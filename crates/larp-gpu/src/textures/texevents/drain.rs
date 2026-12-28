//! Uploads handed to a submission.

use super::*;

/// One copy of [`ObjectUpload::copies`].
pub(super) type ObjectCopy = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT);

/// Drops from `uploads` (in recording order) each copy that a later upload
/// of the same run of adjacent uploads into one texture (`same`) writes
/// again whole ([`retain_object_copies`]), and the uploads left with none.
/// Only adjacent uploads into the one texture are looked at: nothing else
/// (another texture that may share its memory) is recorded between them.
pub(super) fn drop_overwritten_copies<T>(
    uploads: &mut Vec<T>,
    same: impl Fn(&T, &T) -> bool,
    copies: impl Fn(&mut T) -> &mut Vec<ObjectCopy>,
) {
    let before = uploads.len();
    let mut dropped = 0u64;
    for run in uploads.chunk_by_mut(|a, b| same(a, b)) {
        if run.len() < 2 {
            continue;
        }
        let mut seen = BTreeSet::new();
        for upload in run.iter_mut().rev() {
            let c = copies(upload);
            let had = c.len();
            retain_object_copies(c, &mut seen);
            dropped += (had - c.len()) as u64;
        }
    }
    if dropped != 0 {
        uploads.retain_mut(|u| !copies(u).is_empty());
        tracing::trace!(dropped, uploads_dropped = before - uploads.len(), "texture events: overwritten object copies dropped");
    }
}

/// Keeps the copies of `copies` whose destination (subresource, and the
/// footprint's format and extent, which a copy to the origin with no box
/// writes whole) no later copy writes: none in `seen` (a later upload's),
/// none later in `copies`. Adds those kept to `seen`.
pub(super) fn retain_object_copies(copies: &mut Vec<ObjectCopy>, seen: &mut BTreeSet<(u32, i32, u32, u32, u32)>) {
    // Last first: the last write of a destination is the one kept.
    let keep: Vec<bool> = copies
        .iter()
        .rev()
        .map(|(sub, at)| {
            let f = at.Footprint;
            seen.insert((*sub, f.Format.0, f.Width, f.Height, f.Depth))
        })
        .collect();
    let mut keep = keep.into_iter().rev();
    copies.retain(|_| keep.next().unwrap_or(true));
}

/// An upload a drain records.
pub(crate) struct Upload {
    pub(crate) hosted: Arc<Hosted>,
    /// The address its texture is placed at.
    pub(crate) address: u64,
    /// The upload memory and the offset of its bytes, with the shape that
    /// lays them out; none: no copy.
    pub(super) from: Option<(ID3D12Resource, u64, Arc<Shape>)>,
}
// SAFETY: D3D12 resources are free-threaded.
unsafe impl Send for Upload {}

impl Upload {
    /// The upload memory it copies from, to hold until its submission
    /// finished.
    pub(crate) fn buffer(&self) -> Option<ID3D12Resource> {
        self.from.as_ref().map(|(buffer, _, _)| buffer.clone())
    }

    /// The upload buffer, and per subresource of the host texture the
    /// footprint of its bytes in it.
    pub(crate) fn copies(&self) -> Option<(&ID3D12Resource, impl Iterator<Item = (u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)> + '_)> {
        let (buffer, offset, shape) = self.from.as_ref()?;
        let f = shape.footprints.get()?.as_ref()?;
        let copies = f
            .parts
            .iter()
            .zip(&f.subresources)
            .map(move |(p, &sub)| {
                let mut footprint = p.footprint;
                footprint.Offset += offset;
                (sub, footprint)
            });
        Some((buffer, copies))
    }
}

/// First occurrence in drain order. The small case needs no hash table.
/// No slot or address is remembered across a drain or a publication.
pub(super) fn distinct_handles(first: &mut Vec<u64>, second: Option<&mut Vec<u64>>) {
    let total = first.len() + second.as_ref().map_or(0, |v| v.len());
    if total <= 1 {
        return;
    }
    if second.as_ref().is_none_or(|v| v.is_empty()) && first.is_sorted() {
        first.dedup();
        return;
    }
    if total <= 8 {
        let mut seen = [0; 8];
        let mut n = 0;
        let mut unique = |h: &u64| {
            if seen[..n].contains(h) {
                return false;
            }
            seen[n] = *h;
            n += 1;
            true
        };
        first.retain(&mut unique);
        if let Some(second) = second {
            second.retain(unique);
        }
        return;
    }
    let mut seen = crate::host::FastSet::with_capacity_and_hasher(total, Default::default());
    first.retain(|&h| seen.insert(h));
    if let Some(second) = second {
        second.retain(|&h| seen.insert(h));
    }
}

/// A drain's requests to remake the *current* record of each slot: a
/// mirror of a written slot, or a level refresh (`LARP_FILLED_LEVELS`, a
/// mip handle's exchange). Keep the first request of each slot; a forced
/// level refresh takes precedence over a mirror of the same slot, and
/// first-seen order is kept within each group (VODKA v0.7.7 7b81822).
pub(super) fn distinct_drain_requests(mirrors: &mut Vec<u64>, remakes: &mut Vec<u64>) {
    if remakes.is_empty() {
        distinct_handles(mirrors, None);
    } else {
        distinct_handles(remakes, Some(mirrors));
    }
}

/// Slots a submission's drain makes again, in order (`Host::texture_send`
/// remakes each, `crate::descriptor::remake`). Iterating them opens one
/// batch for all of them on the iterating thread
/// (`crate::descriptor::drain_batch`, VODKA v0.7.7 7b81822): identical
/// texture views are made once in a private CPU-only heap and copied into
/// each slot, and the judgement knows the batch's level refresh. With
/// `LARP_W4_PLACED_SRV_CACHE=0` (the SRV reuse lever,
/// `crate::descriptor::remake_batch_on`) each slot is made alone.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Remakes {
    pub(super) handles: Vec<u64>,
    pub(super) force_level_refresh: bool,
}

impl Remakes {
    pub(super) fn new(handles: Vec<u64>, force_level_refresh: bool) -> Self {
        Self { handles, force_level_refresh }
    }

    pub(crate) fn len(&self) -> usize {
        self.handles.len()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn is_empty(&self) -> bool {
        self.handles.is_empty()
    }

    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn as_slice(&self) -> &[u64] {
        &self.handles
    }
}

/// The slots of [`Remakes`], with the drain batch open until dropped.
pub(crate) struct RemakesIter {
    pub(super) handles: std::vec::IntoIter<u64>,
    pub(super) _batch: Option<crate::descriptor::DrainBatch>,
}

impl Iterator for RemakesIter {
    type Item = u64;

    fn next(&mut self) -> Option<u64> {
        self.handles.next()
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        self.handles.size_hint()
    }
}

impl IntoIterator for Remakes {
    type Item = u64;
    type IntoIter = RemakesIter;

    fn into_iter(self) -> RemakesIter {
        let batch = (!self.handles.is_empty())
            .then(|| crate::descriptor::drain_batch(self.force_level_refresh, self.handles.len()))
            .flatten();
        RemakesIter { handles: self.handles.into_iter(), _batch: batch }
    }
}

/// What a submission puts ahead of its lists ([`take`]).
pub(crate) struct Drained {
    /// Slots showing that texture, whose memory the title released: made
    /// null, if they still show it, once the lists sent by then have
    /// finished ([`linger`]).
    pub(crate) unbind: Vec<(u64, Arc<Hosted>)>,
    pub(crate) uploads: Vec<Upload>,
    pub(crate) mirrors: Remakes,
    /// Slots made again whatever their record (`LARP_FILLED_LEVELS`).
    pub(crate) remakes: Remakes,
}

impl Drained {
    /// The made textures none of whose uploads here has a copy, and that never
    /// had one, by address, each once: moved to the shader-read state all the
    /// same, for the lists recorded with a view of them, but not counted as
    /// sent ([`Hosted::unfilled`]).
    pub(crate) fn unfilled(&self) -> Vec<(u64, Arc<Hosted>)> {
        if self.uploads.iter().all(|u| u.from.is_some()) {
            return Vec::new();
        }
        let of = |u: &Upload| Arc::as_ptr(&u.hosted) as usize;
        let mut seen: crate::host::FastSet<usize> = self.uploads.iter().filter(|u| u.from.is_some()).map(of).collect();
        self.uploads
            .iter()
            .filter(|u| u.hosted.sent.load(Relaxed) == 0 && u.hosted.made().is_some() && seen.insert(of(u)))
            .map(|u| (u.address, u.hosted.clone()))
            .collect()
    }
}

/// What waits for the submission about to start (`Host::texture_send`):
/// the uploads in event order, those that waited without bytes read and
/// detiled now. None if nothing waits.
pub(crate) fn take() -> Option<Drained> {
    let _zone = larp_tracy::zone!("texture events: take for a submission");
    #[cfg(feature = "diagnostics")]
    {
        static FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
        let frame = crate::frame::current();
        if FRAME.swap(frame, Relaxed) != frame {
            settle(frame);
            check(frame);
            mips::frame(frame);
        }
    }
    #[cfg(feature = "diagnostics")]
    let began = std::time::Instant::now();
    // Every upload that waits has its bytes before it leaves the queue,
    // where a release of its memory still finds it: the drain reads those
    // the texture thread has not reached, and waits for the one it is in.
    if filled_on() {
        filled_watch();
    }
    let due = DRAIN_AT.load(Acquire);
    if due == u64::MAX || (due != 0 && arena_tick(std::time::Instant::now()) < due) {
        return None;
    }
    let mut read = None;
    let (pending, mut mirrors, unbind, mut remakes) = loop {
        let mut idle = None;
        let taken = with_queue(|q| {
            if let Some(last) = q.last_cut && q.spares.len() >= SPARES {
                idle = trim_idle(&mut q.arena, q.spares.len(), last.elapsed());
                if idle.is_some() {
                    q.last_cut = None;
                }
            }
            let unread: Vec<_> = q.after_read(&read).iter()
                // Never block unrelated uploads behind an event mutex.
                // Recheck a busy event in read_late after unlocking QUEUE.
                .filter(|p| p.late.state.try_lock().map_or(true, |state| state.pending()))
                .map(|p| p.late.clone())
                .collect();
            if !unread.is_empty() {
                let last = q.uploads.len() - 1;
                return Err((unread, (last, q.uploads[last].late.clone())));
            }
            if q.uploads.is_empty() && q.mirrors.is_empty() && q.unbind.is_empty() && q.remakes.is_empty() {
                return Ok(None);
            }
            q.clear_bytes();
            Ok(Some((
                q.take_uploads(),
                std::mem::take(&mut q.mirrors),
                std::mem::take(&mut q.unbind),
                std::mem::take(&mut q.remakes),
            )))
        });
        drop(idle); // COM release outside QUEUE, even on an empty submission.
        match taken {
            Ok(taken) => break taken?,
            Err((unread, through)) => {
                for late in &unread {
                    read_late(late, true);
                }
                // Drain reads finish in Read or Dropped. Release can only
                // turn Read into Dropped, never back into pending work.
                read = Some(through);
            }
        }
    };
    add(DRAINS, 1);
    // These are requests to remake the *current* record, not snapshots.
    // Both lists are processed as By::Drain after all uploads, with no
    // publication in between. A forced level refresh takes precedence over
    // a mirror of the same slot; keep first-seen order within each group.
    // Uploads, unbinds, mip exchanges and later due flips are independent
    // events.
    static BATCH_REMAKE: OnceLock<bool> = OnceLock::new();
    if crate::perf_flags::env_bool_default_on(&BATCH_REMAKE, "LARP_BATCH_REMAKE", "batched texture slot remakes") {
        distinct_drain_requests(&mut mirrors, &mut remakes);
    } else {
        distinct_handles(&mut mirrors, Some(&mut remakes));
    }
    let mut uploads = Vec::with_capacity(pending.len());
    #[cfg(feature = "diagnostics")]
    let now = crate::frame::current();
    for p in pending {
        let late = p.late;
        late.hosted.queued.fetch_sub(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        waited(now.saturating_sub(p.frame), late.hosted.ready());
        let from = match std::mem::replace(&mut *late.state(), Bytes::Dropped) {
            Bytes::Read(Some((buffer, offset)), _) => Some((buffer, offset, late.shape.clone())),
            _ => None,
        };
        if let Some((_, _, shape)) = &from
            && let Some(Some(f)) = shape.footprints.get()
        {
            add(COPIES, f.parts.len() as u64);
        }
        // (Nothing to record: it stays as it is, in the shader-read state.)
        if from.is_none() && late.hosted.ready() {
            continue;
        }
        uploads.push(Upload { hosted: late.hosted.clone(), address: late.address, from });
    }
    #[cfg(feature = "diagnostics")]
    add(DRAIN_US, began.elapsed().as_micros() as u64);
    Some(Drained { unbind, uploads, mirrors: Remakes::new(mirrors, false), remakes: Remakes::new(remakes, true) })
}
