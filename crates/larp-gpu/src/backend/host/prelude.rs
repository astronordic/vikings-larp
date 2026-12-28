//! The work sent ahead of a submission's own lists.

use super::*;

/// Appends `range` to the slot for `key` in `out`, creating the slot via
/// `make` on first sight and deduplicating identical ranges within it.
pub(super) fn push_declared_range<T>(
    out: &mut Vec<(T, Vec<(usize, usize)>)>,
    by_key: &mut FastMap<usize, usize>,
    key: usize,
    make: impl FnOnce() -> T,
    range: (usize, usize),
) {
    if let Some(&idx) = by_key.get(&key) {
        let ranges = &mut out[idx].1;
        if !ranges.contains(&range) {
            ranges.push(range);
        }
    } else {
        let idx = out.len();
        by_key.insert(key, idx);
        out.push((make(), vec![range]));
    }
}

/// Keep the flight's original first-seen ranges intact. Only the compare
/// uses the sorted union. Card backing is fixed at Shadow creation.
pub(super) fn compare_ranges(back: &[Declared]) -> Vec<Declared> {
    back.iter().filter(|(s, _)| s.carded()).map(|(shadow, ranges)| {
        let mut joined = ranges.clone();
        join_ranges(&mut joined, []);
        (shadow.clone(), joined)
    }).collect()
}

/// The ranges the shaders of `runs` may write, per host copy, as declared.
/// One list's lock at a time: a submission may name a list twice.
pub(super) fn declared_writes(runs: &[&HostList], writes: &[(usize, usize)]) -> Vec<Declared> {
    let mut back: Vec<Declared> = Vec::new();
    let mut by_shadow: FastMap<usize, usize> = FastMap::default();
    let mut add = |shadow: &std::sync::Arc<crate::shadow::Shadow>, address: usize, len: usize| {
        push_declared_range(
            &mut back,
            &mut by_shadow,
            std::sync::Arc::as_ptr(shadow) as usize,
            || shadow.clone(),
            (address, address + len),
        );
    };
    let mut writes = writes.iter().copied().peekable();
    for (i, list) in runs.iter().enumerate() {
        if writes.peek().is_some_and(|&(list, _)| list == i) {
            let deferred = list.deferred();
            while let Some((_, index)) = writes.next_if(|&(list, _)| list == i) {
                let Step::GpuWrite(shadow, address, len) = &deferred.copies[index] else {
                    unreachable!("submitted list changed during preparation");
                };
                add(shadow, *address, *len);
            }
        }
        // What the list's card copies write ([`copy_late`]).
        if list.has_dirty(DIRTY_CARD_DECLARED) {
            for (shadow, address, len) in list.card_declared.lock().unwrap_or_else(|e| e.into_inner()).iter() {
                add(shadow, *address, *len);
            }
        }
    }
    back
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
pub(super) fn read_backs(list: &HostList) {
    #[cfg(feature = "replay")]
    crate::sharpen::replay::record::land(list);
    // Diagnostics: the constants the list read in the heap view, against
    // what they held at its submission.
    #[cfg(feature = "diagnostics")]
    list.deferred().heap_constants.compare();
    let texture_backs = std::mem::take(&mut list.deferred().texture_backs);
    if !texture_backs.is_empty() {
        crate::copyback::ran(texture_backs);
    }
    let readback_backs = std::mem::take(&mut list.deferred().readback_backs);
    if !readback_backs.is_empty() {
        crate::copyback::readbacks::land(readback_backs);
    }
    for (buffer, at, rows) in &list.deferred().backs {
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours, written by the list that has
        // run; the title's destination holds every row (checked when the
        // copy was recorded).
        unsafe {
            if buffer.Map(0, None, Some(&mut data)).is_ok() && !data.is_null() {
                let from = data.cast::<u8>().cast_const();
                for (src, dst) in rows.offsets() {
                    std::ptr::copy_nonoverlapping(from.add(src), (*at as *mut u8).add(dst), rows.row);
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

/// After the card ran what declared `back`: what shaders wrote there goes
/// into title memory, and the ranges are done with.
pub(super) fn hand_back(back: &[Declared]) {
    let _zone = larp_tracy::zone!("hand back what shaders wrote");
    // Every range first (the pieces that differ, found on several threads),
    // then the merges, in order. Each byte compared once: the world
    // declares dozens of views of its 174 MB heap that overlap almost
    // entirely, and comparing every one whole was gigabytes a frame
    // (0.3-0.5 s) for the few MB shaders wrote. Only ranges that overlap or
    // touch are joined: what lies between two was not given to shaders
    // (the snapshot does not hold it).
    let mut work: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize)> = Vec::new();
    for (shadow, declared) in back {
        if shadow.carded() {
            // Done before (`Host::card_back`).
            continue;
        }
        let mut sorted = declared.clone();
        sorted.sort_unstable();
        let mut spans: Vec<(usize, usize)> = Vec::new();
        for (from, to) in sorted {
            match spans.last_mut() {
                Some(last) if from <= last.1 => last.1 = last.1.max(to),
                _ => spans.push((from, to)),
            }
        }
        work.extend(spans.into_iter().map(|(from, to)| (shadow.clone(), from, to)));
    }
    #[cfg(feature = "diagnostics")]
    let scanning = std::time::Instant::now();
    let found = crate::shadow::find_all(&work);
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::BackScanUs, scanning.elapsed().as_micros() as u64);
    for ((shadow, from, to), found) in work.iter().zip(found) {
        let written = shadow.copy_back_with(*from, to - from, found);
        COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::compared(*from, to - from, written);
    }
    for (shadow, declared) in back {
        shadow.copy_back_done(declared);
    }
}

/// Whether pre-submission helper lists on `GRAPHICS` (`object_send`,
/// `texture_drain`, `mips_send`, `readback_up`) coalesce into the submission's
/// `ExecuteCommandLists` batch instead of submitting separate
/// `ExecuteCommandLists` calls (`LARP_COALESCE_SENDS`: default on; set `0`/`off` to disable).
pub(super) fn coalesce_sends() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        !std::env::var("LARP_COALESCE_SENDS")
            .is_ok_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
    })
}

/// `LARP_WDDM_BATCH` (default on; `0`/`off` turns it off): a synchronous
/// submission's graphics-queue helper lists (`object_send`,
/// `texture_drain`, `mips_send`, the heap scatter, the small sends) are
/// gathered as a submission sent ahead gathers them, and sent in one
/// `ExecuteCommandLists` ahead of its lists ([`submit_batch::Batching::Flush`]),
/// instead of one WDDM submission each with a gap on the card between
/// them. Every flush point that sends gathered lists before a CPU wait
/// still does; no list changes queue or moves past a fence mark. With
/// `LARP_COALESCE_SENDS=0` nothing is gathered. Adapted from
/// larp-more-better v0.6.3 `LARP_WDDM_BATCH` (GPL-3.0-or-later).
pub(super) fn wddm_batching(
    batching: submit_batch::Batching,
    late: bool,
    coalesce: bool,
    wddm: bool,
) -> submit_batch::Batching {
    if wddm && coalesce && !late && batching == submit_batch::Batching::Separate {
        submit_batch::Batching::Flush
    } else {
        batching
    }
}

pub(super) fn early_sends_signal() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        crate::enabled_by_default("LARP_EARLY_SENDS_SIGNAL")
            && crate::queues::for_kind(D3D12_COMMAND_LIST_TYPE_COMPUTE.0 as u32)
                == crate::queues::COMPUTE
    })
}

pub(super) fn mip_transition_needed(before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> bool {
    // A loaded mip can be read by shaders and copied at the same time.
    before != after && !(after == D3D12_RESOURCE_STATE_COPY_SOURCE && before.0 & after.0 != 0)
}

pub(super) fn mip_needs_list(ops: usize, mut states: impl Iterator<Item = (D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES)>) -> bool {
    ops != 0 || states.any(|(before, rest)| mip_transition_needed(before, rest))
}

pub(super) fn mip_needs_wait(changed: bool, ready: bool, exposed: bool) -> bool {
    changed && (ready || exposed)
}

/// Whether a drain's texture uploads must go behind the compute queue's
/// flights: a texture moved into the copy state, or one already exposed to
/// a slot (its first upload must not land while async compute samples it).
pub(super) fn upload_conflicts(to_copy: bool, mut exposed: impl Iterator<Item = bool>) -> bool {
    to_copy || exposed.any(|e| e)
}

pub(super) fn split_sends(enabled: bool, uploads: usize, lists: usize, ends: &[usize]) -> bool {
    // A leading empty group already signals immediately after the prepended uploads.
    enabled && uploads != 0 && ends.first().copied().unwrap_or(lists) != 0
}

/// A result-area settle makes room for card compares. An empty or
/// CPU-only write set cannot consume any flags, even under pressure.
pub(super) fn needs_compare_space<T>(writes: &[T], low: impl FnOnce() -> bool, carded: impl FnMut(&T) -> bool) -> bool {
    !writes.is_empty() && low() && writes.iter().any(carded)
}

/// A mip wave is a contiguous slice of the resolved operations. On a
/// conflict the current operation belongs to the next wave.
pub(super) fn mip_wave<'a, T>(ops: &'a [T], start: &mut usize, end: usize) -> &'a [T] {
    &ops[std::mem::replace(start, end)..end]
}

/// Uploads can be followed by Shows for the same texture. Check the
/// newest textures first and bound the scan even for a large drain.
pub(super) const MIP_SCAN: usize = 4;

/// Keep the first resolved slot for each texture. Build the index only
/// after the first successful insertion beyond the scan limit.
pub(super) fn mip_texture_slot<T>(
    seen: &mut Vec<T>,
    index: &mut FastMap<usize, usize>,
    key: usize,
    key_of: impl Fn(&T) -> usize,
    make: impl FnOnce() -> Option<T>,
) -> Option<usize> {
    use std::collections::hash_map::Entry;

    let next = seen.len();
    if next <= MIP_SCAN {
        if let Some(i) = seen.iter().rposition(|entry| key_of(entry) == key) {
            return Some(i);
        }
        seen.push(make()?);
        if next == MIP_SCAN {
            index.extend(seen.iter().enumerate().map(|(i, entry)| (key_of(entry), i)));
        }
        return Some(next);
    }
    match index.entry(key) {
        Entry::Occupied(entry) => Some(*entry.get()),
        Entry::Vacant(entry) => {
            seen.push(make()?);
            entry.insert(next);
            Some(next)
        }
    }
}

/// Helpers already admitted to the same DIRECT execute have explicit
/// transitions (no intervening state decay). Keep one recording until the
/// next actual flush. Immediate sends and the title lists never enter it.
#[derive(Default)]
pub(super) struct PreludeSends {
    pub(super) number: u64,
    pub(super) open: Option<Small>,
    pub(super) held: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    pub(super) lists: Vec<Option<ID3D12CommandList>>,
    /// Loaded mip handles whose upload was deferred in `lists`; notified via
    /// `crate::mips::sent` immediately after `ExecuteCommandLists`.
    pub(super) mips_sent: Vec<u64>,
    pub(super) heap_scatter: Option<&'static HeapScatter>,
    /// Whether the submission's uploads go ahead of its lists
    /// (`upload_prelude`), else to the copy queue.
    pub(super) leads: bool,
    /// The uploads being recorded for the front of `lists`.
    pub(super) uploads: upload_prelude::UploadPrelude,
    /// `lists` starts with uploads that have not been sent.
    pub(super) uploads_listed: bool,
}

impl PreludeSends {
    pub(super) fn is_empty(&self) -> bool {
        self.open.is_none() && self.lists.is_empty() && !self.uploads.holds()
    }

    /// Whether it holds uploads that have not been sent.
    pub(super) fn holds_uploads(&self) -> bool {
        self.uploads_listed || self.uploads.holds()
    }

    pub(super) fn seal(&mut self) {
        // The uploads ahead of the helpers, whichever were taken first: a
        // helper may read what they write.
        let uploads = self.uploads.close(self.number);
        self.uploads_listed |= !uploads.is_empty();
        self.lists.splice(0..0, uploads);
        if let Some(small) = self.open.take() {
            // SAFETY: the submitter owns the only open recording on this lease.
            if let Err(e) = unsafe { crate::submitzones::host(|| small.1.Close()) } {
                fail(format_args!("the graphics upload list did not close ({e})"));
            }
            self.lists.push(Some((*small.1).clone()));
            keep_small(self.number, small, std::mem::take(&mut self.held));
        }
    }

    pub(super) fn finish(&mut self, graphics_mark: u64) {
        if let Some(scatter) = self.heap_scatter.take() {
            debug_assert_ne!(graphics_mark, 0);
            scatter.sent_graphics_fence.fetch_max(graphics_mark, Ordering::Release);
        }
        if std::mem::take(&mut self.uploads_listed) {
            debug_assert_ne!(graphics_mark, 0);
            upload_prelude::sent(graphics_mark);
        }
        crate::mips::sent(&self.mips_sent);
        self.mips_sent.clear();
    }
}

/// The frame of the last submission prepared for the compute queue
/// ([`split_async_prelude`]).
pub(super) static LAST_COMPUTE_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);

pub(super) fn recent_compute(frame: u64, last: u64) -> bool {
    frame.checked_sub(last).is_some_and(|age| age <= 4)
}

/// `LARP_ASYNC_PRELUDE_SPLIT` (default on; `0`/`off`/`false`/`no` turns
/// it off): while async compute is active, the prepended upload lists get
/// a group (and signal) of their own, so compute waits for the uploads
/// rather than the first title group behind them. Adapted from VODKA
/// v0.7.7 (`294efd7` G1, GPL-3.0-or-later).
pub(super) fn split_async_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::queues::async_compute()
            && crate::barriers::runtime_switch_on(std::env::var("LARP_ASYNC_PRELUDE_SPLIT").ok().as_deref());
        tracing::info!(on, "host: upload prelude signalled apart while async compute runs (LARP_ASYNC_PRELUDE_SPLIT)");
        on
    }) && recent_compute(crate::frame::current(), LAST_COMPUTE_FRAME.load(Ordering::Relaxed))
}

#[test]
pub(super) fn async_prelude_requires_recent_compute() {
    assert!(!recent_compute(0, u64::MAX));
    assert!(recent_compute(0, 0));
    assert!(recent_compute(12, 8));
    assert!(!recent_compute(13, 8));
}

/// Return the upload mark and just the marks for title writes. A synthetic
/// upload boundary must never satisfy a title write.
pub(super) fn submission_marks(marks: &[u64], fence: u64, split: bool) -> (u64, &[u64]) {
    (marks.first().copied().unwrap_or(fence), &marks[usize::from(split)..])
}

/// Prepends `prefix` to `target` (preserving relative order in both) and
/// shifts every group-end index in `ends` by `prefix.len()`.
pub(super) fn prepend_batch<T>(prefix: &mut Vec<T>, target: &mut Vec<T>, ends: &mut Vec<usize>, split: bool) -> bool {
    let n = prefix.len();
    if n == 0 {
        return false;
    }
    let split = split && !target.is_empty();
    submit_batch::prepend(prefix, target, ends);
    std::mem::swap(prefix, target);
    if split {
        ends.insert(0, n);
    }
    split
}

/// P0 (#5707): fires `heapfeed::executed` for a cut submission once its
/// lists are handed to the card, on every path past `heapfeed::cut` (else
/// `EXECUTED` would stick below `CUT` and direct writes would fall back
/// forever). Fire explicitly after the execute; the drop is only a backstop
/// (`fail` aborts instead of returning, so it never fires on failure).
pub(super) struct CutExecuted {
    pub(super) number: u64,
    pub(super) fired: bool,
}

impl CutExecuted {
    pub(super) fn executed(number: u64) -> Self {
        Self { number, fired: false }
    }

    pub(super) fn fire(&mut self) {
        if !self.fired {
            self.fired = true;
            crate::heapfeed::executed(self.number);
        }
    }
}

impl Drop for CutExecuted {
    fn drop(&mut self) {
        self.fire();
    }
}

/// Query the supplied device, including WARP for offline preparation.
/// An inconclusive query leaves offline pipeline checks to the driver.
/// Adapted from hodenbaer (6d68f383, #1430).
pub fn mesh_shader_support(device: &ID3D12Device) -> Option<bool> {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
        HighestShaderModel: D3D_SHADER_MODEL_6_6,
    };
    // SAFETY: each query writes its own structure of the given size.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS7,
                (&raw mut options).cast(),
                size_of_val(&options) as u32,
            )
            .ok()?;
        if options.MeshShaderTier == D3D12_MESH_SHADER_TIER_NOT_SUPPORTED {
            return Some(false);
        }
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_SHADER_MODEL,
                (&raw mut model).cast(),
                size_of_val(&model) as u32,
            )
            .ok()?;
    }
    Some(model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0)
}
