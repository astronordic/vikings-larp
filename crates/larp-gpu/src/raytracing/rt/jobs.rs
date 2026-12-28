//! A build asked for by the title, checked against the one before.

use super::*;

/// In place of the DLL's `BuildRaytracingAccelerationStructureBatched2X(list, count, descs)`:
/// the title's asks for compacted sizes (the descriptions' post-build information) are
/// answered from the host structures.
///
/// Each structure is built at its destination, in the block of the title's structure memory
/// it lies in, when its host size fits the range the title gave it ([`placed`], decided here,
/// where no lock of the layer is held: the arena's entries take a lock of the title's), with
/// the scratch the title gave it ([`title_scratch`]).
pub(crate) fn built(list: usize, count: u32, descs: *const u8) {
    let count = u64::from(count.min(4096));
    if off() {
        ready();
        answer_off(list, count, descs as u64);
        return;
    }
    let Some(ready) = ready() else { return };
    C[C_CALL_BUILDS].fetch_add(1, Ordering::Relaxed);
    // Every description's scratch address (+0x28): each build's range ends where the next of
    // the call begins.
    let records = Records::read(descs as u64, count);
    let scratches: smallvec::SmallVec<[u64; 32]> = (0..count).map(|i| records.u64(i, 0x28).unwrap_or(0)).collect();
    let ordered_scratches = ordered_scratch_addresses(&scratches);
    let mut after = 0;
    let mut jobs = Vec::with_capacity(count as usize);
    for i in 0..count {
        let Some(dest) = records.u64(i, 0).filter(|&a| a != 0) else { continue };
        let posts = post_asks(records.u32(i, 0x30), records.u64(i, 0x38));
        if let Some(mut job) = job(dest, records.header(i)) {
            job.posts = posts;
            // Decide before placement and keep this decision through publication.
            let full_tlas = job.top && vendor::full_tlas_builds();
            job.flags = full_build_flags(job.flags, full_tlas);
            size_job(ready, &mut job);
            // An update writes where its source stands and needs the source's bytes (D3D12: "the
            // memory requirement for the output acceleration structure is the same as in the
            // input"), not a full build's: the title updates a compacted structure in the range
            // it allocated at the compacted size. An update with no structure to update is made
            // a full build ([`record_jobs`]) and needs a full build's.
            // Place an oversized BLAS in a slab now, while it is safe to
            // consult the title's allocation table.
            let standing = if job.flags & PERFORM_UPDATE != 0 {
                let m = map_read();
                m.as_ref().and_then(|m| m.get(&dest)).and_then(|s| {
                    let flags = resolved_build_flags(job.flags, Some(s.update_source()), job.top, job.geom_sig);
                    (flags & PERFORM_UPDATE != 0).then_some(s.size)
                })
            } else {
                None
            };
            let (need, what) = match standing {
                Some(size) => (size, "an update"),
                None if job.flags & PERFORM_UPDATE != 0 => (job.info.ResultDataMaxSizeInBytes, "a rebuilt structure"),
                None => (job.info.ResultDataMaxSizeInBytes, "a build"),
            };
            let scratch_need = job.scratch_size(standing.is_some());
            let at = scratches[i as usize];
            let next = next_scratch(&ordered_scratches, at, &mut after);
            let rebuilt = standing.is_none() && job.flags & PERFORM_UPDATE != 0 && rebuild_scratch();
            let Some((scratch, buffer)) = title_scratch(at, next, scratch_need, full_tlas || rebuilt) else {
                let why = if standing.is_none() && job.flags & PERFORM_UPDATE != 0 {
                    "an update without its structure refused for its scratch; need"
                } else {
                    "build refused for its scratch; need"
                };
                crate::rtmiss::note_once(dest, why, scratch_need);
                continue;
            };
            let Some(placement) = placed(dest, need, job.top, what) else { continue };
            job.placement = placement;
            job.scratch = scratch;
            job.scratch_buffer = buffer;
            jobs.push(job);
        }
    }
    record(list, jobs, false);
}

impl Job {
    /// The scratch contents of a full build are private (the parallel
    /// builder may already substitute its own allocation). Different
    /// offsets do not change its output. Keep the old exact-match rule
    /// for updates, which can be promoted and re-sized during recording.
    pub(super) fn equivalent_scratch(&self, prior: &Job) -> bool {
        if self.scratch == prior.scratch {
            return true;
        }
        if self.flags & PERFORM_UPDATE != 0 || self.info.ScratchDataSizeInBytes != prior.info.ScratchDataSizeInBytes
            || self.info.ResultDataMaxSizeInBytes != prior.info.ResultDataMaxSizeInBytes
        {
            return false;
        }
        [self, prior].iter().all(|job| {
            job.scratch.is_some_and(|(at, len)| {
                let need = job.scratch_size(false);
                at != 0 && at.is_multiple_of(256) && need != 0 && len >= need
                    && disjoint_copy(at, need, job.dest, job.info.ResultDataMaxSizeInBytes)
            })
        })
    }

    /// Requests in one native batch see the same input buffers. Never
    /// carry this proof across a command, a post-build query or an allocation
    /// change. A layout signature alone says nothing about input addresses.
    pub(super) fn repeats_build(&self, prior: &Job) -> bool {
        if self.dest != prior.dest
            || self.flags != prior.flags || self.top != prior.top || self.count != prior.count
            || !self.posts.is_empty() || !prior.posts.is_empty() || !self.equivalent_scratch(prior)
            || self.flags & ALLOW_COMPACTION != 0 || self.geom_sig != prior.geom_sig
        {
            return false;
        }
        if self.top {
            // A synthetic refit has a per-build refresh cadence and CPU
            // activity snapshot. Leave that sequence intact.
            return self.instances == prior.instances && self.instance_at == prior.instance_at
                && (self.flags & PERFORM_UPDATE != 0 || tl_refit_every().is_none());
        }
        self.transforms == prior.transforms && self.decodes == prior.decodes && self.positions == prior.positions
            && self.geometries.len() == prior.geometries.len()
            && self.geometries.iter().zip(&prior.geometries).all(|(a, b)| {
                if a.Type != D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES || b.Type != a.Type || a.Flags != b.Flags {
                    return false;
                }
                // SAFETY: both geometry unions contain triangle descriptions.
                let (x, y) = unsafe { (a.Anonymous.Triangles, b.Anonymous.Triangles) };
                x.Transform3x4 == y.Transform3x4 && x.IndexFormat == y.IndexFormat && x.VertexFormat == y.VertexFormat
                    && x.IndexCount == y.IndexCount && x.VertexCount == y.VertexCount && x.IndexBuffer == y.IndexBuffer
                    && x.VertexBuffer.StartAddress == y.VertexBuffer.StartAddress
                    && x.VertexBuffer.StrideInBytes == y.VertexBuffer.StrideInBytes
            })
    }

    pub(super) fn scratch_size(&self, updating: bool) -> u64 {
        if updating { self.info.UpdateScratchDataSizeInBytes } else { self.info.ScratchDataSizeInBytes }
    }

    /// Makes an update a full build, for want of a structure it can update. The title's
    /// scratch then holds an update's only: a short one gives way to the layer's. So does
    /// the place of a compacted bottom level to a slab, as in [`placed`]. A top level that
    /// does not fit its place keeps both, and is refused.
    pub(super) fn rebuild(&mut self) {
        let need = self.info.ResultDataMaxSizeInBytes;
        if let Placement::Block { capacity, .. } = self.placement
            && capacity < need
        {
            if !needs_blas_slab(self.top, capacity, need) {
                return;
            }
            self.placement = Placement::Slab;
        }
        if self.scratch.is_some_and(|(gpu, range)| private_scratch(true, gpu, range, self.scratch_size(false))) {
            self.scratch = None;
            self.scratch_buffer = None;
        }
    }

    pub(super) fn same_block_build(&self, prior: &Job) -> bool {
        self.repeats_build(prior) && matches!((&self.placement, &prior.placement),
            (Placement::Block { resource: a, capacity: x, .. }, Placement::Block { resource: b, capacity: y, .. })
            if a == b && x == y)
    }
}

#[test]
pub(super) fn identical_full_blas_can_use_distinct_valid_scratch_only() {
    let full = |at| {
        let mut j = job(0x2000, Ok(Header { top: false, flags: 0, count: 0, descs: 0 })).unwrap();
        j.scratch = Some((at, 1024));
        j.info.ResultDataMaxSizeInBytes = 512;
        j.info.ScratchDataSizeInBytes = 512;
        j
    };
    let mut a = full(0x4000);
    let mut b = full(0x5000);
    assert!(a.repeats_build(&b));
    for invalid in [None, Some((0x2000, 512)), Some((0x5001, 1024)), Some((0x5000, 511))] {
        b.scratch = invalid;
        assert!(!a.repeats_build(&b));
    }
    b.scratch = Some((0x5000, 1024));
    b.posts.push(8);
    assert!(!a.repeats_build(&b));
    b.posts.clear();
    a.flags = PERFORM_UPDATE;
    b.flags = PERFORM_UPDATE;
    assert!(!a.repeats_build(&b));
}

#[test]
pub(super) fn an_update_made_a_full_build_takes_the_layers_scratch_where_the_titles_is_short() {
    let rebuilt = |top, scratch| {
        let mut j = job(0x2000, Ok(Header { top, flags: ALLOW_UPDATE | PERFORM_UPDATE, count: 0, descs: 0 })).unwrap();
        j.info.ScratchDataSizeInBytes = 1024;
        j.info.UpdateScratchDataSizeInBytes = 256;
        j.scratch = Some(scratch);
        j.rebuild();
        j.scratch
    };
    for top in [false, true] {
        assert_eq!(rebuilt(top, (0x4000, 256)), None, "an update's");
        // Long enough, or refused as ever.
        for kept in [(0x4000, 1024), (0, 256), (0x4001, 256)] {
            assert_eq!(rebuilt(top, kept), Some(kept));
        }
    }
}

#[test]
pub(super) fn repeat_update_checks_full_inputs_and_excludes_compaction_and_queries() {
    let update = |top| job(256, Ok(Header { top, flags: PERFORM_UPDATE, count: 0, descs: 0 })).unwrap();
    let mut a = update(true);
    let mut b = update(true);
    a.instances = Some((4096, 0));
    assert!(!a.repeats_build(&b));
    b.instances = a.instances;
    assert!(a.repeats_build(&b));
    b.posts.push(8);
    assert!(!a.repeats_build(&b));
    b.posts.clear();
    a.flags |= ALLOW_COMPACTION;
    b.flags = a.flags;
    assert!(!a.repeats_build(&b));
    let mut a = update(false);
    let mut b = update(false);
    let triangle = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        ..Default::default()
    };
    a.geometries.push(triangle);
    b.geometries.push(triangle);
    assert!(a.repeats_build(&b));
    a.flags = 0;
    assert!(!a.repeats_build(&b));
    b.flags = 0;
    assert!(a.repeats_build(&b));
    b.transforms.push((0, 32, [1; 12]));
    assert!(!a.repeats_build(&b));
    b.transforms.clear();
    b.scratch = Some((256, 4096));
    assert!(!a.repeats_build(&b));
    b.scratch = None;
    b.geometries[0].Anonymous.Triangles.IndexBuffer = 4096;
    assert!(!a.repeats_build(&b));
}

/// Reject only this build, before changing any standing structure or instance array.
/// A refit promoted to a full build must pass this check again with the full size.
pub(super) fn checked_title_scratch(gpu: u64, range: u64, need: u64) -> Option<(u64, u64)> {
    let why = if gpu == 0 {
        C_SCRATCH_NONE
    } else if !gpu.is_multiple_of(256) {
        C_SCRATCH_UNALIGNED
    } else if range < need {
        C_SCRATCH_SHORT
    } else {
        return Some((gpu, range));
    };
    C[why].fetch_add(1, Ordering::Relaxed);
    None
}

/// The scratch the title gave the build: its address `at` in the
/// title's scratch buffer (`rt_BuildBvhBatch_dup` hands each build of a batch the next range
/// of it, on 256 bytes, of the size its prebuild returned, the host's), as the host address
/// of the buffer's copy, and the bytes to the next distinct start in the same call
/// (`next`) or to the buffer's end. The title's buffer is memory the card
/// owns (`gbuf_new_rw_transient`: the alias pool or the write-combined heap), whose copy is a
/// buffer in the card's memory with unordered access that nothing copies in or out
/// (`crate::shadow`, `owned_copy`), kept by the list it is used on; between batches that
/// reuse the buffer the title puts an unordered access barrier, as on the console. Refused,
/// counted, when missing, unowned or misaligned. A short range is refused
/// except where the title asked for an update and the layer makes a full
/// build (`rebuilt`), which can use private scratch.
pub(super) fn title_scratch(
    at: u64, next: Option<u64>, need: u64, rebuilt: bool,
) -> Option<(Option<(u64, u64)>, Option<ID3D12Resource>)> {
    if at == 0 {
        C[C_SCRATCH_NONE].fetch_add(1, Ordering::Relaxed);
        return None;
    }
    let Some(copy) = crate::shadow::find(at, 1).filter(|c| c.owned()) else {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                at = format_args!("{at:#x}"),
                "host ray tracing: a build's scratch is not in memory the card owns; refused"
            );
        });
        C[C_SCRATCH_NOT_OWNED].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    let left = copy.left(at);
    let range = next.map_or(left, |end| (end - at).min(left));
    let gpu = copy.gpu(at);
    if private_scratch(rebuilt, gpu, range, need) {
        return Some((None, None));
    }
    let scratch = checked_title_scratch(gpu, range, need)?;
    let buffer = narrow_rt_barriers_on().then(|| copy.buffer.clone());
    COPIES.with(|c| c.borrow_mut().push((copy, at, range)));
    Some((Some(scratch), buffer))
}

// `LARP_RT_FULL_TLAS` turns refits of top levels into builds. Preserve
// ALLOW_UPDATE and every other flag used to size the full build.
pub(super) fn full_build_flags(flags: u32, full_tlas: bool) -> u32 {
    if full_tlas { flags & !PERFORM_UPDATE } else { flags }
}

pub(super) fn private_scratch(rebuilt: bool, gpu: u64, range: u64, need: u64) -> bool {
    rebuilt && gpu != 0 && gpu.is_multiple_of(256) && range < need
}

/// `LARP_RT_REBUILD_SCRATCH` (default on; `0`/`off`/`false`/`no` turns it off): an
/// update with no structure to update has what a full build needs ([`Job::rebuild`]).
/// Without it the build is refused for its scratch, and the object stays as it was, or
/// out, in reflections and traced light until the title builds it again.
pub(super) fn rebuild_scratch() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::perf_flags::flag_on_default_on(std::env::var("LARP_RT_REBUILD_SCRATCH").ok().as_deref()))
}

pub(super) fn update_scratch(full_tlas: bool, full: u64, update: u64) -> u64 {
    if full_tlas { update.max(full) } else { update }
}

pub(super) fn ordered_scratch_addresses(addresses: &[u64]) -> std::borrow::Cow<'_, [u64]> {
    if addresses.is_sorted() {
        return std::borrow::Cow::Borrowed(addresses);
    }
    let mut sorted = addresses.to_vec();
    sorted.sort_unstable();
    std::borrow::Cow::Owned(sorted)
}

/// The borrowed slice is in call order. Walk it once, including records
/// whose jobs were refused. Only out-of-order calls need binary searches.
pub(super) fn next_scratch(sorted: &std::borrow::Cow<'_, [u64]>, at: u64, after: &mut usize) -> Option<u64> {
    if matches!(sorted, std::borrow::Cow::Borrowed(_)) {
        while sorted.get(*after).is_some_and(|&start| start <= at) {
            *after += 1;
        }
    } else {
        *after = sorted.partition_point(|&start| start <= at);
    }
    sorted.get(*after).copied()
}

// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later). Snapshot the
// 80-byte records once. A failed bulk read falls back to individual fields.
pub(super) struct Records {
    pub(super) at: u64,
    pub(super) words: Option<smallvec::SmallVec<[u64; 20]>>,
}

impl Records {
    pub(super) fn read(at: u64, count: u64) -> Self {
        let mut words = smallvec::SmallVec::<[u64; 20]>::from_elem(0, (count * 10) as usize);
        // SAFETY: plain data of that many bytes.
        let bytes = unsafe { std::slice::from_raw_parts_mut(words.as_mut_ptr().cast::<u8>(), words.len() * 8) };
        let read = at >= 0x1_0000
            && at.checked_add(bytes.len() as u64).is_some()
            && !bytes.is_empty()
            && ((crate::perf_flags::rt_fast_read()
                && crate::safecopy::copy_known(at as *const u8, bytes.as_mut_ptr(), bytes.len()))
                || crate::host::read_into(at as *const u8, bytes));
        Records { at, words: read.then_some(words) }
    }

    pub(super) fn header(&self, i: u64) -> Result<Header, Refusal> {
        if self.words.is_none() {
            return header(self.at.checked_add(i * 80 + 8).ok_or(Refusal::Unreadable)?);
        }
        let word = |off| self.u32(i, off).ok_or(Refusal::Unreadable);
        checked_header(word(8)?, word(12)?, word(16)?, word(20)?, self.u64(i, 24).ok_or(Refusal::Unreadable)?)
    }

    /// The `u64` at `off` (on 8 bytes) of description `i`.
    pub(super) fn u64(&self, i: u64, off: u64) -> Option<u64> {
        match &self.words {
            Some(w) => w.get((i * 10 + off / 8) as usize).copied(),
            None => read::<u64>(self.at.checked_add(i * 80 + off)?),
        }
    }

    /// The `u32` at `off` (on 4 bytes) of description `i`.
    pub(super) fn u32(&self, i: u64, off: u64) -> Option<u32> {
        match &self.words {
            Some(_) => self.u64(i, off & !7).map(|v| (v >> (8 * (off & 4))) as u32),
            None => read::<u32>(self.at.checked_add(i * 80 + off)?),
        }
    }
}

/// The compacted-size asks of an 80-byte build description, by its post-build descriptions'
/// count (+0x30) and pointer (+0x38) (each D3D12's 16 bytes, the destination then the info
/// type); none where either could not be read. Asks of another type are counted and not
/// answered (the first of each type said once).
pub(super) fn post_asks(n: Option<u32>, at: Option<u64>) -> Vec<u64> {
    let (Some(n), Some(at)) = (n, at) else { return Vec::new() };
    let mut asks = Vec::new();
    for p in 0..u64::from(n.min(16)) {
        let (Some(dest), Some(kind)) = (read::<u64>(at + p * 16), read::<u32>(at + p * 16 + 8)) else { continue };
        if dest == 0 {
            continue;
        }
        if kind == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE.0 as u32 {
            C[C_POST_ASKED].fetch_add(1, Ordering::Relaxed);
            asks.push(dest);
            continue;
        }
        C[C_POST_OTHER_TYPE].fetch_add(1, Ordering::Relaxed);
        static SAID: Mutex<Vec<u32>> = Mutex::new(Vec::new());
        let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
        if !said.contains(&kind) {
            said.push(kind);
            tracing::warn!(
                kind,
                dest = format_args!("{dest:#x}"),
                "host ray tracing: the title asks for post-build information of a type other \
                 than the compacted size; not answered"
            );
        }
    }
    asks
}

/// Answers compacted-size requests on the same submission without recording a BVH build.
pub(super) fn answer_off(list: usize, count: u64, descs: u64) {
    let asks: Vec<_> = (0..count)
        .map(|i| descs + i * 80)
        .filter(|&d| read::<u64>(d).is_some_and(|dest| dest != 0))
        .flat_map(|d| post_asks(read(d + 0x30), read(d + 0x38)))
        .collect();
    if asks.is_empty() {
        return;
    }
    let done = crate::list::with_recording(list as crate::object::This, |l, _| {
        for dest in asks {
            if crate::pieces::holds(dest, 8) {
                crate::pieces::refused(crate::pieces::Refused::PostBuild, dest, 8);
                continue;
            }
            if !crate::regions::owned(dest as usize, 8) {
                C[C_POST_NO_COPY].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            crate::bufobj::destination(dest as usize, 8);
            l.defer_write(dest as *mut u8, crate::queue::Written::Value(OFF_SIZE), 8);
            SLOTS.insert(dest, PostAnswer::Off);
            C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
        }
    });
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
}

/// In place of the DLL's `RehydrateRaytracingAccelerationStructureBatched2X(list, count, descs,
/// cpu)`: full builds from the descriptions' inputs. Diagnostics builds also count the opaque
/// bits of the dehydrated leaves against the geometries' flags ([`leaf_flags`]).
pub(crate) fn rehydrated(list: usize, count: u32, descs: *const u8, cpu: *const u64) {
    if off() {
        ready();
        return;
    }
    let Some(ready) = ready() else { return };
    C[C_CALL_REHYDRATES].fetch_add(1, Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = cpu;
    let mut jobs = Vec::new();
    // (the description's index, its address, its destination)
    let dests: Vec<(u64, u64, u64)> = (0..u64::from(count.min(4096)))
        .filter_map(|i| {
            let d = descs as u64 + i * 48;
            read::<u64>(d).filter(|&a| a != 0).map(|dest| (i, d, dest))
        })
        .collect();
    // A rehydrate where a structure stands: the title rehydrates a blob again while its
    // resource is loaded (or names one where its memory was not seen taken back).
    let over = map_read().as_ref().map_or(0, |m| dests.iter().filter(|e| m.contains_key(&e.2)).count());
    C[C_REHYDRATE_OVER].fetch_add(over as u64, Ordering::Relaxed);
    for (i, d, dest) in dests {
        #[cfg(not(feature = "diagnostics"))]
        let _ = i;
        if let Some(mut job) = job(dest, header(d + 8)) {
            job.flags = rehydrate_flags(job.flags, job.top, ready.rt_host.compact_prebuilt_rt);
            size_job(ready, &mut job);
            #[cfg(feature = "diagnostics")]
            leaf_flags(&job, d, cpu as u64, i);
            jobs.push(job);
        }
    }
    record(list, jobs, true);
}
