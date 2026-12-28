//! Builds recorded: the batches, their order and their scratch memory.

use super::*;

/// Records `jobs` on the host list of the title's list `list`: the decodes and instance
/// passes, then the builds and the compacted sizes.
pub(super) fn record(list: usize, jobs: Vec<Job>, rehydrate: bool) {
    let copies = COPIES.with(|c| std::mem::take(&mut *c.borrow_mut()));
    if jobs.is_empty() {
        return;
    }
    let Some(ready) = made() else { return };
    let done = crate::list::with_recording(list as crate::object::This, |l, state| {
        for (copy, at, len) in &copies {
            copy.refresh(l, *at, *len, Ask::sized(Who::RtRange, *len));
        }
        let passes = record_jobs(ready, l, jobs, rehydrate);
        if passes {
            // Our passes set the compute root signature and pipeline.
            state.host_compute_lost();
        }
    });
    if done.is_none() {
        C[C_NO_LIST].fetch_add(1, Ordering::Relaxed);
    }
}

/// Takes the next entry for a job index from an index-sorted table list.
#[inline]
pub(super) fn next_indexed<'a, T>(items: &'a [(usize, T)], cursor: &mut usize, index: usize) -> Option<&'a T> {
    while items.get(*cursor).is_some_and(|(at, _)| *at < index) {
        *cursor += 1;
    }
    let (at, item) = items.get(*cursor)?;
    if *at != index {
        return None;
    }
    *cursor += 1;
    Some(item)
}

#[cfg(test)]
pub(super) mod indexed_table_tests {
    use super::next_indexed;

    #[test]
    fn sorted_cursor_matches_linear_lookup_for_sparse_indices() {
        let tables = [(1usize, 10usize), (4, 40), (7, 70)];
        let mut cursor = 0;

        for index in 0..9 {
            let expected = tables
                .iter()
                .find(|(at, _)| *at == index)
                .map(|(_, value)| value);
            assert_eq!(next_indexed(&tables, &mut cursor, index), expected);
        }
        assert_eq!(cursor, tables.len());
    }

    #[test]
    #[ignore = "microbenchmark; run in release mode with --ignored --nocapture"]
    fn benchmark_sorted_table_cursor() {
        use std::{hint::black_box, time::Instant};

        for (jobs, rounds) in [(64usize, 1_000usize), (256, 250), (1_024, 50), (4_096, 5)] {
            // Half the jobs have a table, matching a sparse set of top-level builds.
            let tables: Vec<(usize, usize)> =
                (0..jobs).step_by(2).map(|index| (index, index)).collect();

            let begin = Instant::now();
            for _ in 0..rounds {
                for job in 0..jobs {
                    black_box(
                        tables
                            .iter()
                            .find(|(at, _)| *at == job)
                            .map(|(_, value)| value),
                    );
                }
            }
            let linear = begin.elapsed();

            let begin = Instant::now();
            for _ in 0..rounds {
                let mut cursor = 0;
                for job in 0..jobs {
                    black_box(next_indexed(&tables, &mut cursor, job));
                }
            }
            let sorted = begin.elapsed();

            println!(
                "rt_table_lookup jobs={jobs} tables={} rounds={rounds} linear_find={:.2} ms sorted_cursor={:.2} ms speedup={:.2}x",
                tables.len(),
                linear.as_secs_f64() * 1_000.0,
                sorted.as_secs_f64() * 1_000.0,
                linear.as_secs_f64() / sorted.as_secs_f64().max(1e-9),
            );
        }
    }
}

/// Recent outputs of one decoder in one recording call. All source refreshes
/// precede this pass and only its private output buffer is written. Equal SRV
/// addresses and *all* root constants therefore produce identical bytes. The
/// result is read-only after the UAV transition, through the list's own hold.
/// Never carry this across calls: even an in-place refit can change the bytes
/// behind the same address, and other lists may run in a different order.
#[derive(Default)]
pub(super) struct DecodeCache<const N: usize> {
    pub(super) slots: [Option<(u64, [u32; N], u64)>; 16],
}

impl<const N: usize> DecodeCache<N> {
    pub(super) fn output(&mut self, source: u64, constants: [u32; N], next: u64, dispatch: impl FnOnce()) -> u64 {
        // Index by address only. A collision or a different decode of
        // the same view evicts the entry, never substitutes its output.
        let key = source.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let slot = &mut self.slots[(key >> 60) as usize];
        if let Some((old, params, output)) = *slot
            && old == source
            && params == constants
        {
            #[cfg(feature = "diagnostics")]
            DECODES_REUSED.fetch_add(1, Ordering::Relaxed);
            return output;
        }
        dispatch();
        *slot = Some((source, constants, next));
        next
    }
}

/// A build of [`record_jobs`] whose allocations are made, waiting to be published into
/// [`MAP`] with the others of its batch ([`publish_builds`]).
pub(super) struct AcceptedBuild<'p> {
    pub(super) k: usize,
    pub(super) dest: u64,
    /// The build of the generation it was sized against (`None`: none stood).
    pub(super) previous: Option<u64>,
    /// The title's scratch; `None`: a range of the layer's, placed at publication.
    pub(super) title_scratch: Option<u64>,
    pub(super) need: u64,
    pub(super) post: Option<&'p Arc<PostBuild>>,
    pub(super) updating: bool,
    /// A top level built for refits (`LARP_RT_TL_REFIT`): its updates since
    /// its last full build and its instances' active set ([`instance_activity`],
    /// `None`: unknown), noted at publication ([`tl_refit_note`]).
    pub(super) tl_refit: Option<(u32, Option<u64>)>,
    pub(super) counter: usize,
    pub(super) desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    /// Its record; `compactable`, `compacted` and `updated` are set at publication from
    /// the standing record then.
    pub(super) structure: Structure,
}

/// Where [`publish_builds`] puts what [`record_jobs`] goes on with.
pub(super) struct PublishedInto<'a> {
    pub(super) list: u64,
    pub(super) writes: &'a mut Vec<(usize, Arc<Range>)>,
    pub(super) scratch_len: &'a mut u64,
    pub(super) build_memory: &'a mut Vec<BuildMemory>,
    pub(super) build_resources: Option<&'a mut Vec<ID3D12Resource>>,
    pub(super) slots: &'a mut u32,
    pub(super) recording: &'a mut Recordings,
    pub(super) descs: &'a mut Vec<(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<u32>)>,
    #[cfg(feature = "diagnostics")]
    pub(super) published: &'a mut Vec<(usize, bool)>,
}

/// A full build can recur after independent builds in the same call.
/// Check the actual accepted writer, including its allocation and (for
/// TLAS) its BLAS snapshot. Never reuse a prior list's output or infer
/// unchanged geometry from a layout signature.
impl PublishedInto<'_> {
    pub(super) fn repeats_published(
        &self,
        job: &Job,
        earlier: &[Job],
        standing: &Arc<Generation>,
        tables: &[(usize, InstanceTable)],
    ) -> bool {
        if job.flags & (ALLOW_COMPACTION | PERFORM_UPDATE) != 0 || !job.posts.is_empty() {
            return false;
        }
        // Each successful publish appends one write and one descriptor.
        let Some(index) = self.recording.writes.iter().rposition(|(_, g)| Arc::ptr_eq(g, standing)) else {
            return false;
        };
        let k = self.descs[index].1;
        if !job.same_block_build(&earlier[k]) || (!job.top && job.count != 0 && standing.range.is_none()) {
            return false;
        }
        if job.instances.is_some() {
            let Ok(i) = tables.binary_search_by_key(&k, |&(at, _)| at) else { return false };
            if tables[i].1.live.epoch != BOTTOMS.load(Ordering::Acquire) {
                return false;
            }
        }
        let Some((scratch, _)) = job.scratch else { return false };
        self.descs[index + 1..].iter().zip(&self.build_memory[index + 1..]).all(|((d, i, _), m)| {
            let other = &earlier[*i];
            other.top == job.top && other.posts.is_empty() && other.flags & ALLOW_COMPACTION == 0
                && independent_repeat(
                    standing.gpu, standing.size, scratch, job.scratch_size(false), d.DestAccelerationStructureData, m,
                )
        })
    }
}

pub(super) fn independent_repeat(dest: u64, size: u64, scratch: u64, need: u64, other: u64, m: &BuildMemory) -> bool {
    let BuildScratch::TitleAddress(at) = m.scratch else { return false };
    disjoint_copy(dest, size, other, m.size)
        && disjoint_copy(dest, size, at, m.need.max(1))
        && disjoint_copy(scratch, need.max(1), other, m.size)
}

/// The destinations of one batch: a repeat must see the builds before it
/// published ([`record_jobs`] publishes the batch so far first).
#[derive(Default)]
pub(super) struct DestBatch {
    pub(super) seen: Titles,
}

impl DestBatch {
    /// True if `dest` was in the batch before.
    pub(super) fn repeat(&mut self, dest: u64) -> bool {
        !self.seen.insert(dest)
    }
}

/// Whether the record at `dest` is still the generation of build `previous`
/// (`None`: none). Never erase a newer writer.
pub(super) fn still_previous<T>(m: &BTreeMap<u64, Versions<T>>, dest: u64, previous: Option<u64>) -> bool {
    m.get(&dest).map(|s| s.build) == previous
}

/// Publishes `accepted` (emptied) into [`MAP`] under one write lock, in job order: each is
/// revalidated against the generation it was sized against, and a build another writer
/// overtook is dropped (after the lock is let go of: its lease and range go back) and its
/// claim of the destination given back to `access` ([`ListAccess::release`]), so a later
/// cross-list copy from the overtaking writer is not refused for a write that never happens.
pub(super) fn publish_builds(accepted: &mut Vec<AcceptedBuild<'_>>, into: &mut PublishedInto<'_>, access: &mut ListAccess) {
    if accepted.is_empty() {
        return;
    }
    let mut rejected: smallvec::SmallVec<[AcceptedBuild<'_>; 2]> = smallvec::SmallVec::new();
    {
        let mut guard = map();
        let m = guard.get_or_insert_default();
        for mut b in accepted.drain(..) {
            if !still_previous(m, b.dest, b.previous) {
                crate::rtmiss::note(b.dest, "build refused, another came between; list", into.list);
                rejected.push(b);
                continue;
            }
            if !b.structure.top
                && let Some(r) = &b.structure.range
            {
                into.writes.push((b.k, r.clone()));
            }
            let scratch = match b.title_scratch {
                Some(at) => BuildScratch::TitleAddress(at),
                None => {
                    let at = *into.scratch_len;
                    *into.scratch_len += b.need.max(1).next_multiple_of(256);
                    BuildScratch::LayerOffset(at)
                }
            };
            into.build_memory.push(BuildMemory { scratch, need: b.need, size: b.structure.size });
            if let Some(resources) = into.build_resources.as_deref_mut() {
                collect_build_resource(resources, &b.structure.resource);
            }
            // Its compacted size's qword.
            let slot = b.post.map(|p| {
                *into.slots += 1;
                (p.clone(), *into.slots - 1)
            });
            let at = slot.as_ref().map(|(_, index)| *index);
            // (an update keeps the full build's qword of the structure it updates, and its own
            // is its newest update's, [`Structure::compacted_size`])
            // (the source is the generation this list sees, [`current_for_list`])
            let (compacted, updated, prev_compactable) = if b.updating {
                let prev = m.get(&b.dest).and_then(|v| v.for_list(into.list));
                (prev.and_then(|s| s.compacted.clone()), slot, prev.is_some_and(|s| s.compactable))
            } else {
                (slot, None, false)
            };
            b.structure.compactable = compactable_after_build(b.structure.build_flags, b.updating, prev_compactable);
            b.structure.compacted = compacted;
            b.structure.updated = updated;
            let kind = into.recording.put(m, b.dest, into.list, b.structure);
            access.recorded(b.dest, kind);
            if let Some((updates, activity)) = b.tl_refit {
                let build = m.get(&b.dest).map(|s| s.build);
                tl_refit_note(b.dest, build.zip(activity), updates);
            }
            into.descs.push((b.desc, b.k, at));
            C[b.counter].fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            into.published.push((b.k, b.updating));
        }
    }
    // MAP is let go of: the rejected builds' resources go back, then one
    // claim each (a repeat of the destination accepted keeps its own).
    for b in rejected {
        let dest = b.dest;
        drop(b);
        access.release(dest);
    }
}

pub(super) struct InstanceTable {
    pub(super) out: ID3D12Resource,
    pub(super) gpu: u64,
    pub(super) tail: InstanceTail,
    pub(super) upload: InstanceUpload,
    pub(super) live: Arc<Live>,
}

/// Unused space in the last instance UAV, local to this recording. Every
/// slice is written once and consumed after the same UAV -> SRV transition.
#[derive(Clone, Copy, Default)]
pub(super) struct InstanceTail {
    pub(super) next: u64,
    pub(super) left: u64,
}

impl InstanceTail {
    pub(super) fn take(self, count: u32) -> Option<(u64, Self)> {
        let len = instance_bytes(count);
        let left = self.left.checked_sub(len)?;
        Some((self.next, Self { next: self.next.checked_add(len)?, left }))
    }
}

pub(super) fn instance_bytes(count: u32) -> u64 {
    (u64::from(count) * 64).next_multiple_of(256)
}

/// Allocate once for the whole descriptor pass when it fits a normal
/// transient buffer. Each slice keeps its own output and BLAS snapshot.
/// On failure retry the original per-job size, including under pressure.
pub(super) fn instance_buffer<T>(need: u64, batch: u64, mut take: impl FnMut(u64) -> Option<T>) -> Option<T> {
    if batch > need && batch <= TRANSIENT_POOLED_MOST && let Some(buffer) = take(batch) {
        return Some(buffer);
    }
    take(need)
}

/// The instance table of top-level job `k` (`count` instances), pushed onto
/// `tables` (index-sorted: jobs are visited in order); its index there, or
/// `None` where no table or output range could be had. The bottom levels
/// alive ([`live`]) are read now, so the caller publishes this batch's
/// earlier bottom levels first.
/// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
pub(super) fn instance_table_for(
    l: &HostList,
    tables: &mut Vec<(usize, InstanceTable)>,
    table_upload: &mut Option<(Arc<Live>, InstanceUpload)>,
    k: usize,
    count: u32,
    batch: u64,
) -> Option<usize> {
    // This cache belongs to just this recording. Revalidate against the
    // same epoch as live_with's fast path, including after a BLAS publish.
    let live = table_upload.as_ref()
        .filter(|(last, _)| last.epoch == BOTTOMS.load(Ordering::Acquire))
        .map_or_else(|| live(l.id()), |(last, _)| last.clone());
    let upload = instance_table(table_upload, &live, |live| instance_upload(l, live))?;
    let (out, gpu, tail) = if let Some((_, last)) = tables.last()
        && let Some((gpu, tail)) = last.tail.take(count)
    {
        (last.out.clone(), gpu, tail)
    } else {
        let pooled = instance_buffer(instance_bytes(count), batch, |bytes| {
            take_transient_uav(bytes, true, "ray tracing instances")
        })?;
        // SAFETY: a live buffer. The list owns it through the last submission.
        let next = unsafe { pooled.GetGPUVirtualAddress() };
        let space = InstanceTail { next, left: pooled.cap };
        let (gpu, tail) = space.take(count)?;
        let out = pooled.resource().clone();
        l.hold(Box::new(pooled));
        (out, gpu, tail)
    };
    tables.push((k, InstanceTable { out, gpu, tail, upload, live }));
    Some(tables.len() - 1)
}

/// [`record`] on the host list `l`; whether a pass of ours ran.
pub(super) fn record_jobs(ready: &Ready, l: &HostList, mut jobs: Vec<Job>, rehydrate: bool) -> bool {
    let _zone = larp_tracy::zone!("ray tracing: host structure builds recorded");
    let Ok(l4) = l.list.cast::<ID3D12GraphicsCommandList4>() else { return false };
    if !rehydrate && jobs.len() > 1 && coalesce_build_barriers() {
        jobs.dedup_by(|next, prior| next.same_block_build(prior));
    }
    place_transforms(l, &mut jobs);
    if jobs.is_empty() {
        return false;
    }
    // Claim the writes before preparing instance arrays. An outstanding
    // cross-list copy must still see its exact source on every execution.
    let mut access = ListAccess::new(l.id());
    access.writes.reserve(jobs.len());
    {
        let mut active = COPY_ACCESS.lock().unwrap_or_else(|e| e.into_inner());
        jobs.retain_mut(|j| {
            // No compaction can start after this check until we release the
            // writer. A copy that won the race sends this build elsewhere.
            let Some(reuse) = access.claim_build(&mut active, j.dest) else {
                C[C_BUILD_PINNED].fetch_add(1, Ordering::Relaxed);
                crate::rtmiss::note(j.dest, "build refused, its place is still copied from; list", l.id());
                return false;
            };
            j.reuse_slab = reuse;
            true
        });
    }
    if jobs.is_empty() {
        return false;
    }
    // Claim this batch first. Otherwise a mixed batch can compact the very
    // BLAS it is about to overwrite, forcing a fresh build lease and a copy
    // that cannot land. The GPU copy still precedes all preparation passes.
    if ready.rt_host.compact_prebuilt_rt && !rehydrate && jobs.iter().any(|j| j.top) {
        compact_prebuilt(l, &l4);
    }
    // Decoded indices ([`decoded_indices`]) and positions (12 bytes a vertex): one buffer for
    // the call.
    let decoded: u64 = jobs
        .iter()
        .flat_map(|j| {
            let indices = j.decodes.iter().map(|d| decoded_indices(d.2));
            indices.chain(j.positions.iter().map(|p| (u64::from(p.2) * 12).next_multiple_of(256)))
        })
        .sum();
    let mut passes = false;
    let parallel_rt = crate::perf_flags::rt_parallel_blas();
    let mut storage = scratch::take();
    let scratch::Lists { written, tables, descs, build_resources, build_memory, writes, before } = &mut storage.0;
    if decoded > 0
        && let Some(pooled) = take_transient_uav(decoded, true, "ray tracing decoded inputs")
    {
        let out = pooled.resource().clone();
        // The list owns the buffer through its last submission: the decoders
        // below write it whatever becomes of the builds.
        l.hold(Box::new(pooled));
        // The decoders can read title shader writes, just like the builds.
        // SAFETY: an open list and a live buffer.
        let base = unsafe {
            // Prior title writes to vertex and index inputs are unknown.
            if parallel_rt {
                prepare_builds(l);
            } else {
                l.list.ResourceBarrier(&[uav_barrier()]);
            }
            out.GetGPUVirtualAddress()
        };
        // Preserve the original allocation and offsets even on a hit. No
        // lookup table or separate sizing pass for unrelated geometries.
        let mut at = 0u64;
        let mut indices = DecodeCache::default();
        if jobs.iter().any(|j| !j.decodes.is_empty()) {
            ready.decode.bind(l);
        }
        for job in &mut jobs {
            for &(g, (source, bias), triangles, swap, ib_bytes) in &job.decodes {
                // SAFETY: geometry() produces only triangle descriptions.
                let vertex_count = unsafe { job.geometries[g].Anonymous.Triangles.VertexCount };
                let constants = [triangles, u32::from(swap), bias as u32, vertex_count, ib_bytes];
                let gpu = indices.output(source, constants, base + at, || {
                    // SAFETY: an open list, live buffers (the copy is held by the list).
                    unsafe {
                        l.list.SetComputeRoot32BitConstants(0, 5, constants.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, source);
                        l.list.SetComputeRootUnorderedAccessView(2, base + at);
                        l.list.Dispatch(triangles.div_ceil(2).div_ceil(64).max(1), 1, 1);
                    }
                    C[C_DECODED].fetch_add(1, Ordering::Relaxed);
                });
                job.geometries[g].Anonymous.Triangles.IndexBuffer = gpu;
                at += decoded_indices(triangles);
            }
        }
        if jobs.iter().any(|j| !j.positions.is_empty()) {
            ready.positions.bind(l);
        }
        let mut positions = DecodeCache::default();
        for job in &mut jobs {
            for &(g, (source, bias), vertices, stride) in &job.positions {
                let constants = [vertices, stride, bias as u32, 0];
                let gpu = positions.output(source, constants, base + at, || {
                    // SAFETY: an open list, live buffers (the copy is held by the list).
                    unsafe {
                        l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                        l.list.SetComputeRootShaderResourceView(1, source);
                        l.list.SetComputeRootUnorderedAccessView(2, base + at);
                        l.list.Dispatch(vertices.div_ceil(64).max(1), 1, 1);
                    }
                    C[C_POSITIONS].fetch_add(1, Ordering::Relaxed);
                    C[C_POSITION_VERTICES].fetch_add(u64::from(vertices), Ordering::Relaxed);
                });
                job.geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = gpu;
                at += (u64::from(vertices) * 12).next_multiple_of(256);
            }
        }
        passes = true;
        written.push(out);
    } else if decoded > 0 {
        // No buffer: the structures with packed indices or quantised positions get none.
        jobs.retain(|j| {
            if j.decodes.is_empty() && j.positions.is_empty() {
                return true;
            }
            discard(j.dest);
            false
        });
    }
    // Instance tables are snapshotted lazily, per top-level job inside the
    // build loop ([`instance_table_for`]), after the bottom levels accepted
    // before it in this batch are published into MAP: a mixed BLAS + TLAS
    // batch then binds the BLAS it just built, not none or the one before.
    // Writes to persistent instance arrays still wait until every accepted
    // build has scratch and a destination.
    let mut table_upload = None;
    let coalesce = coalesce_build_barriers();
    let narrow = narrow_rt_barriers_on();
    let mut instance_budget = if coalesce {
        jobs.iter().filter(|j| j.instances.is_some()).map(|j| instance_bytes(j.count)).sum()
    } else {
        0
    };
    // The builds.
    // With one global barrier per dependency boundary, skip COM clones and
    // destination deduplication under the structure map's write lock.
    // Grow the reusable descriptor storage before entering the shared
    // structure map. A burst should not reallocate it under the write lock.
    descs.reserve(jobs.len());
    build_memory.reserve(jobs.len());
    writes.reserve(jobs.len());
    let mut scratch_len = 0u64;
    // An incompatible refit can revert to a full build, so count the original
    // flags for capacity but allocate only after resolving the effective flags.
    let max_slots = jobs.iter().filter(|j| j.flags & ALLOW_COMPACTION != 0).count() as u64;
    let post = std::cell::OnceCell::new();
    let mut slots = 0u32;
    let mut recording = Recordings::default();
    recording.writes.reserve(jobs.len());
    // The diagnostics' notes of each published build: (job, updating).
    #[cfg(feature = "diagnostics")]
    let mut published: Vec<(usize, bool)> = Vec::with_capacity(jobs.len());
    {
        // Accepted builds wait here and are published under one MAP write
        // lock per batch ([`publish_builds`]), not one per job.
        let mut accepted: Vec<AcceptedBuild<'_>> = Vec::with_capacity(jobs.len());
        let mut dests = DestBatch::default();
        // Every job's list-visible standing generation ([`Versions::for_list`],
        // the refit source) and the map's newest build id there (what
        // [`still_previous`] revalidates against), under one MAP read lock.
        // Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
        let mut snapshot = Vec::with_capacity(jobs.len());
        {
            let guard = map_read();
            snapshot.extend(jobs.iter().map(|j| {
                let v = guard.as_ref().and_then(|m| m.get(&j.dest));
                (v.and_then(|v| v.for_list(l.id()).cloned()), v.and_then(|v| v.latest()).map(|g| g.build))
            }));
        }
        let mut published_into = PublishedInto {
            list: l.id(),
            writes,
            scratch_len: &mut scratch_len,
            build_memory,
            build_resources: (!coalesce && !narrow).then_some(build_resources),
            slots: &mut slots,
            recording: &mut recording,
            descs,
            #[cfg(feature = "diagnostics")]
            published: &mut published,
        };
        let mut pending_bottom = false;
        let mut activity_bytes = Vec::new();
        for k in 0..jobs.len() {
            let (earlier, rest) = jobs.split_at_mut(k);
            let job = &mut rest[0];
            // Re-resolve after placement. Do not hold the map across host calls.
            // A destination already in this batch is read again once the
            // builds before it are published.
            let (previous, expected_latest) = if dests.repeat(job.dest) {
                publish_builds(&mut accepted, &mut published_into, &mut access);
                pending_bottom = false;
                let (previous, latest) = current_for_list(job.dest, l.id());
                if coalesce && !rehydrate && let Some(g) = &previous
                    && Some(g.build) == latest && published_into.repeats_published(job, earlier, g, tables)
                {
                    access.release(job.dest);
                    continue;
                }
                (previous, latest)
            } else {
                std::mem::take(&mut snapshot[k])
            };
            let (source, was_compactable, old_lease) = previous.as_ref()
                .map_or((None, false, None), |s| (Some(s.update_source()), s.compactable, s.lease.clone()));
            let geom_sig = job.geom_sig;
            // A top level built for refits (`LARP_RT_TL_REFIT`): an update in
            // place of its last build where that is safe ([`tl_refit_plan`]),
            // else a full build that later ones can update.
            // (Made here, before any refusal below, as all were made before.)
            let instances = if job.instances.is_some() {
                // Same-batch bottom levels first, so this table sees them.
                if pending_bottom {
                    publish_builds(&mut accepted, &mut published_into, &mut access);
                    pending_bottom = false;
                }
                // Attempt the combined lease only once, even if allocation
                // or a table upload fails. Never retry it per rejected row.
                instance_table_for(l, tables, &mut table_upload, k, job.count, std::mem::take(&mut instance_budget))
            } else {
                None
            };
            let instances = instances.map(|i| &tables[i].1);
            let refit_every = if job.top && !rehydrate { tl_refit_every() } else { None };
            let (job_flags, tl_refit) = match refit_every {
                Some(every) if job.flags & PERFORM_UPDATE == 0 => {
                    let flags = tl_refit_flags(true, job.flags, true);
                    let state = previous.as_ref()
                        .filter(|p| Some(p.build) == expected_latest && p.build_flags == flags && p.geom_sig == geom_sig)
                        .and_then(|p| tl_refit_get(job.dest).filter(|r| r.build == p.build));
                    // Which instances the translation pass leaves active (a
                    // bottom level it finds): an update must not change it.
                    let activity = match (job.count, instances) {
                        (0, _) => Some(instance_activity(&[], &[])),
                        (_, Some(t)) if job.instance_at != 0 => {
                            activity_bytes.resize(job.count as usize * 64, 0);
                            crate::host::read_title(job.instance_at as *const u8, &mut activity_bytes)
                                .then(|| instance_activity(&activity_bytes, &t.live.table))
                        }
                        _ => None,
                    };
                    let candidate = TlRefitCandidate {
                        state,
                        activity,
                        frame: crate::frame::current(),
                        every,
                        block: matches!(job.placement, Placement::Block { .. }),
                        standing: previous.as_ref().map(|p| {
                            let ordered = state.is_some() && (p.list == l.id() || standing_is(job.dest, p.build));
                            (p.gpu, p.top, p.updatable, ordered)
                        }),
                        dest: job.dest,
                        title_flags: job.flags,
                        posts: !job.posts.is_empty(),
                        scratch: (job.scratch_size(false), job.scratch_size(true)),
                    };
                    match tl_refit_plan(&candidate) {
                        Some(updates) => (flags | PERFORM_UPDATE, Some((updates, activity))),
                        None => (flags, Some((0, activity))),
                    }
                }
                _ => (job.flags, None),
            };
            let mut flags = resolved_build_flags(job_flags, source, job.top, geom_sig);
            if !job.reuse_slab && matches!(job.placement, Placement::Slab) {
                // A later, updatable allocation can reuse this name before
                // the old copy list resets. A fresh lease requires a full
                // build, with its scratch rechecked below.
                flags &= !PERFORM_UPDATE;
            }
            let updating = flags & PERFORM_UPDATE != 0;
            // Diagnostics only. Never touch the mapped query under MAP.
            #[cfg(feature = "diagnostics")]
            if updating && previous.as_ref().is_some_and(|s| s.resized()) {
                C[C_UPDATE_RESIZED].fetch_add(1, Ordering::Relaxed);
            }
            if job.flags & PERFORM_UPDATE != 0 && !updating {
                C[C_UPDATE_WITHOUT].fetch_add(1, Ordering::Relaxed);
                if rebuild_scratch() {
                    job.rebuild();
                }
            }
            // A refit refused by the checks above is a full build: its count
            // of updates starts again.
            let tl_refit = tl_refit.map(|(updates, activity)| (if updating { updates } else { 0 }, activity));
            if tl_refit.is_some() {
                TL_REFIT_BUILDS[usize::from(updating)].fetch_add(1, Ordering::Relaxed);
            }
            let need = job.scratch_size(updating);
            // The title's scratch (a host address), or `None`: a range of
            // the layer's buffer, its offset given at publication.
            let title_scratch = match job.scratch {
                Some((gpu, range)) => {
                    let Some(at) = access.recheck_scratch(job.dest, gpu, range, need) else {
                        crate::rtmiss::note_once(job.dest, "build refused for its scratch; need", need);
                        continue;
                    };
                    Some(at)
                }
                None => None,
            };
            if job.top {
                if job.count > 0 && instances.is_none() {
                    Refusal::NoCopy.count();
                    discard_previous(job.dest, previous.as_ref());
                    access.release(job.dest);
                    continue;
                }
                // Even an empty TLAS may be bound before a later nonempty build.
                job.array = instance_array(job.dest, u64::from(job.count) * 4);
                if job.array.is_none() {
                    discard_previous(job.dest, previous.as_ref());
                    access.release(job.dest);
                    continue;
                }
            }
            let (holds, ranges) = instances.map_or((None, None), |t| {
                (Some(t.upload.holds.clone()), Some(t.live.ranges.clone()))
            });
            let instance_descs = instances.map_or(0, |t| t.gpu);
            let inputs = host_inputs(job.top, flags, job.count, &job.geometries, instance_descs);
            let info = job.info;
            // Keep the driver allocation outside the structure map's write lock.
            let updatable = flags & ALLOW_UPDATE != 0;
            let post_for_job = if updating && !was_compactable {
                None
            } else {
                compaction_buffer(&post, flags, || post_build(max_slots))
            };
            // Reuse a slab lease for a matching level if the build fits.
            // Refits stay in place and use the standing structure's size.
            let placed = match &job.placement {
                Placement::Block { resource, span, capacity } => {
                    Some((resource.clone(), job.dest, None, span.clone(), *capacity))
                }
                Placement::Slab => {
                    let reuse = old_lease.filter(|l| {
                        can_reuse_slab(
                            job.reuse_slab, source.map(|s| s.0), job.top, updating,
                            l.title, rehydrate, l.len, info.ResultDataMaxSizeInBytes,
                        )
                    });
                    if reuse.is_some() {
                        C[C_IN_PLACE].fetch_add(1, Ordering::Relaxed);
                    }
                    reuse.or_else(|| Lease::take(info.ResultDataMaxSizeInBytes, !rehydrate).map(Arc::new)).map(|l| {
                        let capacity = l.len;
                        (l.resource.clone(), l.gpu, Some(l), None, capacity)
                    })
                }
            };
            let Some((resource, gpu, lease, span, capacity)) = placed else {
                discard_previous(job.dest, previous.as_ref());
                access.release(job.dest);
                continue;
            };
            if updating && !previous.as_ref().is_some_and(|s| s.gpu == gpu) {
                discard_previous(job.dest, previous.as_ref());
                access.release(job.dest);
                continue;
            }
            let standing = previous.as_ref().map(|s| s.size);
            let Some(size) = build_write_size(flags, info.ResultDataMaxSizeInBytes, standing, capacity) else {
                C[C_LARGER].fetch_add(1, Ordering::Relaxed);
                discard_previous(job.dest, previous.as_ref());
                access.release(job.dest);
                continue;
            };
            // A bottom level's copy: in its own range again where its structure is built in
            // place (an update always is) and the range is large enough, else in a new one. A
            // top level built before keeps the range it was built with, so a structure built
            // in place whose copy moved is read through its old copy until the next top-level
            // build: positions of before, bounded by that copy's own counts.
            let range = if job.top {
                job.array.clone()
            } else {
                let (len, triangles) = copy_len(&job.geometries);
                let triangles = opt::copied_triangles(triangles);
                let own = previous.as_ref()
                    .filter(|s| !s.top && s.gpu == gpu)
                    .and_then(|s| s.range.clone())
                    .filter(|r| r.len >= len);
                if triangles == 0 {
                    None
                } else if let Some(own) = own {
                    POS[X_IN_PLACE].fetch_add(1, Ordering::Relaxed);
                    Some(own)
                } else {
                    allocate(len, triangles, false)
                }
            };
            let counter = match (rehydrate, job.top, updating) {
                (true, ..) => C_REHYDRATES,
                (_, true, _) => C_TOPS,
                (_, _, true) => C_UPDATES,
                _ => C_BUILDS,
            };
            pending_bottom |= !job.top;
            accepted.push(AcceptedBuild {
                k,
                dest: job.dest,
                previous: expected_latest,
                title_scratch,
                need,
                post: post_for_job,
                updating,
                tl_refit,
                counter,
                desc: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                    DestAccelerationStructureData: gpu,
                    Inputs: inputs,
                    SourceAccelerationStructureData: if updating { gpu } else { 0 },
                    ScratchAccelerationStructureData: 0,
                },
                structure: Structure {
                    resource,
                    gpu,
                    size,
                    lease,
                    span,
                    top: job.top,
                    updatable,
                    build_flags: flags & !PERFORM_UPDATE,
                    geom_sig,
                    holds,
                    range,
                    ranges,
                    compactable: compactable_after_build(flags, updating, false),
                    compacted: None,
                    refitted: updating,
                    updated: None,
                },
            });
        }
        publish_builds(&mut accepted, &mut published_into, &mut access);
    }
    #[cfg(feature = "diagnostics")]
    let mut published_cursor = 0;
    #[cfg(feature = "diagnostics")]
    for (k, updating) in published {
        let job = &mut jobs[k];
        if job.top {
            if let Some(t) = next_indexed(tables, &mut published_cursor, k) {
                count_instances(&job.described, &t.live);
            }
            let described = Arc::new(std::mem::take(&mut job.described));
            with(&TOPS, |m| {
                let builds = m.entry(job.dest).or_default();
                builds.push_front(described);
                builds.truncate(KEPT_BUILDS);
            });
        } else {
            let how = match (rehydrate, updating, job.flags & 0x20 != 0) {
                (true, ..) => "rehydrated",
                (_, true, _) => "updated",
                (_, false, true) => "built (an update without a structure)",
                _ => "built",
            };
            let geometries = job
                .geometries
                .iter()
                .enumerate()
                .map(|(g, d)| {
                    // SAFETY: triangle descriptions (`geometry` makes only those).
                    let t = unsafe { d.Anonymous.Triangles };
                    Geometry {
                        vertex_format: t.VertexFormat.0 as u32,
                        stride: t.VertexBuffer.StrideInBytes,
                        vertices: t.VertexCount,
                        index_format: t.IndexFormat.0 as u32,
                        indices: t.IndexCount,
                        transform: t.Transform3x4 != 0,
                        packed: job.decodes.iter().any(|x| x.0 == g),
                        quantised: job.positions.iter().any(|x| x.0 == g),
                        opaque: d.Flags.0 & 1 != 0,
                        source: job.sources[g],
                    }
                })
                .collect();
            with(&MADE, |m| m.insert(job.dest, Made { how: how.to_owned(), geometries }));
        }
    }
    let post = post.into_inner().flatten().filter(|_| slots != 0);
    // Failed batches can only have dispatched decoders into private buffers.
    let decoded_bytes = if written.is_empty() { 0 } else { decoded };
    let finish_preparation = || {
        if decoded_bytes != 0 {
            l.hold(Box::new(CountedBytes::new(&TRANSIENT, decoded_bytes)));
        }
        for w in written.iter() {
            l.keep(w);
        }
        if passes {
            // SAFETY: an open list with preparation dispatches to order.
            unsafe { l.list.ResourceBarrier(&[uav_barrier()]) };
        }
        passes
    };
    if descs.is_empty() {
        return finish_preparation();
    }
    let pure_level = descs.iter().all(|(_, k, _)| jobs[*k].top == jobs[descs[0].1].top);
    if descs.iter().any(|(_, k, _)| jobs[*k].top) {
        C[C_TOP_BATCHES].fetch_add(1, Ordering::Relaxed);
    }
    if scratch_len != 0 && !pure_level && coalesce {
        scratch_len = pack_level_scratch(descs.iter().zip(build_memory.iter_mut()).map(|((_, k, _), m)| (jobs[*k].top, m)));
    }
    SCRATCH_MOST.fetch_max(scratch_len, Ordering::Relaxed);
    let private_scratch = if scratch_len != 0 {
        // Reuse the same bounded pool as redirected title scratch. A rounded
        // allocation may fail where the original exact allocation fits.
        let make = |bytes| buffer(bytes, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing scratch");
        let pooled = (parallel_rt && parallel_builds() && scratch_len <= PARALLEL_SCRATCH_LIMIT)
            .then(|| recording_scratch(&SCRATCH_POOL, l.id(), scratch_len, make)).flatten().map(ScratchLease::Shared);
        let Some(scratch) = pooled.or_else(|| {
            take_transient_uav(scratch_len, false, "ray tracing scratch").map(ScratchLease::Pooled)
        }) else {
            // Dropping the unattached recording cancels exactly these builds.
            return finish_preparation();
        };
        Some(scratch)
    } else {
        None
    };
    let parallel = if private_scratch.is_none() && descs.len() > 1 && parallel_builds() && !ordered_disjoint(build_memory) {
        let allocate = |bytes| {
            recording_scratch(&SCRATCH_POOL, l.id(), bytes, |size| {
                buffer(size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing parallel scratch")
            })
        };
        let common = (coalesce && pure_level && (parallel_rt || !jobs[descs[0].1].top))
            .then(|| shared_title_plan(descs.iter().map(|(d, _, _)| d.DestAccelerationStructureData), build_memory))
            .flatten();
        if let Some(plan) = common {
            plan.assign(build_memory, allocate)
        } else if coalesce && (parallel_rt || (pure_level && !jobs[descs[0].1].top))
            && let Some(plan) = mixed_title_plan(build_memory, |i| {
                let (desc, k, _) = &descs[i];
                (jobs[*k].top, desc.DestAccelerationStructureData)
            })
        {
            plan.assign(build_memory, allocate)
        } else {
            let builds = descs.iter().zip(build_memory.iter_mut()).map(|((desc, k, _), memory)| {
                (jobs[*k].top, desc.DestAccelerationStructureData, memory)
            });
            parallel_scratch(builds, coalesce, parallel_rt, allocate)
        }
    } else {
        None
    };
    l.hold(Box::new(access));
    l.note_rt_write();
    let mut transient = decoded_bytes + scratch_len;
    let mut instances_prepared = InstanceBatch::default();
    let mut bound_table = None;
    let mut table_cursor = 0;
    for (_, k, _) in descs.iter() {
        let Some(table) = next_indexed(tables, &mut table_cursor, *k) else { continue };
        let job = &jobs[*k];
        let (source, bias) = job.instances.unwrap();
        let array = job.array.as_ref().unwrap();
        let addresses = table.upload.addresses;
        let (first, synchronize) = instances_prepared.push(array.at, passes);
        if first {
            ready.copies.instances.bind(l);
            l.keep(&ready.counts);
        }
        let array_gpu = ready.copies.gpu + array.at;
        let out_gpu = table.gpu;
        // SAFETY: an open list, live buffers.
        unsafe {
            let mask = table.live.gpu.as_ref().map_or(0, |gpu| gpu.group_mask);
            let constants = [job.count, table.live.entries, bias, mask];
            l.list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            l.list.SetComputeRootShaderResourceView(1, source - u64::from(bias));
            if bound_table != Some(addresses) {
                l.list.SetComputeRootShaderResourceView(2, addresses[0]);
                l.list.SetComputeRootShaderResourceView(3, addresses[1]);
                l.list.SetComputeRootShaderResourceView(4, addresses[2]);
                bound_table = Some(addresses);
            }
            l.list.SetComputeRootUnorderedAccessView(5, out_gpu);
            if first {
                l.list.SetComputeRootUnorderedAccessView(
                    6,
                    ready.counts_gpu + u64::from(larp_shader::emit::sites::RT_COUNTS) * 4,
                );
            }
            l.list.SetComputeRootUnorderedAccessView(7, array_gpu);
            match synchronize {
                InstanceWait::None => {}
                // The title may have produced the input descriptors by compute.
                InstanceWait::PriorWork if parallel_rt => prepare_builds(l),
                InstanceWait::PriorWork => l.list.ResourceBarrier(&[uav_barrier()]),
                InstanceWait::SameArray => l.list.ResourceBarrier(&[pool_uav_barrier(&ready.copies._pool)]),
            }
            l.list.Dispatch(job.count.div_ceil(64), 1, 1);
        }
        POS[X_ARRAYS].fetch_add(1, Ordering::Relaxed);
        passes = true;
        transient += instance_bytes(job.count);
        // Slices from one resource are consecutive, even if some builds
        // were rejected. Transition each resource exactly once.
        if written.last() != Some(&table.out) {
            written.push(table.out.clone());
        }
    }
    // Keep the UAV -> SRV transitions. The post-build query buffer is
    // independent and can join the same ResourceBarrier call.
    for w in written.iter() {
        before.push(transition(w, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
        l.keep(w);
    }
    if !coalesce && !before.is_empty() {
        // SAFETY: an open list, live buffers in unordered access.
        unsafe { l.list.ResourceBarrier(before) };
        before.clear();
    }
    // SAFETY: a live buffer.
    let scratch = private_scratch.as_deref().or(parallel.as_deref());
    let base = scratch.map_or(0, |s| unsafe { s.GetGPUVirtualAddress() });
    // If a preparation pass started this batch, it already ordered prior
    // title work. The output transitions above order the decoded build inputs.
    if !passes {
        // Unknown title inputs, prior traversals, scratch and position-pool reads.
        if parallel_rt {
            prepare_builds(l);
        } else {
            before.push(uav_barrier());
        }
    }
    if let Some(p) = &post {
        before.push(transition(&p.resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    }
    if !before.is_empty() {
        // SAFETY: an open list; the post-build buffer starts in common.
        unsafe { l4.ResourceBarrier(before) };
    }
    l.used_pipeline_static("[layer: host ray-tracing builds]");
    // The copies of the positions, from what the builds read.
    if !writes.is_empty() {
        write_copies(&ready.copies, l, &jobs, writes);
        passes = true;
    }
    l.flush_pending_barriers();
    crate::cardzones::own(l, "layer: ray-tracing structure builds");
    // Whether `post` leaves the builds in copy source ([`give_sizes`]).
    let post_ready;
    // SAFETY: an open list; the structures, scratch and inputs live while the list holds
    // them; the geometry descriptions live through the calls.
    unsafe {
        // (the post-build buffer's GPU address: a live buffer)
        let post_gpu = post.as_ref().map_or(0, |p| p.resource.GetGPUVirtualAddress());
        // Whether any build's scratch is the title's (its resource is not
        // known here, so an inter-build barrier then stays global).
        let title_scratch = !narrow && !coalesce && build_memory.iter().any(|m| matches!(m.scratch, BuildScratch::TitleAddress(_)));
        // Most title batches advance through separate result and scratch
        // arenas. Prove that case in one pass without building two trees.
        let ranges = descs.iter().zip(build_memory.iter()).map(|((d, k, _), m)| {
            (jobs[*k].top, d.DestAccelerationStructureData, m)
        });
        let independent = coalesce && descs.len() > 1 && ordered_builds(ranges, base);
        // Put the longest TLAS on the GPU first so the smaller trees
        // can overlap it. Only move independent builds, after instance
        // translation and publication in title order. Never reorder
        // refits, post-build queries, or a BLAS/TLAS dependency.
        if independent && parallel_rt && jobs[descs[0].1].top && post.is_none()
            && let Some(first) = largest_full_top(descs.iter().map(|(_, k, _)| {
                let job = &jobs[*k];
                (job.count, job.flags, !job.posts.is_empty())
            }))
        {
            descs.swap(0, first);
            build_memory.swap(0, first);
        }
        let mut batch = (descs.len() > 1 && !independent).then(BuildBatch::default);
        // Publication appends a generation for each accepted descriptor. Only
        // TLAS descriptors can be reordered, and those always require a full
        // wait because their BLAS reads are not enumerated here.
        let segment_barriers = |range: std::ops::Range<usize>, include_pool: bool| {
            if !narrow {
                return None;
            }
            let resources = range.flat_map(|i| {
                let (desc, k, slot) = &descs[i];
                let job = &jobs[*k];
                let dest = recording.writes.get(i)
                    .filter(|(_, g)| !job.top && g.gpu == desc.DestAccelerationStructureData)
                    .map(|(_, g)| &g.resource);
                let scratch = match build_memory[i].scratch {
                    BuildScratch::TitleAddress(_) => job.scratch_buffer.as_ref(),
                    BuildScratch::LayerOffset(_) => scratch,
                };
                let query = slot.is_some().then(|| post.as_ref().map(|p| &p.resource));
                [dest, scratch].into_iter().chain(query)
            });
            let pool = (include_pool && !writes.is_empty()).then_some(Some(&ready.copies._pool));
            narrow_rt_resources(resources.chain(pool), |r| r.as_raw() as usize)
        };
        let mut segment_start = 0;
        for (i, ((desc, k, slot), memory)) in descs.iter().zip(build_memory.iter()).enumerate() {
            let mut desc = *desc;
            desc.ScratchAccelerationStructureData = memory.scratch.address(base);
            if batch.as_mut().is_some_and(|batch| {
                batch.push(
                    jobs[*k].top,
                    desc.DestAccelerationStructureData,
                    memory.size,
                    desc.ScratchAccelerationStructureData,
                    memory.need,
                )
            }) {
                // A TLAS may read any BLAS. Order the entire preceding
                // segment once, including scratch reused by the next one.
                C[C_BUILD_BARRIERS].fetch_add(1, Ordering::Relaxed);
                if let Some(resources) = segment_barriers(segment_start..i, false) {
                    let barriers: smallvec::SmallVec<[_; 8]> = resources.into_iter().map(resource_uav_barrier).collect();
                    l4.ResourceBarrier(&barriers);
                } else if coalesce && parallel_rt {
                    order_build_segment(l);
                } else if coalesce || narrow {
                    l4.ResourceBarrier(&[uav_barrier()]);
                } else {
                    l4.ResourceBarrier(&build_barriers(build_resources, scratch, title_scratch));
                }
                segment_start = i;
            }
            let info = slot.map(|slot| D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
                DestBuffer: post_gpu + 8 * u64::from(slot),
                InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
            });
            l4.BuildRaytracingAccelerationStructure(&desc, info.as_ref().map(std::slice::from_ref));
        }
        // Also order the shared position/instance pool, counters, title scratch
        // and later title writes to inputs read here, including on rehydrate.
        let mut after = smallvec::SmallVec::<[D3D12_RESOURCE_BARRIER; 2]>::new();
        // Whether a compacted size may be copied out of `post` on the card
        // ([`give_sizes`]); answers into the GPU's own staging memory are
        // read by the CPU after the list ran and need no barrier.
        let copies_post = post.is_some() && descs.iter().any(|(_, k, slot)| {
            slot.is_some() && jobs[*k].posts.iter().any(|&dest| post_copied_on_card(dest))
        });
        // Every level change already emitted an inter-build wait. The
        // final wait has the same producer and consumer scopes for mixed
        // batches, including the last segment's scratch and position UAVs.
        let defer = parallel_rt && (pure_level || coalesce) && !copies_post;
        if !defer {
            if let Some(resources) = segment_barriers(segment_start..descs.len(), true) {
                after.extend(resources.into_iter().map(resource_uav_barrier));
            } else {
                after.push(uav_barrier());
            }
        }
        post_ready = !post_transition_skippable(rt_lean_barriers(), copies_post);
        if let Some(p) = post.as_ref().filter(|_| post_ready) {
            after.push(transition(&p.resource, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE));
        }
        if !after.is_empty() {
            l4.ResourceBarrier(&after);
        }
        if defer {
            // HostList merges compatible waits and flushes at the next GPU
            // command or Close. Keep the query transition immediate above.
            l.queue_barriers(&[post_build_wait()], &[]);
        }
    }
    if transient != 0 {
        recording.transient = Some(CountedBytes::new(&TRANSIENT, transient));
    }
    recording.attach(l);
    give_sizes(l, post.as_ref(), post_ready, &jobs, descs);
    if let Some(lease) = private_scratch.or(parallel.map(ScratchLease::Shared)) {
        // The recording, including any replays, owns the exclusive use
        // through the last submission. Never recycle by frame number.
        l.hold(Box::new(lease));
    }
    drop(jobs);
    passes
}

/// Scope the producer wait to the decoder, instance and AS build stages.
/// A direct list can also consume title UAVs written by graphics shaders.
/// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
pub(super) fn prepare_builds(l: &HostList) {
    // SAFETY: the list is open and the barrier and group live through Barrier.
    unsafe {
        let shading = if l.list.GetType() == D3D12_COMMAND_LIST_TYPE_DIRECT {
            D3D12_BARRIER_SYNC_ALL_SHADING
        } else {
            D3D12_BARRIER_SYNC_COMPUTE_SHADING
        };
        let build = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE;
        let writes = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE
            | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
        let wait = D3D12_GLOBAL_BARRIER {
            SyncBefore: shading | build | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COPY,
            SyncAfter: build | D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            AccessBefore: writes | D3D12_BARRIER_ACCESS_COPY_DEST,
            AccessAfter: writes | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ | D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        };
        l.list7.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &wait },
        }]);
    }
}

pub(super) fn order_build_segment(l: &HostList) {
    let wait = inter_build_wait();
    // SAFETY: an open recording and a live global barrier for the call.
    unsafe {
        l.list7.Barrier(&[D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &wait },
        }]);
    }
}

/// One dependency boundary between build segments, adapted from
/// larp-more-better v0.6.3 (GPL-3.0-or-later). Order scratch, results
/// and TLAS reads without stalling unrelated graphics or copy work.
/// The final consumer wait still covers all stages.
pub(super) fn inter_build_wait() -> D3D12_GLOBAL_BARRIER {
    let stages = D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE | D3D12_BARRIER_SYNC_COMPUTE_SHADING;
    let writes = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    D3D12_GLOBAL_BARRIER {
        SyncBefore: stages,
        SyncAfter: stages,
        AccessBefore: writes,
        AccessAfter: writes | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
    }
}

/// Order AS and scratch writes plus the shared positions and instance UAVs.
/// The consumer can be graphics, compute, a copy, or another AS operation.
pub(super) fn post_build_wait() -> crate::barriers::Global {
    use crate::barriers::{ACCESS_COMMON, ACCESS_UNORDERED_ACCESS, Global, SYNC_ALL, SYNC_COMPUTE_SHADING};
    Global {
        sync: [D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32 | SYNC_COMPUTE_SHADING, SYNC_ALL],
        access: [D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32 | ACCESS_UNORDERED_ACCESS, ACCESS_COMMON],
    }
}

#[cfg(test)]
#[test]
#[ignore = "requires an isolated D3D12 adapter with hardware ray tracing"]
pub(super) fn deferred_rt_wait_orders_scratch_reuse_and_flushes_at_close() {
    let host = host().expect("D3D12 host");
    let device = host.device.cast::<ID3D12Device5>().unwrap();
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: valid empty TLAS inputs and writable result storage.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let output = buffer(info.ResultDataMaxSizeInBytes, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE, "test TLAS").unwrap();
    let scratch = buffer(info.ScratchDataSizeInBytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "test scratch").unwrap();
    let list = host.new_list().unwrap();
    let l4 = list.list.cast::<ID3D12GraphicsCommandList4>().unwrap();
    for pass in 0..3 {
        list.note_gpu_work();
        if pass == 1 {
            order_build_segment(&list);
        } else {
            prepare_builds(&list);
        }
        // SAFETY: both allocations live through the synchronous submission.
        unsafe {
            l4.BuildRaytracingAccelerationStructure(&D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
                DestAccelerationStructureData: output.GetGPUVirtualAddress(),
                ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
                SourceAccelerationStructureData: 0,
                Inputs: inputs.clone(),
            }, None);
        }
        if pass != 0 {
            list.queue_barriers(&[post_build_wait()], &[]);
        }
    }
    list.close();
    host.execute(&[&list]);
    // SAFETY: the adapter and device remain live.
    unsafe { device.GetDeviceRemovedReason() }.unwrap();
}

/// Instance dispatches share a pipeline and can overlap when they write
/// different pool allocations. The diagnostic count uses an atomic add.
#[derive(Default)]
pub(super) struct InstanceBatch {
    pub(super) arrays: Titles,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum InstanceWait {
    None,
    PriorWork,
    SameArray,
}

impl InstanceBatch {
    /// Whether to bind the pass and whether to order preceding GPU work.
    pub(super) fn push(&mut self, at: u64, already_ordered: bool) -> (bool, InstanceWait) {
        let first = self.arrays.len == 0;
        let repeated = !self.arrays.insert(at);
        let wait = if first && !already_ordered {
            InstanceWait::PriorWork
        } else if repeated {
            // This orders all preceding writes to the pool, so only
            // remember the array about to be written in the new interval.
            self.arrays.clear();
            self.arrays.insert(at);
            InstanceWait::SameArray
        } else {
            InstanceWait::None
        };
        (first, wait)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum BuildScratch {
    TitleAddress(u64),
    LayerOffset(u64),
}

impl BuildScratch {
    pub(super) fn address(self, base: u64) -> u64 {
        match self {
            Self::TitleAddress(address) => address,
            Self::LayerOffset(offset) => base + offset,
        }
    }
}

pub(super) struct BuildMemory {
    pub(super) scratch: BuildScratch,
    pub(super) need: u64,
    pub(super) size: u64,
}

/// Builds of one batch that share title scratch run side by side on scratch
/// of their own from the pooled ring (`LARP_RT_PARALLEL`, default on; `=0`,
/// `off` or `false` keeps them one after another on the title's scratch).
pub(super) fn parallel_builds() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| crate::renderopt::enabled_by_default("LARP_RT_PARALLEL"))
}

pub(super) fn coalesce_build_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_RT_BARRIER_COALESCE"))
}

pub(super) fn ordered_disjoint(memory: &[BuildMemory]) -> bool {
    memory.windows(2).all(|pair| match (pair[0].scratch, pair[1].scratch) {
        (BuildScratch::TitleAddress(a), BuildScratch::TitleAddress(b)) => a.saturating_add(pair[0].need.max(1)) <= b,
        _ => false,
    })
}

pub(super) fn largest_full_top(builds: impl Iterator<Item = (u32, u32, bool)>) -> Option<usize> {
    let (mut first, mut largest) = (0, 0);
    for (i, (count, flags, queried)) in builds.enumerate() {
        if queried || flags & (ALLOW_COMPACTION | PERFORM_UPDATE) != 0 {
            return None;
        }
        if count > largest {
            first = i;
            largest = count;
        }
    }
    (first != 0).then_some(first)
}

/// Sufficient proof only. Unordered or interleaved ranges, a level change and
/// address overflow go through the full dependency tracker. Use actual
/// post-redirection GPU addresses, including slab destinations.
pub(super) fn ordered_builds<'a>(builds: impl Iterator<Item = (bool, u64, &'a BuildMemory)>, base: u64) -> bool {
    let (mut first_result, mut first_scratch) = (u64::MAX, u64::MAX);
    let (mut result_end, mut scratch_end) = (0, 0);
    let mut level = None;
    for (top, dest, memory) in builds {
        let scratch = memory.scratch.address(base);
        if level.replace(top).is_some_and(|prior| prior != top) || dest < result_end || scratch < scratch_end {
            return false;
        }
        first_result = first_result.min(dest);
        first_scratch = first_scratch.min(scratch);
        let Some(end) = dest.checked_add(memory.size.max(1)) else { return false };
        result_end = end;
        let Some(end) = scratch.checked_add(memory.need.max(1)) else { return false };
        scratch_end = end;
    }
    result_end <= first_scratch || scratch_end <= first_result
}

/// A change of level always orders the entire previous segment, even
/// when the first build of the new segment uses title scratch. Reuse
/// private offsets only there. BuildBatch checks the final addresses.
pub(super) fn pack_level_scratch<'a>(builds: impl Iterator<Item = (bool, &'a mut BuildMemory)>) -> u64 {
    let (mut level, mut cursor, mut peak) = (None, 0, 0);
    for (top, memory) in builds {
        if level.replace(top) != Some(top) {
            cursor = 0;
        }
        if let BuildScratch::LayerOffset(offset) = &mut memory.scratch {
            *offset = cursor;
            cursor += memory.need.max(1).next_multiple_of(256);
            peak = peak.max(cursor);
        }
    }
    peak
}

pub(super) const PARALLEL_SCRATCH_LIMIT: u64 = 16 << 20;

/// Each slot holds (capacity, resource, recording id). A later batch of
/// the same native list is ordered by the previous batch's final UAV
/// barrier or post_build_wait. Reset assigns a fresh id. Other recordings
/// must prove exclusive ownership, including across replay.
pub(super) type ScratchPool<T> = Mutex<Vec<(u64, Arc<T>, u64)>>;
pub(super) static SCRATCH_POOL: ScratchPool<ID3D12Resource> = Mutex::new(Vec::new());
pub(super) const SCRATCH_SLOTS: usize = 8;
pub(super) const SCRATCH_POOL_BYTES: u64 = 32 << 20;

#[cfg(test)]
pub(super) fn pooled_scratch<T>(pool: &ScratchPool<T>, bytes: u64, make: impl FnOnce(u64) -> Option<T>) -> Option<Arc<T>> {
    recording_scratch(pool, 0, bytes, make)
}

pub(super) fn recording_scratch<T>(pool: &ScratchPool<T>, list: u64, bytes: u64, make: impl FnOnce(u64) -> Option<T>) -> Option<Arc<T>> {
    if !(1..=PARALLEL_SCRATCH_LIMIT).contains(&bytes) {
        return None;
    }
    {
        let mut slots = pool.lock().unwrap_or_else(|e| e.into_inner());
        // Prefer a slot already pinned by this recording, leaving idle
        // ones free for another worker. Zero means no recording identity.
        if list != 0 && let Some((_, resource, _)) = slots.iter().find(|(n, _, id)| *id == list && *n >= bytes) {
            return Some(resource.clone());
        }
        for (size, resource, owner) in slots.iter_mut() {
            if *size >= bytes && Arc::get_mut(resource).is_some() {
                *owner = list;
                return Some(resource.clone());
            }
        }
    }
    let size = bytes.max(64 << 10).next_power_of_two();
    let resource = Arc::new(make(size)?);
    // Keep a pool warmed on small batches useful when larger spawns
    // arrive. Drop displaced resources only after unlocking the pool.
    let mut displaced = smallvec::SmallVec::<[Arc<T>; SCRATCH_SLOTS]>::new();
    let mut slots = pool.lock().unwrap_or_else(|e| e.into_inner());
    let mut total = slots.iter().map(|s| s.0).sum::<u64>() + size;
    while slots.len() >= SCRATCH_SLOTS || total > SCRATCH_POOL_BYTES {
        let Some(i) = slots.iter_mut().position(|(n, r, _)| *n < size && Arc::get_mut(r).is_some()) else { break };
        let (n, old, _) = slots.remove(i);
        total -= n;
        displaced.push(old);
    }
    if slots.len() < SCRATCH_SLOTS && total <= SCRATCH_POOL_BYTES {
        let at = slots.partition_point(|s| s.0 < size);
        slots.insert(at, (size, resource.clone(), list));
    }
    // A saturated pool never waits on a flight. Overflow is list-local.
    Some(resource)
}

/// Takes every slot of `pool` no recording holds (the same `get_mut` proof
/// [`recording_scratch`] reuses a slot on): the buffers, to be retired with no
/// lock held, and their bytes. Slots a recording holds stay in the pool.
pub(super) fn drain_idle_scratch<T>(pool: &ScratchPool<T>) -> (Vec<T>, u64) {
    let idle: Vec<(u64, Arc<T>, u64)> = {
        let mut slots = pool.lock().unwrap_or_else(|e| e.into_inner());
        slots.extract_if(.., |(_, r, _)| Arc::get_mut(r).is_some()).collect()
    };
    let bytes = idle.iter().map(|s| s.0).sum();
    // (out of the pool, each Arc is the only one)
    (idle.into_iter().filter_map(|(_, r, _)| Arc::into_inner(r)).collect(), bytes)
}

/// When every build of one level aliases the same title scratch, leave the
/// largest one there. This can fit an entire segment in the bounded pool
/// even when redirecting the second build alone would exhaust it.
pub(super) struct SharedTitlePlan {
    pub(super) keep: usize,
    pub(super) bytes: u64,
}

pub(super) fn shared_title_plan(dests: impl ExactSizeIterator<Item = u64>, memory: &[BuildMemory]) -> Option<SharedTitlePlan> {
    if dests.len() != memory.len() || memory.len() < 2 {
        return None;
    }
    let BuildScratch::TitleAddress(title) = memory[0].scratch else { return None };
    let (mut keep, mut largest, mut total) = (0, 0, 0u64);
    let (mut first, mut end) = (u64::MAX, 0);
    for (i, (dest, m)) in dests.zip(memory).enumerate() {
        // Slab allocations can descend or extend either end of the
        // occupied interval. Interior holes still go through BuildBatch.
        let dest_end = dest.checked_add(m.size.max(1))?;
        if m.scratch != memory[0].scratch || (dest < end && dest_end > first) {
            return None;
        }
        first = first.min(dest);
        end = end.max(dest_end);
        let size = m.need.max(1).checked_next_multiple_of(256)?;
        total = total.checked_add(size)?;
        if size > largest {
            keep = i;
            largest = size;
        }
    }
    let bytes = total - largest;
    if bytes > PARALLEL_SCRATCH_LIMIT || (title < end && title.checked_add(largest)? > first) {
        return None;
    }
    Some(SharedTitlePlan { keep, bytes })
}

impl SharedTitlePlan {
    pub(super) fn assign<T>(self, memory: &mut [BuildMemory], allocate: impl FnOnce(u64) -> Option<T>) -> Option<T> {
        // No staging vector. On failure every original address is intact.
        let buffer = allocate(self.bytes)?;
        self.apply(memory);
        Some(buffer)
    }

    pub(super) fn apply(self, memory: &mut [BuildMemory]) {
        let mut cursor = 0;
        for (i, m) in memory.iter_mut().enumerate() {
            if i != self.keep {
                m.scratch = BuildScratch::LayerOffset(cursor);
                cursor += m.need.max(1).next_multiple_of(256);
            }
        }
        debug_assert_eq!(cursor, self.bytes);
        REDIRECTED_BUILDS.fetch_add((memory.len() - 1) as u64, Ordering::Relaxed);
    }
}

/// Within each level keep the largest user of *each* distinct title
/// scratch range. E.g. A, B, A, B must not spend the whole redirect
/// budget on the last two builds when the first two are much smaller.
/// Sort indices only. Recording still checks actual addresses in order.
pub(super) struct MixedTitlePlan {
    pub(super) redirects: smallvec::SmallVec<[(usize, u64); 16]>,
    pub(super) peak: u64,
}

pub(super) fn mixed_title_plan(memory: &[BuildMemory], at: impl Fn(usize) -> (bool, u64)) -> Option<MixedTitlePlan> {
    let mut plan = MixedTitlePlan { redirects: smallvec::SmallVec::new(), peak: 0 };
    let mut indices = smallvec::SmallVec::<[usize; 32]>::new();
    let mut first = 0;
    while first < memory.len() {
        let top = at(first).0;
        let mut end = first + 1;
        while end < memory.len() && at(end).0 == top {
            end += 1;
        }
        if end > first + 1 {
            indices.clear();
            indices.extend(first..end);
            indices.sort_unstable_by_key(|&i| at(i).1);
            let start = at(indices[0]).1;
            let mut limit = start;
            for &i in &indices {
                let dest = at(i).1;
                if dest < limit || !matches!(memory[i].scratch, BuildScratch::TitleAddress(_)) {
                    return None;
                }
                limit = dest.checked_add(memory[i].size.max(1))?;
            }
            indices.sort_unstable_by_key(|&i| (memory[i].scratch.address(0), std::cmp::Reverse(memory[i].need), i));
            // A mandatory level wait permits reusing the same offsets.
            let (mut last, mut scratch_end, mut cursor) = (None, 0, 0u64);
            for &i in &indices {
                let title = memory[i].scratch.address(0);
                let need = memory[i].need.max(1);
                if last.replace(title) != Some(title) {
                    // Partial overlaps and aliases with results require
                    // the general dependency tracker.
                    if title < scratch_end {
                        return None;
                    }
                    scratch_end = title.checked_add(need)?;
                    if title < limit && scratch_end > start {
                        return None;
                    }
                } else {
                    plan.redirects.push((i, cursor));
                    cursor = cursor.checked_add(need.checked_next_multiple_of(256)?)?;
                    if cursor > PARALLEL_SCRATCH_LIMIT {
                        return None;
                    }
                }
            }
            plan.peak = plan.peak.max(cursor);
        }
        first = end;
    }
    Some(plan)
}

impl MixedTitlePlan {
    pub(super) fn assign<T>(self, memory: &mut [BuildMemory], allocate: impl FnOnce(u64) -> Option<T>) -> Option<T> {
        if self.peak == 0 {
            return None;
        }
        let buffer = allocate(self.peak)?;
        REDIRECTED_BUILDS.fetch_add(self.redirects.len() as u64, Ordering::Relaxed);
        for (i, offset) in self.redirects {
            memory[i].scratch = BuildScratch::LayerOffset(offset);
        }
        Some(buffer)
    }
}

pub(super) fn parallel_scratch<'a, T>(
    builds: impl Iterator<Item = (bool, u64, &'a mut BuildMemory)>,
    reuse_after_barrier: bool,
    parallel_tlas: bool,
    allocate: impl FnOnce(u64) -> Option<T>,
) -> Option<T> {
    let mut batch = BuildBatch::default();
    let mut bytes = 0;
    let mut peak = 0;
    let mut redirects = smallvec::SmallVec::<[(&mut BuildScratch, u64); 16]>::new();
    for (top, dest, memory) in builds {
        let BuildScratch::TitleAddress(title) = memory.scratch else { return None };
        let barrier = batch.push_with(top, dest, memory.size, title, memory.need, || {
            if top && !parallel_tlas {
                return false;
            }
            if memory.need.max(1) > PARALLEL_SCRATCH_LIMIT - bytes {
                return false;
            }
            redirects.push((&mut memory.scratch, bytes));
            bytes += memory.need.max(1).next_multiple_of(256);
            true
        });
        // Redirected ranges belong to a separate layer resource. At a
        // dependency (including scratch exhaustion) this build stays on
        // title scratch. Recording rechecks the real addresses and orders
        // that boundary before any later BLAS reuses the layer offsets.
        peak = peak.max(bytes);
        if reuse_after_barrier && barrier {
            bytes = 0;
        }
    }
    if peak == 0 {
        return None;
    }
    // Commit offsets only after allocation. Recording checks the actual GPU
    // addresses again, so allocation failure keeps the original barriers.
    let buffer = allocate(peak)?;
    REDIRECTED_BUILDS.fetch_add(redirects.len() as u64, Ordering::Relaxed);
    for (scratch, offset) in redirects {
        *scratch = BuildScratch::LayerOffset(offset);
    }
    Some(buffer)
}

/// Builds at one level can overlap while both results and scratch are
/// disjoint. Updates in this path read their own destination. A TLAS can
/// read any mapped BLAS, so changing levels ends the batch.
/// The ranges are kept sorted and coalesced (`LARP_BARRIERS_SORTED_RT`,
/// [`crate::barriers::RtRanges`]).
#[derive(Default)]
pub(super) struct BuildBatch {
    pub(super) top: Option<bool>,
    pub(super) results: crate::barriers::RtRanges,
    pub(super) scratch: crate::barriers::RtRanges,
}

impl BuildBatch {
    /// Adds a build and says whether a UAV barrier must precede it.
    pub(super) fn push(&mut self, top: bool, dest: u64, result_size: u64, scratch: u64, scratch_size: u64) -> bool {
        self.push_with(top, dest, result_size, scratch, scratch_size, || false)
    }

    pub(super) fn push_with(
        &mut self,
        top: bool,
        dest: u64,
        result_size: u64,
        scratch: u64,
        scratch_size: u64,
        redirect: impl FnOnce() -> bool,
    ) -> bool {
        let dest_end = dest.saturating_add(result_size.max(1));
        let scratch_end = scratch.saturating_add(scratch_size.max(1));
        let overlaps = |ranges: &crate::barriers::RtRanges, at, end| ranges.overlaps(at, end);
        // Tequila: a build's scratch over an earlier build's results, or its
        // results over an earlier scratch, is a dependency too (parallel
        // builds, `LARP_RT_PARALLEL`); only scratch over scratch may redirect.
        let dependency = self.top.is_some_and(|old| old != top)
            || overlaps(&self.results, dest, dest_end)
            || overlaps(&self.results, scratch, scratch_end)
            || overlaps(&self.scratch, dest, dest_end);
        let conflict = !dependency && overlaps(&self.scratch, scratch, scratch_end);
        if conflict && redirect() {
            self.results.insert(dest, dest_end);
            return false;
        }
        let barrier = dependency || conflict;
        if barrier {
            self.results.clear();
            self.scratch.clear();
        }
        self.top = Some(top);
        self.results.insert(dest, dest_end);
        self.scratch.insert(scratch, scratch_end);
        barrier
    }
}

#[cfg(test)]
pub(super) mod prebuild_key_tests {
    use super::host_inputs;
    use super::prebuild::prebuild_key;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    fn triangles(vb: u64, ib: u64, transform: u64, vertices: u32, indices: u32, stride: u64) -> D3D12_RAYTRACING_GEOMETRY_DESC {
        D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: transform,
                    IndexFormat: DXGI_FORMAT_R16_UINT,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: indices,
                    VertexCount: vertices,
                    IndexBuffer: ib,
                    VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: vb, StrideInBytes: stride },
                },
            },
        }
    }

    fn key_of(top: bool, flags: u32, count: u32, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC], instances: u64) -> Option<Vec<u32>> {
        let inputs = host_inputs(top, flags, count, geometries, instances);
        let mut key = vec![0xDEAD];
        // SAFETY: `geometries` lives through the call.
        unsafe { prebuild_key(&inputs, &mut key) }.then_some(key)
    }

    #[test]
    fn bulk_build_records_use_the_correct_stride_and_field_width() {
        let mut words = [0u64; 20];
        words[10] = 0x1000;
        words[11] = (0x83 << 32) | 1;
        words[12] = 7;
        words[13] = 0x1234_5678_9abc_def0;
        words[15] = 0x5000;
        words[16] = 3;
        words[17] = 0x6000;
        let records = super::Records::read(words.as_ptr() as u64, 2);
        assert_eq!(records.u64(1, 0), Some(0x1000));
        let Ok(h) = records.header(1) else { panic!("valid header") };
        assert_eq!((h.top, h.flags, h.count, h.descs), (false, 3, 7, words[13]));
        assert_eq!(records.u64(1, 40), Some(0x5000));
        assert_eq!(records.u32(1, 48), Some(3));
        assert_eq!(records.u64(1, 56), Some(0x6000));
        assert!(super::Records::read(0, 1).words.is_none());
    }

    #[test]
    fn parallel_builds_are_on_unless_switched_off() {
        if std::env::var_os("LARP_RT_PARALLEL").is_none() {
            assert!(super::parallel_builds());
        }
    }

    #[test]
    fn same_shape_at_other_addresses_shares_a_key() {
        let a = [triangles(0x1000, 0x2000, 0, 300, 900, 12), triangles(0x3000, 0x4000, 0x50, 30, 90, 16)];
        let b = [triangles(0x9000, 0xA000, 0, 300, 900, 12), triangles(0xB000, 0xC000, 0x70, 30, 90, 16)];
        let ka = key_of(false, 0, 2, &a, 0).unwrap();
        assert_eq!(ka, key_of(false, 0, 2, &b, 0).unwrap());
        // (the scratch key's earlier contents are not kept)
        assert_ne!(ka[0], 0xDEAD);
    }

    #[test]
    fn every_field_a_driver_may_read_changes_the_key() {
        let base = [triangles(0x1000, 0x2000, 0, 300, 900, 12)];
        let k = key_of(false, 0, 1, &base, 0).unwrap();
        let variants = [
            triangles(0x1000, 0x2000, 0, 301, 900, 12),
            triangles(0x1000, 0x2000, 0, 300, 903, 12),
            triangles(0x1000, 0x2000, 0, 300, 900, 16),
            triangles(0x1000, 0x2000, 0x40, 300, 900, 12),
            triangles(0x1000, 0, 0, 300, 900, 12),
            triangles(0, 0x2000, 0, 300, 900, 12),
        ];
        for v in variants {
            assert_ne!(k, key_of(false, 0, 1, &[v], 0).unwrap());
        }
        let mut other_format = base;
        other_format[0].Anonymous.Triangles.IndexFormat = DXGI_FORMAT_R32_UINT;
        assert_ne!(k, key_of(false, 0, 1, &other_format, 0).unwrap());
        let mut other_flags = base;
        other_flags[0].Flags = D3D12_RAYTRACING_GEOMETRY_FLAG_NONE;
        assert_ne!(k, key_of(false, 0, 1, &other_flags, 0).unwrap());
        // Build flags (update allowed) and the geometry count.
        assert_ne!(k, key_of(false, 0x1, 1, &base, 0).unwrap());
        let two = [base[0], base[0]];
        assert_ne!(k, key_of(false, 0, 2, &two, 0).unwrap());
    }

    #[test]
    fn top_levels_key_on_count_flags_and_instances_present() {
        let k = key_of(true, 0, 64, &[], 0x1000).unwrap();
        assert_eq!(k, key_of(true, 0, 64, &[], 0x8000).unwrap());
        assert_ne!(k, key_of(true, 0, 65, &[], 0x1000).unwrap());
        assert_ne!(k, key_of(true, 0, 64, &[], 0).unwrap());
        // Flags the build keeps key apart (compaction); `ALLOW_UPDATE` does
        // only while top levels are not all built for refits (`LARP_RT_TL_REFIT`).
        assert_ne!(k, key_of(true, super::ALLOW_COMPACTION, 64, &[], 0x1000).unwrap());
        assert_eq!(k == key_of(true, 0x1, 64, &[], 0x1000).unwrap(), super::tl_refit_every().is_some());
        // A bottom level of the same count is another key.
        assert_ne!(k, key_of(false, 0, 0, &[], 0).unwrap());
    }

    #[test]
    fn pointer_layouts_are_not_kept() {
        let mut inputs = host_inputs(true, 0, 4, &[], 0x1000);
        inputs.DescsLayout = D3D12_ELEMENTS_LAYOUT_ARRAY_OF_POINTERS;
        let mut key = vec![1, 2, 3];
        // SAFETY: a top level reads no description.
        assert!(!unsafe { prebuild_key(&inputs, &mut key) });
        assert!(key.is_empty());
    }
}
