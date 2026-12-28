//! Positions and instances copied beside a build, and the barriers around them.

use super::*;

#[cfg(test)]
pub(super) mod uav_barrier_tests {
    use super::{build_barriers, scoped_uav_barriers, uav_barrier, uav_barriers_or_global};
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_TYPE_UAV, ID3D12Resource};

    /// Whether `barrier` is the global UAV barrier (`pResource` null).
    fn is_global(barrier: &D3D12_RESOURCE_BARRIER) -> bool {
        // SAFETY: every barrier here was just built as a UAV barrier.
        unsafe { barrier.Anonymous.UAV.pResource.is_none() }
    }

    #[test]
    fn inter_build_barrier_falls_back_to_global_for_unknown_scratch() {
        // The fallback is exactly one global UAV barrier (`pResource` null).
        let fallback = uav_barriers_or_global(std::iter::empty::<&ID3D12Resource>());
        assert_eq!(fallback.len(), 1);
        assert_eq!(fallback[0].Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
        assert!(is_global(&fallback[0]));
        assert!(scoped_uav_barriers(std::iter::empty::<&ID3D12Resource>()).is_empty());
        let global = uav_barrier();
        assert_eq!(global.Type, D3D12_RESOURCE_BARRIER_TYPE_UAV);
        assert!(is_global(&global));
        // A build on the title's scratch (resource unknown) stays global too.
        let titled = build_barriers(&[], None, true);
        assert_eq!(titled.len(), 1);
        assert!(is_global(&titled[0]));
        let no_scratch = build_barriers(&[], None, false);
        assert_eq!(no_scratch.len(), 1);
        assert!(is_global(&no_scratch[0]));
    }
}

#[cfg(test)]
pub(super) mod compact_budget_tests {
    use super::{
        COMPACT_BYTES, COMPACT_BYTES_OVER_TARGET, CompactBytes, CompactFrame, compact_budget, compact_bytes_most,
        compact_refund,
    };

    const MB: u64 = 1 << 20;

    fn start() -> CompactFrame {
        CompactFrame { frame: u64::MAX, copies: 0, bytes: 0 }
    }

    #[test]
    fn prebuilt_compaction_is_bounded_per_frame_not_per_recording() {
        let mut state = start();
        let copies = |state: &mut CompactFrame, frame, most| compact_budget(state, frame, most, u64::MAX).0;
        // The first top-level recording of frame 7 reserves the whole budget
        // and gives back what its walk did not find.
        assert_eq!(copies(&mut state, 7, 64), 64);
        compact_refund(&mut state, 7, 64 - 40, 0);
        // Later recordings of the frame share the rest, then walk nothing.
        assert_eq!(copies(&mut state, 7, 64), 24);
        compact_refund(&mut state, 7, 0, 0);
        assert_eq!(copies(&mut state, 7, 64), 0);
        compact_refund(&mut state, 7, 0, 0);
        // A refund for a frame gone by never feeds the next one.
        assert_eq!(copies(&mut state, 8, 64), 64);
        compact_refund(&mut state, 7, 64, 0);
        assert_eq!(copies(&mut state, 8, 64), 0);
        // A larger budget under memory pressure applies at once.
        assert_eq!(copies(&mut state, 8, 256), 192);
        assert_eq!(copies(&mut state, 9, 0), 0);
    }

    #[test]
    fn compaction_bytes_are_paced_per_frame_and_refunded() {
        let mut state = start();
        // Frame 3's first walk reserves all 16 MiB and copies 10 of them.
        let (_, bytes) = compact_budget(&mut state, 3, 64, 16 * MB);
        assert_eq!(bytes, CompactBytes { left: 16 * MB, fresh: true });
        compact_refund(&mut state, 3, 63, 6 * MB);
        // The next recording of the frame shares the 6 left and is not fresh.
        let (_, bytes) = compact_budget(&mut state, 3, 64, 16 * MB);
        assert_eq!(bytes, CompactBytes { left: 6 * MB, fresh: false });
        assert!(bytes.admits(0, 6 * MB));
        assert!(!bytes.admits(0, 6 * MB + 1));
        assert!(!bytes.admits(4 * MB, 3 * MB));
        compact_refund(&mut state, 3, 64, 6 * MB);
        // A walk that found nothing gives all back: the frame is fresh again.
        let mut idle = start();
        let (n, b) = compact_budget(&mut idle, 4, 64, 16 * MB);
        compact_refund(&mut idle, 4, n, b.left);
        assert!(compact_budget(&mut idle, 4, 64, 16 * MB).1.fresh);
        // A new frame starts over.
        let (_, bytes) = compact_budget(&mut state, 4, 64, 16 * MB);
        assert_eq!(bytes, CompactBytes { left: 16 * MB, fresh: true });
    }

    #[test]
    fn a_frames_first_copy_goes_over_the_whole_allowance_only_once() {
        let mut state = start();
        let (_, bytes) = compact_budget(&mut state, 5, 64, 16 * MB);
        // One 40 MiB structure is never starved: it is the frame's first copy.
        assert!(bytes.admits(0, 40 * MB));
        // Nothing joins it once it went over.
        assert!(!bytes.admits(40 * MB, 256));
        compact_refund(&mut state, 5, 63, bytes.left.saturating_sub(40 * MB));
        // The frame is spent for every later recording.
        let (_, later) = compact_budget(&mut state, 5, 64, 16 * MB);
        assert_eq!(later, CompactBytes { left: 0, fresh: false });
        assert!(!later.admits(0, 256));
    }

    #[test]
    fn over_target_cards_compact_faster() {
        let mut f = crate::cardmem::Figures { budget: 0, system: 0, used: 1 };
        assert_eq!(compact_bytes_most(None), COMPACT_BYTES);
        assert_eq!(compact_bytes_most(Some(f)), COMPACT_BYTES);
        f.budget = 8 << 30;
        f.used = f.target();
        assert_eq!(compact_bytes_most(Some(f)), COMPACT_BYTES);
        f.used += 1;
        assert_eq!(compact_bytes_most(Some(f)), COMPACT_BYTES_OVER_TARGET);
    }
}

/// D3D12's (and the title's build descriptions') `ALLOW_COMPACTION` build flag.
pub(super) const ALLOW_COMPACTION: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;
pub(super) const ALLOW_UPDATE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
pub(super) const PERFORM_UPDATE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PERFORM_UPDATE.0 as u32;

/// A [`PostBuild`] of `qwords` qwords, zeroed; `None` (counted: no buffer) when it cannot be
/// made, and then the call's structures have no compacted size.
pub(super) fn post_build(qwords: u64) -> Option<Arc<PostBuild>> {
    let (resource, data) = host()?.shared_scratch(crate::hostmem::Pool::RayTracing, qwords * 8).or_else(|| {
        C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
        None
    })?;
    crate::host::name(&resource, || "host ray tracing: compacted sizes".into());
    // SAFETY: the mapping of a buffer of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, qwords as usize * 8) };
    Some(Arc::new(PostBuild { resource, data }))
}

/// `LARP_RT_LEAN_BARRIERS` (on by default): see [`post_transition_skippable`].
#[inline]
pub(super) fn rt_lean_barriers() -> bool {
    crate::perf_flags::rt_lean_barriers()
}

/// Whether [`give_sizes`] copies a compacted size for `dest` out of the
/// post-build buffer on the card: not at a piece's address (refused), and not
/// into the GPU's own staging memory (the CPU writes those after the run).
pub(super) fn post_copied_on_card(dest: u64) -> bool {
    !crate::pieces::holds(dest, 8) && !crate::regions::owned(dest as usize, 8)
}

/// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later): with lean
/// barriers, a post-build buffer no card copy reads skips its move to copy
/// source in the builds' closing barrier. Its sizes are read by the CPU after
/// the list ran (buffers decay to common then); a copy not foreseen moves it
/// in [`give_sizes`] first.
pub(super) fn post_transition_skippable(lean: bool, copies_post: bool) -> bool {
    lean && !copies_post
}

/// After the builds of [`record_jobs`] on `l` (their post-build information
/// written into `post`, in unordered access), each title ask for a compacted size of a
/// structure built here is answered: the qword copied from `post` into the host copy of the
/// title's destination, declared written, so that the layer puts it back into title memory
/// after the submission, where the title reads it (`gbuf_readback_size_qword_then_alloc_q`,
/// two BVH frames later). As a title copy into that memory is (`list.rs` `copy_owned`): a
/// buffer object there leaves its class first; a destination whose copy is the GPU's own
/// memory, or that has no copy, is not answered (counted).
///
/// `ready`: the builds' barrier already moved `post` to copy source. Else
/// (`LARP_RT_LEAN_BARRIERS`, when no card copy was foreseen) the first card
/// copy out of it, if any, moves it first.
pub(super) fn give_sizes(
    l: &HostList,
    post: Option<&Arc<PostBuild>>,
    mut ready: bool,
    jobs: &[Job],
    descs: &[(D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC, usize, Option<u32>)],
) {
    if let Some(post) = post {
        l.keep(&post.resource);
    }
    let mut copied = PostCopyBarriers::default();
    for (_, k, slot) in descs {
        let job = &jobs[*k];
        if job.posts.is_empty() {
            continue;
        }
        let (Some(post), Some(slot)) = (post, slot) else {
            // Built without ALLOW_COMPACTION, or the call's post-build buffer could not be
            // made.
            let why = if job.flags & ALLOW_COMPACTION == 0 { C_POST_UNFLAGGED } else { C_POST_NO_BUFFER };
            C[why].fetch_add(job.posts.len() as u64, Ordering::Relaxed);
            continue;
        };
        for &dest in &job.posts {
            // At a piece's address (`crate::pieces`): not memory; refused.
            if crate::pieces::holds(dest, 8) {
                crate::pieces::refused(crate::pieces::Refused::PostBuild, dest, 8);
                continue;
            }
            crate::bufobj::destination(dest as usize, 8);
            // The destination is a slot of the title's staging buffer, memory the GPU owns
            // (the write-combined heap): the size is stored there when the list has run, and
            // the slot remembers its answer for the title's own copy of it into the entry's
            // readback buffer ([`size_copied`]), which is what its CPU reads.
            if crate::regions::owned(dest as usize, 8) {
                let from = post.data as usize + 8 * *slot as usize;
                l.defer_write(dest as *mut u8, crate::queue::Written::Mapped(from), 8);
                SLOTS.insert(dest, PostAnswer::Mapped(post.clone(), from));
                continue;
            }
            let Some(copy) = crate::shadow::find(dest, 8).filter(|c| c.left(dest) >= 8 && !c.owned() && !c.uploaded())
            else {
                C[C_POST_NO_COPY].fetch_add(1, Ordering::Relaxed);
                continue;
            };
            copy.refresh(l, dest, 8, Ask::sized(Who::RtRange, 8));
            copy.gpu_writes(l, dest, 8);
            if !std::mem::replace(&mut ready, true) {
                // Not foreseen (a destination changed class since): order
                // the builds' size writes before the copy reads them, and
                // any wait the builds left queued before the copy.
                l.flush_pending_barriers();
                // SAFETY: an open list; the buffer is in unordered access.
                unsafe {
                    l.list.ResourceBarrier(&[transition(
                        &post.resource,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                }
            }
            // SAFETY: an open list; both buffers live while the list holds them (the copy is
            // kept by its refresh).
            let offset = 8 * u64::from(*slot);
            unsafe { l.list.CopyBufferRegion(&copy.buffer, copy.offset(dest), &post.resource, offset, 8) };
            C[C_POST_GIVEN].fetch_add(1, Ordering::Relaxed);
            copied.push(&copy.buffer);
        }
    }
    // Order the copies into title memory before later work on those
    // buffers: one barrier per destination buffer, none without a copy. The
    // builds before were ordered by record_jobs' own global barrier
    // (larpcity/larp#6757).
    let barriers = copied.barriers();
    if !barriers.is_empty() {
        // SAFETY: an open list; the buffers live while the list holds them
        // (each copy is kept by its refresh) and `copied` holds a reference.
        unsafe { l.list.ResourceBarrier(&barriers) };
    }
}

/// The distinct destination buffers of [`give_sizes`]' copies, each held,
/// in first-copied order (a few: the inline eight cover a batch).
#[derive(Default)]
pub(super) struct PostCopyBarriers {
    pub(super) buffers: smallvec::SmallVec<[ID3D12Resource; 8]>,
}

impl PostCopyBarriers {
    pub(super) fn push(&mut self, buffer: &ID3D12Resource) {
        if self.buffers.iter().all(|b| b.as_raw() != buffer.as_raw()) {
            self.buffers.push(buffer.clone());
        }
    }

    /// A scoped UAV barrier per buffer copied into; none if none was.
    pub(super) fn barriers(&self) -> Vec<D3D12_RESOURCE_BARRIER> {
        scoped_uav_barriers(self.buffers.iter())
    }
}

/// Thread groups a pass of ours dispatches at most in x; its threads step by the threads
/// dispatched (D3D12's limit is 65535).
pub(super) const MOST_GROUPS: u32 = 65535;

/// The instance counts the title asked top-level sizes for ([`prebuild`]): the host's size to
/// the largest count answered with it. The title sizes a top level's memory once, by a
/// prebuild of its capacity (`xmem_bvh_tlas_prebuild`), and builds any count up to that there.
pub(super) static TOP_ASKS: Mutex<BTreeMap<u64, u32>> = Mutex::new(BTreeMap::new());

pub(super) fn top_asks() -> std::sync::MutexGuard<'static, BTreeMap<u64, u32>> {
    TOP_ASKS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The top levels' instance arrays by the structure's name, from its first build until the
/// title gives the memory at that name back ([`arrays_end`]). Taken with no other lock of this
/// module held but the pool's inside it.
pub(super) static ARRAYS: Mutex<BTreeMap<u64, Arc<Range>>> = Mutex::new(BTreeMap::new());

pub(super) fn arrays() -> std::sync::MutexGuard<'static, BTreeMap<u64, Arc<Range>>> {
    ARRAYS.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title gives `len` bytes of structure memory at `at` back: the instance arrays of the
/// top levels named there go (a list or record that holds one keeps it until it is reset or
/// replaced).
pub(super) fn arrays_end(at: u64, len: u64) {
    let ended: Vec<Arc<Range>> = {
        let mut a = arrays();
        a.extract_if(at..=at.saturating_add(len.saturating_sub(1)), |_, _| true).map(|(_, r)| r).collect()
    };
    drop(ended);
}

/// The range of top-level `dest`'s instance array: one for the structure's name, at one place
/// from its first build on. The structure is built in place at its name, so a list recorded
/// before a build and run after it traces the new structure: the array it bound when it was
/// recorded ([`structure`]) must be the one that build writes, in the same list order. So the
/// array is made for every count the title can build there: the largest count it asked a
/// top-level size for that fits the range it gave the structure ([`TOP_ASKS`]: its capacity),
/// and no less than this build's. A build of more instances than the array holds gets a new
/// one at another place (counted: must be 0; a list recorded before then reads the old one,
/// which is short of the new structure's instances). `None` when the pool has no room
/// (counted): the top level gets no host structure.
pub(super) fn instance_array(dest: u64, len: u64) -> Option<Arc<Range>> {
    if let Some(r) = arrays().get(&dest).filter(|r| r.len >= len) {
        return Some(r.clone());
    }
    // The title's arena entries take a lock of its own: with none of ours held.
    let given = range_at(dest).map_or(0, |r| r.1);
    let most = top_asks().range(..=given).map(|(_, &count)| count).max().unwrap_or(0);
    let mut a = arrays();
    if let Some(r) = a.get(&dest).filter(|r| r.len >= len) {
        return Some(r.clone());
    }
    let made = allocate((u64::from(most) * 4).max(len), 0, true)?;
    let old = a.insert(dest, made.clone());
    drop(a);
    if old.is_some() {
        POS[X_ARRAYS_MOVED].fetch_add(1, Ordering::Relaxed);
    }
    Some(made)
}

/// The shader bounds each row by its own triangle count. Round up to
/// the larger row, allowing at most one idle group to save a dispatch.
/// The second index view uses the otherwise idle transform SRV.
pub(super) fn paired_indices(
    t: &D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    triangles: u32,
    next: Option<&D3D12_RAYTRACING_GEOMETRY_DESC>,
) -> Option<(u32, u64)> {
    let next = next?;
    let count = triangles_of(next);
    // SAFETY: `geometry` only produces triangle descriptions.
    let other = unsafe { next.Anonymous.Triangles };
    (triangles != 0
        && count != 0
        && triangles.div_ceil(64).abs_diff(count.div_ceil(64)) <= 1
        && t.Transform3x4 == 0
        && other.Transform3x4 == 0
        && t.IndexBuffer != 0
        && other.IndexBuffer != 0
        && t.IndexFormat == other.IndexFormat
        && t.VertexFormat == other.VertexFormat
        && t.VertexBuffer == other.VertexBuffer
        && t.VertexCount == other.VertexCount)
        .then_some((count, other.IndexBuffer))
}

pub(super) struct TriangleDispatch {
    pub(super) constants: [u32; 16],
    pub(super) views: [u64; 3],
    pub(super) groups: u32,
    pub(super) rows: u32,
    pub(super) written: u32,
}

pub(super) fn triangle_dispatch(
    t: &D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC,
    pool: u64,
    geometry: u32,
    geometries: u32,
    first: u32,
    triangles: u32,
    pair: Option<(u32, u64)>,
) -> TriangleDispatch {
    let align = |a: u64| (a & !15, (a & 15) as u32);
    let index_size = match t.IndexFormat {
        DXGI_FORMAT_R16_UINT => 2,
        DXGI_FORMAT_R32_UINT => 4,
        _ => 0,
    };
    // (a view nothing reads, where a geometry has no such buffer: the vertices', or the
    // pool's)
    let any = if t.VertexBuffer.StartAddress != 0 { t.VertexBuffer.StartAddress } else { pool };
    let (vb, vbias) = align(any);
    let (ib, ibias) = align(if index_size != 0 && t.IndexBuffer != 0 { t.IndexBuffer } else { any });
    let rows = 1 + u32::from(pair.is_some());
    let (second, auxiliary) = pair.unwrap_or((0, t.Transform3x4));
    let (tf, tbias) = align(if auxiliary != 0 { auxiliary } else { any });
    let groups = triangles.max(second).div_ceil(64).clamp(1, MOST_GROUPS);
    let constants = [
        triangles,
        first,
        geometry,
        geometries,
        t.VertexFormat.0 as u32,
        t.VertexBuffer.StrideInBytes as u32,
        t.VertexCount,
        vbias,
        index_size,
        ibias,
        u32::from(t.Transform3x4 != 0),
        tbias,
        groups * 64,
        second,
        0,
        0,
    ];
    TriangleDispatch { constants, views: [vb, ib, tf], groups, rows, written: triangles + second }
}

/// Records [`TRIANGLES`] from the geometry descriptions as the build takes them, one
/// geometry per dispatch or a compatible pair within the same bottom level.
pub(super) fn write_copies(copies: &Copies, l: &HostList, jobs: &[Job], writes: &[(usize, Arc<Range>)]) {
    l.used_pipeline_static("[layer: position copies]");
    crate::cardzones::own(l, "layer: position copies for the builds");
    copies.triangles.bind(l);
    let mut previous_views = None;
    let mut written = Titles::default();
    let mut pairs = 0u64;
    let mut total_triangles = 0;
    for (k, range) in writes {
        if !written.insert(range.at) {
            // Multiple builds can reuse a BLAS copy in one rehydrate batch.
            // BuildBatch orders AS writes, not these earlier pool dispatches.
            // SAFETY: an open list and the process-lifetime positions pool.
            unsafe { l.list.ResourceBarrier(&[pool_uav_barrier(&copies._pool)]) };
            written.clear();
            written.insert(range.at);
        }
        let job = &jobs[*k];
        let geometries = job.geometries.len() as u32;
        let mut first = 0u32;
        let mut g = 0;
        while let Some(d) = job.geometries.get(g) {
            let triangles = triangles_of(d);
            // SAFETY: triangle descriptions (`geometry` makes only those).
            let t = unsafe { d.Anonymous.Triangles };
            let pair = if copies.batch_copies {
                paired_indices(&t, triangles, job.geometries.get(g + 1))
            } else {
                None
            };
            let TriangleDispatch { constants, views: [vb, ib, tf], groups, rows, written } =
                triangle_dispatch(&t, copies.gpu, g as u32, geometries, first, triangles, pair);
            let output = copies.gpu + range.at;
            let [bind_vb, bind_ib, bind_tf, bind_out] = changed_position_views(&mut previous_views, [vb, ib, tf, output]);
            // SAFETY: an open list; the inputs live while the list holds them (their copies, the
            // call's decode buffer), the pool as long as the process.
            unsafe {
                l.list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
                if bind_vb {
                    l.list.SetComputeRootShaderResourceView(1, vb);
                }
                if bind_ib {
                    l.list.SetComputeRootShaderResourceView(2, ib);
                }
                if bind_tf {
                    l.list.SetComputeRootShaderResourceView(3, tf);
                }
                if bind_out {
                    l.list.SetComputeRootUnorderedAccessView(4, output);
                }
                l.list.Dispatch(groups, rows, 1);
            }
            first += written;
            pairs += u64::from(rows - 1);
            g += rows as usize;
        }
        total_triangles += u64::from(first);
    }
    // Keep every allocation through replay, with one deferred-list lock
    // per batch. Singletons retain the original single allocation.
    if let [(_, range)] = writes {
        l.hold(Box::new(range.clone()));
    } else {
        l.hold(Box::new(writes.iter().map(|(_, range)| range.clone()).collect::<Vec<_>>()));
    }
    POS[X_WRITTEN].fetch_add(writes.len() as u64, Ordering::Relaxed);
    POS[X_TRIANGLES].fetch_add(total_triangles, Ordering::Relaxed);
    if pairs > 0 {
        PAIRED_COPIES.fetch_add(pairs, Ordering::Relaxed);
    }
}

pub(super) fn changed_position_views(previous: &mut Option<[u64; 4]>, current: [u64; 4]) -> [bool; 4] {
    previous.replace(current).map_or([true; 4], |old| std::array::from_fn(|i| old[i] != current[i]))
}

/// Counts (diagnostics) the instances of a top-level build (`described`, as the call read them)
/// whose bottom level has a copy, and those whose bottom level has a host structure without
/// one, by the instance pass's table of (title, host) pairs and the copies' offsets beside it;
/// and those that name no host structure at an address whose structure ended with its memory
/// ([`ENDED`]).
#[cfg(feature = "diagnostics")]
pub(super) fn count_instances(described: &[[u32; 16]], live: &Live) {
    let mut row = instance_rows(&live.table);
    let (mut with, mut without) = (0u64, 0u64);
    let mut unnamed: Vec<u64> = Vec::new();
    for d in described {
        let bottom = u64::from(d[14]) | u64::from(d[15]) << 32;
        if bottom == 0 {
            continue;
        }
        if let Some(i) = row(bottom) && live.foreign_pending.binary_search(&bottom).is_err() {
            if live.offsets[i] != NONE {
                with += 1;
            } else {
                without += 1;
            }
        } else {
            unnamed.push(bottom);
        }
    }
    POS[X_WITH].fetch_add(with, Ordering::Relaxed);
    POS[X_WITHOUT].fetch_add(without, Ordering::Relaxed);
    if !unnamed.is_empty() {
        let pending = unnamed.iter().filter(|a| live.foreign_pending.binary_search(a).is_ok()).count();
        FOREIGN_MISSES.fetch_add(pending as u64, Ordering::Relaxed);
        let n = self::with(&ENDED, |e| unnamed.iter().filter(|a| e.contains_key(a)).count());
        C[C_NAMED_ENDED].fetch_add(n as u64, Ordering::Relaxed);
    }
}

pub(super) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
    }
}

pub(super) const NARROW_RT_CAP: usize = 64;

pub(super) fn narrow_rt_barriers_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_on(
        &ON,
        "LARP_V2_NARROW_RT_BARRIERS",
        "per-resource UAV barriers between and after ray-tracing builds",
    )
}

/// Borrow each distinct resource in first-use order. A missing resource,
/// an empty segment or more than 64 distinct writes requires a full wait.
/// Most segments share a scratch buffer and a single result allocation.
pub(super) fn narrow_rt_resources<T: Copy>(
    resources: impl IntoIterator<Item = Option<T>>,
    key: impl Fn(T) -> usize,
) -> Option<smallvec::SmallVec<[T; 8]>> {
    let mut picked = smallvec::SmallVec::<[T; 8]>::new();
    for resource in resources {
        let resource = resource?;
        let id = key(resource);
        if !picked.iter().any(|&r| key(r) == id) {
            if picked.len() == NARROW_RT_CAP {
                return None;
            }
            picked.push(resource);
        }
    }
    (!picked.is_empty()).then_some(picked)
}

#[cfg(test)]
#[test]
pub(super) fn narrow_rt_barriers_require_a_complete_bounded_set_of_writes() {
    let pick = |items: Vec<Option<usize>>| narrow_rt_resources(items, |k| k);
    assert!(pick(vec![]).is_none());
    assert!(pick(vec![Some(1), None, Some(2)]).is_none());
    assert_eq!(&pick(vec![Some(7), Some(3), Some(7)]).unwrap()[..], &[7, 3]);
    let twice = (0..NARROW_RT_CAP).flat_map(|i| [Some(i), Some(i)]);
    assert_eq!(pick(twice.collect()).unwrap().len(), NARROW_RT_CAP);
    assert!(pick((0..=NARROW_RT_CAP).map(Some).collect()).is_none());
}

/// A UAV barrier scoped to one resource (`pResource` set), so only that
/// resource's UAV accesses are ordered, unlike [`uav_barrier`]'s global one.
pub(super) fn resource_uav_barrier(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: the barrier borrows the live resource for its call.
                pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(resource) }),
            }),
        },
        ..uav_barrier()
    }
}

/// One scoped UAV barrier per distinct resource in `resources` (several
/// builds may write ranges of one block resource), in first-seen order.
pub(super) fn scoped_uav_barriers<'a>(resources: impl IntoIterator<Item = &'a ID3D12Resource>) -> Vec<D3D12_RESOURCE_BARRIER> {
    let mut seen: Vec<*mut core::ffi::c_void> = Vec::new();
    let mut barriers = Vec::new();
    for resource in resources {
        let ptr = resource.as_raw();
        if !seen.contains(&ptr) {
            seen.push(ptr);
            barriers.push(resource_uav_barrier(resource));
        }
    }
    barriers
}

/// [`scoped_uav_barriers`], or the single global UAV barrier when no
/// specific resource is known.
pub(super) fn uav_barriers_or_global<'a>(resources: impl IntoIterator<Item = &'a ID3D12Resource>) -> Vec<D3D12_RESOURCE_BARRIER> {
    let barriers = scoped_uav_barriers(resources);
    if barriers.is_empty() { vec![uav_barrier()] } else { barriers }
}

/// The UAV barriers that must precede a build whose batch cannot overlap
/// the builds before it: scoped to every build destination (and the
/// layer's scratch) when those resources are all known; global when a
/// build uses the title's scratch, whose resource is not known here.
pub(super) fn build_barriers(
    resources: &[ID3D12Resource],
    scratch: Option<&ID3D12Resource>,
    title_scratch: bool,
) -> Vec<D3D12_RESOURCE_BARRIER> {
    if title_scratch {
        return vec![uav_barrier()];
    }
    uav_barriers_or_global(resources.iter().chain(scratch))
}

/// Adds `resource` to the distinct build destinations `resources`.
pub(super) fn collect_build_resource(resources: &mut Vec<ID3D12Resource>, resource: &ID3D12Resource) {
    if resources.iter().all(|r| r.as_raw() != resource.as_raw()) {
        resources.push(resource.clone());
    }
}

pub(super) fn pool_uav_barrier(pool: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: the barrier borrows the live pool for its call.
                pResource: std::mem::ManuallyDrop::new(unsafe { std::mem::transmute_copy(pool) }),
            }),
        },
        ..uav_barrier()
    }
}

/// Deduplicated resources that need a UAV barrier ahead of
/// `CopyRaytracingAccelerationStructure` and its accompanying positions-pool
/// copy dispatch in [`copied`]: always `from`, `dest` when distinct from `from`
/// (ordering against prior reads/writes to a reused destination buffer on the
/// same list), and `pool` when the positions copy dispatch runs (RAW/WAR on
/// `ready.copies._pool`).
pub(super) fn pre_copy_uav_targets<T: Copy + Eq>(from: T, dest: T, pool: Option<T>) -> ([T; 3], usize) {
    let mut out = [from; 3];
    let mut len = 1;
    if dest != from {
        out[len] = dest;
        len += 1;
    }
    if let Some(p) = pool
        && !out[..len].contains(&p)
    {
        out[len] = p;
        len += 1;
    }
    (out, len)
}

#[cfg(test)]
pub(super) mod pre_copy_uav_targets_tests {
    #[test]
    fn pre_copy_uav_targets_includes_dest_and_positions_pool_without_duplicates() {
        use super::pre_copy_uav_targets;

        // Distinct AS buffers + positions copy: barriers all three in one batch.
        let (targets, len) = pre_copy_uav_targets(1u32, 2, Some(3));
        assert_eq!(&targets[..len], &[1, 2, 3]);

        // Distinct AS buffers without positions copy: barriers source and destination.
        let (targets, len) = pre_copy_uav_targets(1u32, 2, None);
        assert_eq!(&targets[..len], &[1, 2]);

        // Suballocated source and destination in the same buffer + positions copy: deduplicates AS buffer.
        let (targets, len) = pre_copy_uav_targets(1u32, 1, Some(3));
        assert_eq!(&targets[..len], &[1, 3]);

        // Same AS buffer and no positions copy: single barrier.
        let (targets, len) = pre_copy_uav_targets(1u32, 1, None);
        assert_eq!(&targets[..len], &[1]);
    }
}

// ---- our passes ----

/// A compute pass of ours.
pub(super) struct Pass {
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
}

impl Pass {
    pub(super) fn bind(&self, l: &HostList) {
        // SAFETY: an open list; the objects live as long as the process.
        unsafe {
            l.list.SetComputeRootSignature(&self.root);
            l.list.SetPipelineState(&self.pso);
        }
    }
}

/// Root parameters: `constants` constants at b0, then root SRVs and UAVs from register 0 each.
pub(super) struct RootShape {
    pub(super) constants: u32,
    pub(super) srvs: u32,
    pub(super) uavs: u32,
}

pub(super) const DECODE_ROOT: RootShape = RootShape { constants: 5, srvs: 1, uavs: 1 };
pub(super) const POSITIONS_ROOT: RootShape = RootShape { constants: 4, srvs: 1, uavs: 1 };
/// [`INSTANCES`]: the copies' offsets beside the table (t2), the instance array (u2).
pub(super) const INSTANCES_ROOT: RootShape = RootShape { constants: 4, srvs: 4, uavs: 3 };
pub(super) const TRIANGLES_ROOT: RootShape = RootShape { constants: 16, srvs: 3, uavs: 1 };
pub(super) const COPY_ROOT: RootShape = RootShape { constants: 4, srvs: 0, uavs: 1 };

/// The sources of the passes [`make_ready`] makes, and what each is for.
pub(super) fn sources() -> [(&'static str, Cow<'static, str>); 5] {
    let triangles = if crate::renderopt::enabled_by_default("LARP_RT_BATCH_COPIES") {
        ("paired triangle positions", paired_triangles().into())
    } else {
        ("triangle positions", TRIANGLES.into())
    };
    [
        ("packed indices", DECODE.into()),
        ("quantised positions", POSITIONS.into()),
        triangles,
        ("copies of positions", COPY.into()),
        ("instances with their copies", instances_source()),
    ]
}

/// Compiles our passes before the title asks for its first structure, on a thread of its
/// own (`LARP_RT_COMPILE_AHEAD`, on by default): the system's compiler takes 0.25 s for them,
/// and the title's start stood still for it. Only the compiling: their root signatures are
/// made where they always were, as the driver's shader cache goes by the order of those
/// (`crate::pipeline::roots`).
pub(crate) fn compile_ahead() {
    if !crate::renderopt::enabled_by_default("LARP_RT_COMPILE_AHEAD") {
        return;
    }
    let spawned = std::thread::Builder::new().name("larp-rt-compile".into()).spawn(|| {
        let _zone = larp_tracy::zone!("ray tracing: passes compiled ahead");
        for (what, source) in sources() {
            bytecode(what, &source);
        }
    });
    if let Err(e) = spawned {
        tracing::debug!(error = %e, "host ray tracing: the passes are compiled at the first ask");
    }
}

/// `source` compiled, once in a run: by [`compile_ahead`] or by the first [`pass`] that needs
/// it. A pass that comes while it is being compiled waits for the rest.
pub(super) fn bytecode(what: &str, source: &str) -> Option<Arc<[u8]>> {
    type Code = Arc<OnceLock<Option<Arc<[u8]>>>>;
    static CODE: Mutex<BTreeMap<String, Code>> = Mutex::new(BTreeMap::new());
    let code = {
        let mut all = CODE.lock().unwrap_or_else(|e| e.into_inner());
        all.entry(source.to_owned()).or_default().clone()
    };
    code.get_or_init(|| compiled(what, source)).clone()
}

pub(super) fn compiled(what: &str, source: &str) -> Option<Arc<[u8]>> {
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; out pointers ours.
    let compiled = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            PCSTR::null(),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if compiled.is_err() {
        let text = errors.map(|e| {
            // SAFETY: the blob's own bytes.
            let b = unsafe { std::slice::from_raw_parts(e.GetBufferPointer().cast::<u8>(), e.GetBufferSize()) };
            String::from_utf8_lossy(b).into_owned()
        });
        tracing::warn!(what, errors = text.unwrap_or_default(), "host ray tracing: a pass of ours does not compile");
        return None;
    }
    let code = code?;
    // SAFETY: the blob's own bytes.
    Some(unsafe { std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize()) }.into())
}

/// One of our passes, `source` compiled for a root signature of `shape`.
pub(super) fn pass(device: &ID3D12Device, what: &str, source: &str, shape: &RootShape) -> Option<Pass> {
    let bytes = bytecode(what, source)?;
    let mut params = vec![crate::host::root_param_constants(0, shape.constants)];
    params.extend((0..shape.srvs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, r)));
    params.extend((0..shape.uavs).map(|r| crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, r)));
    let root = crate::host::root_signature_from_params(device, &params).ok()?;
    // SAFETY: the bytecode and the root signature outlive the call.
    let pso = unsafe {
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })
    };
    match pso {
        Ok(pso) => Some(Pass { root, pso }),
        Err(e) => {
            tracing::warn!(what, error = %e, "host ray tracing: a pass of ours has no pipeline");
            None
        }
    }
}

/// The bytes [`DECODE`] writes for `triangles` triangles, on 256 bytes: 12 a pair.
pub(super) fn decoded_indices(triangles: u32) -> u64 {
    (u64::from(triangles.div_ceil(2)) * 12).next_multiple_of(256)
}

/// The console's packed index buffer (DXGI format 53) as 16-bit
/// indices (R16_UINT, what the title's prebuilds are told; an index is one of the buffer's
/// 16-bit values), in triangle order, one pair of triangles a thread: the pair's six indices are
/// three whole dwords at 12 bytes a pair, so no two threads write one dword (a store to a
/// `RWByteAddressBuffer` is of dwords). The last pair of an odd count has a second triangle of
/// 0 0 0, past the build's index count. At `bias` bytes into t0: a 12-byte header (dword 0 bits
/// 16:0 the block records, dword 1 the triangle dwords), the 16-byte block records, a dword per
/// triangle (corners in bits 6:0, 13:7, 20:14, block in 31:21), then the 16-bit indices; a
/// block's base in indices is its record's dword 0 bit 14 << 16 | dword 1 bits 15:0. A triangle
/// past the triangle dwords is 0 0 0. `swap`: corners 0 and 2 change places (the geometry's
/// stride bit 15).
pub(super) const DECODE: &str = r"
cbuffer C : register(b0) { uint triangles; uint swap; uint bias; uint vertex_count; uint ib_bytes; };
ByteAddressBuffer ib : register(t0);
RWByteAddressBuffer outb : register(u0);
uint u16at(uint o) {
    uint a = bias + o;
    uint w = ib.Load(a & ~3u);
    return (w >> ((a & 2u) * 8u)) & 0xFFFFu;
}
uint3 corners(uint t, uint first, uint words, uint blocks, uint at) {
    if (t >= triangles || t >= words) return uint3(0u, 0u, 0u);
    uint tri = ib.Load(bias + first + 4u * t);
    uint id = tri >> 21;
    if (id >= blocks) return uint3(0u, 0u, 0u);
    uint2 rec = ib.Load2(bias + 12u + 16u * id);
    uint base = (((rec.x >> 14) & 1u) << 16) | (rec.y & 0xFFFFu);
    uint c0 = tri & 0x7Fu;
    uint c1 = (tri >> 7) & 0x7Fu;
    uint c2 = (tri >> 14) & 0x7Fu;
    if (swap != 0u) { uint c = c0; c0 = c2; c2 = c; }
    uint max_c = max(c0, max(c1, c2));
    uint max_off = 2u * (base + max_c);
    uint stream_bytes = ib_bytes - at;
    if (stream_bytes < 4u || (max_off & ~3u) > stream_bytes - 4u) return uint3(0u, 0u, 0u);
    uint3 v = uint3(u16at(at + 2u * (base + c0)), u16at(at + 2u * (base + c1)), u16at(at + 2u * (base + c2)));
    if (v.x >= vertex_count || v.y >= vertex_count || v.z >= vertex_count) {
        return uint3(0u, 0u, 0u);
    }
    return v;
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint p = id.x;
    if (2u * p >= triangles) return;
    uint blocks = ib.Load(bias) & 0x1FFFFu;
    uint words = ib.Load(bias + 4u);
    uint first = 12u + 16u * blocks;
    if (vertex_count == 0u || first > ib_bytes || words > ((ib_bytes - first) >> 2)) {
        outb.Store3(12u * p, uint3(0u, 0u, 0u));
        return;
    }
    uint at = first + 4u * words;
    uint3 a = corners(2u * p, first, words, blocks, at);
    uint3 b = corners(2u * p + 1u, first, words, blocks, at);
    outb.Store3(12u * p, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
";

/// Bytes of vertex format 16's header before the vertex buffer ([`POSITIONS`]).
pub(super) const HEADER: u64 = 32;

/// [`POSITIONS`] on the CPU, for the report: one vertex (dwords `d0`, `d1`) with its geometry's
/// header (8 dwords).
#[cfg(feature = "diagnostics")]
pub(super) fn quantised(header: &[u32; 8], d0: u32, d1: u32) -> [f64; 3] {
    let q = [d0 >> 8, ((d1 & 0xFFFF) << 8) | (d0 & 0xFF), d1 >> 16];
    let p: [f32; 3] = std::array::from_fn(|i| q[i] as f32 * f32::from_bits(header[4 + i]) + f32::from_bits(header[i]));
    let p = p.map(f64::from);
    match header[3] {
        0 => [p[2], p[1], p[0]],
        1 => [p[1], p[2], p[0]],
        _ => p,
    }
}

/// The console's vertex format 16, a quantised position of 8 bytes, as the console's builder
/// decodes it (`LeafRehydration` block 404), written as R32G32B32_FLOAT
/// for every vertex of a geometry, one vertex a thread. [`HEADER`] bytes before the vertex
/// buffer (at `bias` bytes into t0): the offset (3 floats) and a mode dword, then the scale (3
/// floats) at -16. A vertex is two dwords d0, d1 at the stride's step: a = d0 bits 31:8, b = d1
/// bits 15:0 << 8 | d0 bits 7:0, c = d1 bits 31:16, as unsigned integers;
/// p = (a, b, c) * scale + offset per component. The mode orders p's components as x, y, z:
/// 0 (p2, p1, p0), 1 (p1, p2, p0), any other (p0, p1, p2).
pub(super) const POSITIONS: &str = r"
cbuffer C : register(b0) { uint vertices; uint stride; uint bias; uint unused; };
ByteAddressBuffer vb : register(t0);
RWByteAddressBuffer outb : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint v = id.x;
    if (v >= vertices) return;
    uint4 head = vb.Load4(bias);
    float3 offset = asfloat(head.xyz);
    float3 scale = asfloat(vb.Load3(bias + 16u));
    uint2 d = vb.Load2(bias + 32u + stride * v);
    float3 q = float3(float(d.x >> 8), float(((d.y & 0xFFFFu) << 8) | (d.x & 0xFFu)), float(d.y >> 16));
    float3 p = q * scale + offset;
    float3 o = head.w == 0u ? p.zyx : (head.w == 1u ? p.yzx : p);
    uint3 u = asuint(o);
    uint3 m = u & 0x7FFFFFFFu;
    // Map NaN, +/-Inf, or |coord| > 1e10 (0x501502F9) to quiet NaN (DXR inactive triangle).
    if (m.x > 0x501502F9u || m.y > 0x501502F9u || m.z > 0x501502F9u) {
        u = uint3(0x7FC00000u, 0x7FC00000u, 0x7FC00000u);
    }
    outb.Store3(12u * v, u);
}
";

/// The title's instance descriptions (64 bytes, the bottom level's title address at +56) with
/// that address replaced by its host structure's, found in the table of (title, host) pairs
/// sorted by title address, and with the flags byte (+55) cut to the four D3D12 instance flags
/// (the title's `rt_instance_flags_to_d3d12` can set 0xC0 there, which is no D3D12 flag). An instance whose structure is not there gets mask 0 and no
/// structure (it stays in its place, so instance indices do not move), and is counted.
///
/// Beside the table, a dword an entry (t2), the pool
/// offset of the entry's copy or [`NONE`]; instance i's goes to dword i of the instance array
/// (u2), [`NONE`] for an instance that names no bottom level or one with no host structure.
pub(super) const INSTANCES: &str = r"
cbuffer C : register(b0) { uint count; uint entries; uint bias; uint groupMask; };
ByteAddressBuffer src : register(t0);
ByteAddressBuffer table : register(t1);
RWByteAddressBuffer outb : register(u0);
RWByteAddressBuffer misses : register(u1);
ByteAddressBuffer copies : register(t2);
ByteAddressBuffer late : register(t3);
RWByteAddressBuffer arrayb : register(u2);
bool before(uint2 a, uint2 b) { return a.y < b.y || (a.y == b.y && a.x < b.x); }
// See instance_index.rs. Always compare the entire title address. An
// exhausted probe window can contain an overflow, so search as before.
uint lookup(uint2 name, out uint2 gpu) {
    gpu = uint2(0u, 0u);
    if (groupMask != 0u) {
        uint h = name.x ^ (name.y * 0x9e3779b9u);
        h ^= h >> 16u;
        h *= 0x7feb352du;
        h ^= h >> 15u;
        [loop] for (uint step = 0u; step < 4u; ++step) {
            uint4 slots = copies.Load4(4u * entries + 16u * ((h + step) & groupMask));
            // Select a candidate before loading it so lanes matching
            // different slots issue the same table load.
            uint4 diff = (slots ^ h) & 0xfff00000u;
            uint slot = diff.x == 0u ? slots.x : diff.y == 0u ? slots.y :
                        diff.z == 0u ? slots.z : diff.w == 0u ? slots.w : 0u;
            if (slot != 0u) {
                uint row = (slot & 0xfffffu) - 1u;
                uint4 candidate = table.Load4(16u * row);
                if (all(candidate.xy == name)) {
                    gpu = candidate.zw;
                    return row;
                }
                break; // tag collision, resolve with the sorted table
            }
            if (slots.w == 0u) return entries;
        }
    }
    uint lo = 0u;
    uint hi = entries;
    while (lo < hi) {
        uint mid = (lo + hi) / 2u;
        if (before(table.Load2(16u * mid), name)) lo = mid + 1u; else hi = mid;
    }
    if (lo < entries) {
        uint4 entry = table.Load4(16u * lo);
        if (all(entry.xy == name)) {
            gpu = entry.zw;
            return lo;
        }
    }
    return entries;
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint i = id.x;
    if (i >= count) return;
    uint at = bias + 64u * i;
    uint4 d0 = src.Load4(at);
    uint4 d1 = src.Load4(at + 16u);
    uint4 d2 = src.Load4(at + 32u);
    uint4 d3 = src.Load4(at + 48u);
    // Of the flags byte only the four D3D12 instance flags: the title's can hold 0xC0.
    d3.y &= 0x0FFFFFFFu;
    uint2 blas = d3.zw;
    uint copy = 4294967295u;
    if (blas.x != 0u || blas.y != 0u) {
        uint2 found_gpu;
        uint lo = lookup(blas, found_gpu);
        bool found = lo < entries;
        if (found) {
            d3.zw = found_gpu;
            copy = copies.Load(4u * lo);
        } else {
            uint n = late.Load(0);
            uint a = 0u, b = n;
            while (a < b) {
                uint mid = (a + b) / 2u;
                if (before(late.Load2(4u + 20u * mid), blas)) a = mid + 1u; else b = mid;
            }
            if (a < n) {
                uint4 row = late.Load4(4u + 20u * a);
                if (all(row.xy == blas)) {
                    d3.zw = row.zw;
                    copy = late.Load(20u + 20u * a);
                    found = true;
                }
            }
        }
        if (!found) {
            uint missOffset = (d3.x >> 24u) == 0u ? 4u : 0u;
            d3.x &= 0x00FFFFFFu;
            d3.zw = uint2(0u, 0u);
            uint was;
            misses.InterlockedAdd(missOffset, 1u, was);
#ifdef MISSED_AT
            misses.Store2(MISSED_AT + 8u * (was & 63u), blas);
#endif
        }
    }
    outb.Store4(64u * i, d0);
    outb.Store4(64u * i + 16u, d1);
    outb.Store4(64u * i + 32u, d2);
    outb.Store4(64u * i + 48u, d3);
    arrayb.Store(4u * i, copy);
}
";

pub(super) fn paired_triangles() -> String {
    format!("#define BATCH_COPIES 1\n{TRIANGLES}")
}

/// [`INSTANCES`] as this run has it, with the record of the misses for `crate::rtmiss`.
pub(super) fn instances_source() -> Cow<'static, str> {
    if crate::rtmiss::on() {
        format!("#define MISSED_AT {}u\n{INSTANCES}", (MISSED_AT - MISS_AT as u32) * 4).into()
    } else {
        INSTANCES.into()
    }
}

/// A bottom level's copy of its triangles' positions ([`Range`]), one geometry per row,
/// from the inputs its build reads: vertices at `vbias` bytes into t0 (stride, count, the DXGI
/// format the build takes: the decoded format 16 is R32G32B32_FLOAT), indices at `ibias` into
/// t1 (2 or 4 bytes; 0: none, the vertices in threes), the Transform3x4 at `tbias` into t2
/// (when `transform`), into u0 from the range's start. For a pair t2 instead holds the
/// second index buffer at `tbias`. A vertex is decoded as D3D12 reads it:
/// UNORM n / (2^b - 1), SNORM max(n / (2^(b-1) - 1), -1), a two-component format's z 0, a
/// fourth component not read. An index past the vertices reads the last vertex (a root view
/// has no bounds). Thread 0 writes the geometry's dword of the header (and the first
/// geometry's the count, the last's the total); the threads step by `threads`.
pub(super) const TRIANGLES: &str = r"
cbuffer C : register(b0) {
    uint base_triangles; uint base_first; uint base_geometry; uint geometries;
    uint format; uint stride; uint vertices; uint vbias;
    uint index_size; uint ibias; uint transform; uint tbias;
    uint threads; uint next_triangles; uint unused1; uint unused2;
};
ByteAddressBuffer vb : register(t0);
ByteAddressBuffer ib : register(t1);
ByteAddressBuffer tf : register(t2);
RWByteAddressBuffer outb : register(u0);
uint byte_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 3u) * 8u)) & 0xFFu; }
uint half_at(uint a) { return (vb.Load(a & ~3u) >> ((a & 2u) * 8u)) & 0xFFFFu; }
// Three consecutive halfwords always touch exactly two aligned dwords.
// Keep both addresses in 32-bit byte arithmetic, as in the scalar loads.
uint3 halves3(uint a, uint lo, uint hi) {
    return (a & 2u) == 0u
        ? uint3(lo & 0xFFFFu, lo >> 16u, hi & 0xFFFFu)
        : uint3(lo >> 16u, hi & 0xFFFFu, hi >> 16u);
}
float unorm16(uint h) { return float(h) / 65535.0; }
float snorm16(uint h) { return max(float(asint(h << 16u) >> 16) / 32767.0, -1.0); }
float unorm8(uint b) { return float(b) / 255.0; }
float snorm8(uint b) { return max(float(asint(b << 24u) >> 24) / 127.0, -1.0); }
float3 vertex(uint v) {
    uint a = vbias + stride * min(v, vertices - 1u);
    if (format == 6u) return asfloat(vb.Load3(a));
    if (format == 10u || format == 13u || format == 11u) {
        uint aligned = a & ~3u;
        uint3 h = halves3(a, vb.Load(aligned), vb.Load(aligned + 4u));
        if (format == 10u) return f16tof32(h);
        if (format == 13u) return float3(snorm16(h.x), snorm16(h.y), snorm16(h.z));
        return float3(unorm16(h.x), unorm16(h.y), unorm16(h.z));
    }
    if (format == 34u) return float3(f16tof32(uint2(half_at(a), half_at(a + 2u))), 0.0);
    if (format == 37u) return float3(snorm16(half_at(a)), snorm16(half_at(a + 2u)), 0.0);
    if (format == 35u) return float3(unorm16(half_at(a)), unorm16(half_at(a + 2u)), 0.0);
    if (format == 24u) {
        uint w = vb.Load(a);
        return float3(float(w & 0x3FFu), float((w >> 10) & 0x3FFu), float((w >> 20) & 0x3FFu)) / 1023.0;
    }
    if (format == 28u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), unorm8(byte_at(a + 2u)));
    if (format == 31u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), snorm8(byte_at(a + 2u)));
    if (format == 49u) return float3(unorm8(byte_at(a)), unorm8(byte_at(a + 1u)), 0.0);
    if (format == 51u) return float3(snorm8(byte_at(a)), snorm8(byte_at(a + 1u)), 0.0);
    return float3(0.0, 0.0, 0.0);
}
uint3 indices_of(uint k, bool second) {
#ifdef BATCH_COPIES
    // The paired geometry's indices (Tequila RT batch copies), one at a time as before.
    [branch] if (second) {
        uint3 r;
        [unroll] for (uint i = 0u; i < 3u; i++) {
            uint a = tbias + index_size * (k + i);
            uint value = tf.Load(a & ~3u);
            r[i] = index_size == 2u ? (value >> ((a & 2u) * 8u)) & 0xFFFFu : value;
        }
        return r;
    }
#endif
    if (index_size == 0u) return uint3(k, k + 1u, k + 2u);
    if (index_size == 2u) {
        uint a = ibias + 2u * k;
        uint aligned = a & ~3u;
        return halves3(a, ib.Load(aligned), ib.Load(aligned + 4u));
    }
    uint start = ibias + 4u * k;
    return uint3(ib.Load(start), ib.Load(start + 4u), ib.Load(start + 8u));
}
float3 placed(float3 p, float4 r0, float4 r1, float4 r2) {
    if (transform == 0u) return p;
    return float3(dot(r0.xyz, p) + r0.w, dot(r1.xyz, p) + r1.w, dot(r2.xyz, p) + r2.w);
}
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
#ifdef BATCH_COPIES
    bool second = id.y != 0u;
#else
    const bool second = false;
#endif
    uint triangles = second ? next_triangles : base_triangles;
    uint first = base_first + (second ? base_triangles : 0u);
    uint geometry = base_geometry + (second ? 1u : 0u);
    if (id.x == 0u) {
        if (geometry == 0u) outb.Store(0u, geometries);
        outb.Store(4u + 4u * geometry, first);
        if (geometry + 1u == geometries) outb.Store(8u + 4u * geometry, first + triangles);
    }
    float4 r0 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r1 = float4(0.0, 0.0, 0.0, 0.0);
    float4 r2 = float4(0.0, 0.0, 0.0, 0.0);
    if (transform != 0u && id.x < triangles) {
        r0 = asfloat(tf.Load4(tbias));
        r1 = asfloat(tf.Load4(tbias + 16u));
        r2 = asfloat(tf.Load4(tbias + 32u));
    }
    uint area = 4u * (geometries + 2u);
    for (uint t = id.x; t < triangles; t += threads) {
        uint3 idx = indices_of(3u * t, second);
        float3 p0 = placed(vertex(idx.x), r0, r1, r2);
        float3 p1 = placed(vertex(idx.y), r0, r1, r2);
        float3 p2 = placed(vertex(idx.z), r0, r1, r2);
        uint at = area + 36u * (first + t);
        outb.Store3(at, asuint(p0));
        outb.Store3(at + 12u, asuint(p1));
        outb.Store3(at + 24u, asuint(p2));
    }
}
";

/// A range of the pool copied to another: `quads` 16-byte units from byte `source` to byte
/// `dest` of u0, the threads stepping by `threads`.
pub(super) const COPY: &str = r"
cbuffer C : register(b0) { uint source; uint dest; uint quads; uint threads; };
RWByteAddressBuffer pool : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    for (uint q = id.x; q < quads; q += threads) {
        pool.Store4(dest + 16u * q, pool.Load4(source + 16u * q));
    }
}
";

// ---- what the report says of the structures the committed hits' samples name ----

/// A bottom level's geometry as the host built it.
#[cfg(feature = "diagnostics")]
#[derive(Clone)]
pub(super) struct Geometry {
    pub(super) vertex_format: u32,
    pub(super) stride: u64,
    pub(super) vertices: u32,
    /// The host's (a packed buffer: R16 after the decode).
    pub(super) index_format: u32,
    pub(super) indices: u32,
    pub(super) transform: bool,
    /// From the title's packed format 53, decoded.
    pub(super) packed: bool,
    /// From the title's quantised vertex format 16, decoded.
    pub(super) quantised: bool,
    pub(super) opaque: bool,
    pub(super) source: Source,
}

/// Where a geometry's triangles are in title memory, as its build named them: what the report
/// needs to read one triangle again.
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
pub(super) struct Source {
    pub(super) vertices_at: u64,
    pub(super) indices_at: u64,
    /// 0: none.
    pub(super) transform_at: u64,
    /// The low 15 bits, as the build masks it (bit 15 is `swap`).
    pub(super) stride: u64,
    pub(super) vertex_format: u32,
    /// The title's: 0 none, 57 R16, 42 R32, 53 packed.
    pub(super) index_format: u32,
    /// Packed indices: corners 0 and 2 change places.
    pub(super) swap: bool,
    pub(super) vertices: u32,
    pub(super) indices: u32,
}
