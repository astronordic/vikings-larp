//! The title's build descriptions read and turned into the host's.

use super::*;

/// The host form of the D3D12 inputs at `inputs` (type, flags, count, layout, pointer) for a
/// structure at `dest`; `None` (the structure loses any host structure it had) when refused.
pub(super) fn job(dest: u64, inputs: Result<Header, Refusal>) -> Option<Job> {
    let refuse = |r: Refusal| -> Option<Job> {
        r.count();
        discard(dest);
        None
    };
    let Header { top, flags, count, descs: at } = match inputs {
        Ok(h) => h,
        Err(r) => return refuse(r),
    };
    let mut job = Job {
        dest,
        top,
        flags,
        count,
        geometries: Vec::new(),
        decodes: Vec::new(),
        positions: Vec::new(),
        transforms: Vec::new(),
        instances: None,
        instance_at: 0,
        array: None,
        info: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default(),
        geom_sig: 0,
        placement: Placement::Slab,
        reuse_slab: false,
        scratch: None,
        scratch_buffer: None,
        posts: Vec::new(),
        #[cfg(feature = "diagnostics")]
        described: Vec::new(),
        #[cfg(feature = "diagnostics")]
        sources: Vec::new(),
    };
    if count == 0 {
        return Some(job);
    }
    if top {
        // 64-byte instance descriptions in title memory.
        let len = u64::from(count) * 64;
        let Some(copy) = crate::shadow::find(at, len).filter(|c| c.left(at) >= len) else {
            return refuse(Refusal::NoCopy);
        };
        let gpu = copy.gpu(at);
        if gpu % 4 != 0 {
            return refuse(Refusal::Alignment);
        }
        job.instances = Some((gpu, (gpu & 15) as u32));
        // The CPU cannot certify what INSTANCES will read from a GPU-only
        // source or a range with shader writes still pending. Keep the GPU
        // input, but don't seed or perform a synthetic refit from it.
        if tl_refit_every().is_some() && !copy.owned() && !copy.writes_stay() && !copy.writes_pending() {
            job.instance_at = at;
        }
        #[cfg(feature = "diagnostics")]
        {
            let mut d = vec![[0u32; 16]; count.min(1 << 16) as usize];
            // SAFETY: plain data of that many bytes.
            let bytes = unsafe { std::slice::from_raw_parts_mut(d.as_mut_ptr().cast::<u8>(), d.len() * 64) };
            // Title memory holds the descriptions as the CPU wrote them, which is
            // what the build reads, also when the ring member is a buffer the GPU
            // owns (its shader writes come after the build): not a stale read.
            if crate::host::read_title(at as *const u8, bytes) {
                job.described = d;
            }
        }
        COPIES.with(|c| c.borrow_mut().push((copy, at, len)));
        return Some(job);
    }
    let geometries = count.min(MOST_GEOMETRIES) as usize;
    job.geometries.reserve_exact(geometries);
    let mut copies = Vec::with_capacity(2 * geometries);
    for i in 0..geometries as u64 {
        match geometry(at + i * 56, &mut copies) {
            Ok((g, decode, positions, transform, seen)) => {
                if let Some((source, triangles, swap, ib_bytes)) = decode {
                    job.decodes.push((job.geometries.len(), source, triangles, swap, ib_bytes));
                }
                if let Some((source, stride)) = positions {
                    // SAFETY: triangle descriptions (`geometry` makes only those).
                    let vertices = unsafe { g.Anonymous.Triangles.VertexCount };
                    job.positions.push((job.geometries.len(), source, vertices, stride));
                }
                if let Some((at, bytes)) = transform {
                    job.transforms.push((job.geometries.len(), at, bytes));
                }
                job.geometries.push(g);
                #[cfg(feature = "diagnostics")]
                job.sources.push(seen);
                #[cfg(not(feature = "diagnostics"))]
                let () = seen;
            }
            Err(r) => return refuse(r),
        }
    }
    COPIES.with(|c| c.borrow_mut().extend(copies));
    Some(job)
}

/// The host's sizes of `job` built in full (an update's scratch beside them), into
/// [`Job::info`]: the prebuild of the inputs the build will take, with the addresses the
/// build sets later (transforms, decoded indices and positions, the instances) present.
pub(super) fn size_job(ready: &Ready, job: &mut Job) {
    let stand_in = ready.empty_gpu;
    let size = |geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]| {
        let instances = if job.top && job.count > 0 { stand_in } else { 0 };
        let inputs = host_inputs(job.top, job.flags & !PERFORM_UPDATE, job.count, geometries, instances);
        // SAFETY: inputs whose descriptions live through the call; D3D12 reads no address.
        unsafe { prebuild_info(&ready.device, &inputs) }
    };
    // TLASes and native triangle views already have the correct address
    // presence. Only staged transforms and decoded views need a patched copy.
    if job.transforms.is_empty() && job.decodes.is_empty() && job.positions.is_empty() {
        job.geom_sig = geom_signature(job.top, job.count, &job.geometries);
        job.info = size(&job.geometries);
        return;
    }
    thread_local! {
        static SIZED: std::cell::RefCell<Vec<D3D12_RAYTRACING_GEOMETRY_DESC>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    SIZED.with_borrow_mut(|geometries| {
        geometries.clear();
        geometries.extend_from_slice(&job.geometries);
        for g in job.transforms.iter().map(|t| t.0) {
            geometries[g].Anonymous.Triangles.Transform3x4 = stand_in;
        }
        for g in job.decodes.iter().map(|d| d.0) {
            geometries[g].Anonymous.Triangles.IndexBuffer = stand_in;
        }
        for g in job.positions.iter().map(|p| p.0) {
            geometries[g].Anonymous.Triangles.VertexBuffer.StartAddress = stand_in;
        }
        // Recording fills in GPU addresses but preserves the presence of each
        // transform. Only presence, never the stand-in address, enters the hash.
        job.geom_sig = geom_signature(job.top, job.count, geometries);
        job.info = size(geometries);
    });
}

thread_local! {
    /// Host copies the jobs being made read, with the title range: brought up to date on the
    /// list the jobs are recorded on.
    pub(super) static COPIES: std::cell::RefCell<Vec<(Arc<crate::shadow::Shadow>, u64, u64)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The component bytes of a vertex format the host builds from (tier 1.1), `None` for
/// others.
pub(super) fn component(format: u32) -> Option<u64> {
    match format {
        6 | 16 | 24 => Some(4),
        10 | 34 | 13 | 37 | 11 | 35 => Some(2),
        28 | 31 | 49 | 51 => Some(1),
        _ => None,
    }
}

/// The bytes of one vertex of a format [`component`] takes.
pub(super) fn vertex_bytes(format: u32) -> u64 {
    match format {
        6 => 12,
        16 | 10 | 13 | 11 => 8,
        34 | 37 | 35 | 24 | 28 | 31 => 4,
        _ => 2,
    }
}

/// What [`geometry`] says of the title's side of a geometry: its [`Source`] in diagnostics
/// builds, nothing in others.
#[cfg(feature = "diagnostics")]
pub(super) type Seen = Source;
#[cfg(not(feature = "diagnostics"))]
pub(super) type Seen = ();

/// Geometries of one bottom level the host builds and sizes at most (the rest of a longer
/// list are not built).
pub(super) const MOST_GEOMETRIES: u32 = 1 << 16;

/// The 24-byte D3D12 inputs at `at` (type, flags, count, layout, pointer) as the host takes
/// them: the level, the D3D12 build flags (the title's bits above them dropped), the count, the
/// title address of the instance or geometry descriptions. A layout other than an array is
/// refused (with descriptions to read).
pub(super) struct Header {
    pub(super) top: bool,
    pub(super) flags: u32,
    pub(super) count: u32,
    pub(super) descs: u64,
}

pub(super) fn header(at: u64) -> Result<Header, Refusal> {
    let window = opt::Window::<24>::new(at);
    let (Some(kind), Some(flags), Some(count), Some(layout), Some(descs)) =
        (window.word(at), window.word(at + 4), window.word(at + 8), window.word(at + 12), window.long(at + 16))
    else {
        return Err(Refusal::Unreadable);
    };
    checked_header(kind, flags, count, layout, descs)
}

pub(super) fn checked_header(kind: u32, flags: u32, count: u32, layout: u32, descs: u64) -> Result<Header, Refusal> {
    if count > 0 && layout != 0 {
        return Err(Refusal::Layout);
    }
    Ok(Header { top: kind == 0, flags: flags & 0x3F, count, descs })
}

/// A geometry description as the host builds it, from its 56 bytes alone ([`describe`]), and
/// the title's side of it that the build reads buffers by.
pub(super) struct Described {
    pub(super) desc: D3D12_RAYTRACING_GEOMETRY_DESC,
    /// The title's index and vertex formats, the description's transform field (an address, or
    /// at a prebuild a marker: 0 none, else one), index and vertex counts, index and vertex
    /// buffers (title addresses), stride (the low 15 bits), corner swap (stride bit 15).
    pub(super) index_format: u32,
    pub(super) vertex_format: u32,
    pub(super) transform: u64,
    pub(super) indices: u32,
    pub(super) vertices: u32,
    pub(super) ib: u64,
    pub(super) vb: u64,
    pub(super) stride: u64,
    pub(super) swap: bool,
}

/// The geometry description (56 bytes: type, flags, transform, index format, vertex format,
/// index count, vertex count, index buffer, vertex buffer, stride) at `g` in host form, reading
/// no buffer: what the build takes ([`geometry`] sets its addresses) and the prebuild sizes
/// ([`prebuild`]), so that the title is told the sizes of what the host builds. The host's
/// formats: format 16 (quantised positions) decoded to R32G32B32_FLOAT with a stride of 12,
/// the packed index format 53 decoded to R16_UINT, three indices a triangle (what the title
/// tells its prebuilds: 57 and that count). D3D12's prebuild may look at whether an address is
/// null and at nothing behind it: each address the build will have (a transform where the
/// field is not 0, an index buffer where there is an index format, a vertex buffer where there
/// are vertices) is `stand_in` here, the others 0.
pub(super) fn describe(g: u64, stand_in: u64) -> Result<Described, Refusal> {
    let window = opt::Window::<56>::new(g);
    let r = |at: u64| window.word(at).ok_or(Refusal::Unreadable);
    let r64 = |at: u64| window.long(at).ok_or(Refusal::Unreadable);
    if r(g)? != 0 {
        return Err(Refusal::Procedural);
    }
    let flags = r(g + 4)?;
    let transform = r64(g + 8)?;
    let (index_format, vertex_format) = (r(g + 16)?, r(g + 20)?);
    let (indices, vertices) = (r(g + 24)?, r(g + 28)?);
    let (ib, vb) = (r64(g + 32)?, r64(g + 40)?);
    let stride_word = r64(g + 48)?;
    // The console's stride is the low 15 bits; bit 15 swaps corners 0 and 2 of a packed
    // index buffer's triangles.
    let stride = stride_word & 0x7FFF;
    let swap = stride_word & 0x8000 != 0;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    if vertices > 0 && stride % comp != 0 {
        return Err(Refusal::Alignment);
    }
    // What the build reads: the decoded positions of format 16, else the title's vertices.
    let (vertex_host, stride_host) =
        if vertex_format == 16 { (DXGI_FORMAT_R32G32B32_FLOAT, 12) } else { (DXGI_FORMAT(vertex_format as i32), stride) };
    let (index_host, count_host) = match index_format {
        0 => (DXGI_FORMAT_UNKNOWN, indices),
        57 | 42 => (DXGI_FORMAT(index_format as i32), indices),
        53 => (DXGI_FORMAT_R16_UINT, indices / 3 * 3),
        _ => return Err(Refusal::IndexFormat),
    };
    let present = |yes: bool| if yes { stand_in } else { 0 };
    let desc = D3D12_RAYTRACING_GEOMETRY_DESC {
        Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
        Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32 & 3),
        Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
            Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: present(transform != 0),
                IndexFormat: index_host,
                VertexFormat: vertex_host,
                IndexCount: count_host,
                VertexCount: vertices,
                IndexBuffer: present(index_format != 0),
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: present(vertices > 0),
                    StrideInBytes: stride_host,
                },
            },
        },
    };
    Ok(Described { desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap })
}

/// The legacy traversal preference (`LARP_RT_FAST_TRACE`): `0`/`off` promotes
/// nothing, `all`/`blas` promotes every non-updatable level, else (default)
/// the TLAS only. Consulted for whichever level the policies below leave
/// alone (their switch off).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum FastTrace {
    Off,
    TlasOnly,
    All,
}

pub(super) fn parse_fast_trace(raw: Option<&str>) -> FastTrace {
    match raw.map(str::trim) {
        Some("0" | "off") => FastTrace::Off,
        Some("all" | "blas") => FastTrace::All,
        _ => FastTrace::TlasOnly,
    }
}

pub(super) const FAST_BUILD: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_BUILD.0 as u32;
pub(super) const FAST_TRACE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_PREFER_FAST_TRACE.0 as u32;

/// The traversal preference of a level, the pure policy of [`traversal_flags`]
/// (adapted from larp-more-better v0.6.3, GPL-3.0-or-later):
///
/// - a TLAS is rebuilt every frame and traced once: `fast_tlas` makes it
///   `PREFER_FAST_BUILD` (clearing `PREFER_FAST_TRACE`);
/// - a static (not updatable) BLAS is built once and traced every frame:
///   `prefer_static` makes it `PREFER_FAST_TRACE` (clearing
///   `PREFER_FAST_BUILD`). A larger result than the title's range goes to a
///   slab of ours ([`needs_blas_slab`]), so the larger structure is never
///   refused for its size (the holes of issue #66);
/// - an updatable BLAS keeps the title's flags.
pub(super) fn traversal_flags_with(top: bool, flags: u32, fast_tlas: bool, prefer_static: bool, legacy: FastTrace) -> u32 {
    let promote = |flags: u32| (flags & !FAST_BUILD) | FAST_TRACE;
    if top {
        return if fast_tlas {
            (flags & !FAST_TRACE) | FAST_BUILD
        } else if legacy != FastTrace::Off {
            promote(flags)
        } else {
            flags
        };
    }
    let fixed = flags & (ALLOW_UPDATE | PERFORM_UPDATE) == 0;
    if fixed && (prefer_static || legacy == FastTrace::All) { promote(flags) } else { flags }
}

/// Keep the traversal preference consistent between sizing, builds and
/// updates: [`host_inputs`] makes the inputs of the prebuild and of the build
/// alike, so the title's sizes are the host's for the flags built with.
/// `LARP_RT_FAST_BUILD_TLAS` and `LARP_RT_PREFER_STATIC_TRACE` (both on by
/// default) choose [`traversal_flags_with`]'s policies.
pub(super) fn traversal_flags(top: bool, flags: u32) -> u32 {
    static LEGACY: OnceLock<FastTrace> = OnceLock::new();
    let legacy = *LEGACY.get_or_init(|| parse_fast_trace(std::env::var("LARP_RT_FAST_TRACE").ok().as_deref()));
    let selected = traversal_flags_with(
        top,
        flags,
        crate::perf_flags::rt_fast_build_tlas(),
        crate::perf_flags::rt_prefer_static_trace(),
        legacy,
    );
    if selected != flags {
        static SAID: [std::sync::Once; 2] = [const { std::sync::Once::new() }; 2];
        SAID[usize::from(top)].call_once(|| {
            tracing::info!(
                top,
                original = format_args!("{flags:#x}"),
                selected = format_args!("{selected:#x}"),
                "host ray tracing: traversal preference (LARP_RT_FAST_BUILD_TLAS, LARP_RT_PREFER_STATIC_TRACE)"
            );
        });
    }
    selected
}

/// Adapted from iceboerg00/larp-amd 5414ec2 via VGLALALA/vodka-rdna 6b35050
/// and VGLALALA's VODKA #1160.
pub(super) fn resolved_build_flags(
    flags: u32,
    existing: Option<(bool, bool, u32, u64)>,
    top: bool,
    geom_sig: u64,
) -> u32 {
    if flags & PERFORM_UPDATE == 0 {
        return flags;
    }
    if !existing.is_some_and(|s| update_compatible(s, top, flags, geom_sig)) {
        return flags & !PERFORM_UPDATE;
    }
    // NVIDIA can hang (Xid 109 / CardWait) on the flag or its
    // compacted-size query during an update.
    flags & !ALLOW_COMPACTION
}

/// An update inherits eligibility for a later COMPACT copy (#66), even if
/// the driver workaround stripped the flag. A compacted copy also retains
/// its original build flags, but must never be compacted a second time.
pub(super) fn compactable_after_build(flags: u32, updating: bool, prev_compactable: bool) -> bool {
    if updating { prev_compactable } else { flags & ALLOW_COMPACTION != 0 }
}

// Tequila v0.2.0 (vaststudios, VODKA #669). Only allocate for an actual size query.
// Remember allocation failure as well, so one batch attempts it at most once.
pub(super) fn compaction_buffer<T>(
    post: &std::cell::OnceCell<Option<T>>,
    flags: u32,
    allocate: impl FnOnce() -> Option<T>,
) -> Option<&T> {
    if flags & ALLOW_COMPACTION == 0 {
        return None;
    }
    post.get_or_init(allocate).as_ref()
}

#[cfg(test)]
pub(super) mod compaction_tests {
    use super::{
        ALLOW_COMPACTION, PERFORM_UPDATE, build_write_size, compactable_after_build, compaction_buffer,
        needs_blas_slab, resolved_build_flags,
    };

    #[test]
    fn full_tlas_keeps_build_flags_and_uses_private_scratch_only_for_short_aligned_ranges() {
        use super::{ALLOW_UPDATE, full_build_flags, private_scratch, update_scratch};
        let flags = ALLOW_UPDATE | ALLOW_COMPACTION | PERFORM_UPDATE;
        assert_eq!(full_build_flags(flags, true), ALLOW_UPDATE | ALLOW_COMPACTION);
        assert_eq!(full_build_flags(flags, false), flags);
        assert_eq!(update_scratch(true, 1024, 512), 1024);
        assert_eq!(update_scratch(true, 1024, 2048), 2048);
        assert_eq!(update_scratch(false, 1024, 512), 512);
        assert!(private_scratch(true, 0x1000, 512, 1024));
        assert!(!private_scratch(false, 0x1000, 512, 1024));
        assert!(!private_scratch(true, 0x1000, 1024, 1024));
        assert!(!private_scratch(true, 0, 512, 1024));
        assert!(!private_scratch(true, 0x1001, 512, 1024));
    }

    #[test]
    fn compaction_requires_the_current_query_even_when_an_older_size_fits() {
        let size = |refit, update: Option<u64>| {
            super::checked_compacted_size(1024, refit, Some(&256), update.as_ref(), |n| *n)
        };
        assert_eq!(size(false, None), Some(256));
        assert_eq!(size(true, None), None); // No query on a stripped refit.
        assert_eq!(size(true, Some(0)), None); // Not yet written.
        assert_eq!(size(true, Some(1025)), None);
        assert_eq!(size(true, Some(768)), Some(768));
        assert_eq!(size(true, Some(1024)), Some(1024));
    }

    #[test]
    fn copies_require_disjoint_resolved_gpu_ranges_in_both_directions() {
        use super::disjoint_copy;
        // Different title names may resolve to the same slab address.
        assert!(!disjoint_copy(0x1000, 0x400, 0x1000, 0x100));
        assert!(!disjoint_copy(0x1000, 0x400, 0x1300, 0x200));
        assert!(!disjoint_copy(0x1000, 0x400, 0x0f00, 0x200));
        assert!(disjoint_copy(0x1000, 0x400, 0x1400, 0x200));
        assert!(disjoint_copy(0x1000, 0x400, 0x0f00, 0x100));
        assert!(!disjoint_copy(u64::MAX - 1, 2, 1, 1));
        assert!(!disjoint_copy(1, 1, u64::MAX - 1, 2));
        assert!(!disjoint_copy(1, 0, 2, 1));
    }

    #[test]
    fn promoted_refit_needs_full_storage_even_without_a_sparse_span() {
        let (compact, full) = (39_168, 62_848);
        let flags = 0x05 | ALLOW_COMPACTION;
        for top in [false, true] {
            let resolve = |source| resolved_build_flags(flags | PERFORM_UPDATE, source, top, 123);
            let matching = Some((top, true, flags, 123));
            let mismatch = Some((top, true, flags & !ALLOW_COMPACTION, 123));
            // A matching update still fits the compacted range. The
            // compaction workaround also keeps the refit in place.
            for refit in [resolve(matching), resolve(mismatch)] {
                assert_eq!(build_write_size(refit, full, Some(compact), compact), Some(compact));
                assert_eq!(build_write_size(refit, full, Some(compact + 1), compact), None);
                assert_eq!(build_write_size(refit, full, None, compact), None);
            }
            // An incompatible or lost source forces a full build. Only a
            // BLAS can move to a slab, and only before placement is fixed.
            for rebuild in [resolve(Some((top, false, flags, 123))), resolve(None)] {
                let size = build_write_size(rebuild, full, Some(compact), full).unwrap();
                assert_eq!(size, full);
                assert_eq!(needs_blas_slab(top, compact, size), !top);
                assert_eq!(build_write_size(rebuild, full, Some(compact), compact), None);
                assert_eq!(build_write_size(rebuild, full, None, full - 1), None);
            }
        }
    }

    #[test]
    fn refits_drop_the_compaction_flag_at_both_levels() {
        for top in [false, true] {
            let source = (top, true, 0x05 | ALLOW_COMPACTION, 123);
            let flags = source.2 | PERFORM_UPDATE;
            let refit = resolved_build_flags(flags, Some(source), top, 123);
            assert_eq!(refit, flags & !ALLOW_COMPACTION);
            // Only a build queries a fresh size.
            let post = std::cell::OnceCell::new();
            assert_eq!(compaction_buffer(&post, refit, || panic!()), None);
            assert!(post.get().is_none());
            assert_eq!(compaction_buffer(&post, source.2, || Some(42)), Some(&42));
        }
    }

    #[test]
    fn incompatible_refits_rebuild_with_the_sized_flags() {
        for top in [false, true] {
            for flags in [0x05, 0x05 | ALLOW_COMPACTION] {
                let request = flags | PERFORM_UPDATE;
                for incompatible in [
                    None,
                    Some((top, false, flags, 123)),
                    Some((!top, true, flags, 123)),
                    Some((top, true, flags, 124)),
                ] {
                    assert_eq!(resolved_build_flags(request, incompatible, top, 123), flags);
                }
                assert_eq!(resolved_build_flags(flags, None, top, 123), flags);
            }
        }
    }

    #[test]
    fn unflagged_refits_skip_compaction_storage_and_full_builds_share_it() {
        let post = std::cell::OnceCell::new();
        let flags = ALLOW_COMPACTION | 0x20;
        assert_eq!(compaction_buffer(&post, flags & !ALLOW_COMPACTION, || panic!()), None);
        assert!(post.get().is_none());
        // Incompatible refit promoted to a full build.
        assert_eq!(compaction_buffer(&post, flags & !0x20, || Some(42)), Some(&42));
        assert_eq!(compaction_buffer(&post, 0, || panic!()), None);
        assert_eq!(compaction_buffer(&post, ALLOW_COMPACTION, || panic!()), Some(&42));
    }

    #[test]
    fn compaction_allocation_failure_is_not_retried_per_job() {
        let post = std::cell::OnceCell::<Option<u32>>::new();
        assert_eq!(compaction_buffer(&post, ALLOW_COMPACTION, || None), None);
        assert_eq!(compaction_buffer(&post, ALLOW_COMPACTION, || panic!()), None);
    }

    #[test]
    fn in_place_update_preserves_prior_compactability() {
        // A full build with ALLOW_COMPACTION is compactable.
        assert!(compactable_after_build(ALLOW_COMPACTION, false, false));
        // An in-place update's D3D12 flags have ALLOW_COMPACTION stripped, but the structure
        // stays as compactable as the full build it stands on (#66: C_COMPACT_UNFLAGGED).
        assert!(compactable_after_build(0, true, true));
        // An update of a structure that was never compactable stays not compactable.
        assert!(!compactable_after_build(0, true, false));
        // An already compacted copy retains the original flag.
        assert!(!compactable_after_build(ALLOW_COMPACTION, true, false));
        assert!(compactable_after_build(ALLOW_COMPACTION, true, true));
        // A fresh full build without the flag is not compactable, whatever stood there before.
        assert!(!compactable_after_build(0, false, true));
    }
}

/// D3D12 inputs of a structure: `count` instances at `instances` for a top level, `geometries`
/// for a bottom level. The prebuild and the build make theirs here.
pub(super) fn host_inputs(
    top: bool,
    flags: u32,
    count: u32,
    geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC],
    instances: u64,
) -> D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
    // Top levels built for refits (`LARP_RT_TL_REFIT`) take updates: their
    // sizes (the title's prebuild answers) and their builds alike.
    let flags = tl_refit_flags(top, flags, tl_refit_every().is_some());
    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: if top {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL
        } else {
            D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL
        },
        Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(traversal_flags(top, flags) as i32),
        NumDescs: if top { count } else { geometries.len() as u32 },
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        Anonymous: if top {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: instances }
        } else {
            D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: geometries.as_ptr() }
        },
    }
}

/// In place of the DLL's `GetRaytracingAccelerationStructurePrebuildInfo(inputs, stream,
/// info)`: the sizes (result, scratch, update scratch) the title is told for a structure of the
/// 24-byte D3D12 inputs at `inputs` (descriptions as the build's, [`header`] and [`describe`]),
/// the host device's prebuild of them; 0 for inputs the layer does not build by their
/// description (counted by why), which the title takes as no structure. `None` without host
/// ray tracing ([`ready`]): the console library answers ([`crate::bvh`]). The stream
/// description (the console's, of a dehydrated structure) is null at every call the title
/// makes; one that is not is said once, counted and not read.
pub(crate) fn prebuild(inputs: u64, stream: u64) -> Option<[u64; 3]> {
    if off() {
        // Make the empty TLAS before the title creates views. The guest still
        // needs a nonzero size for its result and both scratch allocations.
        ready();
        return Some(if inputs == 0 { [0; 3] } else { [OFF_SIZE; 3] });
    }
    let Some(ready) = ready() else {
        C[C_PREBUILD_CONSOLE].fetch_add(1, Ordering::Relaxed);
        return None;
    };
    if stream != 0 {
        C[C_PREBUILD_STREAM].fetch_add(1, Ordering::Relaxed);
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                stream = format_args!("{stream:#x}"),
                "host ray tracing: a prebuild with a stream description; answered with the host's sizes of its \
                 inputs, the description not read"
            );
        });
    }
    let stand_in = ready.empty_gpu;
    let sized = header(inputs).and_then(|h| {
        let mut geometries = smallvec::SmallVec::<[D3D12_RAYTRACING_GEOMETRY_DESC; 4]>::new();
        if !h.top {
            geometries.reserve_exact(h.count.min(MOST_GEOMETRIES) as usize);
            for i in 0..u64::from(h.count.min(MOST_GEOMETRIES)) {
                geometries.push(describe(h.descs + i * 56, stand_in)?.desc);
            }
        }
        let instances = if h.top && h.count > 0 { stand_in } else { 0 };
        let flags = full_build_flags(h.flags, h.top && vendor::full_tlas_builds());
        let inputs = host_inputs(h.top, flags, h.count, &geometries, instances);
        // SAFETY: inputs whose descriptions live through the call; D3D12 reads no address.
        let info = unsafe { prebuild_info(&ready.device, &inputs) };
        Ok((h.top, h.top.then_some(h.count), info))
    });
    match sized {
        Ok((top, top_count, info)) => {
            C[if top { C_PREBUILD_TOP } else { C_PREBUILD_BOTTOM }].fetch_add(1, Ordering::Relaxed);
            if let Some(count) = top_count.filter(|_| info.ResultDataMaxSizeInBytes > 0) {
                let mut asked = top_asks();
                let most = asked.entry(info.ResultDataMaxSizeInBytes).or_insert(0);
                *most = (*most).max(count);
            }
            // A scratch of 0 is the title's word for no structure as much as a result of 0;
            // D3D12 may need none for a structure it builds: the title is told 256 bytes (the
            // scratch's alignment) for it.
            let result = info.ResultDataMaxSizeInBytes;
            let scratch = if result > 0 { info.ScratchDataSizeInBytes.max(256) } else { info.ScratchDataSizeInBytes };
            let update = update_scratch(top && vendor::full_tlas_builds(), scratch, info.UpdateScratchDataSizeInBytes);
            Some([result, scratch, update])
        }
        Err(r) => {
            r.zero();
            Some([0; 3])
        }
    }
}

/// A geometry description (56 bytes) at `g` in host form ([`describe`], with the build's
/// addresses), the packed index buffer to decode for it: (host address and bias, triangles,
/// corner swap), the quantised positions to decode for it: (host address and bias of the
/// header, stride), its transform (title address, the 48 bytes there now; the description's
/// `Transform3x4` is set by [`place_transforms`]), and its title side.
#[allow(clippy::type_complexity)]
pub(super) fn geometry(
    g: u64,
    copies: &mut Vec<(Arc<crate::shadow::Shadow>, u64, u64)>,
) -> Result<
    (
        D3D12_RAYTRACING_GEOMETRY_DESC,
        Option<((u64, u64), u32, bool, u32)>,
        Option<((u64, u64), u32)>,
        Option<(u64, [u32; 12])>,
        Seen,
    ),
    Refusal,
> {
    let Described { mut desc, index_format, vertex_format, transform, indices, vertices, ib, vb, stride, swap } =
        describe(g, 0)?;
    let comp = component(vertex_format).ok_or(Refusal::VertexFormat)?;
    let mut copy_of = |at: u64, len: u64| -> Result<u64, Refusal> {
        let c = crate::shadow::find(at, len).ok_or(Refusal::NoCopy)?;
        if c.left(at) < len {
            return Err(Refusal::NoCopy);
        }
        let gpu = c.gpu(at);
        copies.push((c, at, len));
        Ok(gpu)
    };
    // The title's bytes now: it wrote them before the call and does not again while the
    // record is in use ([`Job::transforms`]).
    let transform_bytes = if transform != 0 {
        Some((transform, read::<[u32; 12]>(transform).ok_or(Refusal::Unreadable)?))
    } else {
        None
    };
    // Vertex format 16, the console's quantised position ([`POSITIONS`]): its header, before
    // the vertex buffer, is read with the vertices from the same host copy.
    let quantised = vertex_format == 16;
    let mut positions = None;
    let vertex_gpu = if vertices > 0 {
        let len = u64::from(vertices - 1) * stride + vertex_bytes(vertex_format);
        let gpu = if quantised {
            let header = vb.checked_sub(HEADER).ok_or(Refusal::Header)?;
            // Readable title memory: a page that is not reads as zeros in a
            // copy. A piece's address is not memory: its system copy is
            // read (`crate::pieces`), and a header outside the vertex
            // buffer's piece is counted.
            crate::pieces::header(header, vb);
            read::<[u32; 8]>(crate::pieces::readable(header, HEADER, crate::pieces::Reader::Header)).ok_or(Refusal::Header)?;
            copy_of(header, HEADER + len)? + HEADER
        } else {
            copy_of(vb, len)?
        };
        if gpu % comp != 0 {
            return Err(Refusal::Alignment);
        }
        if quantised {
            let header = gpu - HEADER;
            // (the decoded buffer's address is set when it is made)
            positions = Some(((header & !15, header & 15), stride as u32));
            0
        } else {
            gpu
        }
    } else {
        0
    };
    let (index_gpu, decode) = match index_format {
        0 => (0, None),
        57 | 42 => {
            let size = if index_format == 57 { 2 } else { 4 };
            let gpu = copy_of(ib, u64::from(indices) * size)?;
            if gpu % size != 0 {
                return Err(Refusal::Alignment);
            }
            (gpu, None)
        }
        // 53 ([`describe`] takes no other)
        _ => {
            // The local BVH reader already uses VEH-guarded header and block
            // reads with a bounded TLS scratch and whole-chunk kernel fallback.
            let len = crate::bvh::packed_indices(ib);
            if len == 0 {
                return Err(Refusal::Unreadable);
            }
            let ib_bytes = u32::try_from(len)
                .ok()
                .filter(|&n| n <= u32::MAX - 16)
                .ok_or(Refusal::Unreadable)?;
            let gpu = copy_of(ib, len)?;
            if gpu % 4 != 0 {
                return Err(Refusal::Alignment);
            }
            // (the decoded buffer's address is set when it is made)
            (0, Some(((gpu & !15, gpu & 15), indices / 3, swap, ib_bytes)))
        }
    };
    // SAFETY: triangle descriptions (`describe` makes only those).
    unsafe {
        let t = &mut desc.Anonymous.Triangles;
        t.Transform3x4 = 0;
        t.IndexBuffer = index_gpu;
        t.VertexBuffer.StartAddress = vertex_gpu;
    }
    #[cfg(feature = "diagnostics")]
    let seen = Source {
        vertices_at: vb,
        indices_at: ib,
        transform_at: transform,
        stride,
        vertex_format,
        index_format,
        swap,
        vertices,
        indices,
    };
    #[cfg(not(feature = "diagnostics"))]
    let seen = ();
    Ok((desc, decode, positions, transform_bytes, seen))
}

/// Puts the jobs' transforms ([`Job::transforms`]) in `l`'s upload memory, 48 bytes each (on
/// 16 bytes, as D3D12 asks), and points their geometries' `Transform3x4` there. Without
/// upload memory the jobs that have transforms are taken out (counted: no buffer) and their
/// structures lose any host structure. In diagnostics builds the title's bytes are read again when the list is submitted, where the mirror read
/// them before, and compared ([`transforms_checked`]).
pub(super) fn place_transforms(l: &HostList, jobs: &mut Vec<Job>) {
    let n: usize = jobs.iter().map(|j| j.transforms.len()).sum();
    if n == 0 {
        return;
    }
    let Some((gpu, data)) = l.scratch(48 * n as u64) else {
        C[C_NO_MEMORY].fetch_add(1, Ordering::Relaxed);
        jobs.retain(|j| {
            if j.transforms.is_empty() {
                return true;
            }
            discard(j.dest);
            false
        });
        return;
    };
    let mut at = 0u64;
    let mut last = None;
    for job in jobs.iter_mut() {
        for &(g, _, bytes) in &job.transforms {
            // Immutable for this recording. Compare all 48 bytes, including
            // signed zeros and NaN payloads, never just the title pointer.
            if let Some((previous, address)) = last && previous == bytes {
                job.geometries[g].Anonymous.Triangles.Transform3x4 = address;
                continue;
            }
            // SAFETY: `data` maps `48 * n` bytes of upload memory the list holds until it is
            // reset; `at` stays below that.
            unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr().cast::<u8>(), data.add(at as usize), 48) };
            job.geometries[g].Anonymous.Triangles.Transform3x4 = gpu + at;
            last = Some((bytes, gpu + at));
            at += 48;
        }
    }
    C[C_TRANSFORMS].fetch_add(n as u64, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    {
        let kept: Vec<(u64, [u32; 12])> =
            jobs.iter().flat_map(|j| j.transforms.iter().map(|&(_, at, bytes)| (at, bytes))).collect();
        l.defer_host(move || transforms_checked(&kept));
    }
}

/// The transforms' check (diagnostics builds), at the
/// submission of the list a call's builds were recorded on: the title's 48 bytes at each
/// transform's address against those read at the call ([`TRANSFORM_CHECK`]).
#[cfg(feature = "diagnostics")]
pub(super) fn transforms_checked(kept: &[(u64, [u32; 12])]) {
    for &(at, bytes) in kept {
        let mut now = [0u32; 12];
        // SAFETY: plain data of 48 bytes.
        let to = unsafe { std::slice::from_raw_parts_mut(now.as_mut_ptr().cast::<u8>(), 48) };
        let i = if !crate::host::read_title(at as *const u8, to) {
            T_UNREADABLE
        } else if now != bytes {
            static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
            if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
                tracing::warn!(
                    at = format_args!("{at:#x}"),
                    "host ray tracing: a geometry transform changed in title memory between the title's build call and \
                     the submission of its list, the build used the bytes at the call (the first 8 are said)"
                );
            }
            T_CHANGED
        } else {
            T_SAME
        };
        TRANSFORM_CHECK[i].fetch_add(1, Ordering::Relaxed);
    }
}

/// The transforms' check since the last report: the same at the submission, changed, not
/// readable.
#[cfg(feature = "diagnostics")]
pub(super) static TRANSFORM_CHECK: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
#[cfg(feature = "diagnostics")]
pub(super) const T_SAME: usize = 0;
#[cfg(feature = "diagnostics")]
pub(super) const T_CHANGED: usize = 1;
#[cfg(feature = "diagnostics")]
pub(super) const T_UNREADABLE: usize = 2;
