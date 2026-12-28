//! Host ray-tracing structures, the only ones the title's structures are made as.
//!
//! The title builds its structures through `XboxBvhBuilder.dll` ([`crate::bvh`] hooks the
//! calls). The DLL's prebuild, build, rehydrate and copy are not called: the prebuild is
//! answered with the host device's, and each other call is recorded on the host list of the
//! title's list as host D3D12 work in its place:
//!
//! - **prebuild** ([`prebuild`]): the host's sizes of the same inputs, translated as the build
//!   translates them ([`header`], [`describe`]: levels, counts, formats, flags, which buffers
//!   are present; no buffer is read, as D3D12's prebuild reads none). Every size the title has
//!   for a structure and its scratch comes from this call, so its arena, budget and caps count
//!   the host's bytes. Inputs the layer does not build by their description (procedural, a
//!   format or layout it does not take) are answered 0, the title's own word for no
//!   structure: it allocates and builds nothing for them;
//! - **build**: a bottom level from the call's geometry descriptions (vertex and index
//!   buffers from their host copies, each geometry's 3x4 transform as the title's bytes at the
//!   call ([`Job::transforms`]); the console's packed index format 53, as 16-bit indices, and
//!   its quantised vertex format 16 decoded by passes of ours first), a top level from its
//!   instance descriptions with every prebuilt bottom level's title address replaced by its
//!   host structure's (a pass of ours; an instance naming no host structure gets mask 0 and no
//!   structure, and is counted). An update needs the structure it updates; without one it is
//!   a full build, counted. Its scratch is the range of the title's scratch buffer the call
//!   names ([`title_scratch`]);
//! - **rehydrate**: a full build from the call's geometry descriptions (the build does not
//!   read the dehydrated bytes; diagnostics builds count their leaves' opaque bits), with
//!   scratch of the layer's own (the title gives a rehydrate none);
//! - **copy**: a clone of the source's host structure, or a compaction of it (below).
//!
//! **The title's structure memory is the layer's buffers.** Every block of it the title asks
//! for (`xmem_alloc_wc_256_or_break`: its arena's block, each top level's, the cube's and the
//! quad's) is a host buffer in the structures' state (reserved, below), and the title is
//! given its card address ([`block`]); the title's own allocator hands out ranges of the
//! arena's block as offsets from that address. So a structure the title allocates is named
//! by its card address: a build's or a copy's destination is used as it is, inside the block
//! it lies in, and an update is in place. A build or copy is refused, and counted, when the host's size is
//! larger than the range the title gave it (the arena's size entry for a range it handed out,
//! the block's size for a block) or when the address is in no such range ([`range_at`]). The
//! title's free (`xmem_free_bvh`, [`freed`]) of an arena range ends the layer's record of the
//! structure there and lets the arena have it back; of a block, releases the buffer once the
//! submissions in flight have run, and every record in it ends. The title's order (the fills
//! it waits before a free, its barriers) keeps a range from being written while a list that
//! reads what was there may run, as on the console.
//!
//! **Prebuilt structures** (a rehydrate's: the console builder's output inside a drawable's
//! streamed resource) are the one kind named by a title address, an address of streamed
//! memory. Each lies in a range on 256 bytes of a buffer of the layer's that several share
//! ([`Slab`], [`Lease`]); a rehydrate at a mapped address builds into the same range when it
//! is large enough, else into a new one. One ends when the streamed memory its address lies
//! in is taken back ([`released`]), as on the console, where it is bytes of that memory; its
//! range is free again once no top level built while it was alive can name it ([`Lease`]).
//! No buffer of the layer's that holds structures has a card range that meets streamed
//! memory's address range ([`structure_buffer`]), so a name is one kind or the other.
//!
//! The layer's record of a structure ([`Structure`], [`MAP`], by its name) says what it built
//! there: its level and flags (an update and a compaction need them), where the card writes
//! its compacted size, its copy of positions, and the buffer it lies in (held by the lists that
//! use it). Lifetime: a buffer is released only when the title frees it (a block) or its last
//! range goes (a slab), and no top level built from it and no list that used it (until that
//! list is reset) holds it. A top level holds the buffers its bottom levels lie in ([`Holds`]):
//! the arena's block and the slabs.
//!
//! Translated programs that query a structure view (`larp_shader::emit::sites`) are bound
//! the host top level of the view's address ([`structure`]), or an empty top level of ours
//! when none was built there.
//!
//! The title's compacted-size asks are answered from the host structure's own post-build
//! information (emitted into a layer buffer at the build, copied into the title's destination
//! on the same list, which the layer puts back into title memory after the submission), and a
//! compaction copy compacts the host structure to the size in that layer buffer. Without host
//! ray tracing ([`ready`]: no hooks, or a device below tier 1.1) the calls make nothing, the
//! prebuild is the console library's own and the title's memory functions run as they were
//! ([`crate::bvh`]).
//!
//! Each host bottom level also has a copy of its triangles' positions in one pool buffer
//! ([`Range`]), written by a pass of ours ([`TRIANGLES`]) from the inputs its build reads, and
//! each host top level an array of one dword an instance: the pool offset of the copy of the
//! bottom level the instance names, or [`NONE`]. A replacement shader that declares them
//! (`shader_replace`, `positions` in its `.views`) reads both through root UAVs
//! ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
//!
//! **Memory where it is used.** The blocks of the title's structure memory and the positions'
//! pool are named by addresses that must not change, and are used in a small part of their
//! size: each is a reserved buffer whose memory is mapped chunk by chunk where it is used
//! (`crate::sparse`), made whole where that cannot be. What names bytes of one holds the span
//! of those bytes for as long as it does, so a chunk is not unmapped under it: a structure's
//! record ([`Structure`]), the top levels built over it ([`Holds`]), every list that builds into
//! it, copies from or into it, or binds a top level (the list's holds, until its reset), and a
//! view-heap slot that shows a top level ([`Shown`]); a range of the pool, which its holders
//! hold ([`Range`]). A list recorded before a fill's builds and run behind them traces
//! structures it holds no span of ([`structure`] binds the record of the build before): such a
//! list is of the frame of that fill, and the title gives a structure's memory back two fills
//! after its last request at the earliest,
//! so by then it has been submitted, and an unmapping goes behind everything
//! submitted. A chunk mapped again holds anything: every taker writes its bytes before anything
//! reads them (a build, a structure copy, the passes that write a copy of positions or an
//! instance array).

use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::{Interface, PCSTR, s};

use crate::askwhy::{Ask, Who};
use crate::host::{HostList, host, transition};
use crate::sparse::{Class, Span, Sparse};
use crate::vendor;

mod positions;
mod transient;
mod versions;
mod live_tables;
mod instances;
mod slabs;
mod slots;
mod jobs;
mod compaction;
mod inputs;
mod record;
mod copies;
mod check;
mod refit;

pub(crate) use positions::*;
use transient::*;
pub(crate) use versions::*;
pub(crate) use live_tables::*;
pub(crate) use instances::*;
pub(crate) use slabs::*;
pub(crate) use slots::*;
pub(crate) use jobs::*;
pub(crate) use compaction::*;
pub(crate) use inputs::*;
use record::*;
pub(crate) use copies::*;
pub(crate) use check::*;
pub(crate) use refit::*;

/// The pool's size, `LARP_RT_POSITIONS_MB` (MiB, 1 to 4095: a pool offset is a dword),
/// default [`POOL_MB`]. The triangles alive are not known before a run counts them; the report
/// says the pool's most used.
fn pool_bytes() -> u64 {
    if off() {
        return 1 << 20;
    }
    let mb = std::env::var("LARP_RT_POSITIONS_MB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|&mb| (1..4096).contains(&mb))
        .unwrap_or(POOL_MB);
    mb << 20
}

/// The same counts (the first three) for each program outside the table whose structure
/// views its replacement declares (`shader_replace`, `<hash>.<stage>.views`), by hash, since
/// the last report.
#[cfg(feature = "diagnostics")]
static DECLARED: Mutex<Vec<(String, [u64; 3])>> = Mutex::new(Vec::new());

/// Counts `what` for the program with this hash (as logs name it): in [`P`] if it is in the
/// table, else (diagnostics builds) in [`DECLARED`]: a structure slot outside the table is
/// one a replacement declares.
fn count(hash: &str, what: usize) {
    if let Some(k) = u64::from_str_radix(hash, 16).ok().and_then(larp_shader::emit::sites::program) {
        P[k][what].fetch_add(1, Ordering::Relaxed);
        return;
    }
    #[cfg(feature = "diagnostics")]
    if what < 3 {
        let mut d = DECLARED.lock().unwrap_or_else(|e| e.into_inner());
        match d.iter_mut().find(|e| e.0 == hash) {
            Some(e) => e.1[what] += 1,
            None => {
                let mut n = [0; 3];
                n[what] = 1;
                d.push((hash.to_owned(), n));
            }
        }
    }
}
/// Most private scratch bytes used in one call, including full TLAS builds.
static SCRATCH_MOST: AtomicU64 = AtomicU64::new(0);
static REDIRECTED_BUILDS: AtomicU64 = AtomicU64::new(0);
static PAIRED_COPIES: AtomicU64 = AtomicU64::new(0);

pub(crate) fn build_activity() -> (u64, u64) {
    (REDIRECTED_BUILDS.load(Ordering::Relaxed), PAIRED_COPIES.load(Ordering::Relaxed))
}

/// For `crate::cutlog`: bottom levels built whole and updated, since the
/// log's last line of them.
pub(crate) fn cut_counts() -> [u64; 2] {
    [C_BUILDS, C_UPDATES].map(|c| C[c].load(Ordering::Relaxed))
}

/// `LARP_RT_BATCH_OPT` (default on; `=0` disables): the host device's prebuild sizes are
/// kept by the exact inputs D3D12 lets a driver look at ([`prebuild_key`]), so the title's
/// prebuild of a structure ([`prebuild`]) and the build of it ([`size_job`]), and every
/// rebuild of the same shape after, ask the driver once. The answer is the driver's own for
/// those inputs: no size, flag or geometry changes.
fn batch_opt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::optimization("LARP_RT_BATCH_OPT"))
}

mod instance_index;
mod opt;
mod scratch;
mod prebuild;
use prebuild::prebuild_info;
#[cfg(feature = "diagnostics")]
use prebuild::prebuild_counts;

/// Why a structure gets no host structure. Those [`header`] and [`describe`] find (a format, a
/// stride, procedural, the layout, a description that cannot be read) are of the description
/// alone, and the prebuild answers 0 for them; the others only a build's buffers show.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Refusal {
    VertexFormat,
    IndexFormat,
    /// A stride that is not a multiple of the vertex format's component (the description), or
    /// a buffer's host address that is not on its element's size (the build).
    Alignment,
    /// A vertex, index or instance buffer with no host copy.
    NoCopy,
    Procedural,
    /// Descriptions through an array of pointers.
    Layout,
    /// A description that cannot be read.
    Unreadable,
    /// Vertex format 16 whose header (the 32 bytes before the vertex buffer) is not readable
    /// title memory.
    Header,
}

impl Refusal {
    const ALL: [Refusal; 8] = [
        Refusal::VertexFormat,
        Refusal::IndexFormat,
        Refusal::Alignment,
        Refusal::NoCopy,
        Refusal::Procedural,
        Refusal::Layout,
        Refusal::Unreadable,
        Refusal::Header,
    ];

    fn name(self) -> &'static str {
        match self {
            Refusal::VertexFormat => "vertex format",
            Refusal::IndexFormat => "index format",
            Refusal::Alignment => "alignment",
            Refusal::NoCopy => "no host copy",
            Refusal::Procedural => "procedural",
            Refusal::Layout => "array of pointers",
            Refusal::Unreadable => "unreadable",
            Refusal::Header => "format 16 header",
        }
    }

    fn index(self) -> usize {
        Refusal::ALL.iter().position(|r| *r == self).unwrap_or(0)
    }

    /// A build refused.
    fn count(self) {
        C[C_REFUSED + self.index()].fetch_add(1, Ordering::Relaxed);
    }

    /// A prebuild answered 0.
    fn zero(self) {
        C[C_PREBUILD_ZERO + self.index()].fetch_add(1, Ordering::Relaxed);
    }
}

// ---- the map ----

/// The layer's record of a host structure, by its name in [`MAP`].
struct Structure {
    /// The buffer it lies in: the [`Block`] of the title's structure memory its name lies in, or
    /// its [`Slab`]'s ([`lease`](Structure::lease)).
    resource: ID3D12Resource,
    /// Its card address: its name for one the title allocates, its range's for a prebuilt one.
    gpu: u64,
    /// The host's size of it.
    size: u64,
    /// Its range of a [`Slab`] for a rehydrate or an oversized bottom level.
    lease: Option<Arc<Lease>>,
    /// One the title allocates in a reserved [`Block`]: the span of its bytes ([`placed`]), held
    /// by the record, the top levels built over it ([`Holds`]) and every list and heap slot that
    /// names it. `None` in a slab or a block made whole.
    span: Option<Arc<Span>>,
    top: bool,
    /// Built with `ALLOW_UPDATE`.
    updatable: bool,
    /// Host build flags (without `PERFORM_UPDATE`) used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE` (larp #5464).
    build_flags: u32,
    /// Stable signature of the geometry/instance layout used when this structure was built,
    /// checked before permitting an in-place `PERFORM_UPDATE` (larp #5464).
    geom_sig: u64,
    /// A top level: the bottom levels alive when it was built (what its instances may name).
    holds: Option<Arc<Holds>>,
    /// A bottom level's copy of its positions, a top level's instance
    /// array (none for a bottom level whose copy was refused, or with no triangles).
    range: Option<Arc<Range>>,
    /// A top level: the copies of the bottom levels alive when it was built.
    ranges: Option<Arc<Vec<Arc<Range>>>>,
    /// Built with `ALLOW_COMPACTION` (a clone keeps the flag; a compacted structure is not
    /// compacted again).
    compactable: bool,
    /// Where the compacted size of the full build is written (a [`PostBuild`]
    /// and its qword). Retained for the title's readback and comparison with
    /// later updates. Only a non-refitted structure can compact from this size.
    compacted: Option<(Arc<PostBuild>, u32)>,
    /// An update without a fresh query (including the NVIDIA workaround)
    /// cannot use the full build's size. Clones inherit this distinction.
    refitted: bool,
    /// An updated structure: where its newest update's compacted size is written.
    updated: Option<(Arc<PostBuild>, u32)>,
}

impl Structure {
    /// Whether `next`, built in the memory this structure lies in, is the same kind of
    /// structure (the title's refit of it, or its full build again): of the same size, flags
    /// and geometry layout, with the same copy of positions. A copy sized and described from
    /// either fits what the other leaves. Never a top level: its holds are its own.
    fn alike(&self, next: &Self) -> bool {
        // (a refit can lose ALLOW_COMPACTION, [`resolved_build_flags`])
        let key = |s: &Self| {
            (s.size, s.updatable, s.build_flags & !ALLOW_COMPACTION, s.geom_sig, s.range.as_ref().map(Arc::as_ptr))
        };
        !self.top && !next.top && key(self) == key(next)
    }

    /// Why a title COMPACT of this structure became a clone (a counter of
    /// [`C`]): it was never flagged, or its size was unread.
    fn clone_reason(&self) -> usize {
        if self.compactable { C_COMPACT_UNREAD } else { C_COMPACT_UNFLAGGED }
    }

    /// #3295: a title COMPACT whose size was unread (a producer still pending or replayable,
    /// or a stable producer with a missing or invalid result) spills to a full-size clone. An immutable bottom-level
    /// clone then gets a private compacted-size query of its own (one qword, `allocate`), so
    /// the prebuilt compaction ([`compact_prebuilt`]) can shrink it later instead of keeping
    /// the spill's whole size. Only where prebuilt copies are on and the clone has a lease.
    /// Adapted from VODKA v0.8.0, GPL-3.0-or-later.
    fn spill_query(
        &self, reason: Option<usize>, enabled: bool,
        allocate: impl FnOnce(u64) -> Option<Arc<PostBuild>>,
    ) -> Option<Arc<PostBuild>> {
        if enabled && reason == Some(C_COMPACT_UNREAD) && !self.top && !self.updatable {
            allocate(1)
        } else {
            None
        }
    }

    fn update_source(&self) -> (bool, bool, u32, u64) {
        (self.top, self.updatable, self.build_flags, self.geom_sig)
    }

    /// The size in `slot`, zero until the GPU or the recording CPU writes it.
    fn qword(slot: &(Arc<PostBuild>, u32)) -> u64 {
        // SAFETY: the mapping of a buffer of at least `slot + 1` qwords, alive while `post` is;
        // the GPU writes it whole or the CPU fills it before publishing the structure.
        unsafe { std::ptr::read_volatile(slot.0.data.cast::<u64>().add(slot.1 as usize)) }
    }

    /// Never fall back to an older, possibly smaller result while the latest
    /// update is pending. Without its own query the safe fallback is a clone.
    fn compacted_size(&self) -> Option<u64> {
        checked_compacted_size(self.size, self.refitted, self.compacted.as_ref(), self.updated.as_ref(), Self::qword)
    }

    /// Its newest update's compacted size, written, is not its full build's.
    #[cfg(feature = "diagnostics")]
    fn resized(&self) -> bool {
        let written = |slot: &Option<(Arc<PostBuild>, u32)>| slot.as_ref().map(Self::qword).filter(|&n| n != 0);
        matches!((written(&self.updated), written(&self.compacted)), (Some(update), Some(build)) if update != build)
    }
}

#[cfg(test)]
mod generation_tests;

#[cfg(test)]
mod build_batch_tests;

#[cfg(test)]
mod meshlet_bounds_tests;
#[cfg(test)]
mod triangles_shader_tests {
    use super::*;

    #[test]
    fn paired_indices_requires_shared_vertices_and_at_most_one_idle_group() {
        let t = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
            VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE { StartAddress: 0x1000, StrideInBytes: 12 },
            VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
            VertexCount: 6,
            IndexFormat: DXGI_FORMAT_R16_UINT,
            IndexBuffer: 0x2000,
            IndexCount: 3,
            ..Default::default()
        };
        let next = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { IndexBuffer: 0x3002, IndexCount: 192, ..t };
        let pair = |count, other| {
            let d = D3D12_RAYTRACING_GEOMETRY_DESC {
                Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
                Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: other },
                ..Default::default()
            };
            paired_indices(&t, count, Some(&d))
        };
        assert_eq!(pair(1, next), Some((64, 0x3002)));
        assert_eq!(paired_indices(&t, 1, None), None);
        assert_eq!(pair(0, next), None);
        assert_eq!(pair(65, next), Some((64, 0x3002)));
        assert_eq!(pair(129, next), None);
        let two_groups = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { IndexCount: 384, ..next };
        assert_eq!(pair(65, two_groups), Some((128, 0x3002)));
        assert_eq!(pair(129, two_groups), Some((128, 0x3002)));
        let larger_second = pair(1, two_groups);
        assert_eq!(larger_second, Some((128, 0x3002)));
        let dispatch = triangle_dispatch(&t, 0, 0, 2, 0, 1, larger_second);
        assert_eq!((dispatch.groups, dispatch.rows, dispatch.written), (2, 2, 129));
        assert_eq!(&dispatch.constants[12..14], &[128, 128]);
        for change in [
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { IndexCount: 0, ..next },
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { IndexCount: 387, ..next },
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { Transform3x4: 0x4000, ..next },
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { VertexCount: 3, ..next },
            D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC { IndexFormat: DXGI_FORMAT_R32_UINT, ..next },
        ] {
            assert_eq!(pair(1, change), None);
        }
    }

    #[test]
    fn every_pass_is_compiled_once_whoever_asks_first() {
        let asked: Vec<_> = std::thread::scope(|scope| {
            let ask = || super::sources().map(|(what, source)| super::bytecode(what, &source).expect(what));
            let other = scope.spawn(ask);
            vec![ask(), other.join().unwrap()]
        });
        for (first, second) in asked[0].iter().zip(&asked[1]) {
            assert!(first.starts_with(b"DXBC"));
            assert!(std::sync::Arc::ptr_eq(first, second));
        }
        assert_eq!(super::bytecode("not a program", "void main("), None);
    }

    #[test]
    fn triangles_shader_hoists_transform_loads_and_compiles() {
        let loop_pos = TRIANGLES.find("for (uint t = id.x;").expect("triangle loop present");
        let (before_loop, in_loop) = TRIANGLES.split_at(loop_pos);
        assert!(before_loop.contains("if (transform != 0u && id.x < triangles)"));
        assert_eq!(before_loop.matches("tf.Load4(").count(), 3);
        assert_eq!(in_loop.matches("tf.Load4(").count(), 0);

        for shader in [TRIANGLES, &paired_triangles()] {
            let mut code: Option<ID3DBlob> = None;
            let mut errors: Option<ID3DBlob> = None;
            // SAFETY: shader source and entry/target literals live for the call.
            let res = unsafe {
                D3DCompile(
                    shader.as_ptr().cast(),
                    shader.len(),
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
            assert!(res.is_ok(), "TRIANGLES shader failed to compile: {res:?}");
            let blob = code.expect("compiled DXBC blob");
            // SAFETY: valid COM blob returned by D3DCompile.
            assert!(unsafe { blob.GetBufferSize() } > 0);
        }
    }

    #[test]
    fn update_compatible_rejects_flag_and_geometry_mismatches() {
        let make_tri = |vcount, icount, ifmt, transform, flags| D3D12_RAYTRACING_GEOMETRY_DESC {
            Type: D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES,
            Flags: flags,
            Anonymous: D3D12_RAYTRACING_GEOMETRY_DESC_0 {
                Triangles: D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                    Transform3x4: transform,
                    IndexFormat: ifmt,
                    VertexFormat: DXGI_FORMAT_R32G32B32_FLOAT,
                    IndexCount: icount,
                    VertexCount: vcount,
                    IndexBuffer: 0,
                    VertexBuffer: Default::default(),
                },
            },
        };

        let base_geom = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let sig_base = geom_signature(false, 1, &base_geom);
        let existing = (false, true, 0x05, sig_base);

        assert!(update_compatible(existing, false, 0x25, sig_base));
        assert!(update_compatible((false, true, 0x07, sig_base), false, 0x25, sig_base));
        assert!(!update_compatible(existing, false, 0x29, sig_base));
        assert!(!update_compatible(existing, true, 0x25, sig_base));
        assert!(!update_compatible((false, false, 0x05, sig_base), false, 0x25, sig_base));

        let diff_vcount = [make_tri(101, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_icount = [make_tri(100, 303, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_ifmt = [make_tri(100, 300, DXGI_FORMAT_R32_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let diff_xform = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0x1000, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        let uploaded = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0x8000, D3D12_RAYTRACING_GEOMETRY_FLAG_OPAQUE)];
        assert_eq!(geom_signature(false, 1, &diff_xform), geom_signature(false, 1, &uploaded));
        let diff_gflag = [make_tri(100, 300, DXGI_FORMAT_R16_UINT, 0, D3D12_RAYTRACING_GEOMETRY_FLAG_NONE)];
        for alt in [&diff_vcount, &diff_icount, &diff_ifmt, &diff_xform, &diff_gflag] {
            assert!(!update_compatible(existing, false, 0x25, geom_signature(false, 1, alt)));
        }

        let tlas_sig_10 = geom_signature(true, 10, &[]);
        let tlas_sig_11 = geom_signature(true, 11, &[]);
        assert!(update_compatible((true, true, 0x01, tlas_sig_10), true, 0x21, tlas_sig_10));
        assert!(!update_compatible((true, true, 0x01, tlas_sig_10), true, 0x21, tlas_sig_11));
    }
}

#[cfg(test)]
mod prebuilt_tests;

#[cfg(test)]
mod cpu_overhaul_tests;

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
#[cfg(test)]
mod rt_allocator_tests {
    use super::*;

    #[test]
    fn runs_matches_linear_first_fit_for_one_million_operations() {
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let capacity = 32_768;
        let mut fast = Runs::new(capacity);
        let mut slow = BTreeMap::from([(0, capacity)]);
        let mut live = Vec::new();
        let mut peak_gaps = 0;
        let mut refused = 0;
        for operation in 0..1_000_000 {
            if !live.is_empty() && random() % 100 < 48 {
                let index = random() as usize % live.len();
                let (at, len) = live.swap_remove(index);
                fast.give(at, len);
                // Independent reference coalesces by walking neighboring
                // entries of the map after inserting the returned allocation.
                assert_eq!(slow.insert(at, len), None);
                let mut from = at;
                if let Some((&left, &size)) = slow.range(..at).next_back()
                    && left + size == at
                {
                    slow.remove(&at);
                    slow.insert(left, size + len);
                    from = left;
                }
                if let Some(right) = slow.remove(&(at + len)) {
                    *slow.get_mut(&from).unwrap() += right;
                }
            } else {
                let len = 1 + random() % if operation % 11 == 0 { 2048 } else { 128 };
                let first = slow.iter().find(|&(_, &available)| available >= len).map(|(&at, &available)| (at, available));
                let expected = first.map(|(at, available)| {
                    slow.remove(&at);
                    if available > len {
                        slow.insert(at + len, available - len);
                    }
                    at
                });
                assert_eq!(fast.take(len), expected, "allocation at operation {operation} for {len} bytes");
                if let Some(at) = expected {
                    live.push((at, len));
                } else {
                    refused += 1;
                }
            }
            peak_gaps = peak_gaps.max(slow.len());
            if operation % 257 == 0 {
                assert_eq!(fast.free, slow, "free runs at operation {operation}");
            }
        }
        assert_eq!(fast.free, slow);
        assert!(peak_gaps > 100 && refused > 1000);
    }

    #[test]
    fn runs_skip_a_failed_search_until_the_prefix_can_fit() {
        let mut runs = Runs::new(64);
        assert_eq!(runs.take(64), Some(0));
        runs.give(0, 8);
        runs.give(32, 16);
        assert_eq!(runs.take(17), None);
        let cursor = (runs.resume, runs.prefix_max);
        assert_eq!(cursor, (33, 16));
        assert_eq!(runs.take(18), None);
        assert_eq!((runs.resume, runs.prefix_max), cursor);
        assert_eq!(runs.take(16), Some(32));
        assert_eq!(runs.take(8), Some(0));
        assert_eq!(runs.take(1), None);
    }

    #[test]
    fn runs_zero_length_preserves_the_first_nonempty_run() {
        let mut runs = Runs::new(64);
        assert_eq!(runs.take(0), Some(0));
        assert_eq!(runs.take(64), Some(0));
        runs.give(8, 8);
        runs.give(32, 16);
        assert_eq!(runs.take(12), Some(32));
        assert_eq!(runs.take(0), Some(8));
        assert_eq!(runs.take(8), Some(8));
        assert_eq!(runs.take(4), Some(44));
    }

    #[test]
    fn runs_rewinds_to_start_of_coalesced_gap() {
        let mut runs = Runs::new(1000);
        for (at, size) in [(0, 8), (8, 16), (24, 12), (36, 16)] {
            assert_eq!(runs.take(size), Some(at));
        }
        runs.give(0, 8);
        runs.give(24, 12);
        assert_eq!(runs.take(32), Some(52));
        assert_eq!((runs.resume, runs.prefix_max), (52, 12));
        runs.give(8, 16);
        assert_eq!(runs.resume, 0);
        assert_eq!(runs.take(32), Some(0));
    }

    #[test]
    fn oversized_spares_use_the_smallest_fit_within_twice_the_request() {
        let pick = |len| pick_oversized_spare(&[16, 12, 10], len, |&size| size);
        assert_eq!(pick(4), None);
        assert_eq!(pick(5), Some(2));
        assert_eq!(pick(11), Some(1));
        assert_eq!(pick(16), Some(0));
        assert_eq!(pick(17), None);
        assert_eq!(oversized_spare_cap_for(8 << 30), 0);
        assert_eq!(oversized_spare_cap_for(10 << 30), 4);
        assert_eq!(oversized_spare_cap_for(16 << 30), 4);
    }

    #[test]
    fn oversized_spares_enforce_both_bytes_and_count() {
        let mib = 1 << 20;
        let mut kept = Vec::new();
        for len in [20 * mib, 10 * mib, 3 * mib, 2 * mib, mib, 33 * mib] {
            if oversized_spare_fits(kept.iter().copied(), 4, len) {
                kept.push(len);
            }
        }
        assert_eq!(kept, [20 * mib, 10 * mib, 2 * mib]);
        assert_eq!(kept.iter().sum::<u64>(), OVERSIZED_SPARE_BYTES);
        assert!(!oversized_spare_fits([mib; 4].into_iter(), 4, mib));
        assert!(!oversized_spare_fits([].into_iter(), 4, OVERSIZED_SPARE_BYTES + 1));
        assert!(!oversized_spare_fits([].into_iter(), 0, mib));
    }
}

/// Ports from larp-more-better v0.6.3 (GPL-3.0-or-later): pooled
/// transient buffers, chunked live tables, traversal flags, lean barriers and
/// spare slabs.
#[cfg(test)]
mod transient_tests;

/// `LARP_RT_TL_REFIT` (adapted from larp-more-better v0.6.3's
/// `tl_refit_plan_and_defaults_behave_conservatively`, GPL-3.0-or-later).
#[cfg(test)]
mod tl_refit_tests;

/// Whether host ray tracing compacts its own copies of the title's structures
/// (asked by the raw reflection path, `crate::rrraw`, which needs compacted
/// static levels). Tequila's host structures always go through the
/// compaction modes above, so this is always on.
pub(crate) fn own_compaction() -> bool {
    true
}
