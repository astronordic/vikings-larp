//! Draws on the host GPU (decision 0007, step 3). A list keeps the state
//! the title sets for its draws (pipeline, descriptor heaps, root
//! arguments, vertex and index buffers, targets); each draw then brings the
//! host list up to date: the host pipeline and our root signature, the
//! user data the translated shaders read, the host copies of the buffers
//! and descriptors they read, and the states of the textures involved.
//! State the host keeps across draws (viewports, scissors, blend factor,
//! stencil reference, topology, targets) is set on the host list as the
//! title sets it.

use std::collections::hash_map::Entry as HashEntry;
use std::sync::atomic::{AtomicU64, Ordering};

use larp_shader::{ResourceType, RootType, UsedResource};

use crate::askwhy::{Ask, Who};
use crate::descriptor::host::{HeldView, HeldViewKind};
use crate::descriptor::{DecodedRecord, View};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

use crate::host::{HostList, TwinReach};
use crate::list::v2_bind;
use crate::object::This;
use crate::pipeline::host::{HostPipeline, RectMode};
use crate::pipeline::known::Is;
use crate::shadow::{Shadow, UploadUnavailable};
use std::sync::Arc;
use crate::tablefill::Described;
use picks::{Picked, Picks};

mod picks;
mod water;

/// A missing copy may have a defined fallback. A refused upload must
/// instead drop the bind so the next draw can retry it.
type Lookup<T> = Result<Option<T>, UploadUnavailable>;

/// A root argument as the title set it.
#[derive(Debug, Clone, Default)]
enum Root {
    #[default]
    None,
    /// A descriptor table's first descriptor (an address in a heap).
    Table(u64),
    // Keep small updates inline across slot changes and list resets.
    Constants(smallvec::SmallVec<[u32; 4]>),
    /// A root view's GPU address, and the size the engine's setter stored
    /// for it right before the bind (`crate::rootsize`; 0: none).
    View(u64, u64),
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct VertexView {
    address: u64,
    size: u32,
    stride: u32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct IndexView {
    address: u64,
    size: u32,
    format: u32,
}

/// What a depth view does with its texture ([`depth_state`]): writes it
/// or only tests it, as the legacy state of each
/// (`crate::host::HostList::uses`).
const DEPTH_WRITE: u32 = 0x10;
const DEPTH_READ: u32 = 0x20;

thread_local! {
    /// While a stage's tables are walked (`State::bind`): whether that
    /// stage's shader can store to buffers (`Translated::stores`).
    static STORES: std::cell::Cell<bool> = const { std::cell::Cell::new(true) };
    /// The grid of pixels last read after a draw on this thread
    /// (`State::cells_after`): the host list, the target and the grid's
    /// first slot. The next draw there takes it as its "before".
    #[cfg(feature = "diagnostics")]
    static CELLS_READ: std::cell::Cell<(usize, usize, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
    /// While a draw or dispatch is prepared (`State::bind`): the title
    /// textures its views move to unordered access, and those it reads
    /// through a view in another format that is a view of the texture
    /// itself (`crate::formatviews`).
    static CAST_USE_DIRTY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    static CAST_USE: std::cell::RefCell<CastUse> = const {
        std::cell::RefCell::new(CastUse {
            written: Vec::new(),
            #[cfg(feature = "diagnostics")]
            read: Vec::new(),
            #[cfg(feature = "diagnostics")]
            both: false,
        })
    };
}

/// The pixel shaders of the title's decoration bake (the title:
/// `PS_BakeDecorations_*`), by the first 16 hex digits of their hash as the
/// frame listings print it. They draw into a 256x256 corner of 2048x2048
/// targets and name no texture in a table.
pub(crate) const BAKE_PIXEL_SHADERS: [&str; 4] =
    ["c0a7fe77b1862e10", "0d1575a396dfe513", "b7cfd8dda91ebb6b", "280967ad158cee0b"];

// A buffer range a shader names through an unordered access view is given
// to shaders as written (snapshot before the submission, compare and write
// back after) only if that shader's code can store to buffers. The title
// binds buffers its shaders only read through such views, and every range
// declared costs a snapshot and a compare of its bytes: 3.97 GB a frame in
// 31 submissions, 0.49 s of snapshots and 0.28 s of comparing.

/// What the quad sample mask does to a draw ([`State::quad_class`]).
#[derive(Clone, Copy)]
enum Quad {
    /// Every pixel of the quad as the pipeline's own sample mask has it: drawn
    /// with the pipeline.
    Whole,
    /// Bit `(x & 1) | (y & 1) << 1` set: the pixel at window position (x, y)
    /// has a sample enabled; and whether a pixel has some of its samples but
    /// not all (drawn as if all were: the variant kills whole pixels).
    Pixels(u32, bool),
}

/// Diagnostics: the quad sample mask's counts ([`quad_report`]).
#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy)]
enum QuadN {
    /// Per frame: masks set, of them not all enabled, of those put back by a
    /// pipeline set before a draw used them, and of those a draw used (of
    /// several set before one draw, the last).
    Set,
    SetOther,
    ResetUnused,
    UsedSets,
    /// Per frame: draws with a mask other than their pipeline's, by the
    /// pixels of the quad it enables (none: drawn for what their first stage
    /// stores), then 1 to 4.
    Pixels0,
    Pixels1,
    Pixels2,
    Pixels3,
    Pixels4,
    /// Per frame: of those, drawn with the variant, drawn whole, and with a
    /// pixel of only some of its samples; draws not recorded (no pixel).
    Variant,
    Whole,
    Partial,
    Skipped,
    /// Since the start: pixel programs' variants translated, of programs the
    /// console depth-tests before they run, of those storing through views;
    /// variant pipelines made, of them given a pixel stage.
    Translated,
    TranslatedFirst,
    TranslatedFirstStores,
    Made,
    MadeStage,
}

#[cfg(feature = "diagnostics")]
static QUAD: [AtomicU64; 18] = [const { AtomicU64::new(0) }; 18];

#[cfg(feature = "diagnostics")]
fn quad_count(n: impl Into<usize>, by: u64) {
    QUAD[n.into()].fetch_add(by, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
impl From<QuadN> for usize {
    fn from(n: QuadN) -> usize {
        n as usize
    }
}

/// Diagnostics: a pixel program's quad mask variant was translated; whether the
/// console depth-tests the program before it runs, and whether it stores.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_translated(first: bool, stores: bool) {
    quad_count(QuadN::Translated, 1);
    if first {
        quad_count(QuadN::TranslatedFirst, 1);
        if stores {
            quad_count(QuadN::TranslatedFirstStores, 1);
        }
    }
}

/// Diagnostics: a quad mask variant pipeline was made; whether it was given a
/// pixel stage.
#[cfg(feature = "diagnostics")]
pub(crate) fn quad_variant_made(stage: bool) {
    quad_count(QuadN::Made, 1);
    if stage {
        quad_count(QuadN::MadeStage, 1);
    }
}

/// Diagnostics: each distinct quad sample mask value, the first time it is set
/// (at most 1,024 of them).
#[cfg(feature = "diagnostics")]
fn quad_value_seen(mask: u64) {
    use std::sync::atomic::AtomicBool;
    thread_local! {
        static RECENT: [std::cell::Cell<Option<u64>>; 16] = const { [const { std::cell::Cell::new(None) }; 16] };
    }
    static FULL: AtomicBool = AtomicBool::new(false);
    static SEEN: std::sync::Mutex<Option<crate::host::FastSet<u64>>> = std::sync::Mutex::new(None);
    if FULL.load(Ordering::Relaxed) {
        return;
    }
    let slot = (mask.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 60) as usize;
    if RECENT.with(|recent| recent[slot].replace(Some(mask))) == Some(mask) {
        return;
    }
    let first = {
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(Default::default);
        let first = seen.len() < 1024 && seen.insert(mask);
        if seen.len() == 1024 {
            FULL.store(true, Ordering::Relaxed);
        }
        first
    };
    if first {
        let fields = [0, 1, 2, 3].map(|i| format!("{:#06x}", (mask >> (16 * i)) & 0xffff));
        tracing::debug!(
            frame = crate::frame::current(),
            "quad sample mask: first set: {mask:#018x} (by pixel of the quad, x even y even, x odd y even, x even y \
             odd, x odd y odd: {})",
            fields.join(" ")
        );
    }
}

/// The quad sample mask lines (diagnostics), per frame and since the start.
#[cfg(feature = "diagnostics")]
fn quad_report(frames: f64) {
    use QuadN::*;
    let take = |n: QuadN| QUAD[n as usize].swap(0, Ordering::Relaxed) as f64 / frames;
    let [set, other, reset, used] = [Set, SetOther, ResetUnused, UsedSets].map(take);
    let [p0, p1, p2, p3, p4] = [Pixels0, Pixels1, Pixels2, Pixels3, Pixels4].map(take);
    let [variant, whole, partial, skipped] = [Variant, Whole, Partial, Skipped].map(take);
    let total = |n: QuadN| QUAD[n as usize].load(Ordering::Relaxed);
    tracing::debug!(
        "  quad sample mask, per frame: {set:.1} set ({other:.1} not all enabled, {used:.1} of those used by a draw, \
         {reset:.1} put back by a pipeline set before any draw used them); draws with a mask other than their \
         pipeline's: {:.1} by the pixels of the quad enabled: 1 {p1:.1}, 2 {p2:.1}, 3 {p3:.1}, 4 (fewer samples) \
         {p4:.1}, none {p0:.1} (drawn for their stores); {variant:.1} drawn with the variant, {whole:.1} drawn whole \
         (its variant not made yet, or none), {partial:.1} with a pixel of only some of its samples enabled (drawn as \
         all of them); {skipped:.1} draws not recorded (no pixel enabled); since the start: {} pixel programs' \
         variants translated ({} of programs the console depth-tests before they run, {} of those storing through \
         views, which the variant runs for pixels the depth test rejects), {} variant pipelines made ({} given a pixel \
         stage)",
        p0 + p1 + p2 + p3 + p4,
        total(Translated),
        total(TranslatedFirst),
        total(TranslatedFirstStores),
        total(Made),
        total(MadeStage),
    );
}

/// Default-on runtime optimization flag (mirrors Whiskey's `optimization`).
pub(crate) fn opt_flag(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| {
        !matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false")
    })
}

/// The exposure histogram sums compute shader. It reads the histogram the
/// preceding clear/accumulate dispatches write as UAVs: without a
/// compute-to-compute UAV barrier between them the sums race the clear,
/// and auto exposure blows out (golden interiors, neon-blue nights).
/// (Adapted from larp-more-better v0.6.1, GPL-3.0-or-later.)
pub(crate) const EXPOSURE_HISTOGRAM_SUMS: &str = "214cae4f6e1ef745";

/// `LARP_EXPOSURE_UAV_BARRIER`: on unless `0`, `off` or `false`.
fn exposure_uav_barrier_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_EXPOSURE_UAV_BARRIER"))
}

/// Whether a dispatch of the compute shader `hash` waits for the UAV
/// writes of the dispatches before it ([`EXPOSURE_HISTOGRAM_SUMS`]).
#[inline]
fn needs_exposure_uav_barrier(enabled: bool, hash: &str) -> bool {
    enabled && hash == EXPOSURE_HISTOGRAM_SUMS
}

/// [`needs_exposure_uav_barrier`] for the compute pipeline `p`.
#[inline]
fn exposure_uav_barrier_for(p: &crate::pipeline::host::HostPipeline) -> bool {
    p.compute
        && p.is(Is::ExposureSums)
        && p.stages.first().is_some_and(|s| needs_exposure_uav_barrier(exposure_uav_barrier_enabled(), s.shader.hash.as_str()))
}

fn far_gather_barriers_for(p: &crate::pipeline::host::HostPipeline) -> crate::bvh::GatherBarriers {
    if !p.compute || !p.is(Is::FarGather) {
        return crate::bvh::GatherBarriers::default();
    }
    p.stages
        .first()
        .map(|s| {
            crate::bvh::far_gather_barriers(
                s.shader.hash.as_str(),
                s.plan.structures || s.heap_structures || s.walks_listed,
            )
        })
        .unwrap_or_default()
}

// W11 twins, `LARP_UBER_DUMP` and the store-provenance dispatch scope:
// adapted from larp-more-better v0.6.3 (draw.rs `run_uber`, `record_uber`,
// `bind_with_dispatch_scope`), GPL-3.0-or-later.

/// The dwords the title set at root parameter `slot`, if that parameter
/// holds root constants.
#[inline]
fn root_constants(roots: &[Root], slot: u8) -> Option<&[u32]> {
    match roots.get(usize::from(slot)) {
        Some(Root::Constants(words)) => Some(words),
        _ => None,
    }
}

/// Whether `bound` (the host list's current PSO) serves a command that
/// records with `run`: it is `run`, or the base or twin of `p` (which share
/// one root signature and every root argument, so switching between them
/// is the PSO alone).
#[inline(always)]
fn pso_bound_for(p: &HostPipeline, bound: usize, run: usize) -> bool {
    bound == run || twin_pair_bound(bound, p.pso.as_raw() as usize, p.twin().map(|t| t.pso.as_raw() as usize))
}

/// Whether `bound` is one of a pipeline's pair: its base `base` or its
/// twin `twin` (none without one).
#[inline(always)]
fn twin_pair_bound(bound: usize, base: usize, twin: Option<usize>) -> bool {
    twin.is_some_and(|twin| bound != 0 && (bound == twin || bound == base))
}

/// The constant view entry `entry` of the table the title bound at root
/// parameter `slot`, with its host copy (`LARP_UBER_DUMP`). `None` for no
/// table, another kind of view, an empty one, or one in memory the GPU
/// owns: nothing a guard could read.
fn bound_cbv(roots: &[Root], slot: u8, entry: u16) -> Option<crate::uber_guard::BoundCbv> {
    let Some(&Root::Table(table)) = roots.get(usize::from(slot)) else {
        return None;
    };
    if table == 0 {
        return None;
    }
    // Records are 32 bytes (8 dwords): the profile's entry is the table
    // dword over 8 (`crate::uber_dump::words`).
    let View::Constant(address, size) = crate::descriptor::view(table.checked_add(u64::from(entry) * 32)?)? else {
        return None;
    };
    let byte_len = u64::from(size);
    if address == 0 || byte_len == 0 || crate::regions::touches_owned(address as usize, byte_len as usize) {
        return None;
    }
    let shadow = crate::shadow::find(address, byte_len)?;
    Some(crate::uber_guard::BoundCbv { bound_gpu_va: shadow.gpu(address), title_address: address, byte_len, shadow })
}

use crate::pipeline::replaced::Stores;

/// Empties a map or set that holds anything: a reset of a list that drew
/// little skips the walk over every table's control bytes.
macro_rules! clear_nonempty {
    ($m:expr) => {
        if !$m.is_empty() {
            $m.clear();
        }
    };
}

macro_rules! once {
    ($($arg:tt)*) => {{
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!($($arg)*));
    }};
}

mod bound_views;
mod vertex_input;
mod promoted;
mod standing;
mod staged;
mod frame_counts;
mod heap_pass;
mod root_arguments;
mod state_set;
mod state_bind;
mod state_heap;
mod state_trace;
mod state_raw_views;
mod state_promoted;
mod state_tables;
mod split;
mod built_tables;
mod fixed_function;

pub(crate) use bound_views::*;
pub(crate) use vertex_input::*;
use promoted::*;
use standing::*;
use staged::*;
pub use frame_counts::*;
pub(crate) use heap_pass::*;
pub(crate) use root_arguments::*;
use state_set::*;
pub(crate) use split::*;
use built_tables::*;
pub(crate) use fixed_function::*;

/// Replacement stages' store kinds ([`replaced_stores`]), by shader and
/// variant. Each entry holds its shader, so its address is never another's.
type ReplacedStores = crate::host::FastMap<(usize, u8), (std::sync::Arc<crate::pipeline::Shader>, Stores)>;
static REPLACED_STORES: std::sync::RwLock<Option<ReplacedStores>> = std::sync::RwLock::new(None);
/// Entries kept at most: replacements are few; past this the map restarts.
const REPLACED_STORES_MOST: usize = 4096;

/// What a replacement stage's code can store: its container classified
/// (`crate::pipeline::replaced::classify_replacement`: an audited
/// fingerprint, else its store scan met with the UAVs it declares), once a
/// shader and variant. Without its code: [`Stores::Mixed`].
fn replaced_stores(stage: &crate::pipeline::host::Stage) -> Stores {
    let key = (
        std::sync::Arc::as_ptr(&stage.shader) as usize,
        u8::from(stage.quad) | u8::from(stage.lean) << 1 | u8::from(stage.fallback) << 2,
    );
    if let Some((_, stores)) = REPLACED_STORES.read().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&key)) {
        return *stores;
    }
    // A replacement's code is never shed: held, no reload.
    let stores = stage
        .shader
        .dxil_bytes_for(stage.quad, stage.fallback, stage.lean)
        .map_or(Stores::Mixed, |dxil| crate::pipeline::replaced::classify_replacement(&dxil));
    let mut kept = REPLACED_STORES.write().unwrap_or_else(|e| e.into_inner());
    let map = kept.get_or_insert_with(Default::default);
    if map.len() >= REPLACED_STORES_MOST {
        map.clear();
    }
    map.insert(key, (std::sync::Arc::clone(&stage.shader), stores));
    stores
}

/// What a stage's code can store, an upper bound: the translator's flags
/// for a translation of the console program
/// (`crate::pipeline::Translated::stores`, `stores_images`), its
/// classification for a replacement.
fn stage_stores(stage: &crate::pipeline::host::Stage) -> Stores {
    let t = stage.translated();
    if t.replaced {
        replaced_stores(stage)
    } else {
        Stores::from_kinds(t.stores || t.stores_by_address, t.stores_images)
    }
}

/// Whether the store-provenance scope may narrow what a command of `p` is
/// taken to write: `LARP_STORE_PROVENANCE` on and no W11 twin (whose code
/// is not the one classified).
#[inline]
fn provenance_scope(p: &HostPipeline) -> bool {
    p.twin().is_none() && crate::perf_flags::store_provenance()
}

/// Whether `stage` of `p` can store to buffers: the translator's flags
/// (`Translated::stores`), narrowed, never widened, for a replacement
/// proven to store no buffer ([`stage_stores`]) under
/// [`provenance_scope`]. False leaves its table UAV ranges, root views and
/// memory by address undeclared as written: nothing to copy back.
#[inline]
fn stage_writes_buffers(p: &HostPipeline, stage: &crate::pipeline::host::Stage) -> bool {
    let t = stage.translated();
    narrowed_buffer_writes(t.stores, t.replaced, || provenance_scope(p), || replaced_stores(stage))
}

/// [`stage_writes_buffers`] of a stage whose translator flag is `stores`:
/// only a replacement (`replaced`) in scope (`scope`) whose classification
/// (`proven`) stores no buffer is narrowed; nothing is ever widened.
#[inline]
fn narrowed_buffer_writes(stores: bool, replaced: bool, scope: impl FnOnce() -> bool, proven: impl FnOnce() -> Stores) -> bool {
    stores && !(replaced && scope() && !proven().writes_buffers())
}

/// Whether a dispatch of compute pipeline `p` leaves every depth texture
/// and colour twin as they were (`HostList::note_gpu_commands`). The
/// translator's rule first (with `LARP_TWIN_VERSIONING`, a translation that
/// stores no image; else one that stores nothing); then, under
/// [`provenance_scope`], the same rule of what each stage is proven to
/// store, replacements included ([`keeps_twins`]).
fn dispatch_preserves_twin(p: &HostPipeline) -> bool {
    let Some(stage) = p.stages.first() else {
        return false;
    };
    let shader = stage.translated();
    let versioning = crate::host::twin_versioning();
    let translator = if versioning {
        // Non-replaced compute shaders that write only buffers (`!stores_images`)
        // cannot alter any depth texture or colour twin (`RWTexture2D`).
        !(shader.replaced || shader.stores_images)
    } else {
        !(shader.replaced || shader.stores || shader.stores_images)
    };
    keeps_twins(translator, versioning, || provenance_scope(p), p.stages.iter().map(stage_stores))
}

/// What a dispatch of compute pipeline `p` reaches of the twins of depth
/// textures (`LARP_TWIN_GIVE_LATE`, [`HostList::note_dispatch`]); `groups`:
/// its thread groups, none for an indirect one. By what the code of a few
/// of the title's programs does; of every other program, and of one
/// replaced or specialized, nothing is known:
/// - 764ca63daec9c616, 87bf9e3f2bf2f052 and 9146291b38ea9ce1 (culling for
///   the shadow maps) store to buffers only, and use the view heap for
///   buffers only;
/// - bad01f53f53248e5 has unordered access to textures by fixed entries of
///   its tables only (of the scene's depth texture, to the depth plane);
/// - ec982aaadc623a49 (a shadow map brought to twice its size) has one
///   unordered view, which it never reads: each thread of a group of 16x16
///   stores the four texels of its own 2x2, whatever it finds, from the
///   first texel of the texture on.
fn twin_reach(p: &HostPipeline, groups: Option<[u32; 3]>) -> TwinReach {
    let [stage] = p.stages.as_slice() else {
        return TwinReach::Any;
    };
    if p.twin().is_some() || stage.translated().replaced {
        return TwinReach::Any;
    }
    match (stage.shader.hash.as_str(), groups) {
        ("764ca63daec9c616" | "87bf9e3f2bf2f052" | "9146291b38ea9ce1", _) => TwinReach::Nothing,
        ("bad01f53f53248e5", Some(_)) => TwinReach::Viewed,
        ("ec982aaadc623a49", Some([x, y, 1])) => TwinReach::Covers([x.saturating_mul(32), y.saturating_mul(32)]),
        _ => TwinReach::Any,
    }
}

/// [`dispatch_preserves_twin`]: the translator's answer `translator`, else
/// in scope (`scope`) whether every stage's proven kind (`stages`) stores
/// no image ([`crate::resource::dispatch_keeps_twins`]) and, without
/// per-pair versioning (`versioning`), nothing at all: the translator's own
/// rule there, which a proof only extends to replacements.
fn keeps_twins(translator: bool, versioning: bool, scope: impl FnOnce() -> bool, mut stages: impl Iterator<Item = Stores>) -> bool {
    translator
        || (scope() && stages.all(|s| crate::resource::dispatch_keeps_twins(s) && (versioning || s.is_read_only())))
}

/// Whether a dispatch of `p` is proven to store nothing at all (a
/// replacement classified [`Stores::ReadOnly`], under
/// [`provenance_scope`]): it alters no buffer, so the list's
/// indirect-argument epoch need not move. A translation is never taken for
/// read-only here (its flags do not speak for every host-side write).
#[inline]
fn dispatch_read_only(p: &HostPipeline) -> bool {
    !p.stages.is_empty()
        && p.stages.iter().all(|s| s.translated().replaced)
        && provenance_scope(p)
        && p.stages.iter().all(|s| replaced_stores(s).is_read_only())
}

/// Notes a mesh draw of `stages` on `list`, direct or indirect: moves the
/// list's indirect-argument epoch when it must ([`mesh_draw_moves_epoch`]),
/// and with it goes whatever the binds hold until a program may have written
/// where it was read from: the constants copied for the list, the static
/// root arguments it was given, the promoted stages' arguments.
#[inline]
fn note_mesh_draw(list: &HostList, stages: &[crate::pipeline::host::Stage]) {
    if mesh_draw_moves_epoch(crate::perf_flags::mesh_keeps_epoch(), stages) {
        list.bump_indirect_epoch();
    }
}

/// With `keeps`, a mesh draw of `stages` that all store nothing keeps the
/// epoch as every other draw does: what it writes are its targets, whose
/// uses the list counts by themselves. A replacement's stores, or those of a
/// stage given a root view to write, are not known. Without, each mesh draw
/// moves it.
#[inline]
fn mesh_draw_moves_epoch(keeps: bool, stages: &[crate::pipeline::host::Stage]) -> bool {
    !keeps
        || stages.iter().any(|s| {
            let t = s.translated();
            t.replaced || t.stores || t.stores_by_address || t.stores_images || !s.root_uavs.is_empty()
        })
}

fn contiguous_bundle(slots: &[u32]) -> Option<u32> {
    let &first = slots.first()?;
    slots.iter().enumerate().all(|(i, &slot)| first.checked_add(i as u32) == Some(slot))
        .then_some(first)
}

// A 2D descriptor cannot be bound to a Texture2DArray declaration.
// Rebuild an explicit one-slice view with the original mip, plane and LOD.
// Never guess an element format for an untyped ByteAddressBuffer.
fn array_view(view: &View, expected: u8) -> Option<View> {
    use windows::Win32::Graphics::Direct3D12::*;
    match *view {
        View::Shader(resource, Some(mut words)) if expected == 7
            && words[1] == D3D12_SRV_DIMENSION_TEXTURE2D.0 as u32 => {
            words[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
            words.copy_within(6..8, 8);
            words[6] = 0;
            words[7] = 1;
            Some(View::Shader(resource, Some(words)))
        }
        View::Unordered(resource, 0, Some(mut words)) if expected == 0x47
            && words[1] == D3D12_UAV_DIMENSION_TEXTURE2D.0 as u32 => {
            words[1] = D3D12_UAV_DIMENSION_TEXTURE2DARRAY.0 as u32;
            words[5] = words[3];
            words[3] = 0;
            words[4] = 1;
            Some(View::Unordered(resource, 0, Some(words)))
        }
        _ => None,
    }
}

/// Inline MRU span entries in a [`Memo`], matching any `[address, end)` inside
/// a registered non-object buffer's valid `holding_span` `(from, until, entry_end)`
/// without hashing or touching `shadow::BUFFERS`.
const MEMO_RANGES: usize = 16;

/// The permanent fed copy can outlive both a memo slot and the list. Only
/// borrow it if the resolver chose that allocation, since a nested buffer
/// can take precedence at the same address. Cloning this answer for vertex,
/// index or indirect state then copies just the reference. So does a large
/// buffer of pieces' copy, which stays for the run.
#[derive(Clone)]
enum MemoCopy {
    Fed(&'static Arc<Shadow>),
    Shared(Arc<Shadow>),
}

impl MemoCopy {
    fn resolved(found: crate::shadow::Found, address: u64, len: u64) -> Self {
        static BORROW: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if let crate::shadow::Found::Stays(copy) = found {
            return Self::Fed(copy);
        }
        if let crate::shadow::Found::Kept(copy) = &found
            && crate::perf_flags::env_bool_default_on(&BORROW, "LARP_DRAW_BORROW_FED", "borrow validated fed copies in draw lists")
            && let Some(fed) = crate::heapfeed::copy_holding(address, len.max(1))
            && Arc::ptr_eq(copy, fed)
        {
            #[cfg(feature = "diagnostics")]
            crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::RESOLVED_FED, 1);
            return Self::Fed(fed);
        }
        Self::Shared(found.shared())
    }
}

impl std::ops::Deref for MemoCopy {
    type Target = Arc<Shadow>;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Fed(copy) => copy,
            Self::Shared(copy) => copy,
        }
    }
}

/// The host copies `crate::shadow::find` gave a list's draws, by span
/// ([`Memo::range_bounds`]/[`Memo::range_shadows`]) and by exact `(address, length)`
/// ([`Memo::slots`]). Both caches may borrow a validated fed copy.
/// An answer stands while no change was told (`crate::descriptor::stage::seq`:
/// every change of what `find` answers for an address is told, `crate::shadow`),
/// in the frame it was given in. Emptied when the count moves or the frame
/// changes (at the next ask), and when the list's tables are done or its state
/// cleared.
#[derive(Default)]
struct Memo {
    /// Hot flat Structure-of-Arrays `(from, until, entry_end)` bounds scanned
    /// linearly without loading `Arc<Shadow>` pointers until a hit.
    range_bounds: [(u64, u64, u64); MEMO_RANGES],
    range_shadows: [Option<MemoCopy>; MEMO_RANGES],
    range_count: usize,
    slots: Vec<Option<(u64, u64, MemoCopy)>>,
    /// Slots that hold an answer.
    filled: usize,
    /// The count of changes and the frame the answers were given at.
    seq: u64,
    frame: u64,
}

impl Memo {
    fn clear(&mut self) {
        if self.range_count > 0 {
            for s in &mut self.range_shadows[..self.range_count] {
                *s = None;
            }
            self.range_count = 0;
        }
        if self.filled > 0 {
            self.slots.iter_mut().for_each(|s| *s = None);
            self.filled = 0;
        }
    }

    /// The copy `crate::shadow::find(address, len)` gives now: kept, or
    /// found and kept, borrowed without cloning the `Arc`.
    #[track_caller]
    fn find_ref(&mut self, address: u64, len: u64, asker: Asker) -> Lookup<&Arc<Shadow>> {
        Ok(self.find_copy(address, len, asker)?.map(std::ops::Deref::deref))
    }

    #[track_caller]
    fn find_copy(&mut self, address: u64, len: u64, asker: Asker) -> Lookup<&MemoCopy> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(not(feature = "diagnostics"))]
        let _ = asker;
        let Some(end) = address.checked_add(len.max(1)) else {
            return Ok(None);
        };
        // Before the find: a change it does not see moves the count after.
        let seq = crate::descriptor::stage::buffer_seq();
        let frame = crate::frame::current();
        if seq != self.seq || frame != self.frame {
            self.clear();
            self.seq = seq;
            self.frame = frame;
        }
        // Fast path: scan flat `(from, until, end)` bounds (hits indirect/vertex/
        // index/CBV/UAV draws at any offset inside the same buffer in ~3 ns with
        // zero RwLock/BTreeMap and zero Arc loads until hit).
        let rc = self.range_count;
        let mut hit_idx = None;
        for (idx, &(from, until, entry_end)) in self.range_bounds[..rc].iter().enumerate() {
            if from <= address && address < until && end <= entry_end {
                hit_idx = Some(idx);
                break;
            }
        }
        if let Some(idx) = hit_idx {
            if idx != 0 {
                self.range_bounds.swap(0, idx);
                self.range_shadows.swap(0, idx);
            }
            let shadow = self.range_shadows[0].as_ref().unwrap();
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_MEMO, 1);
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the draw state's memo",
                    address,
                    len,
                    self.seq,
                    None,
                    Some((shadow, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            shadow.used_again();
            return Ok(self.range_shadows[0].as_ref());
        }
        if self.slots.is_empty() {
            self.slots.resize_with(MEMO_SLOTS, || None);
        }
        let h = (address ^ address >> 17 ^ len.rotate_left(29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let i = (h >> 58) as usize % MEMO_SLOTS;
        if let Some((a, l, shadow)) = &self.slots[i]
            && *a == address
            && *l == len
        {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_MEMO, 1);
                let fresh = crate::shadow::find(address, len);
                resolved_check::compare(
                    asker.words(),
                    "the draw state's memo",
                    address,
                    len,
                    self.seq,
                    None,
                    Some((shadow, address, len)),
                    fresh.as_ref().map(|f| (f, address, len)),
                );
            }
            shadow.used_again();
            return Ok(self.slots[i].as_ref().map(|(_, _, s)| s));
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(
            match asker {
                Asker::RootSrv => drawstat::FIND_ROOT_SRV,
                asker => drawstat::FINDS + asker as usize,
            },
            1,
        );
        let Some((found, from, until, entry_end)) = crate::shadow::try_found_with_span(address, len)? else {
            return Ok(None);
        };
        let found = MemoCopy::resolved(found, address, len);
        // If `try_found_with_span` returned a real buffer span (more than this single byte),
        // insert at front of the MRU range array so subsequent offsets in the same buffer hit O(1).
        if until > address.saturating_add(1) {
            let limit = self.range_count.min(MEMO_RANGES - 1);
            if self.range_count < MEMO_RANGES {
                self.range_count += 1;
            }
            for j in (1..=limit).rev() {
                self.range_bounds[j] = self.range_bounds[j - 1];
                self.range_shadows.swap(j - 1, j);
            }
            self.range_bounds[0] = (from, until, entry_end);
            self.range_shadows[0] = Some(found);
            return Ok(self.range_shadows[0].as_ref());
        }
        if self.slots[i].is_none() {
            self.filled += 1;
        }
        self.slots[i] = Some((address, len, found));
        Ok(self.slots[i].as_ref().map(|(_, _, s)| s))
    }

    /// The copy `crate::shadow::find(address, len)` gives now: kept, or
    /// found and kept.
    #[track_caller]
    fn find(&mut self, address: u64, len: u64, asker: Asker) -> Option<MemoCopy> {
        // Index and indirect inputs already drop the draw on either miss.
        self.find_copy(address, len, asker).ok().flatten().cloned()
    }
}

#[cfg(all(test, not(feature = "diagnostics")))]
mod memo_tests {
    use super::*;
    use crate::pieces::LARGE;

    /// Every buffer of one large geometry buffer is found by one kept span,
    /// and the draws that bind them write nothing the other threads read.
    #[test]
    fn a_large_piece_buffer_is_one_span_and_is_lent_without_a_count() {
        if crate::texevents::registry_tests::run_isolated(
            "drawing::draw::memo_tests::a_large_piece_buffer_is_one_span_and_is_lent_without_a_count",
        ) {
            return;
        }
        const BASE: u64 = 1 << 40;
        let Some([large, own]) = crate::pieces::open_for_test(BASE, 4) else { return };
        let counts = [Arc::strong_count(&large), Arc::strong_count(&own)];
        let mut memo = Memo::default();
        let mut bound = Vec::new();
        for (at, len, asker) in [(0x40, 0x100, Asker::Vertex), (0x9_0000, 0x40, Asker::Index), (LARGE - 0x10, 0x10, Asker::Indirect)] {
            let copy = memo.find(BASE + LARGE + at, len, asker).expect("the large buffer's");
            assert!(Arc::ptr_eq(&copy, &large));
            bound.push(copy);
        }
        assert_eq!((memo.range_count, memo.filled), (1, 0));
        assert_eq!(Arc::strong_count(&large), counts[0]);
        // An ask that ends in the next slot is answered, for itself alone.
        assert!(Arc::ptr_eq(&memo.find(BASE + 2 * LARGE - 4, 8, Asker::Vertex).unwrap(), &large));
        assert_eq!((memo.range_count, memo.filled), (1, 1));
        // A piece's own buffer can go: it is held by its count.
        bound.push(memo.find(BASE + 2 * LARGE + 0x40, 0x100, Asker::Vertex).unwrap());
        assert!(Arc::ptr_eq(bound.last().unwrap(), &own));
        assert_eq!((memo.range_count, memo.filled), (1, 2));
        assert_eq!(Arc::strong_count(&own), counts[1] + 2);
    }
}

/// Diagnostics builds: every kept answer
/// used is compared with the one found now; differences counted, the first
/// few said.
#[cfg(feature = "diagnostics")]
mod resolved_check {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use crate::descriptor::host::drawstat;
    use crate::shadow::Shadow;

    /// A kept answer (`kept`: copy, address, bytes) against the one found
    /// now (`fresh`), for `asker`, kept by `cache` with the count of
    /// changes at `stamp`: a memo's (`range` none: any change since empties
    /// it), or a staged view's, the count up to which no change told met
    /// its `range`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn compare(
        asker: &str,
        cache: &str,
        address: u64,
        len: u64,
        stamp: u64,
        range: Option<(u64, u64)>,
        kept: Option<(&Arc<Shadow>, u64, u64)>,
        fresh: Option<(&Arc<Shadow>, u64, u64)>,
    ) {
        drawstat::add(drawstat::CHECK_COMPARED, 1);
        let same = match (kept, fresh) {
            (Some(k), Some(f)) => Arc::ptr_eq(k.0, f.0) && k.1 == f.1 && k.2 == f.2,
            (None, None) => true,
            _ => false,
        };
        if same {
            return;
        }
        // A change told since the stamp that could account for it: the
        // kept answer may be one a change on another thread replaced
        // meanwhile. None: a change of the answer was not told (the
        // premise of the kept answers).
        let now = crate::descriptor::stage::seq();
        let told = match range {
            Some(range) => crate::descriptor::stage::met_since(stamp, range),
            None => now != stamp,
        };
        drawstat::add(if told { drawstat::CHECK_DIFFERENT_TOLD } else { drawstat::CHECK_DIFFERENT }, 1);
        static SAID: AtomicU64 = AtomicU64::new(0);
        if SAID.fetch_add(1, Relaxed) < 16 {
            let copy = |c: Option<(&Arc<Shadow>, u64, u64)>| match c {
                Some((s, a, l)) => {
                    let (start, bytes) = s.span();
                    format!("copy {} of {start:#x}+{bytes:#x} ({}), read {a:#x}+{l:#x}", s.id(), s.placement())
                }
                None => "none".into(),
            };
            tracing::warn!(
                address = format_args!("{address:#x}"),
                len,
                stamp,
                now,
                told,
                "bind path check: {cache} kept for {asker} another host copy than a find gives now: kept {}, found {} \
                 (the first 16 are said)",
                copy(kept),
                copy(fresh),
            );
        }
    }
}

/// The temporaries of a bind, kept with the list's state so later binds
/// can reuse them (a run's profile: heap allocation 6% of the recording
/// threads' samples). Each is emptied where it is filled; what one holds
/// between binds is never read.
#[derive(Default)]
struct Scratch {
    /// A stage's user-data dwords ([`State::bind`]).
    values: Vec<u32>,
    /// The tables' user-data dwords of a stage that reads its tables
    /// through lists, by root parameter ([`State::table_lists`]).
    made: Vec<(u8, u32)>,
    /// [`State::memory_ready`]: the root views' addresses and the root
    /// constants.
    addresses: Vec<u64>,
    constants: Vec<u32>,
    /// [`State::set_targets`]: the host's render target views.
    rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    // Allocate on first use. Each stage can then borrow the rest of State
    // while moving just one pointer out and back.
    tables: Option<Box<TableScratch>>,
    layer: Option<Box<LayerUpload>>,
}

type LayerWords = [u32; crate::tonemap::LAYER_CONSTANTS_DWORDS as usize];

/// Immutable per-list upload. The address can be reused even across
/// signatures, but Sent still decides whether the new root needs a set.
struct LayerUpload {
    list: u64,
    values: LayerWords,
    gpu: u64,
}

impl LayerUpload {
    fn resolve(
        last: &mut Option<Box<Self>>,
        list: u64,
        values: &LayerWords,
        upload: impl FnOnce() -> Option<u64>,
    ) -> Option<u64> {
        if let Some(prev) = last && prev.list == list && prev.values == *values {
            return Some(prev.gpu);
        }
        let gpu = upload()?;
        let next = Self { list, values: *values, gpu };
        match last {
            Some(prev) => **prev = next,
            None => *last = Some(Box::new(next)),
        }
        Some(gpu)
    }
}

/// Temporary data for the tables of one shader stage.
#[derive(Default)]
struct TableScratch {
    words: Vec<u32>,
    starts: Vec<Placed>,
    selected: Vec<u32>,
    twins: Vec<(u32, View, View)>,
    viewed: Vec<(u32, ResourceType, usize)>,
    kinds: Vec<Option<ResourceType>>,
    snapshot: TableSnapshot,
}

/// One bind's records. Persistent reads stay under the rewrite guard.
/// Indexed by layout entry. Unvisited entries in a sparse capture are
/// scratch and must never be used to satisfy a later bind.
/// Half views can also name slots outside the layout.
#[derive(Default)]
struct TableSnapshot {
    /// The only selected layout entry, even in a large sparse table.
    single: Option<(usize, [u64; 4])>,
    entries: Vec<[u64; 4]>,
    halves: Vec<[u64; 4]>,
    handles: Vec<u64>,
    indices: Vec<usize>,
    sparse: Vec<[u64; 4]>,
}

impl TableSnapshot {
    #[inline]
    fn entry(&self, i: usize) -> [u64; 4] {
        if let Some((index, words)) = self.single {
            debug_assert_eq!(index, i);
            words
        } else {
            self.entries[i]
        }
    }

    /// Only full captures participate in transient memoization.
    fn full_records(&self) -> &[[u64; 4]] {
        match &self.single {
            Some((0, words)) => std::slice::from_ref(words),
            _ => &self.entries,
        }
    }

    fn capture_one(&mut self, index: usize, handle: u64) {
        let words = if handle == 0 || handle > u64::MAX - 31 {
            [0; 4]
        } else {
            crate::descriptor::record_words(handle)
        };
        self.single = Some((index, words));
    }

    #[allow(clippy::too_many_arguments)]
    fn capture(
        &mut self,
        built: &Built,
        full_table: Option<u64>,
        all: bool,
        dirty: u8,
        reads: Reads<'_>,
        halves: &[u32],
        single_read: bool,
        mut handle: impl FnMut(u32) -> u64,
    ) {
        use crate::descriptor::{read_records_handles_uninit, read_records_table_batch_uninit};
        use crate::tablefill::INDEX;
        self.single = None;
        self.handles.clear();
        if all {
            if single_read && let [entry] = built.entries.as_slice() {
                self.capture_one(0, handle(entry & INDEX));
                self.capture_halves(halves, handle);
                return;
            }
            // Every record is written by the batch read: no zero-fill first
            // (VODKA v0.8.0 `_uninit` reads, GPL-3.0-or-later).
            let len = built.entries.len();
            self.entries.clear();
            self.entries.reserve(len);
            let out = &mut self.entries.spare_capacity_mut()[..len];
            // One striped-lock pass over the table's 32-byte records
            // (`LARP_DESC_BATCH_32`, as larp-more-better v0.7.0 names it).
            if let Some(table) = full_table.filter(|_| crate::perf_flags::desc_batch_32()) {
                read_records_table_batch_uninit(table, &built.entries, INDEX, out);
            } else {
                self.handles.extend(built.entries.iter().map(|&e| handle(e & INDEX)));
                read_records_handles_uninit(&self.handles, out);
            }
            // SAFETY: the batch read initialized all `len` records.
            unsafe { self.entries.set_len(len) };
        } else {
            // A standing list only visits named or selected slots. Keep the
            // walk sparse even when one slot of a large table is owed.
            self.indices.clear();
            // Until an invalidation can add owed work, only the work loop
            // and the stage's byte views can consume layout records. Keep
            // the latter's slot mask conservative (it can include non-bytes).
            // Half views have their own capture below.
            let slots = if built.lasts_mask & dirty != 0 {
                None
            } else if built.bytes.is_empty() {
                Some(&[][..])
            } else {
                reads.slot_bits
            };
            let needed = |at: usize| {
                slots.map_or(u64::MAX, |bits| {
                    built.owing.get(at).copied().unwrap_or(0) | bits.get(at).copied().unwrap_or(0)
                })
            };
            // Keep the first selection on the stack. Only spill to the
            // batched reader if there is a second one.
            let mut first = None;
            let mut take = |k: u32| {
                if let Some(&i) = built.at.get(k as usize)
                    && i != 0
                {
                    if single_read && self.indices.is_empty() {
                        if let Some((index, address)) = first.take() {
                            self.indices.push(index);
                            self.handles.push(address);
                        } else {
                            first = Some((usize::from(i) - 1, handle(k)));
                            return;
                        }
                    }
                    self.indices.push(usize::from(i) - 1);
                    self.handles.push(handle(k));
                }
            };
            for (at, mut bits) in reads.bits.iter().copied().enumerate() {
                bits &= needed(at);
                while bits != 0 {
                    take(at as u32 * 64 + bits.trailing_zeros());
                    bits &= bits - 1;
                }
            }
            for &k in reads.picks {
                if !reads.names(k) && needed(k as usize / 64) & (1 << (k % 64)) != 0 {
                    take(k);
                }
            }
            if let Some((index, address)) = first {
                self.capture_one(index, address);
                self.capture_halves(halves, handle);
                return;
            }
            if self.indices.is_empty() {
                self.capture_halves(halves, handle);
                return;
            }
            self.entries.resize(built.entries.len(), [0; 4]);
            self.read_sparse();
            for (&i, &record) in self.indices.iter().zip(&self.sparse) {
                self.entries[i] = record;
            }
        }
        self.capture_halves(halves, handle);
    }

    fn capture_byte_views(&mut self, viewed: &[(u32, ResourceType, usize)], len: usize, table: u64, in_heap: u32) {
        if let &[(k, _, i)] = viewed && crate::perf_flags::single_read_stand() {
            self.capture_one(i, table_handle(table, in_heap, k));
            return;
        }
        self.single = None;
        self.handles.clear();
        self.handles.extend(viewed.iter().map(|&(k, ..)| table_handle(table, in_heap, k)));
        self.read_sparse();
        self.entries.resize(len, [0; 4]);
        for (&(_, _, i), &record) in viewed.iter().zip(&self.sparse) {
            self.entries[i] = record;
        }
    }

    /// The records at `handles` into `sparse`, in their order. Every record
    /// is written by the batch read: no zero-fill first.
    fn read_sparse(&mut self) {
        let n = self.handles.len();
        self.sparse.clear();
        self.sparse.reserve(n);
        crate::descriptor::read_records_handles_uninit(&self.handles, &mut self.sparse.spare_capacity_mut()[..n]);
        // SAFETY: the batch read initialized all `n` records.
        unsafe { self.sparse.set_len(n) };
    }

    fn capture_halves(&mut self, halves: &[u32], mut handle: impl FnMut(u32) -> u64) {
        self.handles.clear();
        self.halves.clear();
        if halves.is_empty() {
            return;
        }
        self.handles.extend(halves.iter().map(|&dword| handle(dword / 8)));
        let n = halves.len();
        self.halves.reserve(n);
        crate::descriptor::read_records_handles_uninit(&self.handles, &mut self.halves.spare_capacity_mut()[..n]);
        // SAFETY: the batch read initialized all `n` records.
        unsafe { self.halves.set_len(n) };
    }
}

impl Scratch {
    fn clear(&mut self) {
        use crate::host::Reuse;
        let Scratch { values, made, addresses, constants, rtvs, tables, layer } = self;
        *layer = None;
        values.reuse();
        made.reuse();
        addresses.reuse();
        constants.reuse();
        rtvs.reuse();
        if let Some(tables) = tables {
            tables.words.reuse();
            tables.starts.reuse();
            tables.selected.reuse();
            tables.twins.reuse();
            tables.viewed.reuse();
            tables.kinds.reuse();
            tables.snapshot.entries.reuse();
            tables.snapshot.halves.reuse();
            tables.snapshot.handles.reuse();
            tables.snapshot.indices.reuse();
            tables.snapshot.sparse.reuse();
        }
    }
}

/// Memory the list handed out for the CPU to write and the GPU to read at
/// the same address, the list's until its reset: ours, from our heap, not
/// title memory. A root view bound inside it shows the block's bytes as
/// they are when the list is submitted, in the host list's upload memory;
/// no copy of title memory is made for it.
struct UploadBlock {
    start: u64,
    len: u64,
    /// The upload buffer, offset and GPU address, made at the first bind
    /// and again after a cut. The buffer is also used by draw capture.
    copy: Option<(ID3D12Resource, u64, u64)>,
}

impl UploadBlock {
    fn ensure_copy(&mut self, list: &HostList) -> Option<&(ID3D12Resource, u64, u64)> {
        if self.copy.is_none() {
            let (buffer, offset, gpu, to) = list.scratch_view(self.len)?;
            list.defer_fill(to, self.start as *const u8, self.len as usize, crate::host::StepFrom::FillUpload);
            self.copy = Some((buffer.to_owned(), offset, gpu));
        }
        self.copy.as_ref()
    }

    fn view_left(&mut self, list: &HostList, address: u64) -> Option<(u64, u64, u64)> {
        let into = address - self.start;
        let left = self.len - into;
        let (_, offset, gpu) = self.ensure_copy(list)?;
        #[cfg(feature = "diagnostics")]
        {
            UPLOAD_VIEWS[0].fetch_add(1, Ordering::Relaxed);
            UPLOAD_VIEWS[1].fetch_add(left, Ordering::Relaxed);
        }
        Some((offset + into, gpu + into, left))
    }
}

/// Root views bound inside a list's upload block, and their bytes, since
/// the last report.
#[cfg(feature = "diagnostics")]
static UPLOAD_VIEWS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

impl Drop for State {
    fn drop(&mut self) {
        for &(heap, first, n) in &self.dynamic {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        crate::descriptor::room::given();
    }
}

impl State {
    /// The list's submission has run (submissions are waited for): the
    /// dynamic slots its lists and root views took, and what those slots
    /// show, are given back, not kept until the title resets the list.
    /// shortcut: a list the title runs a second time without a reset then
    /// reads slots others may have taken (logged once).
    pub(crate) fn tables_done(&mut self) {
        crate::descriptor::host::clear_list_memo(self.raw_list as usize);
        self.scratch.layer = None;
        self.invalidate_bundle_views();
        self.transient_tables.invalidate();
        self.memo.clear();
        self.heap_tables = Default::default();
        self.vertex_input.clear();
        self.input_index = None;
        self.index_copy = None;
        // The staged slots its lists named may be given back.
        self.live.end();
        if self.tables_gone && self.dynamic.is_empty() {
            return;
        }
        if self.tables_gone {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("descriptor tables: a list ran again after they were given back"));
        }
        for (heap, first, n) in self.dynamic.drain(..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
        crate::descriptor::room::given();
        self.held.clear();
        self.root_uav_slots.clear();
        // The lists name the slots given back: built again at their next
        // bind (the tables stay described).
        self.table_slots.iter_mut().flatten().for_each(SlotTable::reuse);
        self.built_pool.recycle_fast(&mut self.persistent_fast, &mut self.persistent_used);
        for (_, built) in self.persistent.drain() {
            self.built_pool.recycle(built);
        }
        crate::host::Reuse::reuse(&mut self.persistent);
        self.singles = SingleSlots::default();
        self.list_views.clear();
        self.byte_views.clear();
        self.own_cache_list = 0;
        self.own_table_cache.clear();
        self.cbv_cache_key = Default::default();
        self.cbv_gpu_cache.clear();
        self.const_raw_srv.clear();
        self.table_const_raw_srv.clear();
        self.host_views.clear();
        self.srv_cache_key = (0, 0, 0, 0);
        self.srv_gpu_cache.clear();
        self.fed_srv_pad_cache.clear();
        self.srv_pad_gpu_key = (0, 0, 0, 0, 0);
        self.srv_pad_gpu_cache.clear();
        self.fed_pad_gpu_cache.clear();
        self.table_srv_cache_key = Default::default();
        self.table_srv_slot_cache.clear();
        self.placeholder_slots.clear();
        self.placeholder_epoch = 0;
        self.null_shape_slots.clear();
        self.bundle_slots = SingleSlots::default();
        self.last_list_view = (0, 0, 0);
        self.place_slab.clear();
        self.tables_gone = true;
    }
}

/// A view table's list of host view slots ([`State::table_lists`]): a word
/// per slot of the table, the slot its entry's record names
/// ([`State::list_entry`]) for an entry its layout names and the null slot
/// for one it does not (the title does not write such a slot: it holds the
/// page's earlier bytes). Built once at the first draw or dispatch
/// that reads the table, from its description (`crate::tablefill`): a
/// transient table is not written after its fill, so a later bind finds
/// the list where it lies and reads nothing of the table.
///
/// The list stands in the part of the title's list it was built in
/// ([`State::replay`]), in the host list it was built for (its words lie in
/// that list's scratch memory and name the slots it holds), while the state
/// is live as it was then ([`State::live`]: the staged slots it names stay
/// what they show), for the view heap it names slots
/// of, and for a persistent table while nothing wrote into the table
/// (`crate::tablefill::writes`); otherwise it is built again.
///
/// The list's words are the table's: every stage that reads the table reads
/// them (or its own copy of them with some entries replaced,
/// [`State::stage_lists`]). Making an entry's memory readable is the
/// reading stage's work, done for the entries that stage names or selects
/// and no others (a table holds views its stages do not all read, and a
/// view with no steady answer is made readable at every use); an entry
/// named by its bytes' place has the list's read of the fed heap noted at
/// the build, whoever reads it ([`bytes_word`]). So each entry keeps whether that work is
/// owed ([`OWED`]): not done yet, or done with no steady answer (`readable`:
/// unordered access through a copy whose writes do not stay, a view the
/// title placed over a texture object, a depth texture, unordered access to
/// a texture), and how
/// long the work done stands ([`Lasts`], at [`LASTS_SHIFT`]). A bind does
/// it for the owed entries its stage reads, through the entry's view with
/// nothing taken ([`State::read_entry`]), and reads nothing else; with no
/// entry owed (`owed`), it reads no entry at all. Which those are it finds
/// without a look at the table's other entries: the owed entries are bits
/// by slot (`owing`), and so are the entries a stage names
/// (`TablePlan::named_bits`).
///
/// What undoes that work is an event of the host list, told by the counts
/// the state keeps: the list's bits of buffer views or of texture views
/// emptied ([`Seen`]), after which the work of the entries that lasts
/// until then ([`Lasts::Counts`]) is owed again; a write lock on a buffer
/// object opened, after which the work of the entries of buffer objects'
/// copies is ([`Lasts::Opening`]); and a staged view's slot that may have
/// moved (`stage::moved`), after which the entries are taken again by the
/// function that built them. An entry whose copy's card buffer is the
/// layer's ([`Lasts::List`]) owes nothing more while the list stands: the
/// host list holds the copy, which is all it needs of it.
///
/// A transient table is filled anew for nearly every draw, and most of a
/// fill's records are those of the fill before at the same root slot (the
/// title's flush fills a table whole when one of its slots was bound). So
/// where the list of the fill before would stand but for the new fill, the
/// new list is built from it ([`State::stand`]): an entry whose record's
/// 32 bytes are the ones its word was found from keeps its word, its owed
/// work and how long that lasts, exactly as in a list that stands. The
/// others are found as a build finds them; so is a constant view whose
/// place holds bytes taken when it was made (a copy on the card, scratch
/// memory): only constants the card reads in place are carried, since a
/// fill is at another point of the list than the fill before. A single
/// slot of the list's own is taken again for the same record, as at a walk
/// again. A list no word of which changed keeps its place too.
#[derive(Default)]
struct Built {
    /// It holds a list.
    made: bool,
    /// Where it stands: the part of the title's list, the host list
    /// ([`HostList::id`]), the state's serial in the order of lists
    /// ([`State::live`]), the view heap (`heap_key`), the persistent
    /// table's writes (else 0).
    part: u64,
    list: u64,
    live: u64,
    heap: usize,
    writes: u64,
    /// The counts its entries' words and work stand under.
    counts: Counts,
    /// The table's size in slots.
    count: u32,
    /// The entries its layout names, each its index in the table, its class
    /// (`crate::tablefill::CLASS_SHIFT`), how long its work done stands
    /// ([`Lasts`], at [`LASTS_SHIFT`]), whether its work is owed again at
    /// its next use ([`OWED`]) and what its word is ([`Own`], at
    /// [`OWN_SHIFT`]).
    entries: Vec<u32>,
    /// How many of `entries` are [`OWED`], and which, a bit by the entry's
    /// slot of the table.
    owed: u32,
    lasts_mask: u8,
    owing: Vec<u64>,
    /// By slot of the table, its entry's place in `entries` plus one (0: the
    /// layout names none there).
    at: Vec<u16>,
    /// The list: a word per slot, at least one.
    words: Vec<u32>,
    /// The slots whose word names bytes of the fed heap by their place
    /// ([`bytes_word`]): a stage whose program takes one as a slot alone
    /// reads a view of them at it, in a list of its own
    /// ([`State::stage_lists`]).
    bytes: Vec<u32>,
    /// Table slots whose non-heap view has a non-zero raw-buffer shift
    /// `(table_slot, shift >> 2)` (`1..=3` for shifts `4, 8, 12`). Empty for
    /// 99.9%+ of tables; packed into bits `28..29` only for shaders with
    /// `HostShader::packed_shifts`.
    shifted: Vec<(u32, u8)>,
    /// Where its words lie: the scratch chunk (its buffer, as a number) and
    /// the byte offset there.
    chunk: usize,
    offset: u64,
    /// A transient table's, for a build from the list of the fill before
    /// at this root slot ([`State::stand`]): whether a list stood here when
    /// the fill now bound was bound ([`State::set_table`]), the layout the
    /// list was built from, and by entry the 32 bytes of the record its
    /// word was found from (`[0; 4]` for none / past the heap's end).
    prior: bool,
    revision: (u64, u64),
    layout: u64,
    records: Vec<[u64; 4]>,
    /// The entries and the bytes' slots of the list before, while a build
    /// reads them (kept for their room).
    before: Vec<u32>,
    before_bytes: Vec<u32>,
    /// During the bind that built the list from the list before: the
    /// entries the build found anew, a bit by the entry's slot of the table
    /// (their work was done by the build; the carried ones' is owed work).
    found: Vec<u64>,
}

fn set(roots: &mut Vec<Root>, slot: u32, root: Root) {
    let slot = slot as usize;
    if roots.len() <= slot {
        roots.resize(slot + 1, Root::None);
    }
    roots[slot] = root;
}

#[cfg(feature = "diagnostics")]
fn target_hash(handles: &[u64], depth: u64) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut key = std::collections::hash_map::DefaultHasher::new();
    (handles, depth).hash(&mut key);
    key.finish()
}

// A missing record compacts target_views. A later, shorter binding can
// match all surviving views but must still publish the complete set to RR.
fn update_target_views<T: PartialEq>(
    previous_handles: usize,
    views: &mut Vec<T>,
    handles: &[u64],
    mut resolve: impl FnMut(u64) -> Option<T>,
) -> bool {
    // Preserve the matching prefix, then rebuild just the suffix. Read
    // each descriptor once even when a late slot was overwritten in place.
    let mut same = previous_handles == views.len() && handles.len() == views.len();
    if !same {
        views.clear();
    }
    for (i, &handle) in handles.iter().enumerate() {
        let record = resolve(handle);
        if same {
            if record.as_ref() == Some(&views[i]) {
                continue;
            }
            views.truncate(i);
            same = false;
        }
        if let Some(record) = record {
            views.push(record);
        }
    }
    same
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod picks_tests;

#[cfg(test)]
mod lasts_tests;

#[cfg(test)]
mod promoted_stage_cache_tests;

#[cfg(test)]
mod uber_twin_and_provenance_tests {
    use super::*;
    use crate::uber_guard::{ConstAssumption, ConstAssumptions, ConstKind, Outcome, Predicate};

    fn ud(slot: u8, dword: u32, value: u32) -> ConstAssumption {
        ConstAssumption { kind: ConstKind::Ud, table_slot: slot, ud_index: 0, entry_idx: 0, byte_off: dword, value }
    }

    #[test]
    fn twin_selection_reads_only_the_titles_root_constants() {
        let roots = vec![Root::Table(0x1000), Root::Constants(smallvec::smallvec![7, 9]), Root::View(0x2000, 16), Root::None];
        assert_eq!(root_constants(&roots, 1), Some(&[7u32, 9][..]));
        // A table, a root view, an unset or absent parameter: no constants.
        for slot in [0, 2, 3, 4, 200] {
            assert_eq!(root_constants(&roots, slot), None);
        }
        // The guard decides from them as the twin's pick does: every word
        // held picks the twin; a changed, short or missing one the base.
        let hold = ConstAssumptions::new(vec![ud(1, 1, 9)]).unwrap();
        assert!(Predicate::capture(&hold, |s| root_constants(&roots, s), |_, _| None).is_ok());
        let changed = ConstAssumptions::new(vec![ud(1, 0, 8)]).unwrap();
        assert_eq!(
            Predicate::capture(&changed, |s| root_constants(&roots, s), |_, _| None).err(),
            Some(Outcome::Mismatch)
        );
        let short = ConstAssumptions::new(vec![ud(1, 2, 0)]).unwrap();
        assert_eq!(Predicate::capture(&short, |s| root_constants(&roots, s), |_, _| None).err(), Some(Outcome::Unmapped));
        let table = ConstAssumptions::new(vec![ud(0, 0, 0)]).unwrap();
        assert_eq!(Predicate::capture(&table, |s| root_constants(&roots, s), |_, _| None).err(), Some(Outcome::Unmapped));
    }

    #[test]
    fn base_and_twin_swap_only_within_one_pipeline() {
        let (base, twin, other) = (0x100, 0x200, 0x300);
        // No twin: only the exact PSO counts as bound.
        assert!(!twin_pair_bound(base, base, None));
        assert!(!twin_pair_bound(other, base, None));
        // A twin: either of the pair is the PSO alone away.
        assert!(twin_pair_bound(base, base, Some(twin)));
        assert!(twin_pair_bound(twin, base, Some(twin)));
        assert!(!twin_pair_bound(other, base, Some(twin)));
        // Nothing bound yet (or forgotten): a full bind.
        assert!(!twin_pair_bound(0, base, Some(twin)));
    }

    #[test]
    fn provenance_only_narrows_replacements_proven_to_store_no_buffer() {
        let never = || -> Stores { panic!("a translation's flags are never re-classified") };
        // Never widened: a stage the translator proves store-free stays so.
        assert!(!narrowed_buffer_writes(false, true, || true, || Stores::Mixed));
        // A translation keeps its flags.
        assert!(narrowed_buffer_writes(true, false, || true, never));
        // Out of scope (switch off, or a W11 twin bound): conservative.
        assert!(narrowed_buffer_writes(true, true, || false, || Stores::ReadOnly));
        // In scope: read-only or image-only replacements write no buffer.
        assert!(!narrowed_buffer_writes(true, true, || true, || Stores::ReadOnly));
        assert!(!narrowed_buffer_writes(true, true, || true, || Stores::Image));
        assert!(narrowed_buffer_writes(true, true, || true, || Stores::Buffer));
        assert!(narrowed_buffer_writes(true, true, || true, || Stores::Mixed));
    }

    #[test]
    fn read_only_and_buffer_dispatches_keep_depth_twins_in_scope() {
        // The translator's own proof stands without asking further.
        assert!(keeps_twins(true, true, || panic!("not asked"), std::iter::empty()));
        // Out of scope: the conservative answer.
        assert!(!keeps_twins(false, true, || false, [Stores::ReadOnly].into_iter()));
        // In scope: every stage must store no image (and the switch be on).
        let on = crate::perf_flags::store_provenance();
        assert_eq!(keeps_twins(false, true, || true, [Stores::ReadOnly, Stores::Buffer].into_iter()), on);
        assert!(!keeps_twins(false, true, || true, [Stores::Buffer, Stores::Image].into_iter()));
        assert!(!keeps_twins(false, true, || true, [Stores::Mixed].into_iter()));
        // Without per-pair versioning only a stage that stores nothing does.
        assert_eq!(keeps_twins(false, false, || true, [Stores::ReadOnly].into_iter()), on);
        assert!(!keeps_twins(false, false, || true, [Stores::Buffer].into_iter()));
    }

    #[test]
    fn only_a_mesh_draw_whose_every_stage_stores_nothing_keeps_the_epoch() {
        use crate::pipeline::{Translated, cs_canon::shader, fixtures, host::Stage};
        use larp_shader::HwStage::{Ms, Ps};
        let stage = |stage, set: fn(&mut Translated)| {
            let mut t = fixtures::translation(shader(stage, 0));
            set(&mut t);
            fixtures::stage(t)
        };
        let reads = |s| stage(s, |_| ());
        assert!(!mesh_draw_moves_epoch(true, &[reads(Ms)]));
        assert!(!mesh_draw_moves_epoch(true, &[reads(Ms), reads(Ps)]));
        assert!(mesh_draw_moves_epoch(false, &[reads(Ms), reads(Ps)]), "with the switch off");
        let given_a_view = |s| {
            let mut stage = reads(s);
            stage.root_uavs.push((0, 0));
            stage
        };
        let stores: [(&str, &dyn Fn(_) -> Stage); 5] = [
            ("buffers", &|s| stage(s, |t| t.stores = true)),
            ("by address", &|s| stage(s, |t| t.stores_by_address = true)),
            ("images", &|s| stage(s, |t| t.stores_images = true)),
            ("what a replacement does", &|s| stage(s, |t| t.replaced = true)),
            ("through a root view", &given_a_view),
        ];
        for (what, storing) in stores {
            assert!(mesh_draw_moves_epoch(true, &[storing(Ms), reads(Ps)]), "the mesh stage stores {what}");
            assert!(mesh_draw_moves_epoch(true, &[reads(Ms), storing(Ps)]), "the pixel stage stores {what}");
        }
    }
}

#[cfg(test)]
mod split_tests {
    use windows::Win32::Graphics::Direct3D12::*;

    use super::split_extent;

    fn texture(width: u64, height: u32, slices: u16, samples: u32) -> D3D12_RESOURCE_DESC {
        D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: width,
            Height: height,
            DepthOrArraySize: slices,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
            ..Default::default()
        }
    }

    #[test]
    fn adaptive_split_reads_the_grid_only_from_a_plain_screen_texture() {
        assert_eq!(split_extent(&texture(3840, 2160, 1, 1)), Some((3840, 2160)));
        assert_eq!(split_extent(&texture(1920, 1080, 1, 1)), Some((1920, 1080)));
        // Arrays, multisampled, empty and over-limit textures say nothing.
        assert_eq!(split_extent(&texture(3840, 2160, 2, 1)), None);
        assert_eq!(split_extent(&texture(3840, 2160, 1, 4)), None);
        assert_eq!(split_extent(&texture(0, 2160, 1, 1)), None);
        assert_eq!(split_extent(&texture(u64::from(D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION) + 1, 2160, 1, 1)), None);
        let mut buffer = texture(3840, 1, 1, 1);
        buffer.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        assert_eq!(split_extent(&buffer), None);
        // A 4K gather grid needs four of the six parts.
        let (w, h) = split_extent(&texture(3840, 2160, 1, 1)).unwrap();
        let tiles = u64::from(w.div_ceil(16)) * u64::from(h.div_ceil(16));
        let groups = crate::indirect::gather_groups((w, h), (w.div_ceil(16), h.div_ceil(16)), tiles * 8);
        let parts = crate::indirect::active_parts(true, "2dc364df5d3278b8", Some([8, 4, 1]), |_| groups);
        assert_eq!(parts, 4);
        assert!(parts < crate::indirect::SPLIT);
    }
}
