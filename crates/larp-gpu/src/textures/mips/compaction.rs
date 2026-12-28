//! Heaps emptied by moving the last textures out of them.

use super::*;

pub(super) const COMPACT_MOST_TEXTURES: usize = 48;
/// Smaller preventive work slices when VRAM is healthy (under target, level 0),
/// keeping per-frame copy & descriptor-remake bursts off the frame-time tail.
pub(super) const COMPACT_CALM_BYTES: u64 = 8 << 20;
pub(super) const COMPACT_CALM_TEXTURES: usize = 12;
/// Sparse heaps per allocator page, and what a heap holds at most to be one
/// (thousandths of its size).
pub(super) const COMPACT_HEAPS: usize = 64;
pub(super) const SPARSE_MILLI: u64 = 500;
/// Relocations refused in a look before it ends (no room in fuller heaps).
pub(super) const COMPACT_MOST_REFUSED: u32 = 4;

/// Since the start: textures moved and their bytes, kept ones dropped from
/// sparse heaps, moves refused.
pub(super) static COMPACTED: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum CompactionMode {
    Off,
    UnderPressure,
    Always,
    Worker,
}

pub(super) fn compaction_mode(value: Option<&str>) -> CompactionMode {
    match value.map(str::trim) {
        Some("0") => CompactionMode::Off,
        Some(v) if v.eq_ignore_ascii_case("off") => CompactionMode::Off,
        Some("1") => CompactionMode::UnderPressure,
        Some(v) if v.eq_ignore_ascii_case("sync") => CompactionMode::UnderPressure,
        Some(v) if v.eq_ignore_ascii_case("always") => CompactionMode::Always,
        Some(v) if v.eq_ignore_ascii_case("worker") => CompactionMode::Worker,
        _ => CompactionMode::Worker,
    }
}

/// The subresources of a texture of `desc` with one plane; none for a format
/// of several planes (depth with stencil, video).
pub(super) fn single_plane_subresources(desc: &D3D12_RESOURCE_DESC) -> Option<u32> {
    use windows::Win32::Graphics::Dxgi::Common::*;
    const PLANES: [DXGI_FORMAT; 13] = [
        DXGI_FORMAT_R32G8X24_TYPELESS,
        DXGI_FORMAT_D32_FLOAT_S8X24_UINT,
        DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        DXGI_FORMAT_X32_TYPELESS_G8X24_UINT,
        DXGI_FORMAT_R24G8_TYPELESS,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_X24_TYPELESS_G8_UINT,
        DXGI_FORMAT_NV12,
        DXGI_FORMAT_P010,
        DXGI_FORMAT_P016,
        DXGI_FORMAT_420_OPAQUE,
        DXGI_FORMAT_NV11,
    ];
    if PLANES.contains(&desc.Format) || desc.SampleDesc.Count != 1 {
        return None;
    }
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize) };
    Some(u32::from(desc.MipLevels) * slices)
}

pub(super) fn current_compaction_mode() -> CompactionMode {
    static MODE: OnceLock<CompactionMode> = OnceLock::new();
    *MODE.get_or_init(|| compaction_mode(std::env::var("LARP_COMPACT_TEXTURES").ok().as_deref()))
}

// Same-thread supplements to texheap::sparse and texheap::relocate.
// Read immediately after the respective synchronous call. The shim
// returns owned values only, never pointers into its heap table.
unsafe extern "C" {
    pub(super) fn larp_d3d12ma_sparse_stats(pooled: *mut u64, taken: *mut u64, page: *mut u64, revisions: *mut u64, count: u64) -> i32;
    #[cfg(test)]
    pub(super) fn larp_d3d12ma_sparse_page(scan: u64, count: u64, cap: u64) -> u64;
    pub(super) fn larp_d3d12ma_last_refusal() -> u32;
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub(super) struct Pressure {
    pub(super) level: u32,
    pub(super) over_target: bool,
    pub(super) at_budget: bool,
}

pub(super) struct SparseHeaps {
    pub(super) ids: Vec<u64>,
    pub(super) page: usize,
    // Indexed by candidate rank. Changes whenever a piece in that
    // candidate's pool is allocated, moved or actually returned.
    pub(super) revisions: [u64; COMPACT_HEAPS],
    pub(super) pressure: Pressure,
}

/// A full walk of the handles takes MIPS even when every candidate is
/// pinned or already on the refusal list. Let two empty passes confirm
/// that before spacing out further walks of the same allocator state.
#[derive(Default)]
pub(super) struct QuietScan {
    pub(super) pools: Vec<(u64, u64)>,
    pub(super) counts: [u64; 4],
    pub(super) quiet: u8,
    pub(super) retry: u64,
}

impl QuietScan {
    pub(super) fn skip(&mut self, sparse: &SparseHeaps, frame: u64, counts: [u64; 4]) -> bool {
        let pools = sparse.ids.iter().copied().zip(sparse.revisions.iter().copied());
        // A refusal is activity too: keep the cursor moving through a
        // blocked prefix and never suppress consecutive driver retries.
        if self.counts != counts || !self.pools.iter().copied().eq(pools.clone()) {
            self.counts = counts;
            self.pools.clear();
            self.pools.extend(pools);
            self.quiet = 0;
        } else if self.quiet < 2 {
            self.quiet += 1;
        } else if frame < self.retry {
            return true;
        }
        // A handle can settle without a pool revision. Always revisit it.
        self.retry = frame.saturating_add(24);
        false
    }
}

pub(super) fn movable_pools(
    pooled: u64, taken: u64, block: u64, destination_free: u64, over: bool, budget: u64, spare: u64,
) -> bool {
    destination_free != 0 && crate::texheap::compaction_wanted(pooled, taken, block, over, budget, spare)
}

// Start preventive work earlier only on the worker. Preserve tighter
// thresholds for small budgets, upscalers and explicit synchronous mode.
pub(super) fn scan_threshold(mode: CompactionMode, budget: u64, placement: u64) -> u64 {
    if mode == CompactionMode::Worker && crate::texheap::compact_budget(budget) {
        placement.min(budget * 72 / 100)
    } else {
        placement
    }
}

// On a pressured card a half-full cutoff misses heaps just above half
// after a transition. Periodically let the worker drain these too. Keep
// regular passes so heaps in that band still serve as destinations for
// sparser sources (the shim partitions sources and destinations by cutoff).
pub(super) fn sparse_cutoff(mode: CompactionMode, budget: u64, pressure: bool, recovery: bool, frame: u64) -> u64 {
    // During spill recovery reuse the existing periodic pass on every
    // card. No extra scan or handles-lock acquisition within a pass.
    let drain = recovery || (pressure && crate::texheap::compact_budget(budget));
    if mode == CompactionMode::Worker && drain && frame.is_multiple_of(4) {
        625
    } else {
        SPARSE_MILLI
    }
}

/// Heap statistics take allocator locks. Check pressure first and sample
/// fragmentation without holding up streaming workers on the handles lock.
pub(super) fn sparse_heaps() -> Option<SparseHeaps> {
    let mode = current_compaction_mode();
    let always = match mode {
        CompactionMode::Off => return None,
        CompactionMode::Worker if SUBMITTING.get() => return None,
        CompactionMode::UnderPressure | CompactionMode::Worker => false,
        CompactionMode::Always => true,
    };
    let figures = crate::cardmem::figures().map(|f| {
        (f, scan_threshold(mode, f.budget, crate::cardmem::compaction_threshold(f)))
    });
    let budget = figures.map_or(0, |(f, _)| f.budget);
    let recovery = mode == CompactionMode::Worker && budget != 0 && crate::cardmem::recovering();
    let card_over = compaction_pressure(figures, always || recovery)?;
    let level = crate::cardmem::pressure_level();
    let cutoff = sparse_cutoff(mode, budget, card_over || level > 0, recovery, crate::frame::current());
    let idle = mode == CompactionMode::Worker && budget >= 10 << 30 && budget <= 16 << 30
        && !card_over && level == 0 && !recovery && crate::cardmem::idle_rollback();
    let (ids, free) = crate::texheap::sparse(cutoff, COMPACT_HEAPS, idle)?;
    if ids.is_empty() || free == 0 {
        return None;
    }
    let (mut pooled, mut taken, mut page) = (0, 0, 0);
    let mut revisions = [0; COMPACT_HEAPS];
    // SAFETY: sparse returns at most COMPACT_HEAPS ids. The shim checks
    // its own capacity before copying one revision per returned id.
    let ok = unsafe { larp_d3d12ma_sparse_stats(&mut pooled, &mut taken, &mut page, revisions.as_mut_ptr(), ids.len() as u64) };
    // Use the same budget sample for the scan and the slack gate.
    let spare = figures.map_or(0, |(f, _)| f.spare());
    if ok == 0 || !movable_pools(pooled, taken, crate::texheap::block(), free, card_over, budget, spare) {
        return None;
    }
    let pressure = Pressure {
        level,
        over_target: card_over,
        at_budget: figures.is_some_and(|(f, _)| f.budget != 0 && f.used >= f.budget),
    };
    let sparse = SparseHeaps { ids, page: page as usize, revisions, pressure };
    if mode == CompactionMode::Worker && budget > 12 << 30 {
        thread_local! {
            static SCAN: std::cell::RefCell<QuietScan> = std::cell::RefCell::default();
        }
        // No backoff in recovery, under pressure or across allocator
        // pages. Only the worker has this history, with no resource holds.
        let skip = SCAN.with_borrow_mut(|scan| {
            if recovery || pressure != Pressure::default() || page != 0 || sparse.ids.len() == COMPACT_HEAPS {
                scan.pools.clear();
                return false;
            }
            scan.skip(&sparse, crate::frame::current(), compacted())
        });
        if skip {
            return None;
        }
    }
    Some(sparse)
}

/// Arkenoz's VODKA #1008 moves the scan earlier. Only crossing the actual
/// target relaxes the allocator's fragmentation requirement.
pub(super) fn compaction_pressure(figures: Option<(crate::cardmem::Figures, u64)>, always: bool) -> Option<bool> {
    match figures {
        Some((f, threshold)) if f.budget != 0 && (always || f.used > threshold) => Some(f.used > f.target()),
        _ if always => Some(false),
        _ => None,
    }
}

/// The compaction since the start (the budget's line, `crate::cardmem`):
/// textures moved, their bytes, kept textures dropped from sparse heaps,
/// moves refused for room.
pub(crate) fn compacted() -> [u64; 4] {
    std::array::from_fn(|i| COMPACTED[i].load(Relaxed))
}

/// Diagnostics builds with `LARP_KEPT_CHECK=1` (read once): a change
/// answered from the store is still read and detiled as before, and the
/// hash of each piece it detiles is compared with the hash of what filled
/// the found texture there ([`Stored::hashes`], made at its fill and
/// carried through the card copies of the levels a change keeps). The
/// found texture is the one shown all the same.
pub(super) fn kept_check() -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("LARP_KEPT_CHECK").is_some_and(|v| v == "1"))
    }
    #[cfg(not(feature = "diagnostics"))]
    false
}

/// How many differences [`compare`] says, each with its piece.
pub(super) const DIFFERENCES_SAID: u64 = 8;
pub(super) static DIFFERENCES: AtomicU64 = AtomicU64::new(0);

/// The pieces a read for the check detiled (`hashes`) against what filled
/// the found texture: counted compared and different, the first few said.
pub(super) fn compare(check: &Check, handle: u64, hashes: &[((u32, u32), u64)]) {
    for &((level, slice), hash) in hashes {
        let Some(&(expected, kind, shifted)) = check.expected.as_ref().and_then(|e| e.get(&(level, slice))) else {
            add(CHECK_UNCOMPARED, 1);
            continue;
        };
        add(CHECK_COMPARED, 1);
        if expected == hash {
            continue;
        }
        add(CHECK_DIFFERENT, 1);
        let what = || {
            format!(
                "{:?}: level {level} slice {slice} read by handle {handle:#x} ({:?}, shifted {}) differs from what filled \
                 the found texture there (read by a handle {kind:?}, shifted {shifted})",
                check.name, check.kind, check.shifted
            )
        };
        if DIFFERENCES.fetch_add(1, Relaxed) < DIFFERENCES_SAID {
            tracing::debug!("kept mip textures: the check: {}", what());
        }
        premise(KEPT_DIFFERENT, what);
    }
}

// ---------------------------------------------------------------------------
// Loaded handles.

/// A loaded texture at its place (`tex_init_loaded_q`, replaced whole in
/// the front end): what [`hand_out_loaded`] takes.
#[derive(Clone, Copy, Debug)]
pub struct Loaded {
    /// The title's texture object (its address: a name for the
    /// diagnostics).
    pub texture: usize,
    /// The console description as it stands when the title creates the
    /// texture's resource (the level count cut to what its bytes hold).
    pub desc: [u32; 14],
    /// The texture's bytes in title memory, whole there (a resource's
    /// chunks are read before its place), and their size.
    pub memory: usize,
    pub size: u64,
    /// Maximum prefix the title's CPU row reader can address for this width.
    pub row_prefix_len: usize,
}
