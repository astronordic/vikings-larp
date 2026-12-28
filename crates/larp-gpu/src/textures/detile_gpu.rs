//! GPU detiling of addressable, non-XOR streamed block-compressed mips.

use larp_formats::texture::{Dimension, Layout, Swizzle};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::sync::{Arc, Mutex};
use windows::core::{Interface, s};
use windows::Win32::Graphics::Direct3D12::*;

use crate::hostmem::Pool;

const SHADER: &str = r#"
cbuffer Params : register(b0) {
    uint width, height, row_pitch, bpe;
    uint block_w_log2, block_h_log2, blocks_per_row, block_bytes;
    uint x0, x1, x2, x3, x4, x5, x6, x7;
    uint y0, y1, y2, y3, y4, y5, y6, y7;
};
ByteAddressBuffer tiled : register(t0);
RWByteAddressBuffer out_bytes : register(u0);
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint x = id.x, y = id.y;
    if (x >= width || y >= height) return;
    uint src = (((y >> block_h_log2) * blocks_per_row) + (x >> block_w_log2)) * block_bytes;
    src |= ((x & 1) != 0 ? x0 : 0) | ((x & 2) != 0 ? x1 : 0);
    src |= ((x & 4) != 0 ? x2 : 0) | ((x & 8) != 0 ? x3 : 0);
    src |= ((x & 16) != 0 ? x4 : 0) | ((x & 32) != 0 ? x5 : 0);
    src |= ((x & 64) != 0 ? x6 : 0) | ((x & 128) != 0 ? x7 : 0);
    src |= ((y & 1) != 0 ? y0 : 0) | ((y & 2) != 0 ? y1 : 0);
    src |= ((y & 4) != 0 ? y2 : 0) | ((y & 8) != 0 ? y3 : 0);
    src |= ((y & 16) != 0 ? y4 : 0) | ((y & 32) != 0 ? y5 : 0);
    src |= ((y & 64) != 0 ? y6 : 0) | ((y & 128) != 0 ? y7 : 0);
    uint dst = y * row_pitch + x * bpe;
    if (bpe == 8) out_bytes.Store2(dst, tiled.Load2(src));
    else out_bytes.Store4(dst, tiled.Load4(src));
}
"#;

struct Pass {
    root: ID3D12RootSignature,
    pipeline: ID3D12PipelineState,
}

static PASS: OnceLock<Option<Pass>> = OnceLock::new();

/// A scratch buffer is reused only after every command holding it finishes.
/// 16 MiB fits up to 4096x4096 BC7 mips without falling back to CPU detile.
const SCRATCH_BYTES: u64 = 16 * 1024 * 1024;
struct Scratch<T> {
    buffer: T,
    used: AtomicU64,
    frame: AtomicU64,
    idle_since: AtomicU64,
}
// A burst of high-detail textures used to allocate an unlimited number of
// default-heap buffers on storage workers, then release them on the next
// burst. Driver work there can block command recording for hundreds of ms.
// Keep a bounded, VRAM-aware reusable pool placed in `crate::heaps::Kind::Card`
// so burst capacity scales without WDDM creation/teardown stalls, and idle
// excess arenas return cleanly to the card buffer heap. Overflow is detiled on
// the requesting CPU worker, which already has the complete source data.
const SCRATCH_ARENAS_MAX: usize = 4;
const SCRATCH_ARENAS_TIGHT: usize = 3;
const SCRATCH_IDLE_MS: u64 = 2_000;
/// With this much card memory left under the budget the pool grows to
/// [`SCRATCH_ARENAS_AMPLE`] (`LARP_GPU_DETILE_SCRATCH_AMPLE`, default on).
/// Four arenas (64 MiB) were all in flight across the frames a burst of
/// streamed levels spans (and the mip uploads a drain holds back keep
/// theirs a drain or two longer, `crate::mips::take`): every level past
/// them was detiled on the CPU on the storage worker instead. Idle arenas
/// past the two warm ones go after [`SCRATCH_IDLE_MS`] (`trim_idle`).
const AMPLE_HEADROOM: u64 = 4 << 30;
const SCRATCH_ARENAS_AMPLE: usize = 8;

struct ScratchPool<T> {
    arenas: Vec<Arc<Scratch<T>>>,
    /// Arenas being made outside the lock.
    creating: usize,
}

impl<T> ScratchPool<T> {
    const fn new() -> Self {
        Self {
            arenas: Vec::new(),
            creating: 0,
        }
    }
}

static SCRATCH: Mutex<ScratchPool<ID3D12Resource>> = Mutex::new(ScratchPool::new());

/// Whether the pool grows with ample card memory, and workers short of
/// room make arenas side by side up to the limit, rather than detile on the
/// CPU while one is made (`LARP_GPU_DETILE_SCRATCH_AMPLE`; `0`/`off`: at
/// most [`SCRATCH_ARENAS_MAX`], one made at a time, as before).
fn ample_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool(&ON, "LARP_GPU_DETILE_SCRATCH_AMPLE", "GPU detile scratch grows with ample card memory")
}

#[cfg(test)]
fn arena_limit_for(tight: bool, figures: Option<(crate::cardmem::Figures, u64)>) -> usize {
    arena_limit_with(tight, figures, false)
}

fn arena_limit_with(tight: bool, figures: Option<(crate::cardmem::Figures, u64)>, ample: bool) -> usize {
    match figures {
        Some((f, _)) if f.over_budget() => 1,
        Some((f, _)) if ample && f.budget != 0 && f.budget - f.used >= AMPLE_HEADROOM => SCRATCH_ARENAS_AMPLE,
        Some((f, _)) if f.budget != 0 && f.used > f.target() => {
            if tight { 1 } else { 2 }
        }
        Some((f, threshold)) if tight && f.budget != 0 && f.used > threshold => 2,
        _ => {
            if tight {
                SCRATCH_ARENAS_TIGHT
            } else {
                SCRATCH_ARENAS_MAX
            }
        }
    }
}

fn current_arena_limit() -> usize {
    let tight = crate::cardmem::tight_budget();
    let figures = crate::cardmem::figures().map(|f| (f, crate::cardmem::compaction_threshold(f)));
    arena_limit_with(tight, figures, ample_on())
}

fn output_buffer(
    bytes: u64,
    make: impl FnOnce(u64) -> Option<ID3D12Resource>,
) -> Option<(ID3D12Resource, u64, Arc<Scratch<ID3D12Resource>>)> {
    output_buffer_with(
        &SCRATCH,
        bytes,
        crate::frame::current(),
        current_arena_limit(),
        if ample_on() { usize::MAX } else { 1 },
        make,
    )
}

#[cfg(test)]
fn output_buffer_in<T: Clone>(
    scratch: &Mutex<ScratchPool<T>>,
    bytes: u64,
    frame: u64,
    limit: usize,
    make: impl FnOnce(u64) -> Option<T>,
) -> Option<(T, u64, Arc<Scratch<T>>)> {
    output_buffer_with(scratch, bytes, frame, limit, 1, make)
}

/// `makers`: the most arenas made side by side ([`ample_on`]).
fn output_buffer_with<T: Clone>(
    scratch: &Mutex<ScratchPool<T>>,
    bytes: u64,
    frame: u64,
    limit: usize,
    makers: usize,
    make: impl FnOnce(u64) -> Option<T>,
) -> Option<(T, u64, Arc<Scratch<T>>)> {
    let len = bytes.checked_next_multiple_of(512)?;
    if len == 0 || len > SCRATCH_BYTES {
        return None;
    }
    let mut pool = scratch.lock().unwrap_or_else(|e| e.into_inner());
    // 1. Pack into an already-active arena from the same frame so same-frame
    //    mips share one retire hold and minimize state transitions.
    for arena in &pool.arenas {
        if Arc::strong_count(arena) > 1 && arena.frame.load(Ordering::Relaxed) == frame {
            let at = arena.used.load(Ordering::Relaxed);
            if at + len <= SCRATCH_BYTES {
                arena.used.store(at + len, Ordering::Relaxed);
                arena.idle_since.store(0, Ordering::Relaxed);
                return Some((arena.buffer.clone(), at, arena.clone()));
            }
        }
    }
    // 2. Prefer a retired idle arena over re-pinning an older in-flight arena.
    //    The pool is the only owner once all submitted work has retired; only
    //    this lock can hand out a new reservation on an idle arena.
    for arena in &pool.arenas {
        if Arc::strong_count(arena) == 1 {
            arena.used.store(len, Ordering::Relaxed);
            arena.frame.store(frame, Ordering::Relaxed);
            arena.idle_since.store(0, Ordering::Relaxed);
            return Some((arena.buffer.clone(), 0, arena.clone()));
        }
    }
    // 3. Grow up to the current VRAM-aware burst limit without holding the lock.
    if pool.creating < makers && pool.arenas.len() + pool.creating < limit {
        pool.creating += 1;
        drop(pool);
        let buffer = make(SCRATCH_BYTES);
        let mut pool = scratch.lock().unwrap_or_else(|e| e.into_inner());
        pool.creating -= 1;
        let arena = Arc::new(Scratch {
            buffer: buffer?,
            used: AtomicU64::new(len),
            frame: AtomicU64::new(frame),
            idle_since: AtomicU64::new(0),
        });
        pool.arenas.push(arena.clone());
        return Some((arena.buffer.clone(), 0, arena));
    }
    // 4. Pool is at its limit (or another thread is growing it). Only share an
    //    older-frame in-flight arena while it is under half full so nearly-full
    //    arenas drain on the next GPU fence instead of being perpetually
    //    re-pinned by small mips.
    for arena in &pool.arenas {
        let at = if Arc::strong_count(arena) == 1 {
            0
        } else {
            arena.used.load(Ordering::Relaxed)
        };
        if at < SCRATCH_BYTES / 2 && at + len <= SCRATCH_BYTES {
            arena.used.store(at + len, Ordering::Relaxed);
            arena.frame.store(frame, Ordering::Relaxed);
            arena.idle_since.store(0, Ordering::Relaxed);
            return Some((arena.buffer.clone(), at, arena.clone()));
        }
    }
    None
}

fn warm_arenas(limit: usize, over_budget: bool) -> usize {
    if over_budget { 0 } else if limit == SCRATCH_ARENAS_AMPLE { 2 } else { 1 }
}

/// Releases idle scratch arenas beyond the warm reserve (or all idle arenas
/// when VRAM is over budget). Called periodically off the hot streaming path.
pub(crate) fn trim_idle() {
    let figures = crate::cardmem::figures();
    let over_budget = figures.is_some_and(|f| f.over_budget());
    let limit = current_arena_limit();
    let keep = warm_arenas(limit, over_budget);
    let dropped = trim_idle_in(&SCRATCH, crate::host::now_ms(), limit, keep, SCRATCH_IDLE_MS);
    drop(dropped);
}

fn trim_idle_in<T>(
    scratch: &Mutex<ScratchPool<T>>,
    now_ms: u64,
    limit: usize,
    keep: usize,
    idle_ms: u64,
) -> Vec<Arc<Scratch<T>>> {
    let mut dropped = Vec::new();
    let mut pool = scratch.lock().unwrap_or_else(|e| e.into_inner());
    let mut kept_idle = 0usize;
    let mut total_remaining = pool.arenas.len();
    let stamp = now_ms.max(1);
    pool.arenas.retain(|arena| {
        if Arc::strong_count(arena) > 1 {
            arena.idle_since.store(0, Ordering::Relaxed);
            return true;
        }
        let since = arena.idle_since.load(Ordering::Relaxed);
        if since == 0 {
            arena.idle_since.store(stamp, Ordering::Relaxed);
        }
        let over_limit = total_remaining > limit;
        let expired = since != 0 && stamp.saturating_sub(since) >= idle_ms;
        if keep == 0 || over_limit || (kept_idle >= keep && expired) {
            total_remaining -= 1;
            dropped.push(arena.clone());
            return false;
        }
        kept_idle += 1;
        true
    });
    dropped
}

fn pass() -> Option<&'static Pass> {
    PASS.get_or_init(|| {
        let made = make_pass();
        if let Err(e) = &made {
            tracing::warn!(error = %e, "GPU mip detile unavailable; using CPU detile");
        }
        made.ok()
    })
    .as_ref()
}

fn make_pass() -> windows::core::Result<Pass> {
    let host = crate::host::host().ok_or_else(windows::core::Error::empty)?;
    make_pass_for(&host.device)
}

fn make_pass_for(device: &ID3D12Device) -> windows::core::Result<Pass> {
    let params = [
        crate::host::root_param_constants(0, 24),
        crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
        crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
    ];
    let root = crate::host::root_signature_from_params(device, &params)?;
    // SAFETY: the descriptions and compiled bytes live through their calls.
    unsafe {
        let code = crate::host::compile(SHADER, s!("main"), s!("cs_5_1"))?;
        let pipeline = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE {
                pShaderBytecode: code.as_ptr().cast(),
                BytecodeLength: code.len(),
            },
            ..Default::default()
        })?;
        Ok(Pass { root, pipeline })
    }
}

/// CPU detiling is the default. Opt into the compute path and its scratch
/// arenas with `LARP_GPU_DETILE=1` (or `on`, `true`, `yes`). Read once.
/// The internal FXC helper has no effect on title shader-cache keys.
pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| gpu_detile_requested(std::env::var("LARP_GPU_DETILE").ok().as_deref()))
}

fn gpu_detile_requested(value: Option<&str>) -> bool {
    value.is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
}

fn make_scratch(size: u64) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    crate::heaps::buffer(
        &host.device,
        crate::heaps::Kind::Card,
        Pool::Streamed,
        size,
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
    )
    .or_else(|| host.uav_buffer(Pool::Streamed, size))
}

/// Call after gameplay host initialization. A full-size reservation cannot
/// consume space in an active arena. Dropping it leaves the whole arena idle.
pub(crate) fn prewarm() {
    if !enabled() || crate::cardmem::figures().is_some_and(|f| f.over_budget()) || pass().is_none() {
        return;
    }
    drop(output_buffer_with(&SCRATCH, SCRATCH_BYTES, crate::frame::current(), 1, 1, make_scratch));
}

/// The source upload and scratch output must live until the mip send finishes.
#[derive(Clone)]
pub(crate) struct Prepared {
    pub raw: ID3D12Resource,
    pub raw_at: u64,
    pub output: ID3D12Resource,
    output_end: u64,
    _scratch: Arc<Scratch<ID3D12Resource>>,
    pub footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    params: [u32; 24],
}

impl Prepared {
    pub(crate) fn scratch_hold(&self) -> impl Send + 'static {
        self._scratch.clone()
    }
}

// SAFETY: D3D12 resources are free-threaded; the source mapping is copied before publication.
unsafe impl Send for Prepared {}

pub(crate) fn prepare(
    layout: &Layout,
    mip: u32,
    source: &[u8],
    mut footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    output_bytes: u64,
) -> Option<Prepared> {
    if !enabled() || !supports(layout, mip) || pass().is_none() || source.len() > u32::MAX as usize {
        return None;
    }
    let params = parameters(layout, mip, footprint.Footprint.RowPitch)?;
    // The last row may omit trailing pitch padding. Check the shader's
    // actual stores against the same footprint we reserve and later copy.
    let row = u64::from(params[0]) * u64::from(params[3]);
    let pitch = u64::from(params[2]);
    let last = u64::from(params[1].checked_sub(1)?) * pitch;
    if row > pitch || last.checked_add(row)? > output_bytes {
        return None;
    }
    let (output, output_at, scratch) = output_buffer(output_bytes, make_scratch)?;
    let (raw, raw_at, data) = crate::texevents::upload_memory(source.len() as u64)?;
    // SAFETY: upload_memory maps at least source.len() writable bytes at data.
    unsafe { std::ptr::copy_nonoverlapping(source.as_ptr(), data, source.len()) };
    footprint.Offset = output_at;
    Some(Prepared {
        raw,
        raw_at,
        output,
        output_end: output_at + output_bytes,
        _scratch: scratch,
        footprint,
        params,
    })
}

fn parameters(layout: &Layout, mip: u32, row_pitch: u32) -> Option<[u32; 24]> {
    if !supports(layout, mip) {
        return None;
    }
    let m = &layout.mips[mip as usize];
    let base = layout.offset(mip, 0, 0, 0).ok()?;
    let mut params = [0u32; 24];
    params[..8].copy_from_slice(&[
        m.width,
        m.height,
        row_pitch,
        layout.desc.element_bytes,
        layout.block[0].trailing_zeros(),
        layout.block[1].trailing_zeros(),
        m.pitch / layout.block[0],
        layout.alignment.try_into().ok()?,
    ]);
    for bit in 0..8 {
        let x = 1 << bit;
        if x < m.width.min(layout.block[0]) {
            params[8 + bit] = (layout.offset(mip, x, 0, 0).ok()? - base).try_into().ok()?;
        }
        if x < m.height.min(layout.block[1]) {
            params[16 + bit] = (layout.offset(mip, 0, x, 0).ok()? - base).try_into().ok()?;
        }
    }
    Some(params)
}

// Runtime recording only, outside the manifest's LARP_ inputs.
fn batch_setting(value: Option<&str>) -> bool {
    !value.is_some_and(|v| ["0", "off", "false", "no"].iter().any(|s| v.trim().eq_ignore_ascii_case(s)))
}

fn batch_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| batch_setting(std::env::var("VODKA_BATCH_DETILE").ok().as_deref()))
}

enum Command<'a, O, D> {
    Transition(&'a [&'a D], D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES),
    BindPass,
    Dispatch(&'a D),
    Copy(&'a O),
}

/// Only detile dispatches move. They read immutable upload bytes and write
/// private scratch. All texture operations stay in the original wave order.
fn schedule_wave<'a, O, D: 'a>(
    ops: &'a [O],
    batch: bool,
    detile: impl Fn(&'a O) -> Option<&'a D>,
    region: impl Fn(&D) -> (usize, u64, u64),
    mut emit: impl FnMut(Command<'_, O, D>),
) {
    use Command::*;
    let common = D3D12_RESOURCE_STATE_COMMON;
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
    if batch && ops.len() > 1 {
        let mut arenas = smallvec::SmallVec::<[&D; SCRATCH_ARENAS_MAX]>::new();
        let mut spans = smallvec::SmallVec::<[(usize, u64, u64); 16]>::new();
        for d in ops.iter().filter_map(&detile) {
            let span = region(d);
            if !arenas.iter().any(|a| region(a).0 == span.0) {
                arenas.push(d);
            }
            spans.push(span);
        }
        // Allocation and queue order can differ across producers. Sort only
        // metadata, never the ops. Adjacent half-open ranges are independent.
        if arenas.is_empty() {
            for op in ops {
                emit(Copy(op));
            }
            return;
        }
        spans.sort_unstable();
        if spans
            .windows(2)
            .all(|w| w[0].0 != w[1].0 || w[0].2 <= w[1].1)
        {
            emit(Transition(&arenas, common, uav));
            emit(BindPass);
            for d in ops.iter().filter_map(&detile) {
                emit(Dispatch(d));
            }
            emit(Transition(&arenas, uav, source));
            for op in ops {
                emit(Copy(op));
            }
            emit(Transition(&arenas, source, common));
            return;
        }
    }
    // A reused reservation must be copied before another dispatch writes it.
    // Texture copies and transitions leave the compute pass bound.
    let mut bound_pass = false;
    for op in ops {
        if let Some(d) = detile(op) {
            emit(Transition(&[d], common, uav));
            if !bound_pass {
                emit(BindPass);
                bound_pass = true;
            }
            emit(Dispatch(d));
            emit(Transition(&[d], uav, source));
            emit(Copy(op));
            emit(Transition(&[d], source, common));
        } else {
            emit(Copy(op));
        }
    }
}

/// Record a destination-compatible wave, returning every arena to COMMON.
///
/// # Safety
///
/// The caller provides an open graphics list, retains resources through
/// execution and records only the corresponding texture copies in `copy`.
pub(crate) unsafe fn record_wave<'a, O>(
    list: &ID3D12GraphicsCommandList,
    ops: &'a [O],
    detile: impl Fn(&'a O) -> Option<&'a Prepared>,
    copy: impl FnMut(&O),
) {
    // Every Prepared already initialized PASS. CPU-only waves must never
    // trigger shader compilation, even when GPU detiling is disabled.
    let pass = PASS.get().and_then(Option::as_ref);
    // SAFETY: forward the caller's open list, resource holds and copy contract.
    unsafe { record_wave_with(pass, list, ops, batch_enabled(), detile, copy) };
}

// SAFETY: same list and resource contract as record_wave. The test supplies
// its own device's pass instead of modifying the process-global one.
unsafe fn record_wave_with<'a, O>(
    pass: Option<&Pass>,
    list: &ID3D12GraphicsCommandList,
    ops: &'a [O],
    batch: bool,
    detile: impl Fn(&'a O) -> Option<&'a Prepared>,
    mut copy: impl FnMut(&O),
) {
    schedule_wave(
        ops,
        batch,
        detile,
        |d| (d.output.as_raw() as usize, d.footprint.Offset, d.output_end),
        |command| match command {
            Command::Transition(arenas, before, after) => {
                let barriers: smallvec::SmallVec<[_; SCRATCH_ARENAS_MAX]> = arenas
                    .iter()
                    .map(|d| crate::host::transition(&d.output, before, after))
                    .collect();
                // SAFETY: the caller holds each arena through submission.
                unsafe { list.ResourceBarrier(&barriers) };
            }
            Command::BindPass => {
                let pass = pass.expect("prepared detile pass");
                // SAFETY: prepare initialized this pass for the open list's device.
                unsafe {
                    list.SetComputeRootSignature(&pass.root);
                    list.SetPipelineState(&pass.pipeline);
                }
            }
            Command::Dispatch(d) => {
                // SAFETY: the wave bound the pass and prepare reserved this UAV range.
                unsafe { dispatch(list, d) };
            }
            Command::Copy(op) => copy(op),
        },
    );
}

// SAFETY: caller supplies an open list and keeps prepared resources alive through execution.
unsafe fn dispatch(list: &ID3D12GraphicsCommandList, prepared: &Prepared) {
    // SAFETY: the list is open, the resources live through the submission, and
    // prepare established row, source, and output bounds.
    unsafe {
        list.SetComputeRoot32BitConstants(0, 24, prepared.params.as_ptr().cast(), 0);
        list.SetComputeRootShaderResourceView(
            1,
            prepared.raw.GetGPUVirtualAddress() + prepared.raw_at,
        );
        list.SetComputeRootUnorderedAccessView(
            2,
            prepared.output.GetGPUVirtualAddress() + prepared.footprint.Offset,
        );
        list.Dispatch(prepared.params[0].div_ceil(64), prepared.params[1], 1);
    }
}

/// Only layouts whose addresses the format library can calculate are eligible.
/// The caller retains the CPU detile path for every other layout.
pub(crate) fn supports(layout: &Layout, mip: u32) -> bool {
    let d = &layout.desc;
    let Some(m) = layout.mips.get(mip as usize) else {
        return false;
    };
    d.dimension == Dimension::Tex2d
        && d.depth == 1
        && !layout.thick
        && d.samples == 1
        && d.block == 4
        && matches!(d.element_bytes, 8 | 16)
        && d.swizzle != Swizzle::LINEAR
        && !d.swizzle.xor()
        && layout.addressable()
        && m.tail.is_none()
        && u64::from(m.width) * u64::from(m.height) * u64::from(d.element_bytes) >= 64 * 1024
        && u64::from(m.pitch) * u64::from(m.rows) * u64::from(d.element_bytes) >= 64 * 1024
}

#[cfg(test)]
mod tests;
