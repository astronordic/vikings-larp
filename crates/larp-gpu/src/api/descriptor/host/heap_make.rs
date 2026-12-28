//! A heap's host side, made with null descriptors.

use super::*;

/// Buffer views left null because the host would refuse them
/// ([`buffer_view_ok`]), since the start.
pub(crate) static REFUSED_VIEWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the host device is gone, and why (the first time it is asked
/// after that): for passes that make many views, to name the one that did
/// it.
pub(crate) fn device_removed() -> Option<String> {
    let host = host()?;
    // SAFETY: a plain query.
    let reason = unsafe { host.device.GetDeviceRemovedReason() };
    reason.err().map(|e| e.to_string())
}

/// Writes of title view-heap slots with a placed texture view and with a
/// view of a texture object, since the start (diagnostic counts).
pub(crate) static PLACED_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
pub(crate) static OBJECT_TEXTURE_SLOTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Slots of a view heap the title gave back to its pool
/// ([`HostHeap::buffer_slot_freed`]), and those of them that held a buffer
/// view, since the last frame-rate line.
pub(crate) static FREED_SLOTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Bytes per element of a buffer view, as the console's descriptor holds
/// them for indexed reads (structured: the stride; raw: 1, the index is the
/// byte; typed: the format's); `None` if `view` is not a buffer view.
pub(super) fn view_elements(view: &View) -> Option<(u32, bool, u32)> {
    const BUFFER: u32 = 1;
    let (words, unordered): (&[u32; 10], bool) = match view {
        View::Shader(_, Some(d)) if d[1] == BUFFER => (d, false),
        View::Unordered(_, _, Some(d)) if d[1] == BUFFER => (d, true),
        View::Placed(unordered, resource, d) if resource[0] == BUFFER => {
            (d[..10].try_into().ok()?, *unordered)
        }
        _ => return None,
    };
    // SAFETY: buffer views' union members.
    let (stride, raw, format) = unsafe {
        if unordered {
            let d = uav_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_UAV_FLAG_RAW.0 != 0, d.Format)
        } else {
            let d = srv_desc(words);
            let b = d.Anonymous.Buffer;
            (b.StructureByteStride, b.Flags.0 & D3D12_BUFFER_SRV_FLAG_RAW.0 != 0, d.Format)
        }
    };
    Some((stride, raw, format.0 as u32))
}

pub(super) fn stride_from_elements(elements: Option<(u32, bool, u32)>) -> Option<u32> {
    let (stride, raw, format) = elements?;
    Some(if stride > 0 {
        stride
    } else if raw {
        1
    } else {
        crate::resource::element(format).map_or(0, |(bytes, _)| bytes as u32)
    })
}

pub(super) fn kind_from_elements(elements: Option<(u32, bool, u32)>) -> u32 {
    use larp_shader::emit::{VIEW_INTEGER, VIEW_SIGNED};
    match elements {
        Some((0, false, 3 | 7 | 12 | 17 | 25 | 30 | 36 | 42 | 50 | 57 | 62)) => VIEW_INTEGER,
        Some((0, false, 4 | 8 | 14 | 18 | 32 | 38 | 43 | 52 | 59 | 64)) => VIEW_INTEGER | VIEW_SIGNED,
        _ => 0,
    }
}

#[cfg(test)]
pub(super) fn view_stride(view: &View) -> Option<u32> {
    stride_from_elements(view_elements(view))
}

pub(super) fn stride_word(stride: Option<u32>, kind: u32) -> u32 {
    stride.map_or(0, |bytes| bytes | kind)
}

#[cfg(test)]
pub(super) fn view_kind(view: &View) -> u32 {
    kind_from_elements(view_elements(view))
}

/// Host heaps' GPU ranges (start, bytes, bytes per slot, sampler), for
/// device-removed reports: a shader indexing a heap past its end faults.
pub(super) type RangeInfo = (u64, u64, u64, bool);
pub(super) static GPU_RANGES: Mutex<Vec<RangeInfo>> = Mutex::new(Vec::new());

/// One registration per HostHeap, even if two devices report the same range.
pub(super) struct GpuRange(pub(super) RangeInfo);

impl GpuRange {
    pub(super) fn register(gpu: u64, size: u32, step: u32, sampler: bool) -> Self {
        let range = (gpu, u64::from(size) * u64::from(step), u64::from(step), sampler);
        GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner()).push(range);
        Self(range)
    }
}

impl Drop for GpuRange {
    fn drop(&mut self) {
        let mut ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = ranges.iter().position(|r| *r == self.0) {
            ranges.swap_remove(i);
        }
    }
}

/// For device-removed reports: where host GPU address `va` lies against
/// the host descriptor heaps.
pub(crate) fn near_heaps(va: u64) -> String {
    let ranges = GPU_RANGES.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    for &(start, bytes, step, sampler) in ranges.iter() {
        let kind = if sampler { "sampler" } else { "view" };
        let place = if va < start {
            format!("{:#x} below", start - va)
        } else if va < start + bytes {
            format!("inside, slot {}", (va - start) / step)
        } else {
            format!("{:#x} past its end (slot {})", va - start - bytes, (va - start) / step)
        };
        text.push_str(&format!("; {kind} heap {start:#x}+{bytes:#x}: {place}"));
    }
    text
}

/// The host's limit for shader-visible view heaps on resource binding
/// tiers 1 and 2; tier 3 hardware may take more.
pub(super) const PORTABLE_VIEWS: u32 = 1_000_000;

/// The size of every host view heap on a host that takes more than
/// [`PORTABLE_VIEWS`]: the title's heap (a little over 1,000,000
/// views in the retail game) plus the lists' slots ([`SINGLES`],
/// [`STAGED`]) fits, and the last slot is the null slot every view index at
/// or past it reads.
pub(super) const UNCAPPED_VIEWS: u32 = 1 << 21;

/// Picks, once, the null slot at the end of every host view heap and tells
/// the translator now (`set_view_heap_limit`) instead of when the title's
/// heap is made: a shader keeps the limit it was translated with, and the
/// title makes 25 pipelines (their shaders translated at once) before it
/// makes its view heap. Called before a shader is translated and before a
/// view heap is made.
///
/// Every host clamps: a view index past the heap hung the GPU. A compute
/// program reads view slot 16,777,088 (0xffff80) on entering the world.
pub(crate) fn probe_view_limit() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // WARP validates against its own translation settings. Opening a
        // gameplay device here would silently switch to hardware limits.
        if crate::shader_cache::offline_warp() {
            return;
        }
        let Some(host) = host() else { return };
        let fits = |count: u32| {
            // SAFETY: plain heap creation; the heap is released at once.
            let made: windows::core::Result<ID3D12DescriptorHeap> = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            made.is_ok()
        };
        let views = if fits(UNCAPPED_VIEWS) {
            UNCAPPED_VIEWS
        } else {
            PORTABLE_VIEWS
        };
        tracing::info!(
            views,
            "host view heaps: hold {views} views, view indices are clamped to the null slot at the end from the first \
             shader on"
        );
        larp_shader::emit::set_view_heap_limit(views - 1);
        let end = title_end(views);
        tracing::debug!(
            title_slots = end,
            "descriptor tables as lists of view slots: the title's slots end at {end}, a null slot; {SINGLES} single \
             slots and {STAGED} staged views follow"
        );
        larp_shader::emit::set_view_title_limit(end);
    });
}

/// Keep the title clamp and raw heap-view index baked into shaders fixed.
/// Only the split inside this reservation is private to the host. Promoted
/// descriptor bundles need contiguous runs and cannot fall back to staging,
/// while an unstaged view can still be made in a list's own slots.
pub(super) const LIST_SLOTS: u32 = (1 << 17) + (1 << 18);

/// The dynamic slots of a view heap: promoted bundles, single slots for
/// constants and unstaged views, the views of scratch chunks, the root
/// UAVs' one-view tables and the runs of title memory's copies
/// (`crate::memory`). A list holds the slots it took until its submissions
/// have run, or it is reset or released.
///
/// Keep the long-standing split until peak use in demanding scenes is
/// measured ([`note_singles_peak`]): moving slots from the staged region
/// trades staged views for bundle room. When these run low, bundles are lent
/// what that region has not used (`super::lent`).
pub(super) const SINGLES: u32 = 1 << 17;

/// The slots of the view heap made first that hold the staged views
/// (`super::stage`), past the single slots.
pub(super) const STAGED: u32 = LIST_SLOTS - SINGLES;

const _: () = assert!(SINGLES == 131_072 && STAGED == 262_144);

/// The single slots of a view heap the lists take, and where the depth-plane
/// pass's ring ([`crate::host::PlaneRing`], `LARP_PLANE_MAIN_HEAP`) starts
/// among them: with the ring, its [`crate::host::PLANE_RING_SLOTS`] slots
/// are the last of the [`SINGLES`], never handed to a list.
pub(super) fn singles_for_lists(plane_ring: bool) -> (u32, Option<u32>) {
    if plane_ring {
        let lists = SINGLES - crate::host::PLANE_RING_SLOTS;
        (lists, Some(lists))
    } else {
        (SINGLES, None)
    }
}

/// The most single slots any view heap had taken at once since the start
/// (fixed slots included), for headroom reports.
pub(super) static SINGLES_PEAK: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The highest eighth of the single slots already reported in the log.
pub(super) static SINGLES_PEAK_EIGHTH: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// The lifetime peak of single slots in use, and the capacity per heap.
#[cfg(any(feature = "diagnostics", test))]
pub(super) fn singles_peak() -> (u32, u32) {
    (SINGLES_PEAK.load(std::sync::atomic::Ordering::Relaxed), SINGLES)
}

/// A view heap reached a new peak of `used` of its `capacity` single slots.
/// Logs once for each new eighth from half full on, so release logs show
/// the real headroom without a per-frame cost.
#[cold]
pub(super) fn note_singles_peak(used: u32, capacity: u32) {
    use std::sync::atomic::Ordering::Relaxed;
    if SINGLES_PEAK.fetch_max(used, Relaxed) >= used || capacity == 0 {
        return;
    }
    let eighth = (u64::from(used) * 8 / u64::from(capacity)) as u32;
    if eighth >= 4 && SINGLES_PEAK_EIGHTH.fetch_max(eighth, Relaxed) < eighth {
        tracing::info!(
            used,
            capacity,
            staged = STAGED,
            staged_used = super::super::stage::handed_out(),
            "dynamic descriptor slots: new peak, {}% of the single slots in use",
            u64::from(used) * 100 / u64::from(capacity),
        );
    }
}

/// Where the title's slots end in a host view heap of
/// `size` slots whose last one is null. The slot there is null too, what
/// an index a shader computes into the heap past the title's reads
/// (`larp_shader::emit::set_view_title_limit`); the single slots and
/// the staged views follow it.
pub(in crate::api::descriptor) fn title_end(size: u32) -> u32 {
    size.saturating_sub(2 + LIST_SLOTS)
}

/// Diagnostics: the highest title slot a device call wrote (plus one; 0:
/// none), and the writes at or past the host's title slots.
#[cfg(feature = "diagnostics")]
pub(crate) static DEVICE_WRITES: [std::sync::atomic::AtomicU64; 2] =
    [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The most samplers a host sampler heap takes, and what shaders clamp a
/// computed sampler index to.
pub(super) const SAMPLERS: u32 = 2048;

impl HostHeap {
    pub(crate) fn new(sampler: bool, count: u32) -> Option<Self> {
        let host = host()?;
        let kind = if sampler {
            D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER
        } else {
            D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV
        };
        let make = |count: u32| -> windows::core::Result<ID3D12DescriptorHeap> {
            // (A view heap's memory is in no pool of the account: the
            // system's figures around its making say what it takes.)
            if !sampler {
                host.log_video_memory(&format!("right before a view heap of {count} is made"));
            }
            // SAFETY: plain heap creation.
            let heap = unsafe {
                host.device
                    .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: kind,
                        NumDescriptors: count,
                        Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                        NodeMask: 0,
                    })
            };
            if !sampler {
                host.log_video_memory("right after that view heap is made");
            }
            heap
        };
        // A view heap: a null slot, the single slots and the staged views
        // past the title's.
        let extra = if sampler { 0 } else { 1 + SINGLES + STAGED };
        // A view heap ends at the null slot shaders clamp view indices to
        // (`probe_view_limit`), whatever the title's own count: the title's
        // slots, then the lists' ones, then null up to and with that slot.
        if !sampler {
            probe_view_limit();
        }
        let null = if sampler {
            0
        } else {
            larp_shader::emit::view_heap_limit()
        };
        let (heap, count, size) = if sampler {
            // A sampler heap of the most a host takes, whatever the title's
            // count: shaders that pick a sampler by an index they compute
            // clamp it to 2,047 (`larp_shader::emit::Shader::heap_handle`),
            // and an index past a smaller heap read what the host had after
            // it, which stops the card (PS_DecorationBlend's title heap has
            // 128 samplers). The slots past the
            // title's hold a plain sampler.
            let size = count.max(SAMPLERS);
            match make(size) {
                Ok(heap) => (heap, count, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else if null == 0 {
            match make(count + extra) {
                Ok(heap) => (heap, count, count + extra),
                Err(e) => {
                    tracing::warn!(error = %e, count, sampler, "host descriptor heap: not made");
                    return None;
                }
            }
        } else {
            let size = null + 1;
            // The title's slots end where the translator was told.
            let end = title_end(size);
            if count > end {
                tracing::warn!(count, end, "host view heap: title slots past {end} read a null slot");
            }
            let fitted = count.min(end);
            match make(size) {
                Ok(heap) => (heap, fitted, size),
                Err(e) => {
                    tracing::warn!(error = %e, count, size, "host view heap: not made");
                    return None;
                }
            }
        };
        // SAFETY: a live heap.
        let (cpu, step) = unsafe {
            (
                heap.GetCPUDescriptorHandleForHeapStart().ptr,
                host.device.GetDescriptorHandleIncrementSize(kind),
            )
        };
        // Bundle allocation assumes that a published view heap can copy every
        // slot. Refuse it before registration if we cannot provide legal sources.
        let shadow = ViewShadow::for_heap(sampler, step, || {
            // SAFETY: same type and size as the visible heap, CPU-only.
            unsafe {
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: size,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
            }
        })
        .inspect_err(|e| tracing::warn!(error = %e, size, "host view heap: CPU shadow unavailable"))
        .ok()?;
        crate::hostmem::descriptor_heap(&host.device, &heap);
        tracing::debug!(count, sampler, "host descriptor heap: made");
        // SAFETY: a live shader-visible heap.
        let gpu = unsafe { heap.GetGPUDescriptorHandleForHeapStart().ptr };
        let table = |what: &'static str| {
            (!sampler)
                .then(|| {
                    let bytes = u64::from(larp_shader::emit::SLOT_STRIDES_COUNT) * 4;
                    // Read by shaders, only written by the CPU: in the card's
                    // memory, as the lists' scratch memory.
                    let made = host.card_mapped_buffer(crate::hostmem::Pool::Bind, bytes);
                    let (buffer, data) = match made {
                        Some(made) => made,
                        None => host.upload_buffer(crate::hostmem::Pool::Bind, bytes)?,
                    };
                    // SAFETY: the buffer's whole mapping; a live buffer.
                    let gpu = unsafe {
                        std::ptr::write_bytes(data, 0, bytes as usize);
                        buffer.GetGPUVirtualAddress()
                    };
                    crate::host::name(&buffer, || what.to_owned());
                    Some((buffer, gpu, data as usize))
                })
                .flatten()
        };
        let raw_strides = table("element strides by view heap slot");
        let mirror = (!sampler).then(|| {
            let words = if raw_strides.is_some() {
                count.min(larp_shader::emit::SLOT_STRIDES_COUNT) as usize
            } else {
                0
            };
            crate::renderopt::Mirror::new(words, count as usize)
        }).flatten();
        let strides = raw_strides.map(|(buffer, gpu, data)| {
            // `Mirror` owns the stride shadow array when `LARP_OPT_VIEW_MIRROR`
            // is enabled; otherwise `Strides::held` owns it so unchanged WC
            // stores are still elided with zero duplicate allocation.
            let held_len = if mirror.is_some() {
                0
            } else {
                count.min(larp_shader::emit::SLOT_STRIDES_COUNT) as usize
            };
            (gpu, Strides::with_len(buffer, data as *mut u32, held_len))
        });
        let shifts = table("raw view shifts by view heap slot")
            .map(|(buffer, gpu, data)| (gpu, std::sync::Arc::new(Shifts::new(buffer, data as *mut u32))));
        // A view heap: [0, count) the title's, `title_null` null, the single
        // slots (the depth-plane pass's ring last), the staged views, null to
        // the end.
        let (dynamic, dynamic_base, ring_at) = if sampler {
            (0, count, None)
        } else {
            let end = if null == 0 { count } else { title_end(size) };
            let (dynamic, ring) = singles_for_lists(crate::perf_flags::plane_main_heap());
            (dynamic, end + 1, ring)
        };
        let plane_ring = ring_at.map(|at| {
            let first = dynamic_base + at;
            crate::host::PlaneRing::new(
                heap.clone(),
                cpu + first as usize * step as usize,
                gpu + u64::from(first) * u64::from(step),
                step,
            )
        });
        let sampler_hold = (sampler && crate::perf_flags::plane_main_heap())
            .then(|| crate::host::SamplerHeapHold::new(heap.clone()));
        let live_sampler = sampler.then(|| crate::sampler::note_heap(&heap)).flatten();
        #[cfg(feature = "diagnostics")]
        let slots_end = if sampler { count } else { dynamic_base + SINGLES + STAGED };
        // `kept` covers title slots, `title_null`, and dynamic `SINGLES`; the
        // `STAGED` region holds its own resources in `super::stage::Staged`
        // and never touches `HostHeap::kept`.
        let kept_len = if sampler { count } else { dynamic_base + SINGLES };
        // The dynamic slots that are never handed out.
        let fixed = if cfg!(feature = "diagnostics") && larp_shader::emit::loop_report() { 2 } else { 1 };
        let fast_pool = (!sampler && dynamic != 0 && v2_fast::env_enabled()).then(|| {
            let pool = v2_fast::AtomicSlotPool::new(dynamic);
            assert!(pool.reserve(fixed + super::super::lent::held_back(dynamic)));
            pool
        });
        let h = HostHeap {
            _range: None,
            heap,
            cpu,
            shadow,
            gpu,
            step,
            count,
            dynamic,
            dynamic_base,
            sampler,
            heap_view: Default::default(),
            made: crate::renderopt::Made::new(count as usize),
            made_ready: (0..count).map(|_| std::sync::atomic::AtomicU64::new(0)).collect(),
            mirror,
            sampler_made: (0..if sampler { count } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            null_kind: Box::default(),
            slot_null_kind: (0..if sampler { 0 } else { count })
                .map(|_| std::sync::atomic::AtomicU8::new(NULL_KIND_OTHER))
                .collect(),
            paging_id: {
                static NEXT_HEAP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
                NEXT_HEAP.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
            },
            kept: (0..kept_len).map(|_| Mutex::new(None)).collect(),
            kept_title: AtomicSlotSet::new(if sampler { 0 } else { count }),
            // (A view heap's first dynamic slot is the heap view's for good:
            // `HostHeap::heap_view`; with the loop report its second is
            // the report's, `crate::loopreport`.)
            next: Mutex::new(DynamicSlots::new(if fast_pool.is_some() { 0 } else { dynamic }, fixed)),
            kept_dynamic: (0..if fast_pool.is_none() { (dynamic as usize).div_ceil(64) } else { 0 })
                .map(|_| std::sync::atomic::AtomicU64::new(0))
                .collect(),
            lent: fast_pool.as_ref().and_then(|_| super::super::lent::Lent::new(dynamic)),
            fast_pool,
            strides,
            shifts,
            buffers: AtomicSlotSet::new(if sampler { 0 } else { count }),
            changed: AtomicChangeSet::new(if sampler { 0 } else { count }),
            #[cfg(feature = "diagnostics")]
            null_why: (0..if sampler { 0 } else { slots_end })
                .map(|_| std::sync::atomic::AtomicU8::new(0))
                .collect(),
            plane_ring,
            sampler_hold,
            _live_sampler: live_sampler,
            ready_slots: (!sampler && crate::perf_flags::ended_view_sweep()).then(ReadySlots::new),
        };
        // A slot never written is undefined: shaders reading one (a slot
        // the title wrote in a way we do not know, or a table entry no
        // used-resource entry names) read a wild address. Initialize every
        // view slot and only the title slots of a sampler heap, preserving
        // the linear fallbacks in count..size.
        let mut h = h;
        if h.mirror.is_some() {
            h.null_kind = (0..count).map(|_| std::sync::atomic::AtomicU8::new(NULL_KIND_OTHER)).collect();
        }
        let started = std::time::Instant::now();
        initialize_slots(
            sampler,
            count,
            size,
            // SAFETY: a live sampler heap, indices in count..size.
            |i, desc| unsafe { host.device.CreateSampler(desc, h.cpu(i)) },
            |total| h.fill_null(kind, total),
        )
        .inspect_err(|e| tracing::warn!(error = %e, "host descriptor heap: its slots not made null"))
        .ok()?;
        // A failed null-fill allocation must be retried like a failed visible
        // heap. Register only complete heaps, including the staging region.
        h._range = Some(GpuRange::register(gpu, size, step, sampler));
        tracing::debug!(ms = started.elapsed().as_millis(), "host descriptor heap: its slots made null");
        if let Some(shadow) = &h.shadow {
            let shifts = h.shifts.as_ref().map(|s| s.1.clone());
            super::super::stage::use_region(&h.heap, h.cpu, h.step, dynamic_base + SINGLES, STAGED, shifts, shadow);
            #[cfg(feature = "diagnostics")]
            crate::shows::heap(h.cpu, h.step, [dynamic_base, dynamic_base + SINGLES, slots_end]);
            #[cfg(feature = "diagnostics")]
            crate::loopreport::show(&h, dynamic_base);
        }
        if let Some(ring) = &h.plane_ring {
            crate::host::note_plane_ring(ring);
        }
        if let Some(hold) = &h.sampler_hold {
            crate::host::note_sampler_heap(hold);
        }
        Some(h)
    }

    /// Makes the first `total` slots null: one null slot in a CPU-side heap,
    /// doubled by copies to a block, the block copied over the heap.
    pub(super) fn fill_null(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, total: u32) -> windows::core::Result<()> {
        let block_size = null_fill_block_size(total);
        if block_size == 0 {
            return Ok(());
        }
        let Some(host) = host() else { return Ok(()) };
        // SAFETY: plain heap creation and copies inside live heaps.
        unsafe {
            let block: ID3D12DescriptorHeap =
                host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: block_size,
                    ..Default::default()
                })?;
            let start = block.GetCPUDescriptorHandleForHeapStart();
            let at = |i: u32| D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: start.ptr + (i * self.step) as usize,
            };
            if self.sampler {
                null_sampler(start);
            } else {
                null_view(start);
            }
            let mut filled = 1;
            while filled < block_size {
                let n = filled.min(block_size - filled);
                host.device.CopyDescriptorsSimple(n, at(filled), start, kind);
                filled += n;
            }
            copy_null_blocks(
                total,
                block_size,
                self.shadow.as_ref(),
                |i, n| host.device.CopyDescriptorsSimple(n, self.cpu(i), start, kind),
                |shadow, i, n| host.device.CopyDescriptorsSimple(n, shadow.at(i), start, kind),
            );
        }
        Ok(())
    }

    /// A plain point sampler at slot `index`, for sampler slots without a
    /// view.
    pub(super) fn null_sampler(&self, index: u32) {
        null_sampler(self.cpu(index));
    }
}

pub(super) fn initialize_slots(
    sampler: bool,
    count: u32,
    size: u32,
    mut write_sampler: impl FnMut(u32, &D3D12_SAMPLER_DESC),
    fill_null: impl FnOnce(u32) -> windows::core::Result<()>,
) -> windows::core::Result<()> {
    if sampler {
        let desc = fallback_sampler();
        for i in count..size {
            write_sampler(i, &desc);
        }
        fill_null(count)
    } else {
        fill_null(size)
    }
}

pub(super) fn copy_null_blocks<S>(
    total: u32,
    block_size: u32,
    shadow: Option<&S>,
    mut copy_visible: impl FnMut(u32, u32),
    mut copy_shadow: impl FnMut(&S, u32, u32),
) {
    debug_assert!(block_size > 0);
    let mut done = 0;
    while done < total {
        let n = block_size.min(total - done);
        copy_visible(done, n);
        if let Some(shadow) = shadow {
            copy_shadow(shadow, done, n);
        }
        done += n;
    }
}

pub(super) fn null_fill_block_size(total: u32) -> u32 {
    total.min(1 << 16)
}

/// Linear clamp for computed indices past the title's sampler slots.
pub(super) fn fallback_sampler() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    }
}

/// A plain point sampler at `at`.
pub(super) fn null_sampler(at: D3D12_CPU_DESCRIPTOR_HANDLE) {
    let Some(host) = host() else { return };
    let desc = point_sampler();
    // SAFETY: a slot of a sampler heap of ours.
    crate::sampler::clear_slot(at, || unsafe { host.device.CreateSampler(&desc, at) });
}

pub(super) fn point_sampler() -> D3D12_SAMPLER_DESC {
    D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxAnisotropy: 1,
        ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
        ..Default::default()
    }
}

/// Bitmask with bits `[lo, hi)` set (`0 <= lo < hi <= 64`).
#[inline]
pub(super) fn word_mask(lo: usize, hi: usize) -> u64 {
    let width = hi - lo;
    let bits = if width == 64 { u64::MAX } else { (1u64 << width) - 1 };
    bits << lo
}

/// Packed bitset allocator for dynamic descriptor slots (`1` = taken, `0` = free).
/// The 16 KiB bitmap (131,072 slots), its summary of full words, free
/// count, peak and failed-run cache change under one lock.
pub(super) struct DynamicSlots {
    pub(super) next: u32,
    pub(super) len: u32,
    pub(super) free: u32,
    /// The most slots taken at once (fixed slots included).
    pub(super) peak: u32,
    /// Shortest failed search since a release could have made a run that
    /// long. Until then free runs can only shrink, so avoid repeating a
    /// full bitmap scan. A release lifts it only when the free run it
    /// joins is at least this long ([`DynamicSlots::clear_range_count`]).
    pub(super) too_long: u32,
    pub(super) words: Box<[u64]>,
    /// A bit per word of `words`, set while that word is full (all 64
    /// slots taken; the padding past `len` counts as taken): 32 words for
    /// 131,072 slots, so a search passes a full stretch 64 words at a time.
    pub(super) full: Box<[u64]>,
}

impl DynamicSlots {
    pub(super) fn new(len: u32, fixed: u32) -> Self {
        let mut words = vec![0u64; (len as usize).div_ceil(64)].into_boxed_slice();
        let rem = (len as usize) % 64;
        if rem != 0
            && let Some(last) = words.last_mut()
        {
            *last |= !0u64 << rem;
        }
        let full = vec![0u64; words.len().div_ceil(64)].into_boxed_slice();
        let fixed = fixed.min(len);
        let mut slots = Self {
            next: 0,
            len,
            free: len - fixed,
            peak: fixed,
            too_long: u32::MAX,
            words,
            full,
        };
        for w in 0..slots.words.len() {
            slots.note_word(w);
        }
        if fixed > 0 {
            slots.set_range(0, fixed as usize);
            slots.next = if fixed == len { 0 } else { fixed };
        }
        slots
    }

    /// Keeps word `w`'s bit of the summary ([`DynamicSlots::full`]).
    #[inline]
    pub(super) fn note_word(&mut self, w: usize) {
        let bit = 1u64 << (w % 64);
        if self.words[w] == u64::MAX {
            self.full[w / 64] |= bit;
        } else {
            self.full[w / 64] &= !bit;
        }
    }

    /// The first word in `from..to` with a free slot, by the summary.
    #[inline]
    pub(super) fn open_word(&self, from: usize, to: usize) -> Option<usize> {
        let mut w = from;
        while w < to {
            let open = !self.full[w / 64] & (!0u64 << (w % 64));
            if open != 0 {
                let found = (w / 64) * 64 + open.trailing_zeros() as usize;
                return (found < to).then_some(found);
            }
            w = (w / 64 + 1) * 64;
        }
        None
    }

    /// `preferred` slots if a batch that size can be had ([`batch_size`]),
    /// else `n`: one pass over the bitmap finds both.
    pub(super) fn take_batch(&mut self, n: u32, preferred: u32) -> Option<(u32, u32)> {
        let batch = batch_size(n, preferred, self.free, self.len);
        if batch > n && n == 0 {
            return self.take(batch as usize).map(|first| (first as u32, batch));
        }
        if batch > n && batch <= self.free && batch < self.too_long {
            let (want, min) = self.find_runs(batch as usize, n as usize);
            if let Some(first) = want {
                self.take_at(first, batch as usize);
                return Some((first as u32, batch));
            }
            // No run of `batch` anywhere: the cache says so until a
            // release joins one. The search for `batch` passed every run
            // of `n` on its way, so it is not searched for again.
            self.too_long = batch;
            return match min {
                Some(first) => {
                    self.take_at(first, n as usize);
                    Some((first as u32, n))
                }
                None => {
                    self.too_long = n;
                    None
                }
            };
        }
        self.take(n as usize).map(|first| (first as u32, n))
    }
}
