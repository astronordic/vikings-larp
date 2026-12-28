//! The pool of vertex positions that hit shaders read.

use super::*;

/// [`pool_bytes`] by default. Not measured: the triangles alive (a copy is 36 bytes a
/// triangle). Host structures were 144.1 MB in one run and 229.4 MB in another.
pub(super) const POOL_MB: u64 = 512;

/// The pool's chunk where it is a reserved buffer ([`Sparse`]): its ranges are taken first fit
/// ([`Runs`]), so what is in use lies low, and a chunk of several tiles is mapped in one go.
pub(super) const POOL_CHUNK: u64 = 1 << 20;

/// A chunk of a block of the title's structure memory where it is a reserved buffer: one tile
/// (where the title's allocators put a structure in a block was not read).
pub(super) const BLOCK_CHUNK: u64 = 64 << 10;

/// The root UAV `u<SLOT_POOL> space1` of a replacement that declares positions: the pool
/// ([`Range`]), read only.
pub(crate) const SLOT_POOL: u8 = 254;
/// The root UAV `u<SLOT_INSTANCES + k> space1`: the instance array of the top level bound at
/// `t<SLOT_RTAS + k>` (in the pool, read only), beside the structure view `k`.
pub(crate) const SLOT_INSTANCES: u8 = larp_shader::emit::sites::SLOT_RTAS;

/// The structure view whose instance array root UAV `slot` is.
pub(crate) fn instances_view(slot: u8) -> Option<usize> {
    let k = slot.checked_sub(SLOT_INSTANCES)?;
    (k < larp_shader::emit::sites::RTAS_VIEWS).then_some(usize::from(k))
}

/// Whether root UAV `slot` is one of the positions' ([`SLOT_POOL`], [`SLOT_INSTANCES`]).
pub(crate) fn is_positions_slot(slot: u8) -> bool {
    slot == SLOT_POOL || instances_view(slot).is_some()
}

/// An instance array's dword for an instance whose bottom level has no copy.
pub(super) const NONE: u32 = u32::MAX;

/// What the host side needs, made once: the device's ray-tracing interface, our passes,
/// the empty top level and the counters' buffer.
pub(super) struct Ready {
    pub(super) device: ID3D12Device5,
    pub(super) rt_host: RtHost,
    pub(super) oversized_spare_cap: usize,
    pub(super) decode: Pass,
    pub(super) positions: Pass,
    /// The empty top level (built and run before anything could bind it),
    /// and its cached GPU virtual address.
    pub(super) empty: ID3D12Resource,
    pub(super) empty_gpu: u64,
    /// The sites' counters (`larp_shader::emit::sites::RT_COUNTS` dwords), then the
    /// instance misses: written by shaders, read here, plus its cached GPU address.
    pub(super) counts: ID3D12Resource,
    pub(super) counts_gpu: u64,
    pub(super) counts_data: usize,
    pub(super) copies: Copies,
}

/// The positions' pool and passes.
pub(super) struct Copies {
    /// The pool, held for the process's life (the passes and binds use `gpu`): a reserved
    /// buffer mapped where its ranges lie ([`Range`]), or one made whole.
    pub(super) _pool: ID3D12Resource,
    pub(super) gpu: u64,
    /// Our pass that writes a bottom level's copy ([`TRIANGLES`]).
    pub(super) triangles: Pass,
    pub(super) batch_copies: bool,
    /// Our pass that copies a range of the pool to another ([`COPY`]).
    pub(super) copy: Pass,
    /// [`INSTANCES`], which also writes the instance array.
    pub(super) instances: Pass,
}

// SAFETY: D3D12 objects are free-threaded; `counts_data` is a persistent mapping only read.
unsafe impl Send for Ready {}
// SAFETY: as above.
unsafe impl Sync for Ready {}

pub(super) static READY: OnceLock<Option<Ready>> = OnceLock::new();

/// `LARP_RT=off` keeps the DXR bindings valid with an empty TLAS.
pub(super) fn off() -> bool {
    static OFF: OnceLock<bool> = OnceLock::new();
    *OFF.get_or_init(|| {
        let value = std::env::var("LARP_RT").unwrap_or_default();
        match value.trim().to_ascii_lowercase().as_str() {
            "off" => {
                tracing::info!("host ray tracing: LARP_RT=off, rays trace against an empty TLAS");
                true
            }
            "" | "hardware" => false,
            value => {
                tracing::warn!(value, "host ray tracing: invalid LARP_RT, using hardware");
                false
            }
        }
    })
}

/// Minimum aligned size for the title's bookkeeping while BVH builds are off.
pub(super) const OFF_SIZE: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;

/// [`Ready`], made at the first ask (from a builder hook, the prebuild's or the structure
/// memory's detour: no lock of the layer is held there, and making it runs a list of ours);
/// `None` without the builder's hooks or below ray-tracing tier 1.1.
pub(super) fn ready() -> Option<&'static Ready> {
    if !crate::bvh::hooked() {
        return None;
    }
    READY
        .get_or_init(|| {
            let r = make_ready();
            if r.is_none() {
                tracing::warn!(
                    "host ray tracing: off, the title's build, rehydrate and copy calls make no structures, and the \
                     dispatches of the programs translated with host queries are dropped"
                );
            }
            r
        })
        .as_ref()
}

/// [`Ready`] if it is made, without making it.
pub(super) fn made() -> Option<&'static Ready> {
    READY.get().and_then(Option::as_ref)
}

pub(super) fn make_ready() -> Option<Ready> {
    let _zone = larp_tracy::zone!("ray tracing: set-up");
    let host = host()?;
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
    // SAFETY: a plain query into a struct of its size.
    let asked = unsafe {
        host.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS5,
            (&raw mut options).cast(),
            size_of_val(&options) as u32,
        )
    };
    let tier = if asked.is_ok() { options.RaytracingTier.0 } else { 0 };
    TIER.store(tier as u64, Ordering::Relaxed);
    tracing::info!(tier = format_args!("{}.{}", tier / 10, tier % 10), "host ray tracing: the device's ray-tracing tier");
    if tier < D3D12_RAYTRACING_TIER_1_1.0 {
        tracing::warn!("host ray tracing: needs tier 1.1 (inline ray queries, the tier-1.1 vertex formats)");
        return None;
    }
    let device = host.device.cast::<ID3D12Device5>().ok()?;
    let decode = pass(&host.device, "packed indices", DECODE, &DECODE_ROOT)?;
    let positions = pass(&host.device, "quantised positions", POSITIONS, &POSITIONS_ROOT)?;
    let size = pool_bytes();
    let Some(copies) = make_copies(&host.device, size) else {
        tracing::warn!(
            mb = size >> 20,
            "host ray tracing: the positions' pool or passes could not be made (its size: LARP_RT_POSITIONS_MB)"
        );
        return None;
    };
    if !off() {
        tracing::info!(mb = size >> 20, "host ray tracing: on, the triangles' positions are copied into a pool");
    }
    let dwords = COUNTS_DWORDS;
    let (counts, data) = host.shared_buffer(crate::hostmem::Pool::RayTracing, u64::from(dwords) * 4)?;
    crate::host::name(&counts, || "host ray tracing counts".into());
    // SAFETY: the mapping of a buffer of that many bytes.
    unsafe { std::ptr::write_bytes(data, 0, dwords as usize * 4) };
    let empty = make_empty(host, &device)?;
    // SAFETY: live buffers owned by `Ready` for the process lifetime.
    let empty_gpu = unsafe { empty.GetGPUVirtualAddress() };
    let counts_gpu = unsafe { counts.GetGPUVirtualAddress() };
    Some(Ready {
        device,
        rt_host: RtHost::detect(host),
        oversized_spare_cap: oversized_spare_cap_for(host.adapter_memory()),
        decode,
        positions,
        empty,
        empty_gpu,
        counts,
        counts_gpu,
        counts_data: data as usize,
        copies,
    })
}

/// The pool (in unordered access for good: it is written on some lists and read on others,
/// on both queues, and no list knows at its recording what state another left it in; a buffer
/// is promoted to it from the common state at its first use in a list) and its passes. The
/// pool is a reserved buffer ([`Sparse`], chunks of [`POOL_CHUNK`]): a run uses what its
/// triangles need of it, and its offsets stay where they are. Where one cannot be made it is
/// made whole.
pub(super) fn make_copies(device: &ID3D12Device, size: u64) -> Option<Copies> {
    let batched = crate::renderopt::enabled_by_default("LARP_RT_BATCH_COPIES")
        .then(|| pass(device, "paired triangle positions", &paired_triangles(), &TRIANGLES_ROOT))
        .flatten();
    let batch_copies = batched.is_some();
    let triangles = batched.or_else(|| pass(device, "triangle positions", TRIANGLES, &TRIANGLES_ROOT))?;
    let copy = pass(device, "copies of positions", COPY, &COPY_ROOT)?;
    let instances = pass(device, "instances with their copies", &instances_source(), &INSTANCES_ROOT)?;
    const WHAT: &str = "ray tracing positions' pool";
    let sparse = if off() {
        None
    } else {
        Sparse::new(size, POOL_CHUNK, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, Class::Positions)
    };
    let pool = match &sparse {
        Some(s) => {
            crate::host::note_buffer(WHAT, s.resource(), size);
            s.resource().clone()
        }
        None => {
            crate::sparse::whole(Class::Positions);
            buffer(size, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, WHAT)?
        }
    };
    crate::host::name(&pool, || "host ray tracing: the positions' pool".into());
    // SAFETY: a live buffer.
    let gpu = unsafe { pool.GetGPUVirtualAddress() };
    WHOLE_POSITIONS.store(if sparse.is_none() { size } else { 0 }, Ordering::Relaxed);
    *ranges() = Some(Pool::new(size, sparse));
    Some(Copies { _pool: pool, gpu, triangles, batch_copies, copy, instances })
}

/// The first dwords of the counts buffer: the sites' counters, the instance misses, then the
/// samples of the committed hits (`larp_shader::emit::sites::SAMPLES_AT`).
pub(super) const COUNT_DWORDS: u32 = larp_shader::emit::sites::SAMPLES_AT + larp_shader::emit::sites::SAMPLES;

// The instance pass increments exactly one of two reserved dwords per
// non-null miss. Keep zero-mask instances distinct from potential losses.
pub(super) const MISS_AT: usize = larp_shader::emit::sites::RT_COUNTS as usize;
const _: () = assert!(MISS_AT + 2 <= larp_shader::emit::sites::SAMPLES_AT as usize);

/// The counts buffer has [`POSITION_COUNTS`] dwords from here: what a
/// replacement that reads positions counts (`shaders/replace/README.md`, "Ray tracing"): per
/// block b (0 to 3) at 3b lanes at the block's position test, lanes with positions, normals of
/// length 0; at 12 lanes at the facing test, lanes passing it. The replacement writes them at
/// byte 4 x this (34000), which its sources state (`RT_COUNTS_AT`); the dwords between
/// [`COUNT_DWORDS`] and it are unused.
pub(crate) const POSITION_COUNTS_AT: u32 = 34000 / 4;
pub(super) const POSITION_COUNTS: u32 = 16;
const _: () = assert!(COUNT_DWORDS <= POSITION_COUNTS_AT);

/// Diagnostics (`crate::rtmiss`): the addresses last missed, two dwords each.
pub(super) const MISSED_AT: u32 = POSITION_COUNTS_AT + POSITION_COUNTS;

/// Dwords of the counts buffer.
pub(super) const COUNTS_DWORDS: u32 = MISSED_AT + 2 * crate::rtmiss::RING;

// ---- the pool ----

/// A range of the pool: a bottom level's copy of its triangles' positions, or a top level's
/// instance array. Its bytes go back to the pool when the last holder lets it go: the host
/// structure it belongs to, the top levels built while it was alive, and each list that wrote
/// or bound it (until that list is reset), as for a structure's buffer. Those are every list
/// that names its bytes (a pass that writes it, a copy from or into it, a bind of the top level
/// whose array it is or whose instances' copies it holds), so the range holds the span of its
/// bytes in a reserved pool ([`Span`]): they are mapped while it lives. A pass writes a copy or
/// an array before anything reads it, so a chunk mapped anew holds nothing that is read.
///
/// A copy: dword 0 the geometries G, dwords 1 to G the first triangle of each geometry, dword
/// G + 1 the triangles; from byte 4 (G + 2) 36 bytes a triangle, its three vertices' float3 in
/// the order of its indices, after the geometry's Transform3x4 (the bottom level's space). An
/// array: one dword an instance, in the top level's instance order: the pool offset of the
/// copy of the bottom level the instance names, or [`NONE`].
pub(crate) struct Range {
    pub(super) at: u64,
    pub(super) len: u64,
    /// A copy's triangles; 0 for an array.
    pub(super) triangles: u64,
    pub(super) array: bool,
    /// Its bytes' memory in a reserved pool ([`allocate`]); `None` in a whole one.
    pub(super) span: Option<Span>,
}

impl Drop for Range {
    fn drop(&mut self) {
        if let Some(p) = ranges().as_mut() {
            p.give(self);
        }
    }
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
/// Free runs of a range of bytes, taken first fit: offset to length, none touching another. The
/// positions' pool ([`Pool`]) and each buffer of the prebuilt structures ([`Slab`]) are one.
pub(super) struct Runs {
    pub(super) free: BTreeMap<u64, u64>,
    /// All runs strictly before `resume` are at most `prefix_max` bytes.
    pub(super) resume: u64,
    pub(super) prefix_max: u64,
}

impl Runs {
    /// `len` bytes, all free.
    pub(super) fn new(len: u64) -> Runs {
        Runs { free: BTreeMap::from([(0, len)]), resume: 0, prefix_max: 0 }
    }

    /// The first free run of `len` bytes.
    pub(super) fn take(&mut self, len: u64) -> Option<u64> {
        if self.free.len() <= 1 {
            self.resume = 0;
            self.prefix_max = 0;
            let entry = self.free.first_entry()?;
            let (&at, &free) = (entry.key(), entry.get());
            if free < len {
                return None;
            }
            if len != 0 || free == 0 {
                entry.remove();
                if free > len {
                    self.free.insert(at + len, free - len);
                }
            }
            return Some(at);
        }

        if len <= self.prefix_max {
            self.resume = 0;
            self.prefix_max = 0;
        }
        let (&at, &free) = self.free.range(self.resume..).find(|&(&at, &free)| {
            if free >= len {
                return true;
            }
            self.resume = at.saturating_add(1);
            self.prefix_max = self.prefix_max.max(free);
            false
        })?;
        self.resume = at;
        self.free.remove(&at);
        if free > len {
            self.free.insert(at + len, free - len);
        }
        Some(at)
    }

    /// `len` bytes at `at` free again, joined with the free runs beside them.
    pub(super) fn give(&mut self, at: u64, len: u64) {
        let (mut from, mut n) = (at, len);
        if let Some((&before, &l)) = self.free.range(..at).next_back()
            && before + l == at
        {
            self.free.remove(&before);
            from = before;
            n += l;
        }
        if let Some(l) = self.free.remove(&(at + len)) {
            n += l;
        }
        // A coalesce can grow a skipped run from its old start, which can be
        // earlier than the returned allocation. Keep the bound on the prefix
        // that we can still skip.
        if from < self.resume && n > self.prefix_max {
            self.resume = from;
        }
        self.free.insert(from, n);
    }
}

/// The pool's ranges: free ones by offset, and what is in use (for the report).
#[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
pub(super) struct Pool {
    pub(super) size: u64,
    /// The pool's buffer where it is reserved.
    pub(super) sparse: Option<Arc<Sparse>>,
    pub(super) free: Runs,
    pub(super) used: u64,
    pub(super) most: u64,
    pub(super) copies: u64,
    pub(super) copy_bytes: u64,
    pub(super) triangles: u64,
    pub(super) arrays: u64,
    pub(super) array_bytes: u64,
}

impl Pool {
    pub(super) fn new(size: u64, sparse: Option<Arc<Sparse>>) -> Pool {
        Pool {
            size,
            sparse,
            free: Runs::new(size),
            used: 0,
            most: 0,
            copies: 0,
            copy_bytes: 0,
            triangles: 0,
            arrays: 0,
            array_bytes: 0,
        }
    }

    /// The first free range of `len` bytes (a multiple of 16).
    pub(super) fn take(&mut self, len: u64, triangles: u64, array: bool) -> Option<Range> {
        if len > self.size - self.used {
            return None;
        }
        let at = self.free.take(len)?;
        self.used += len;
        POSITIONS_USED.store(self.used, Ordering::Relaxed);
        self.most = self.most.max(self.used);
        if array {
            self.arrays += 1;
            self.array_bytes += len;
        } else {
            self.copies += 1;
            self.copy_bytes += len;
            self.triangles += triangles;
        }
        Some(Range { at, len, triangles, array, span: None })
    }

    /// `r`'s bytes free again, joined with the free ranges beside them.
    pub(super) fn give(&mut self, r: &Range) {
        self.free.give(r.at, r.len);
        self.used -= r.len;
        POSITIONS_USED.store(self.used, Ordering::Relaxed);
        if r.array {
            self.arrays -= 1;
            self.array_bytes -= r.len;
        } else {
            self.copies -= 1;
            self.copy_bytes -= r.len;
            self.triangles -= r.triangles;
        }
    }
}

pub(super) static POOL: Mutex<Option<Pool>> = Mutex::new(None);

/// The pool's ranges (taken inside [`map`]'s lock where both are held, never the reverse; the
/// reserved pool's lock, `crate::sparse`, is taken after this one, never before).
pub(super) fn ranges() -> std::sync::MutexGuard<'static, Option<Pool>> {
    POOL.lock().unwrap_or_else(|e| e.into_inner())
}

/// A range of `len` bytes (on 16), or `None` when the pool has no room. In a reserved pool the
/// range takes the span of its bytes now (memory for its chunks that have none): where no heap
/// memory can be had it is refused as with no room.
pub(super) fn allocate(len: u64, triangles: u64, array: bool) -> Option<Arc<Range>> {
    let len = len.max(16).next_multiple_of(16);
    let (taken, sparse) = {
        let mut p = ranges();
        let p = p.as_mut()?;
        (p.take(len, triangles, array), p.sparse.clone())
    };
    // (a range refused here drops, outside the pool's lock, and gives its bytes back)
    let r = taken.and_then(|mut r| {
        if let Some(s) = &sparse {
            r.span = Some(s.span(r.at, r.len)?);
        }
        Some(Arc::new(r))
    });
    if r.is_none() {
        POS[if array { X_ARRAYS_REFUSED } else { X_REFUSED }].fetch_add(1, Ordering::Relaxed);
    }
    r
}

/// The triangles of a geometry as the host builds it (D3D12's primitive indices run below it).
pub(super) fn triangles_of(d: &D3D12_RAYTRACING_GEOMETRY_DESC) -> u32 {
    // SAFETY: triangle descriptions (`geometry` makes only those).
    let t = unsafe { d.Anonymous.Triangles };
    if t.VertexCount == 0 || t.VertexBuffer.StartAddress == 0 {
        0
    } else if t.IndexFormat == DXGI_FORMAT_UNKNOWN {
        t.VertexCount / 3
    } else {
        t.IndexCount / 3
    }
}

/// The bytes of a copy of `geometries`, with their triangles.
pub(super) fn copy_len(geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> (u64, u64) {
    let triangles: u64 = geometries.iter().map(|g| u64::from(triangles_of(g))).sum();
    (4 * (geometries.len() as u64 + 2) + 36 * triangles, triangles)
}

/// Positions' counts ([`POS`]): copies written (and of them in their own range again), their
/// triangles, copies refused (no room), copies of a copy, instance arrays written, arrays
/// refused (no room: the top level gets no host structure), and (diagnostics builds, counted
/// on the CPU from the instance descriptions the call read) instances whose bottom level has a
/// copy and instances whose bottom level has a host structure without one.
pub(super) const X_WRITTEN: usize = 0;
pub(super) const X_IN_PLACE: usize = 1;
pub(super) const X_TRIANGLES: usize = 2;
pub(super) const X_REFUSED: usize = 3;
pub(super) const X_COPIED: usize = 4;
pub(super) const X_ARRAYS: usize = 5;
pub(super) const X_ARRAYS_REFUSED: usize = 6;
#[cfg(feature = "diagnostics")]
pub(super) const X_WITH: usize = 7;
#[cfg(feature = "diagnostics")]
pub(super) const X_WITHOUT: usize = 8;
/// Instance arrays made anew at another place for a top level that had one ([`instance_array`]).
pub(super) const X_ARRAYS_MOVED: usize = 9;
pub(super) static POS: [AtomicU64; 10] = [const { AtomicU64::new(0) }; 10];

/// The empty top level, built on a list of ours and run now.
pub(super) fn make_empty(host: &'static crate::host::Host, device: &ID3D12Device5) -> Option<ID3D12Resource> {
    let inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
        Type: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL,
        DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY,
        ..Default::default()
    };
    let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
    // SAFETY: plain inputs, no descriptions.
    unsafe { device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
    let structure = buffer(
        info.ResultDataMaxSizeInBytes,
        D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE,
        "ray tracing structure",
    )?;
    let scratch =
        buffer(info.ScratchDataSizeInBytes.max(256), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, "ray tracing scratch")?;
    crate::host::name(&structure, || "host ray tracing: the empty top level".into());
    let list = host.new_list().ok()?;
    let l4 = list.list.cast::<ID3D12GraphicsCommandList4>().ok()?;
    // SAFETY: an open list of ours and live buffers.
    unsafe {
        let desc = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: structure.GetGPUVirtualAddress(),
            Inputs: inputs,
            SourceAccelerationStructureData: 0,
            ScratchAccelerationStructureData: scratch.GetGPUVirtualAddress(),
        };
        l4.BuildRaytracingAccelerationStructure(&desc, None);
    }
    list.note_gpu_work();
    list.keep(&scratch);
    list.close();
    host.execute(&[&list]);
    Some(structure)
}

/// A device-local buffer that shaders may write, starting in `state`; `what` it is for, as
/// `crate::host::note_buffer` logs it. Counted as ray tracing's (`crate::hostmem`): every
/// caller is.
#[track_caller]
pub(super) fn buffer(size: u64, state: D3D12_RESOURCE_STATES, what: &'static str) -> Option<ID3D12Resource> {
    buffer_in(size, state, what, crate::heaps::Kind::Card)
}
