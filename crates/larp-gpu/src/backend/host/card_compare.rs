//! Passes that compare or fetch title memory on the card.

use super::*;

/// A standalone compare runs on the submission's queue, unlike the sync
/// and fetch lists which always run on graphics. Keep its allocator with it.
pub(super) struct CardChecks {
    pub(super) direct: Vec<Prelude>,
    pub(super) compute: Vec<Prelude>,
}

impl CardChecks {
    pub(super) fn pool(&mut self, kind: D3D12_COMMAND_LIST_TYPE) -> &mut Vec<Prelude> {
        match kind {
            D3D12_COMMAND_LIST_TYPE_DIRECT => &mut self.direct,
            D3D12_COMMAND_LIST_TYPE_COMPUTE => &mut self.compute,
            _ => unreachable!("card compare on a non-rendering queue"),
        }
    }

    pub(super) fn take(&mut self, device: &ID3D12Device, queue: usize, compute_type: D3D12_COMMAND_LIST_TYPE) -> Prelude {
        let kind = if queue == crate::queues::COMPUTE { compute_type } else { D3D12_COMMAND_LIST_TYPE_DIRECT };
        self.pool(kind).pop().or_else(|| Host::own_pair_for(device, kind)).unwrap_or_else(|| {
            fail(format_args!("no host list for the compare of host copies in the card's memory"))
        })
    }

    pub(super) fn push(&mut self, pair: Prelude) {
        // SAFETY: the completed list is still held by the pair.
        self.pool(unsafe { pair.1.GetType() }).push(pair);
    }
}

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
pub(super) struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    pub(super) sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    pub(super) check: CardChecks,
    /// After it ran: the pieces that differ come down.
    pub(super) fetch: Prelude,
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
    /// One dword per piece compared, set where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    pub(super) differs: (ID3D12Resource, usize, u64),
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    pub(super) fetched: Option<(ID3D12Resource, usize, u64)>,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    pub(super) taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    pub(super) out: u32,
    /// The fetch inside flights ([`inflight_fetch`]), if it is on and was
    /// made.
    pub(super) inflight: Option<CardInflight>,
}

/// What the fetch inside flights needs ([`inflight_fetch`], [`CARD_FETCH`]).
pub(super) struct CardInflight {
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
    /// PC memory, mapped (buffer, mapping, bytes): dword 0 the counter of
    /// tickets, then one dword per dword of `CardWork::differs`, the entry
    /// of that piece.
    pub(super) table: (ID3D12Resource, usize, u64),
    /// PC memory, mapped (buffer, mapping, slots of [`INFLIGHT_SLOT`]
    /// bytes): where the pieces come down.
    pub(super) fetched: (ID3D12Resource, usize, u32),
    /// Every ticket below it belongs to a landed flight: its slot may be
    /// written over. Raised by the thread that lands flights; read when a
    /// compare's list is recorded (an older value only gives fewer slots).
    pub(super) landed: u32,
    /// What fetches the old way brought (copy, offsets, and the highest
    /// send whose lists were surely on the queue ahead of the fetch: its
    /// order of the queue less one). A flight sent at or before that ran
    /// ahead of the fetch, so the CPU's side holds those bytes as the card
    /// had them after the flight, or newer: the flight's own slot is older
    /// there and is not merged there. Dropped once every flight sent up to
    /// it has landed.
    pub(super) brought: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)>,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, used only
// under the submission lock.
unsafe impl Send for CardWork {}

pub(super) static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

pub(crate) fn root_param_constants(
    shader_register: u32,
    num_32bit_values: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
                Num32BitValues: num_32bit_values,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

pub(crate) fn root_param_descriptor(
    parameter_type: D3D12_ROOT_PARAMETER_TYPE,
    shader_register: u32,
) -> D3D12_ROOT_PARAMETER {
    D3D12_ROOT_PARAMETER {
        ParameterType: parameter_type,
        Anonymous: D3D12_ROOT_PARAMETER_0 {
            Descriptor: D3D12_ROOT_DESCRIPTOR {
                ShaderRegister: shader_register,
                RegisterSpace: 0,
            },
        },
        ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
    }
}

/// Serializes and creates a root signature from `params`.
pub(crate) fn root_signature_from_params(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER],
) -> windows::core::Result<ID3D12RootSignature> {
    let desc = D3D12_ROOT_SIGNATURE_DESC {
        NumParameters: params.len() as u32,
        pParameters: params.as_ptr(),
        NumStaticSamplers: 0,
        pStaticSamplers: std::ptr::null(),
        Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
    };
    // SAFETY: `desc` points at the live `params` slice and the serialized
    // blob bytes are consumed completely before `blob` is dropped.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature(0, bytes)
    }
}

pub(crate) fn card_compare_root_signature(
    device: &ID3D12Device,
) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 6),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
        ],
    )
}

/// [`CARD_FETCH`]'s root signature: 8 constants, the copy, the tickets'
/// table, the slots and the compare's results.
pub(crate) fn card_fetch_root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    root_signature_from_params(
        device,
        &[
            root_param_constants(0, 8),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 1),
            root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 2),
        ],
    )
}

pub(super) const HEAP_SCATTER_HLSL: &str = r#"
cbuffer Params : register(b0) {
    uint base_entry;
    uint entry_count;
};
ByteAddressBuffer entries : register(t0);
ByteAddressBuffer src : register(t1);
RWByteAddressBuffer dst : register(u0);

[numthreads(64, 1, 1)]
void main(uint3 gid : SV_GroupID, uint gtid : SV_GroupIndex) {
    uint idx = base_entry + gid.x;
    if (idx >= entry_count) return;
    uint3 e = entries.Load3(idx * 16);
    uint src_off = e.x;
    uint dst_off = e.y;
    uint len_dw  = e.z;
    for (uint i = gtid; i < len_dw; i += 64) {
        uint off = i << 2;
        dst.Store(dst_off + off, src.Load(src_off + off));
    }
}
"#;

#[repr(C)]
#[derive(Clone, Copy)]
pub(super) struct ScatterEntry {
    pub(super) src_off: u32,
    pub(super) dst_off: u32,
    pub(super) len_dw: u32,
    pub(super) _pad: u32,
}

/// Maximum number of `ScatterEntry` elements addressable by the HLSL compute
/// shader's 32-bit byte offset (`idx * 16` without wrapping `u32::MAX`).
pub(super) const MAX_SCATTER_ENTRIES: usize = (u32::MAX as usize) / std::mem::size_of::<ScatterEntry>();

/// Validates `[start_idx, end_idx)` against the shader's 32-bit byte-offset
/// limit and returns `(start, count)` as `u32`, or `None` to fall back to
/// `copy_send`.
pub(super) fn checked_scatter_range(start_idx: usize, end_idx: usize) -> Option<(u32, u32)> {
    if end_idx < start_idx || end_idx > MAX_SCATTER_ENTRIES {
        return None;
    }
    let start = u32::try_from(start_idx).ok()?;
    let count = u32::try_from(end_idx - start_idx).ok()?;
    start.checked_add(count)?;
    Some((start, count))
}

#[cfg(test)]
pub(super) mod scatter_range_tests {
    use super::{MAX_SCATTER_ENTRIES, checked_scatter_range};

    #[test]
    fn scatter_range_accepts_in_bounds_and_rejects_32bit_byte_overflow() {
        assert_eq!(checked_scatter_range(0, 0), Some((0, 0)));
        assert_eq!(checked_scatter_range(10, 74), Some((10, 64)));
        assert_eq!(
            checked_scatter_range(MAX_SCATTER_ENTRIES - 1, MAX_SCATTER_ENTRIES),
            Some(((MAX_SCATTER_ENTRIES - 1) as u32, 1))
        );
        // Past 32-bit `idx * 16` addressable limit -> must fall back to CopyBufferRegion.
        assert_eq!(checked_scatter_range(0, MAX_SCATTER_ENTRIES + 1), None);
        assert_eq!(checked_scatter_range(MAX_SCATTER_ENTRIES, MAX_SCATTER_ENTRIES + 1), None);
        // Inverted range -> rejected.
        assert_eq!(checked_scatter_range(5, 4), None);
    }
}

pub(super) struct ScatterBuf {
    pub(super) until: u64,
    pub(super) _buffer: ID3D12Resource,
    pub(super) gpu_va: u64,
    pub(super) data: usize,
    pub(super) cap_bytes: u64,
}

/// Finished, independently owned scatter upload buffers dropped after the
/// submission lock is released.
#[derive(Default)]
pub(super) struct IdleScatter(pub(super) Vec<ScatterBuf>);

pub(super) struct HeapScatter {
    pub(super) root: ID3D12RootSignature,
    pub(super) pso: ID3D12PipelineState,
    pub(super) bufs: Mutex<Vec<ScatterBuf>>,
    // The copy queue waits for this graphics mark on fallback.
    pub(super) sent_graphics_fence: AtomicU64,
    pub(super) waited: AtomicU64,
}

pub(super) static HEAP_SCATTER: OnceLock<Option<HeapScatter>> = OnceLock::new();

/// Later lists can read any element grid placed over this buffer.
pub(super) fn scatter_alias_barrier(dst: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                // SAFETY: borrow as in transition(). The barrier never releases dst.
                pResourceBefore: unsafe { std::mem::transmute_copy(dst) },
                pResourceAfter: std::mem::ManuallyDrop::new(None),
            }),
        },
    }
}

pub(super) fn wait_for_scatter(waited: &AtomicU64, value: u64, completed: impl FnOnce() -> u64, wait: impl FnOnce(u64)) {
    if value > waited.load(Ordering::Relaxed) {
        if completed() < value {
            wait(value);
        }
        waited.store(value, Ordering::Relaxed);
    }
}

#[test]
pub(super) fn copy_fallback_waits_once_for_unfinished_graphics_scatter() {
    let waited = AtomicU64::new(0);
    let mut waits = Vec::new();
    wait_for_scatter(&waited, 7, || 6, |v| waits.push(v));
    wait_for_scatter(&waited, 7, || panic!("already ordered"), |v| waits.push(v));
    wait_for_scatter(&waited, 9, || 9, |v| waits.push(v));
    assert_eq!(waits, [7]);
    assert_eq!(waited.load(Ordering::Relaxed), 9);
}

pub(super) fn heap_scatter_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_HEAP_SCATTER")
            .is_ok_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes"))
    })
}

impl HeapScatter {
    pub(super) fn init(host: &Host) -> Option<Self> {
        let made = (|| -> windows::core::Result<Self> {
            use windows::core::s;
            let bytes = compile(HEAP_SCATTER_HLSL, s!("main"), s!("cs_5_1"))?;
            let root = root_signature_from_params(
                &host.device,
                &[
                    root_param_constants(0, 2),
                    root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                    root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 1),
                    root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                ],
            )?;
            // SAFETY: compiled bytecode and root signature live through the call.
            unsafe {
                let pso: ID3D12PipelineState = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE {
                        pShaderBytecode: bytes.as_ptr().cast(),
                        BytecodeLength: bytes.len(),
                    },
                    ..Default::default()
                })?;
                Ok(Self {
                    root,
                    pso,
                    bufs: Mutex::new(Vec::new()),
                    sent_graphics_fence: AtomicU64::new(0),
                    waited: AtomicU64::new(0),
                })
            }
        })();
        match made {
            Ok(s) => {
                tracing::info!("heap scatter: compute shader ready (replaces batched CopyBufferRegion for fed heap)");
                Some(s)
            }
            Err(e) => {
                tracing::warn!(error = %e, "heap scatter: unavailable, falling back to copy queue");
                None
            }
        }
    }

    /// Under the submission lock. Preserve last-writer-wins across drains
    /// when the earlier one went to graphics and this one uses the copy queue.
    pub(super) fn before_heap_copy(&self, host: &Host) {
        let fence = &host.fences[crate::queues::GRAPHICS];
        wait_for_scatter(
            &self.waited,
            self.sent_graphics_fence.load(Ordering::Acquire),
            // SAFETY: plain query of a live host fence.
            || unsafe { fence.GetCompletedValue() },
            |value| {
                // SAFETY: the signal is already on graphics before this wait.
                if let Err(e) = unsafe { host.copy_queue.Wait(fence, value) } {
                    fail(format_args!("the copy queue could not wait for heap scatter ({e})"));
                }
            },
        );
    }

    pub(super) fn acquire(&self, host: &Host, number: u64, need_bytes: u64, idle: &mut IdleScatter) -> Option<(u64, *mut u8)> {
        let finished = FINISHED.load(Ordering::Acquire);
        let mut bufs = self.bufs.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(buf) = bufs.iter_mut().find(|b| b.until <= finished && b.cap_bytes >= need_bytes) {
            buf.until = number;
            return Some((buf.gpu_va, buf.data as *mut u8));
        }
        if bufs.len() >= 8 {
            idle.0.extend(bufs.extract_if(.., |b| b.until <= finished && b.cap_bytes < need_bytes));
        }
        drop(bufs);
        let cap = need_bytes.max(256 * 1024).next_multiple_of(256 * 1024);
        let (buffer, data) = host.upload_buffer(Pool::Upload, cap)?;
        name(&buffer, || "heap scatter entries".into());
        // SAFETY: a live upload buffer.
        let gpu_va = unsafe { buffer.GetGPUVirtualAddress() };
        let mut bufs = self.bufs.lock().unwrap_or_else(|e| e.into_inner());
        bufs.push(ScatterBuf { until: number, _buffer: buffer, gpu_va, data: data as usize, cap_bytes: cap });
        Some((gpu_va, data))
    }
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, a group of 64 threads per 64 KiB piece (cut at
/// multiples of 64 KiB of title memory, as `Shadow::card_piece` cuts
/// them): `differs` gets a dword per piece, 1 where a byte differs. The
/// constants: the first piece, where the copy starts in its piece 0, the
/// copy's buffer in bytes (a multiple of 64 KiB), the pieces, the first
/// piece's dword in `differs` in bytes, and 0 (the hashes are stored) or
/// else compared with those stored (2: and then stored). `hashes` holds
/// 16 bytes per piece: the hash of its bytes when they were last sent up
/// (or hashed whole, the first time). The offsets are widened to 16 bytes;
/// buffers are multiples of 64 KiB, and a piece flagged for a byte just
/// outside the range costs a fetch that finds nothing.
///
/// The threads take the piece's 16-byte steps in turn, 64 each, and their
/// hashes are summed. One thread per piece made 4,096 loads one after the
/// other, so a pass took milliseconds however few its pieces, and a wide
/// one left the card's load units waiting. A change in the steps of one
/// thread always changes that thread's hash; the last mixing keeps changes
/// in several threads from cancelling out in the sum.
/// Written with structured buffers of dwords, the root signature
/// [`card_compare_root_signature`]'s, a group's hashes summed by its first
/// thread from shared memory, no atomics there. A compile failure turns
/// copies in the card's memory off (`make_card_work`).
/// shortcut: the final mixing is not one-to-one, so a change in one thread's
/// steps changes its hash before that mixing, not certainly after it.

pub(crate) const CARD_COMPARE_WIDE: &str = r#"
cbuffer Span : register(b0) {
    uint first;
    uint skew;
    uint size;
    uint pieces;
    uint out_at;
    uint compare;
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> hashes : register(u0);
RWStructuredBuffer<uint> differs : register(u1);
groupshared uint4 part[64];
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    uint piece = first + group.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) ^ ((t + 1u) * 0x9E3779B1u);
    [loop]
    for (uint at = lo + t * 16u; at < hi; at += 1024u) {
        uint w = at / 4u;
        uint4 v = uint4(now[w], now[w + 1u], now[w + 2u], now[w + 3u]);
        h = (h ^ v) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    // Two rounds in which every word goes into every other.
    h = (h ^ (h >> 16)) * 0x85EBCA6Bu;
    h += h.yzwx;
    h = (h ^ (h >> 13)) * 0xC2B2AE35u;
    h += h.zwxy;
    h ^= h >> 16;
    part[t] = h;
    GroupMemoryBarrierWithGroupSync();
    if (t != 0u || group.x >= pieces) return;
    uint4 all = uint4(0u, 0u, 0u, 0u);
    [loop]
    for (uint i = 0u; i < 64u; i++) {
        all += part[i];
    }
    uint hw = piece * 4u;
    if (compare != 0u) {
        uint4 old = uint4(hashes[hw], hashes[hw + 1u], hashes[hw + 2u], hashes[hw + 3u]);
        differs[(out_at / 4u) + group.x] = any(all != old) ? 1u : 0u;
        if (compare == 2u) {
            hashes[hw] = all.x;
            hashes[hw + 1u] = all.y;
            hashes[hw + 2u] = all.z;
            hashes[hw + 3u] = all.w;
        }
    } else {
        hashes[hw] = all.x;
        hashes[hw + 1u] = all.y;
        hashes[hw + 2u] = all.z;
        hashes[hw + 3u] = all.w;
    }
}
"#;

/// Whether the pieces a flight's compare flags come down to the PC inside
/// the flight itself: with [`late`].
///
/// With the relay the thread that lands flights fetched the flagged pieces
/// with a list of its own on the host's queue, the one the submitting
/// thread keeps filling: the fetch ran behind every flight sent meanwhile.
/// Measured on an RTX 3070 Laptop: 140.9 ms a frame of that thread waiting
/// for fetches, for 63 pieces (3.2 MB) in about five fetches, some 28 ms a
/// fetch spent queued behind newer flights; and the submitting thread
/// waited 81.7 ms a frame in "title memory read" settles for that thread.
///
/// So the compare's list does the fetch: right behind the
/// compare, [`CARD_FETCH`] copies each piece it flagged into a slot of a
/// buffer in the PC's memory ([`CardInflight`]), so when the flight's fence
/// is reached its bytes are there, and the landing merges them
/// (`Shadow::card_merge_relay`) with no list, signal or wait of its own.
/// The merge's "fetched after" is the flight's own send number
/// (`CardPlan::sent_as`): see [`Host::relay_card_back`] for why that is
/// exact and when a landing falls back to the old fetch.
///
/// One run (RTX 5090, fetching inside flights): 1,446 pieces (89 MB) a frame merged with no
/// fetch of their own, none fetched the old way, none overflowing the
/// slots; the relay's waits for fetches went from 78.8 ms a frame (in an earlier run) to
/// 0, the settles for title memory read from 77 to 44 ms a frame, the frame
/// from 255-310 ms to 210-232 ms, the picture right. What it costs where
/// nothing is flagged: one dispatch of one group per compared piece, behind
/// the compare in the same list, that writes the piece's table entry.
pub(super) fn inflight_fetch() -> bool {
    late()
}

/// The bytes of the PC's memory pieces fetched inside flights go to
/// ([`inflight_fetch`]): 64 MiB, 1,024 slots ([`inflight_slots`]). A
/// flight whose flagged pieces find no free slot lands the old way.
pub(super) const INFLIGHT_FETCH_BYTES: u64 = 64 << 20;

/// A slot of [`CARD_FETCH`]: a 64 KiB piece as the compare cuts it, widened
/// to 16 bytes at both ends (one more 16-byte step where the copy does not
/// start at a multiple of 16 in its piece).
pub(crate) const INFLIGHT_SLOT: u64 = (64 << 10) + 16;

/// The slots for `bytes` asked of [`INFLIGHT_FETCH_BYTES`]: one per 64 KiB,
/// rounded down to a power of two (at least 1, at most 2^15: the shader's
/// byte offsets into the slots are 32-bit), so that
/// `ticket % slots` runs on without a jump when the 32-bit ticket wraps
/// (2^32 is a multiple of it; with 1,023 slots it would jump by 4 and two
/// tickets in the air could share a slot). The buffer is `slots` times
/// [`INFLIGHT_SLOT`], a little over `bytes`.
pub(crate) fn inflight_slots(bytes: u64) -> u32 {
    let wanted = (bytes >> 16).clamp(1, 1 << 15);
    1u32 << (63 - wanted.leading_zeros())
}

/// [`CARD_FETCH`]'s table entry for a piece the compare did not flag.
pub(crate) const INFLIGHT_NONE: u32 = 0xffff_ffff;

/// Where piece `i` of `span` starts in its [`CARD_FETCH`] slot, as an
/// offset of the copy: the compare's lower bound of the piece, widened down
/// to 16 bytes ([`CARD_COMPARE_WIDE`], before clamping to the declared range).
/// What `Shadow::card_piece` gives for the piece lies at or above it, and
/// within [`INFLIGHT_SLOT`] of it.
pub(crate) fn inflight_piece_from(span: &crate::shadow::CardSpan, i: u32) -> usize {
    let lo = (span.first + i) as usize * 65536;
    let lo = lo.saturating_sub(span.skew as usize);
    lo & !15
}

/// Whether the ticket `k` of [`CARD_FETCH`]'s counter gets a slot, with
/// every ticket below `floor` landed and `slots` slots: the slot is
/// `k % slots`. The tickets of flights still in the air are at or above
/// `floor` (they are taken in the order the compares run, which is the
/// line's: two compares on different host queues are ordered by a wait,
/// [`meet`]; and flights land in the line's order), so two that get a
/// slot are fewer than `slots` apart and never share one. The arithmetic
/// of the shader.
pub(crate) fn inflight_gets_slot(k: u32, floor: u32, slots: u32) -> bool {
    k.wrapping_sub(floor) < slots
}

/// The fetch inside a flight ([`inflight_fetch`]), run in the compare's list
/// right behind the compare of a declared range (a UAV barrier between):
/// one group per piece (looping where a range has more than 65,535); where
/// `differs` flags the piece, its first thread takes a ticket of the
/// counter (`table`'s dword 0) and, if [`inflight_gets_slot`], the group
/// copies the piece, cut and widened as the compare hashes it, into slot
/// `ticket % slots` of `fetched`. Every piece's entry in `table` (dword 1 +
/// its dword in `differs`) is written: the ticket, also one that got no
/// slot (the landing repeats the test with the plan's `landed`), or
/// [`INFLIGHT_NONE`].
/// Written as [`CARD_COMPARE_WIDE`] is (structured buffers of dwords, the root
/// signature [`card_fetch_root_signature`]'s).
pub(crate) const CARD_FETCH: &str = r#"
#define SLOT 65552u
#define NONE 0xffffffffu
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint landed;   // every ticket below it is landed
    uint slots;    // slots of `fetched`
    uint groups;   // groups dispatched
};
StructuredBuffer<uint> now : register(t0);
RWStructuredBuffer<uint> differs : register(u0);
RWStructuredBuffer<uint> table : register(u1);
RWStructuredBuffer<uint> fetched : register(u2);
groupshared uint ticket;
[numthreads(64, 1, 1)]
void main(uint3 group : SV_GroupID, uint t : SV_GroupIndex) {
    [loop]
    for (uint i = group.x; i < pieces; i += groups) {
        if (t == 0u) {
            uint entry = NONE;
            if (differs[(out_at / 4u) + i] != 0u) {
                uint k;
                InterlockedAdd(table[0], 1u, k);
                entry = k;
            }
            table[1u + (out_at / 4u) + i] = entry;
            ticket = entry;
        }
        GroupMemoryBarrierWithGroupSync();
        uint k = ticket;
        GroupMemoryBarrierWithGroupSync();
        if (k != NONE && (k - landed) < slots) {
            uint piece = first + i;
            uint lo = piece * 65536u;
            lo = lo > skew ? lo - skew : 0u;
            uint hi = min((piece + 1u) * 65536u - skew, size);
            lo = lo & ~15u;
            hi = (hi + 15u) & ~15u;
            uint into = (k % slots) * (SLOT / 4u);
            [loop]
            for (uint at = lo + t * 16u; at < hi; at += 1024u) {
                uint w = at / 4u;
                uint d = into + (at - lo) / 4u;
                fetched[d] = now[w];
                fetched[d + 1u] = now[w + 1u];
                fetched[d + 2u] = now[w + 2u];
                fetched[d + 3u] = now[w + 3u];
            }
        }
    }
}
"#;

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
pub(super) static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// One declared range of a copy in the card's memory, in a submission.
pub(super) struct CardRange {
    pub(super) shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    pub(super) declared: (usize, usize),
    pub(super) span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results, if compared.
    pub(super) at: u32,
    /// Whether the card compares it; else every piece is fetched.
    pub(super) compared: bool,
}

/// What a submission does for copies in the card's memory.
pub(super) struct CardPlan {
    pub(super) ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    pub(super) check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    pub(super) _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    pub(super) lists: Vec<(bool, Prelude)>,
    /// With [`late`], the number of this plan's send of changed ranges
    /// (`QUEUE_ORDER`); else 0.
    pub(super) sent_as: u64,
    /// Whether the compare's list fetches the flagged pieces itself
    /// ([`inflight_fetch`]): every compared range has its [`CARD_FETCH`].
    pub(super) inflight: bool,
    /// The `CardInflight::landed` its [`CARD_FETCH`] was told: which of its
    /// tickets got a slot ([`inflight_gets_slot`]).
    pub(super) inflight_landed: u32,
}

/// One dispatch of CARD_COMPARE_WIDE and, when enabled, CARD_FETCH.
/// Only GPU work is joined (Xyzstk, larpcity/larp#3392). Each CardRange
/// still lands just its own bytes, even when it shares a flag and ticket.
pub(super) struct CardCompare {
    /// Index of the first CardRange for this shadow in the plan.
    pub(super) owner: usize,
    pub(super) first: u32,
    pub(super) skew: u32,
    pub(super) pieces: u32,
    pub(super) at: u32,
}

impl CardCompare {
    /// The compare and fetch must address the same pieces and result dwords.
    pub(super) fn constants(&self, size: u64) -> [u32; 5] {
        [self.first, self.skew, size as u32, self.pieces, self.at * 4]
    }
}

pub(super) struct CardCompares {
    pub(super) runs: smallvec::SmallVec<[CardCompare; 4]>,
    pub(super) next: u32,
    pub(super) capacity: u32,
}

impl CardCompares {
    pub(super) fn new(taken: u32, bytes: u64) -> Self {
        Self {
            runs: smallvec::SmallVec::new(),
            next: taken,
            // The shaders take a byte offset, the CPU indexes dwords.
            capacity: (bytes.min(u64::from(u32::MAX)) / 4) as u32,
        }
    }

    /// Ranges arrive in address order per shadow, so only the last run
    /// can overlap or touch. Reserve the entire span or leave it for the
    /// unconditional fetch, without consuming any additional flags.
    pub(super) fn add(&mut self, owner: usize, span: &crate::shadow::CardSpan, twin: bool) -> Option<u32> {
        // Both shaders form the exclusive piece end in 32-bit bytes.
        // This also bounds the dispatch (card copies are below 1 GiB).
        if !twin || span.pieces == 0 || span.first.checked_add(span.pieces)? > 65_535 {
            return None;
        }
        let last = self.runs.last_mut().filter(|run| {
            run.owner == owner
                && run.skew == span.skew
                && (run.first..=run.first + run.pieces).contains(&span.first)
        });
        let at = match &last {
            Some(run) => run.at + (span.first - run.first),
            None => self.next,
        };
        let end = at.checked_add(span.pieces)?;
        if end > self.capacity {
            return None;
        }
        if let Some(run) = last {
            run.pieces = run.pieces.max(end - run.at);
        } else {
            self.runs.push(CardCompare {
                owner,
                first: span.first,
                skew: span.skew,
                pieces: span.pieces,
                at,
            });
        }
        self.next = self.next.max(end);
        Some(at)
    }
}
