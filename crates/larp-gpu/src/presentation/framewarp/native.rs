use super::*;

const HLSL: &str = include_str!("../framewarp.hlsl");
const PASSES: [windows::core::PCSTR; 6] = [
    s!("CS_ExtractHudDelta"),
    s!("CS_WarpPureRotationAndComposite"),
    s!("CS_ClearAndUpdateReservoir"),
    s!("CS_ForwardSplat"),
    s!("CS_SelectSplatSource"),
    s!("CS_ResolveInpaintComposite"),
];

// Two descriptor tables per submitted list. WarpWork owns a lease
// through the direct or private fence, even on a rejected field.
const SLOTS: usize = 8;
const SRVS: usize = 8;
const UAVS: usize = 5;
const TABLE: usize = SRVS + UAVS;
const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const COPY_DEST: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;
#[cfg(test)]
const COPY_SOURCE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;

const INVERTED: u32 = 1;
const HISTORY: u32 = 2;
const ROTATE: u32 = 4;
const RESERVOIR: u32 = 8;
const SCRGB: u32 = 16;
const UPDATE_RESERVOIR: u32 = 32;
const CLEAR_SPLAT: u32 = 128;
const HUD_PLANES: u32 = 256;

type Resources<'a, const N: usize> = [Option<(&'a ID3D12Resource, DXGI_FORMAT)>; N];

struct Pipelines {
    root: ID3D12RootSignature,
    passes: Vec<ID3D12PipelineState>,
}

fn pipelines(device: &ID3D12Device) -> Result<&'static Pipelines, String> {
    static PIPELINES: OnceLock<Result<Pipelines, String>> = OnceLock::new();
    PIPELINES
        .get_or_init(|| Pipelines::new(device))
        .as_ref()
        .map_err(Clone::clone)
}

impl Pipelines {
    fn new(device: &ID3D12Device) -> Result<Self, String> {
        let ranges = [
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
                NumDescriptors: SRVS as u32,
                ..Default::default()
            },
            D3D12_DESCRIPTOR_RANGE {
                RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_UAV,
                NumDescriptors: UAVS as u32,
                OffsetInDescriptorsFromTableStart: SRVS as u32,
                ..Default::default()
            },
        ];
        let parameters = [
            // 48 matrix DWORDs + 8 options + one table fit in the 64 DWORD
            // root budget. The command list snapshots both constant blocks.
            crate::host::root_param_constants(0, 48),
            crate::host::root_param_constants(1, 8),
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                        NumDescriptorRanges: 2,
                        pDescriptorRanges: ranges.as_ptr(),
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
            ..Default::default()
        };
        // SAFETY: these descriptions and compiled bytecode live through each call.
        unsafe {
            let desc = D3D12_ROOT_SIGNATURE_DESC {
                NumParameters: parameters.len() as u32,
                pParameters: parameters.as_ptr(),
                NumStaticSamplers: 1,
                pStaticSamplers: &sampler,
                ..Default::default()
            };
            let mut blob = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
                .map_err(|e| e.to_string())?;
            let blob = blob.ok_or("missing frame warp root signature blob")?;
            let bytes = std::slice::from_raw_parts(
                blob.GetBufferPointer().cast::<u8>(),
                blob.GetBufferSize(),
            );
            let root: ID3D12RootSignature = device
                .CreateRootSignature(0, bytes)
                .map_err(|e| e.to_string())?;
            let mut passes = Vec::with_capacity(PASSES.len());
            for entry in PASSES {
                let code = crate::host::compile(HLSL, entry, s!("cs_5_1"))
                    .map_err(|e| e.to_string())?;
                let pso = device
                    .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                        pRootSignature: std::mem::transmute_copy(&root),
                        CS: D3D12_SHADER_BYTECODE {
                            pShaderBytecode: code.as_ptr().cast(),
                            BytecodeLength: code.len(),
                        },
                        ..Default::default()
                    })
                    .map_err(|e| e.to_string())?;
                passes.push(pso);
            }
            Ok(Self { root, passes })
        }
    }
}

fn texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
    uav: bool,
    state: D3D12_RESOURCE_STATES,
) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Flags: if uav {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        },
        ..Default::default()
    };
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let mut out = None;
    // SAFETY: the device creates a single-mip 2D texture in its resting state.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            D3D12_HEAP_FLAG_NONE,
            &desc,
            state,
            None,
            &mut out,
        )
    }
    .ok()?;
    // Unit tests use a standalone device without creating the gameplay host.
    #[cfg(not(test))]
    if let Some(resource) = &out {
        crate::hostmem::committed(crate::hostmem::Pool::FrameGen, &heap, resource);
    }
    out
}

fn order_uavs(list: &ID3D12GraphicsCommandList) {
    // SAFETY: a global UAV barrier on the open list orders the splat targets.
    unsafe {
        list.ResourceBarrier(&[D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                    pResource: std::mem::ManuallyDrop::new(None),
                }),
            },
        }]);
    };
}

fn typed_store(device: &ID3D12Device, format: DXGI_FORMAT) -> bool {
    let mut support = D3D12_FEATURE_DATA_FORMAT_SUPPORT {
        Format: format,
        ..Default::default()
    };
    // SAFETY: the feature query writes one properly sized support structure.
    unsafe {
        device
            .CheckFeatureSupport(
                D3D12_FEATURE_FORMAT_SUPPORT,
                std::ptr::from_mut(&mut support).cast(),
                size_of_val(&support) as u32,
            )
            .is_ok()
            && support
                .Support2
                .contains(D3D12_FORMAT_SUPPORT2_UAV_TYPED_STORE)
    }
}

struct Parallax {
    keys: ID3D12Resource,
    scatter: ID3D12Resource,
    background: [ID3D12Resource; 2],
}

#[derive(Clone, Copy, PartialEq)]
struct Layout {
    size: [u32; 2],
    format: DXGI_FORMAT,
    render: [u32; 2],
    depth: DXGI_FORMAT,
    parallax: bool,
    hud: bool,
}

fn depth_srv(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format {
        DXGI_FORMAT_R32_TYPELESS | DXGI_FORMAT_R32_FLOAT => DXGI_FORMAT_R32_FLOAT,
        DXGI_FORMAT_R16_TYPELESS | DXGI_FORMAT_R16_UNORM => DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R24G8_TYPELESS => DXGI_FORMAT_R24_UNORM_X8_TYPELESS,
        DXGI_FORMAT_R32G8X24_TYPELESS => DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS,
        _ => return None,
    })
}

fn plain(desc: D3D12_RESOURCE_DESC, size: [u32; 2]) -> bool {
    desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D
        && desc.DepthOrArraySize == 1
        && desc.MipLevels == 1
        && desc.SampleDesc.Count == 1
        && desc.Width == u64::from(size[0])
        && desc.Height == size[1]
}

struct Buffers {
    layout: Layout,
    heap: ID3D12DescriptorHeap,
    step: usize,
    slots: [Arc<()>; SLOTS],
    bare: [ID3D12Resource; 2],
    alpha: Option<ID3D12Resource>,
    parallax: Option<Parallax>,
}

pub(super) struct Hold {
    _slot: Arc<()>,
    _buffers: Arc<Buffers>,
    _scene: ID3D12Resource,
}

pub(super) struct Context {
    buffers: Arc<Buffers>,
    previous: Option<(usize, View, ConsumedInput, bool)>,
}

impl Buffers {
    fn new(device: &ID3D12Device, layout: Layout) -> Option<Self> {
        let Layout {
            size,
            format,
            render,
            ..
        } = layout;
        if !typed_store(device, format) {
            return None;
        }
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: the heap holds two non-overlapping tables for each lease.
        let (heap, step) = unsafe {
            let heap = device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: kind,
                    NumDescriptors: (2 * TABLE * SLOTS) as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .ok()?;
            (heap, device.GetDescriptorHandleIncrementSize(kind) as usize)
        };
        crate::hostmem::descriptor_heap(device, &heap);
        let bare = || texture(device, size, format, false, READ);
        let parallax = if layout.parallax {
            let half = render.map(|n| n.div_ceil(2));
            let bg = || texture(device, half, DXGI_FORMAT_R16G16B16A16_FLOAT, true, READ);
            Some(Parallax {
                keys: texture(device, render, DXGI_FORMAT_R32_UINT, true, UAV)?,
                scatter: texture(device, render, DXGI_FORMAT_R32_UINT, true, UAV)?,
                background: [bg()?, bg()?],
            })
        } else {
            None
        };
        let alpha = if layout.hud {
            Some(texture(device, size, DXGI_FORMAT_R32_FLOAT, true, READ)?)
        } else {
            None
        };
        Some(Self {
            layout,
            heap,
            step,
            slots: std::array::from_fn(|_| Arc::new(())),
            bare: [bare()?, bare()?],
            alpha,
            parallax,
        })
    }

    fn constants(&self, flags: u32, view: View) -> [u32; 8] {
        [
            self.layout.size[0],
            self.layout.size[1],
            self.layout.render[0],
            self.layout.render[1],
            flags
                | if self.layout.format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                    SCRGB
                } else {
                    0
                },
            (-view.to_clip[2][2] as f32).to_bits(),
            (view.to_clip[3][2] as f32).to_bits(),
            0,
        ]
    }

    fn bind(
        &self,
        device: &ID3D12Device,
        pipelines: &Pipelines,
        matrices: &pose::Matrices,
        list: &ID3D12GraphicsCommandList,
        slot: usize,
        srvs: Resources<'_, SRVS>,
        uavs: Resources<'_, UAVS>,
    ) {
        // SAFETY: descriptors occupy only this fence-protected table. Descriptions
        // for absent bindings create typed null descriptors.
        unsafe {
            let start = slot * self.step * TABLE;
            let base = self.heap.GetCPUDescriptorHandleForHeapStart().ptr + start;
            for (i, binding) in srvs.into_iter().enumerate() {
                let null_format = if i == 4 || i == 5 {
                    DXGI_FORMAT_R32_FLOAT
                } else {
                    DXGI_FORMAT_R16G16B16A16_FLOAT
                };
                let (resource, format) =
                    binding.map_or((None, null_format), |(r, f)| (Some(r), f));
                let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        Texture2D: D3D12_TEX2D_SRV {
                            MipLevels: 1,
                            ..Default::default()
                        },
                    },
                };
                device.CreateShaderResourceView(
                    resource,
                    Some(&desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: base + i * self.step,
                    },
                );
            }
            for (i, binding) in uavs.into_iter().enumerate() {
                let null_format = match i {
                    1 => DXGI_FORMAT_R32_FLOAT,
                    2 | 3 => DXGI_FORMAT_R32_UINT,
                    _ => DXGI_FORMAT_R16G16B16A16_FLOAT,
                };
                let (resource, format) =
                    binding.map_or((None, null_format), |(r, f)| (Some(r), f));
                let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                    Format: format,
                    ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                    ..Default::default()
                };
                device.CreateUnorderedAccessView(
                    resource,
                    None,
                    Some(&desc),
                    D3D12_CPU_DESCRIPTOR_HANDLE {
                        ptr: base + (SRVS + i) * self.step,
                    },
                );
            }
            list.SetDescriptorHeaps(&[Some(self.heap.clone())]);
            list.SetComputeRootSignature(&pipelines.root);
            list.SetComputeRoot32BitConstants(0, 48, matrices.as_ptr().cast(), 0);
            let gpu = self.heap.GetGPUDescriptorHandleForHeapStart().ptr + start as u64;
            list.SetComputeRootDescriptorTable(2, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: gpu });
        }
    }

    fn dispatch(
        &self,
        pipelines: &Pipelines,
        list: &ID3D12GraphicsCommandList,
        pass: usize,
        constants: [u32; 8],
        size: [u32; 2],
    ) {
        // SAFETY: this list is open, and bind installed this pipeline's root and descriptors.
        unsafe {
            list.SetPipelineState(&pipelines.passes[pass]);
            list.SetComputeRoot32BitConstants(
                1,
                constants.len() as u32,
                constants.as_ptr().cast(),
                0,
            );
            list.Dispatch(size[0].div_ceil(16), size[1].div_ceil(16), 1);
        }
    }
}

/// The caller brackets scene for COPY_SOURCE. Depth and an optional
/// already-composited picture are shader-readable. Output is in UAV.
/// Tequila normally draws the HUD planes after this pass, so it has no
/// HUD delta to extract and needs no coverage allocation.
#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    state: &mut Option<Context>,
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    scene: &ID3D12Resource,
    shown: Option<&ID3D12Resource>,
    output: &ID3D12Resource,
    inputs: &WarpFrameInputs,
    target: &View,
    previous_stamp: u64,
    parallax: bool,
) -> Option<Hold> {
    // SAFETY: callers hold live references for the entire recording.
    let (src, dst, depth) =
        unsafe { (scene.GetDesc(), output.GetDesc(), inputs.depth.GetDesc()) };
    let size = [u32::try_from(dst.Width).ok()?, dst.Height];
    let render = inputs.depth_size;
    if !plain(src, size)
        || !plain(dst, size)
        || render.contains(&0)
        || !plain(depth, [u32::try_from(depth.Width).ok()?, depth.Height])
        || u64::from(render[0]) > depth.Width
        || render[1] > depth.Height
        || (parallax
            && depth
                .Flags
                .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE))
    {
        return None;
    }
    let format = match src.Format {
        DXGI_FORMAT_R8G8B8A8_TYPELESS | DXGI_FORMAT_R8G8B8A8_UNORM_SRGB => {
            DXGI_FORMAT_R8G8B8A8_UNORM
        }
        DXGI_FORMAT_B8G8R8A8_TYPELESS | DXGI_FORMAT_B8G8R8A8_UNORM_SRGB => {
            DXGI_FORMAT_B8G8R8A8_UNORM
        }
        DXGI_FORMAT_R10G10B10A2_TYPELESS => DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_TYPELESS => DXGI_FORMAT_R16G16B16A16_FLOAT,
        other => other,
    };
    if format != dst.Format
        || !matches!(
            format,
            DXGI_FORMAT_R8G8B8A8_UNORM
                | DXGI_FORMAT_B8G8R8A8_UNORM
                | DXGI_FORMAT_R10G10B10A2_UNORM
                | DXGI_FORMAT_R16G16B16A16_FLOAT
        )
    {
        return None;
    }
    if let Some(full) = shown {
        // SAFETY: the optional SRV must be a distinct, same-size picture.
        let desc = unsafe { full.GetDesc() };
        if full == scene
            || full == output
            || !plain(desc, size)
            || desc.Format != format
            || desc
                .Flags
                .contains(D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE)
        {
            return None;
        }
    }
    // Rotation never samples depth. Do not require an SRV-compatible
    // depth format on that path (fully typed DSV copies are common).
    let depth_fmt = if parallax {
        depth_srv(depth.Format)?
    } else {
        DXGI_FORMAT_UNKNOWN
    };
    let layout = Layout {
        size,
        format,
        render,
        depth: depth_fmt,
        parallax,
        hud: shown.is_some(),
    };
    let pipelines = pipelines(device)
        .map_err(|error| {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(%error, "native frame warp shaders unavailable"));
        })
        .ok()?;
    if state
        .as_ref()
        .is_none_or(|ctx| ctx.buffers.layout != layout)
    {
        *state = None;
        *state = Some(Context {
            buffers: Arc::new(Buffers::new(device, layout)?),
            previous: None,
        });
    }
    let ctx = state.as_mut()?;
    let b = &ctx.buffers;
    let slot = b.slots.iter().position(|s| Arc::strong_count(s) == 1)?;
    let hold = Hold {
        _slot: b.slots[slot].clone(),
        _buffers: b.clone(),
        _scene: scene.clone(),
    };
    let previous = ctx.previous.filter(|(_, _, stamp, inverted)| {
        !inputs.reset
            && stamp.compatible(inputs.consumed)
            && stamp.frame_ns == previous_stamp
            && *inverted == inputs.depth_inverted
    });
    let current = previous.map_or(0, |(i, ..)| 1 - i);
    let old = 1 - current;
    let prev_view = previous.map_or(inputs.view, |(_, view, ..)| view);
    let bare = &b.bare[current];
    let p = b.parallax.as_ref();
    let bg_fmt = DXGI_FORMAT_R16G16B16A16_FLOAT;
    let full = shown.unwrap_or(bare);
    let mut flags = if inputs.depth_inverted { INVERTED } else { 0 };
    if shown.is_none() {
        flags |= HUD_PLANES;
    }
    if previous.is_some() {
        flags |= HISTORY;
    }
    // SAFETY: the same graphics queue orders frame-to-frame use of both
    // ping-pong pairs. Only the descriptors need a separate fence lease.
    unsafe {
        list.ResourceBarrier(&[transition(bare, READ, COPY_DEST)]);
        list.CopyResource(bare, scene);
        list.ResourceBarrier(&[transition(bare, COPY_DEST, READ)]);
        if let Some(alpha) = &b.alpha {
            list.ResourceBarrier(&[transition(alpha, READ, UAV)]);
        }
        if let Some(p) = p {
            list.ResourceBarrier(&[transition(&p.background[current], READ, UAV)]);
        }
    }
    let source = Some((bare, format));
    let depth = parallax.then_some((&inputs.depth, depth_fmt));
    let background = p.map(|p| (&p.background[old], bg_fmt));
    let dispatch = |pass, flags, extent| {
        b.dispatch(
            pipelines,
            list,
            pass,
            b.constants(flags, inputs.view),
            extent,
        )
    };
    if b.alpha.is_some() || p.is_some() {
        b.bind(
            device,
            pipelines,
            &pose::matrices(&inputs.view, &inputs.view, &prev_view),
            list,
            2 * slot,
            [
                None,
                source,
                Some((full, format)),
                None,
                depth,
                None,
                background,
                None,
            ],
            [
                None,
                b.alpha.as_ref().map(|a| (a, DXGI_FORMAT_R32_FLOAT)),
                None,
                None,
                p.map(|p| (&p.background[current], bg_fmt)),
            ],
        );
        if let Some(alpha) = &b.alpha {
            dispatch(0, flags, size);
            // SAFETY: the final composite reads coverage on this list.
            unsafe { list.ResourceBarrier(&[transition(alpha, UAV, READ)]) };
        }
        if let Some(p) = p {
            dispatch(2, flags | UPDATE_RESERVOIR, render.map(|n| n.div_ceil(2)));
            // SAFETY: this frame's background becomes the next frame's history.
            unsafe { list.ResourceBarrier(&[transition(&p.background[current], UAV, READ)]) };
        }
    }
    b.bind(
        device,
        pipelines,
        &pose::matrices(&inputs.view, target, &prev_view),
        list,
        2 * slot + 1,
        [
            source,
            source,
            Some((full, format)),
            Some((&b.bare[old], format)),
            depth,
            b.alpha.as_ref().map(|a| (a, DXGI_FORMAT_R32_FLOAT)),
            background,
            None,
        ],
        [
            Some((output, format)),
            None,
            p.map(|p| (&p.keys, DXGI_FORMAT_R32_UINT)),
            p.map(|p| (&p.scatter, DXGI_FORMAT_R32_UINT)),
            None,
        ],
    );
    if p.is_some() {
        if previous.is_some() {
            flags |= RESERVOIR;
        }
        order_uavs(list);
        dispatch(2, flags | CLEAR_SPLAT, render);
        for pass in [3, 4, 5] {
            order_uavs(list);
            dispatch(pass, flags, if pass == 5 { size } else { render });
        }
    } else {
        dispatch(1, flags | ROTATE, size);
    }
    ctx.previous = Some((current, inputs.view, inputs.consumed, inputs.depth_inverted));
    Some(hold)
}
#[cfg(test)]
mod tests;
