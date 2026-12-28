//! The display planes of a present, drawn into the window's back buffer.
//!
//! The title hands the display one or two planes with each present
//! (`frame_end`): its back buffer, and, where its video settings ask for a
//! user interface of its own size (its Series S preset does), a second
//! back buffer that its HUD phase draws the whole interface into: start
//! screen, menus, map, HUD (`pass_rphase_hud_postfx_q`; with one plane it
//! draws the interface into a target of its own and lays that over its
//! back buffer itself). Each plane covers the whole screen (the placement
//! it passes is the constant 0, 0, 1, 1) whatever its size, and the
//! console's display lays them over each other.
//!
//! The window's back buffer has the first plane's resolution. Later planes
//! are sampled over the full buffer and blended in the order the title
//! gives them, so a 4K interface scales to a 1080p scene. The interface is
//! premultiplied by its alpha when drawn into its cleared target, so the
//! composition uses blend factors one and one minus source alpha.
//!
//! Where the title presents one plane it lays the interface over its
//! picture itself: by the same factors on an SDR output (its shaders
//! 0602c2384acbb3b2 and a78d088fa55aa495), in light on an HDR10 one, before
//! the picture is encoded for the display (88f437208de70cbf and
//! 6cf64d35bc433830). [`in_light`] says where the layer does as that.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

const SOURCE: &str = r#"
Texture2D<float4> plane : register(t0);
Texture2D<float4> scene : register(t1);
SamplerState stretch : register(s0);
cbuffer Params : register(b0) {
    float paper_white_nits;
    uint flags;
};
struct Corner {
    float4 at : SV_Position;
    float2 uv : TEXCOORD0;
};
Corner corner(uint i : SV_VertexID) {
    Corner c;
    c.uv = float2(float(i & 1), float(i >> 1)) * 2.0;
    c.at = float4(c.uv.x * 2.0 - 1.0, 1.0 - c.uv.y * 2.0, 0.0, 1.0);
    return c;
}
float3 linear_to_pq(float3 nits) {
    float3 y = saturate(nits / 10000.0);
    float3 p = pow(y, 0.1593017578125);
    return pow((0.8359375 + 18.8515625 * p) / (1.0 + 18.6875 * p), 78.84375);
}
float3 pq_to_linear(float3 code) {
    float3 p = pow(saturate(code), 1.0 / 78.84375);
    return 10000.0 * pow(max(p - 0.8359375, 0.0) / (18.8515625 - 18.6875 * p), 1.0 / 0.1593017578125);
}
float3 to_2020(float3 lin709) {
    return float3(
        0.6274039 * lin709.r + 0.3292830 * lin709.g + 0.0433131 * lin709.b,
        0.0690973 * lin709.r + 0.9195404 * lin709.g + 0.0113623 * lin709.b,
        0.0163914 * lin709.r + 0.0880133 * lin709.g + 0.8955953 * lin709.b
    );
}
float4 texel(Corner c) : SV_Target {
    float4 col = plane.Sample(stretch, c.uv);
    // flags & 2: SDR UI plane over HDR10 PQ back buffer (un-premultiply before sRGB->PQ, then re-premultiply)
    if ((flags & 2u) != 0u) {
        float alpha = saturate(col.a);
        float3 straight = col.rgb / max(alpha, 1e-4);
        col.rgb = linear_to_pq(to_2020(pow(saturate(straight), 2.2)) * paper_white_nits) * alpha;
        col.a = alpha;
    }
    return col;
}
// The interface's light, and what part of the scene's comes through it: as
// the title's shader 6cf64d35bc433830 has them (the colour stays multiplied
// by its alpha, and what it covers is the alpha to the power 0.65).
float4 plane_light(float4 col) {
    return float4(to_2020(pow(saturate(col.rgb), 2.2)) * paper_white_nits, 1.0 - pow(saturate(col.a), 0.65));
}
float3 scene_light(Corner c) {
    return pq_to_linear(scene.Load(int3(c.at.xy, 0)).rgb);
}
// Over a target that holds the scene: left as it is where the plane is empty.
float4 over_scene(Corner c) : SV_Target {
    float4 col = plane.Sample(stretch, c.uv);
    if (!any(col)) discard;
    float4 ui = plane_light(col);
    return float4(linear_to_pq(ui.rgb + ui.a * scene_light(c)), 1.0);
}
// How much of `over_scene`'s pixel is the interface's, for one who takes the
// two apart by the display's codes, shown = interface + (1 - cover) * scene:
// as much as does not follow the scene when that changes, more where the
// interface would be left with less than nothing. Rounded up to the target's
// steps: no pixel with an interface on it is told to have none.
float4 cover_of_scene(Corner c) : SV_Target {
    float4 col = plane.Sample(stretch, c.uv);
    if (!any(col)) discard;
    float4 ui = plane_light(col);
    float3 now = scene_light(c);
    float3 more = max(now, 0.5);
    float3 less = more * 0.5;
    float3 follows = (linear_to_pq(ui.rgb + ui.a * more) - linear_to_pq(ui.rgb + ui.a * less))
        / (linear_to_pq(more) - linear_to_pq(less));
    float3 most = linear_to_pq(ui.rgb + ui.a * now) / linear_to_pq(now);
    float3 through = min(follows, most);
    float cover = 1.0 - saturate(min(through.r, min(through.g, through.b)));
    return max(ceil(cover * 255.0), 1.0) / 255.0;
}
"#;

/// A view that reads its texture's alpha in all four channels.
const ALPHA_ALONE: u32 = 3 | 3 << 3 | 3 << 6 | 3 << 9 | 1 << 12;

/// Draws whose views a heap of ours holds, used as a ring: they last until
/// their list has run, and a present records one draw for each plane.
const DRAWS: u32 = 64;
/// The views of a draw: the plane, and the scene it is laid over in light.
const VIEWS: u32 = 2;

/// How a plane goes into its target.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Laid {
    /// In place of what the target holds.
    Alone,
    /// Blended over it as the display's codes are.
    Blended,
    /// Computed from it, in light ([`in_light`]).
    InLight,
}

/// `LARP_HDR_UI_LIGHT` (unset: at a 4K output; 1: at every one; 0: at none):
/// the title's interface is laid over an HDR10 picture of `size` in light,
/// its white as bright as `crate::hdr::interface_white` says, which is how
/// the title shows it where it has no plane of its own: at 4K without
/// `LARP_UI_PLANE_4K`. Else its colours are blended as the codes they are
/// encoded in for the display, white at `crate::hdr::paper_white`: that is
/// not how light mixes, and darkens the scene under a translucent panel far
/// more than the title means to.
///
/// (One difference is left: from nine tenths of the display's peak on the
/// title dims what it shows a little, there the interface and the scene
/// together, here the scene alone.)
pub(crate) fn in_light(size: [u32; 2]) -> bool {
    static ASKED: OnceLock<Option<bool>> = OnceLock::new();
    crate::hdr::hdr_active()
        && light_at(size, *ASKED.get_or_init(|| light_asked(std::env::var("LARP_HDR_UI_LIGHT").ok().as_deref())))
}

fn light_at(size: [u32; 2], asked: Option<bool>) -> bool {
    asked.unwrap_or(size == [3840, 2160])
}

fn light_asked(value: Option<&str>) -> Option<bool> {
    match value?.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

/// What the planes are drawn with: the heap of their views, the root
/// signature, and a pipeline for each back buffer format and way to lay one
/// (`None`: the host refused).
struct Pass {
    views: ID3D12DescriptorHeap,
    cpu: usize,
    gpu: u64,
    step: u32,
    next: AtomicU32,
    root: ID3D12RootSignature,
    made: Mutex<Vec<(i32, Laid, Option<ID3D12PipelineState>)>>,
}

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for Pass {}
// SAFETY: as above.
unsafe impl Sync for Pass {}

fn pass(device: &ID3D12Device) -> Option<&'static Pass> {
    static PASS: OnceLock<Option<Pass>> = OnceLock::new();
    PASS.get_or_init(|| match Pass::new(device) {
        Ok(pass) => Some(pass),
        Err(e) => {
            tracing::warn!(error = %e, "present planes: nothing to draw them with, only the first is shown, if it has the window's size");
            None
        }
    })
    .as_ref()
}

impl Pass {
    fn new(device: &ID3D12Device) -> windows::core::Result<Pass> {
        let kind = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        let range = D3D12_DESCRIPTOR_RANGE {
            RangeType: D3D12_DESCRIPTOR_RANGE_TYPE_SRV,
            NumDescriptors: VIEWS,
            BaseShaderRegister: 0,
            RegisterSpace: 0,
            OffsetInDescriptorsFromTableStart: D3D12_DESCRIPTOR_RANGE_OFFSET_APPEND,
        };
        let params = [
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE { NumDescriptorRanges: 1, pDescriptorRanges: &range },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
            D3D12_ROOT_PARAMETER {
                ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
                Anonymous: D3D12_ROOT_PARAMETER_0 {
                    Constants: D3D12_ROOT_CONSTANTS {
                        ShaderRegister: 0,
                        RegisterSpace: 0,
                        Num32BitValues: 2,
                    },
                },
                ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            },
        ];
        let sampler = D3D12_STATIC_SAMPLER_DESC {
            Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
            AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
            ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
            MaxLOD: f32::MAX,
            ShaderRegister: 0,
            RegisterSpace: 0,
            ShaderVisibility: D3D12_SHADER_VISIBILITY_PIXEL,
            ..Default::default()
        };
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: params.len() as u32,
            pParameters: params.as_ptr(),
            NumStaticSamplers: 1,
            pStaticSamplers: &sampler,
            Flags: D3D12_ROOT_SIGNATURE_FLAG_NONE,
        };
        // SAFETY: the description points at the live parameter, range and
        // sampler; the blob's bytes are used before it is dropped; plain
        // heap creation and queries.
        unsafe {
            let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
            D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)?;
            let blob = blob.ok_or_else(windows::core::Error::empty)?;
            let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
            let views: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: kind,
                NumDescriptors: DRAWS * VIEWS,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                NodeMask: 0,
            })?;
            crate::hostmem::descriptor_heap(device, &views);
            Ok(Pass {
                cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                step: device.GetDescriptorHandleIncrementSize(kind),
                views,
                next: AtomicU32::new(0),
                root,
                made: Mutex::default(),
            })
        }
    }

    /// The pipeline that draws a plane, `laid` so, into a target of `format`.
    fn pipeline(&self, device: &ID3D12Device, format: DXGI_FORMAT, laid: Laid) -> Option<ID3D12PipelineState> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (format.0, laid)) {
            return pipeline.clone();
        }
        let pipeline = match self.make(device, format, laid) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                let (blend, light) = (laid == Laid::Blended, laid == Laid::InLight);
                tracing::warn!(error = %e, format = format.0, blend, light, "present planes: no pipeline to draw one, it is not shown");
                None
            }
        };
        made.push((format.0, laid, pipeline.clone()));
        pipeline
    }

    fn make(&self, device: &ID3D12Device, format: DXGI_FORMAT, laid: Laid) -> windows::core::Result<ID3D12PipelineState> {
        use windows::core::s;
        let vs = crate::host::compile(SOURCE, s!("corner"), s!("vs_5_1"))?;
        let ps = match (laid, format) {
            (Laid::InLight, DXGI_FORMAT_R8_UNORM) => s!("cover_of_scene"),
            (Laid::InLight, _) => s!("over_scene"),
            _ => s!("texel"),
        };
        let ps = crate::host::compile(SOURCE, ps, s!("ps_5_1"))?;
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() };
        let mut blending = D3D12_BLEND_DESC::default();
        blending.RenderTarget[0] = D3D12_RENDER_TARGET_BLEND_DESC {
            BlendEnable: (laid == Laid::Blended).into(),
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_INV_SRC_ALPHA,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let mut targets = [DXGI_FORMAT_UNKNOWN; 8];
        targets[0] = format;
        // SAFETY: the description points at live data through the call.
        unsafe {
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&self.root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                BlendState: blending,
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                NumRenderTargets: 1,
                RTVFormats: targets,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            device.CreateGraphicsPipelineState(&desc)
        }
    }
}

/// Records into `list`, a list of the layer's own, the draw of `plane`
/// over all of `back`: `back` a render target of `size` and `format`,
/// `plane` readable by pixel shaders and viewed as `viewed`; blended over
/// what `back` holds (`blend`) or in place of it. The draw sets the list's
/// descriptor heap, root signature, pipeline, target, viewport, scissor
/// and topology and puts none of them back. False if nothing was drawn.
///
/// `scene`, readable by pixel shaders too, is the picture of `size` that
/// `plane` alone is laid over: where that is done [`in_light`], it is
/// computed from it, and the rest of `back`, which holds the same picture,
/// stays as it is.
///
/// Into a target of one channel goes how much of what is under it the plane
/// covers (`crate::dlssfg`, for Streamline): its alpha, or what comes to the
/// same in light.
pub(crate) fn record(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    plane: &ID3D12Resource,
    viewed: DXGI_FORMAT,
    blend: bool,
    scene: Option<&ID3D12Resource>,
) -> bool {
    let Some(pass) = pass(&host.device) else { return false };
    let scene = scene.filter(|_| blend && in_light(size));
    let laid = match (blend, scene) {
        (false, _) => Laid::Alone,
        (true, None) => Laid::Blended,
        (true, Some(_)) => Laid::InLight,
    };
    // (An alpha is no colour to be encoded for the display.)
    let hdr = crate::hdr::hdr_active() && format != DXGI_FORMAT_R8_UNORM;
    let flags: u32 = if hdr && blend { 2 } else if hdr { 1 } else { 0 };
    let white = if laid == Laid::InLight { crate::hdr::interface_white() } else { crate::hdr::paper_white() };
    let target = host.rtv(0, Some(back), None);
    draw(pass, &host.device, list, target, size, format, laid, (plane, viewed), scene, [white.to_bits(), flags])
}

/// [`record`]'s draw, `laid` so into the view `target` with the shader's
/// `constants`.
fn draw(
    pass: &Pass,
    device: &ID3D12Device,
    list: &ID3D12GraphicsCommandList,
    target: D3D12_CPU_DESCRIPTOR_HANDLE,
    size: [u32; 2],
    format: DXGI_FORMAT,
    laid: Laid,
    (plane, viewed): (&ID3D12Resource, DXGI_FORMAT),
    scene: Option<&ID3D12Resource>,
    constants: [u32; 2],
) -> bool {
    let Some(pipeline) = pass.pipeline(device, format, laid) else { return false };
    let slot = pass.next.fetch_add(1, Ordering::Relaxed) % DRAWS * VIEWS;
    let alpha = format == DXGI_FORMAT_R8_UNORM;
    let mapping = if alpha && scene.is_none() { ALPHA_ALONE } else { D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING };
    // (Without a scene its view, read by no shader then, is the plane's too:
    // every view of a table is to be one.)
    let views = [(plane, viewed), scene.map_or((plane, viewed), |scene| (scene, DXGI_FORMAT_R10G10B10A2_UNORM))];
    let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: pass.gpu + u64::from(slot * pass.step) };
    // SAFETY: an open list; a slot of our heap; live resources and objects
    // (the pass's own live as long as the process).
    unsafe {
        for (i, (texture, format)) in views.into_iter().enumerate() {
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
                Shader4ComponentMapping: mapping,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2D: D3D12_TEX2D_SRV { MostDetailedMip: 0, MipLevels: 1, ..Default::default() },
                },
            };
            let cpu = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: pass.cpu + ((slot + i as u32) * pass.step) as usize };
            device.CreateShaderResourceView(texture, Some(&view), cpu);
            crate::shows::wrote(cpu, Some(texture), "as a pass's view of a plane");
        }
        list.SetDescriptorHeaps(&[Some(pass.views.clone())]);
        list.SetGraphicsRootSignature(&pass.root);
        list.SetPipelineState(&pipeline);
        list.SetGraphicsRootDescriptorTable(0, gpu);
        list.SetGraphicsRoot32BitConstants(1, constants.len() as u32, constants.as_ptr().cast(), 0);
        list.OMSetRenderTargets(1, Some(&target), false, None);
        list.RSSetViewports(&[D3D12_VIEWPORT {
            TopLeftX: 0.0,
            TopLeftY: 0.0,
            Width: size[0] as f32,
            Height: size[1] as f32,
            MinDepth: 0.0,
            MaxDepth: 1.0,
        }]);
        list.RSSetScissorRects(&[RECT { left: 0, top: 0, right: size[0] as i32, bottom: size[1] as i32 }]);
        list.IASetPrimitiveTopology(windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4));
        list.DrawInstanced(3, 1, 0, 0);
    }
    true
}

#[cfg(test)]
mod tests;
