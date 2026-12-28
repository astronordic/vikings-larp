//! Compute pass that converts the title's G-buffer targets into the linear guides
//! expected by DLSS Ray Reconstruction (`NVSDK_NGX_Feature_SuperSamplingDenoising`):
//! - Diffuse albedo (`RGBA16F`, linearized via sRGB SRV when the backing is typeless)
//! - Specular albedo (`RGBA16F`, integrated with `EnvBRDFApprox2` from F0 and N·V)
//! - Normals + packed roughness (`RGBA16F`, `oct24` decoded + normalized, `1 - gloss`)
//! - Hit distance (`R16F`, `DLSSD.SpecularHitDistance`), written every frame: the depth-aware 5x5
//!   harmonic mean of the active [`crate::rrhit`] snapshot on glossy surfaces, 64 m on rough ones, the sky
//!   and wherever no snapshot was taken ([`crate::rrdecode`]; larp-more-better v0.6.3, GPL-3.0-or-later)
//!
//! Every input is sanitized (NaN, infinity, negative) before NGX sees it. With
//! `LARP_RR_FOLD_CLEAN` the pass writes the clean copies of the colour and the
//! motion vectors too, in place of a pass of their own (`crate::dlss`, `sanitize`).
//! With `LARP_RR_WATER` the title's water has guides of its own where it lies in front ([`super::water`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use smallvec::SmallVec;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{Map, Normals, Roughness, Specular};
use crate::barriers::{Texture, record_textures, srv_to_uav_around};
use crate::host::HostList;

pub(super) const NOV: f32 = 0.5;
pub(super) const UNWRITTEN: f32 = 0.5;
const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
const HIT_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R16_FLOAT;
const REACTIVE_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8_UNORM;
const GROUP: u32 = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kinds {
    pub oct24: bool,
    pub rough_channel: u32,
    pub gloss: bool,
    pub specular: u32,
    /// The pass can write DLSS's clean input copies.
    pub fold_clean: bool,
    /// The pass can write the guides of the title's water.
    pub water: bool,
}

impl Kinds {
    pub(super) fn of(map: &Map) -> Kinds {
        Kinds {
            oct24: map.normals_kind == Normals::Oct24,
            rough_channel: if map.roughness == Roughness::Packed { 3 } else { 0 },
            gloss: matches!(map.roughness, Roughness::Gloss(_)),
            specular: match map.specular_kind {
                Specular::Albedo => 0,
                Specular::F0 => 1,
                Specular::F0Squared => 2,
            },
            fold_clean: crate::dlss::fold_clean(),
            water: super::water::compiled(),
        }
    }

    fn defines(&self) -> String {
        format!(
            "#define OCT24 {}\n#define ROUGH_CHANNEL {}\n#define GLOSS {}\n#define SPECULAR {}\n#define UNWRITTEN {:?}\n\
             #define FOLD_CLEAN {}\n#define WATER {}\n{}",
            u32::from(self.oct24),
            self.rough_channel,
            u32::from(self.gloss),
            self.specular,
            UNWRITTEN,
            u32::from(self.fold_clean),
            u32::from(self.water),
            crate::rrdecode::defines(),
        )
    }

    /// The pass's whole source for these kinds.
    fn source(&self) -> String {
        let clean = if self.fold_clean { crate::dlss::CLEAN_HLSL } else { "" };
        let water = if self.water { super::water::LAYOUT } else { "" };
        format!("{}{}{clean}{water}{SOURCE}", self.defines(), crate::rrdecode::HLSL)
    }
}

// VODKA v0.8.0 #4047 (GPL-3.0-or-later): the root signature is made in code
// ([`root_signature`]), not embedded with `[RootSignature(...)]`.
const SOURCE: &str = r#"
cbuffer Constants : register(b0) {
    uint width;
    uint height;
    float nov;
    uint camera;
    float3 right;
    float scale_x;
    float3 up;
    float scale_y;
    float3 back;
    // bit 0: a hit distance snapshot is bound; 1: mask output; 2: depth; 3: depth inverted; 4: title mask; 5: glass;
    // 6: a clean copy of the colour; 7: of the motion vectors; 8: a broken colour takes those around it; 9: the water
    uint flags;
    uint hit_width;
    uint hit_height;
    float near_plane;
    float far_plane;
    // The count of the frame, for the water's.
    uint frame;
};
Texture2D<float4> albedo_in : register(t0);
Texture2D<float4> normals_in : register(t1);
Texture2D<float4> rough_in : register(t2);
Texture2D<float4> specular_in : register(t3);
// The active region of the reflections' hit distance (`crate::rrhit`), signed metres in red.
Texture2D<float> hit_in : register(t4);
Texture2D<float4> color_in : register(t5);
Texture2D<float> depth_in : register(t6);
Texture2D<float> reactive_in : register(t7);
Texture2D<float> transparency_in : register(t8);
RWTexture2D<float4> albedo_out : register(u0);
RWTexture2D<float4> specular_out : register(u1);
RWTexture2D<float4> normals_out : register(u2);
RWTexture2D<float> hit_out : register(u3);
RWTexture2D<unorm float> reactive_out : register(u4);
#if FOLD_CLEAN
Texture2D<float4> vectors_in : register(t9);
RWTexture2D<float4> clean_color_out : register(u5);
RWTexture2D<float4> clean_vectors_out : register(u6);
#endif
#if WATER
RWByteAddressBuffer water : register(u7);
#endif

float3 oct24(float3 gba) {
    uint3 b = (uint3)round(saturate(gba) * 255.0);
    uint p = b.x | (b.y << 8) | (b.z << 16);
    float2 e = float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff)) / 2047.5 - 1.0;
    float3 n = float3(e, 1.0 - abs(e.x) - abs(e.y));
    float t = saturate(-n.z);
    n.x -= n.x >= 0.0 ? t : -t;
    n.y -= n.y >= 0.0 ? t : -t;
    return n;
}

float3 EnvBRDFApprox2(float3 SpecularColor, float alpha, float NoV) {
    NoV = saturate(abs(NoV));
    float4 X;
    X.x = 1.f;
    X.y = NoV;
    X.z = NoV * NoV;
    X.w = NoV * X.z;
    float4 Y;
    Y.x = 1.f;
    Y.y = alpha;
    Y.z = alpha * alpha;
    Y.w = alpha * Y.z;
    float2x2 M1 = float2x2(0.99044f, -1.28514f, 1.29678f, -0.755907f);
    float3x3 M2 = float3x3(1.f, 2.92338f, 59.4188f, 20.3225f, -27.0302f, 222.592f, 121.563f, 626.13f, 316.627f);
    float2x2 M3 = float2x2(0.0365463f, 3.32707f, 9.0632f, -9.04756f);
    float3x3 M4 = float3x3(1.f, 3.59685f, -1.36772f, 9.04401f, -16.3174f, 9.22949f, 5.56589f, 19.7886f, -20.2123f);
    float bias = dot(mul(M1, X.xy), Y.xy) * rcp(dot(mul(M2, X.xyw), Y.xyw));
    float scale = dot(mul(M3, X.xy), Y.xy) * rcp(dot(mul(M4, X.xzw), Y.xyw));
    bias *= saturate(SpecularColor.g * 50);
    return mad(SpecularColor, max(0, scale), max(0, bias));
}

// N.V at `pixel`, from the camera if there is one.
float view_angle(uint2 pixel, float3 n) {
    float n_dot_v = nov;
    if (camera != 0) {
        float2 ndc = float2(((float)pixel.x + 0.5) / width * 2.0 - 1.0, 1.0 - ((float)pixel.y + 0.5) / height * 2.0);
        float3 ray = normalize(ndc.x / scale_x * right + ndc.y / scale_y * up - back);
        n_dot_v = dot(n, -ray);
    }
    return n_dot_v;
}

#if WATER
// Writes the guides of the title's water (`rr/water.rs`) where it lies in front of the scene; false where it does not.
bool water_guides(uint2 pixel) {
    uint2 size = uint2(width, height);
    // The lists of a frame are recorded two counts apart at most: water older than that was left by an earlier one.
    if ((int)(frame - water.Load(larp_water_tile(pixel, size) * 4)) > 2) {
        return false;
    }
    uint at = larp_water_texel(pixel, size);
    uint2 texel = water.Load2(at);
    if (texel.y == 0) {
        return false;
    }
    // Used up: the next frame's conversion finds water here only if its own frame's was kept.
    water.Store(at + 4, 0);
    // The nearer depth is the larger one. A little behind is the same surface, in a depth that has the water in it.
    if (!(asfloat(texel.y) >= depth_in[pixel] * 0.999)) {
        return false;
    }
    float3 n = normalize(oct24(float3(texel.x & 255, (texel.x >> 8) & 255, (texel.x >> 16) & 255) / 255.0));
    float roughness = (texel.x >> 24) / 255.0;
    albedo_out[pixel] = float4(0.0, 0.0, 0.0, 1.0);
    specular_out[pixel] = float4(EnvBRDFApprox2(float3(0.02, 0.02, 0.02), roughness * roughness, view_angle(pixel, n)), 1.0);
    normals_out[pixel] = float4(n, roughness);
    hit_out[pixel] = 0.0;
    return true;
}
#endif

[numthreads(8, 8, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= width || id.y >= height) {
        return;
    }
#if FOLD_CLEAN
    if ((flags & 64u) != 0u) {
        float4 color = larp_texel(color_in, int2(id.xy), int2(width, height), (flags & 256u) != 0u);
        clean_color_out[id.xy] = larp_clean(color, true);
    }
    if ((flags & 128u) != 0u) {
        clean_vectors_out[id.xy] = larp_clean(vectors_in[id.xy], false);
    }
#endif
    if ((flags & 2u) != 0u) {
        float bias;
        if ((flags & 16u) != 0u) {
            bias = saturate(reactive_in[id.xy]);
        } else {
            float3 c = color_in[id.xy].rgb;
            float3 safe = all(isfinite(c)) ? max(c, 0.0) : float3(0.0, 0.0, 0.0);
            float luma = dot(safe, float3(0.2126, 0.7152, 0.0722));
            bias = saturate((luma - 4.0) / 12.0) * 0.85;
        }
        if ((flags & 32u) != 0u) {
            bias = max(bias, saturate(transparency_in[id.xy]));
        }
        reactive_out[id.xy] = bias;
    }
#if WATER
    if ((flags & 512u) != 0u && water_guides(id.xy)) {
        return;
    }
#endif
    float4 normal_texel = normals_in[id.xy];
    float4 albedo_texel = albedo_in[id.xy];
    float3 albedo = albedo_texel.rgb;
    float3 specular = specular_in[id.xy].rgb;
    // Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer,
    // GPL-3.0-or-later, `0b50429`): an OCT24 normal lives in .gba, so a written texel can have
    // .rgb all zero (its normal's low bytes) and only .a set: the whole texel decides.
#if OCT24
    if (!any(normal_texel) && !any(albedo) && !any(specular)) {
#else
    if (!any(normal_texel.rgb) && !any(albedo) && !any(specular)) {
#endif
        // No surface (the sky, a cleared texel): neutral albedo, no specular or
        // normal guide, and the sky's steady hit distance (never left unwritten).
        albedo_out[id.xy] = float4(UNWRITTEN, UNWRITTEN, UNWRITTEN, 1.0);
        specular_out[id.xy] = float4(0.0, 0.0, 0.0, 1.0);
        normals_out[id.xy] = float4(0.0, 0.0, 0.0, 0.0);
        hit_out[id.xy] = LARP_SKY_HIT;
        return;
    }
    albedo = larp_valid3(albedo);
    specular = larp_valid3(specular);
    bool normal_ok = all(isfinite(normal_texel)) && !any(normal_texel < 0.0);
#if OCT24
    float3 n = oct24(normal_texel.gba);
#else
    float3 n = normal_texel.rgb;
#endif
    float length_squared = dot(n, n);
    n = normal_ok && length_squared > 1e-12 ? n * rsqrt(length_squared) : float3(0.0, 0.0, 1.0);
    float rough_texel = rough_in[id.xy][ROUGH_CHANNEL];
    float roughness = saturate(rough_texel);
#if GLOSS
    roughness = 1.0 - roughness;
#endif
    // A texel with a broken normal or roughness is guided as a rough one.
    roughness = normal_ok && isfinite(rough_texel) ? roughness : 1.0;
#if SPECULAR == 2
    float3 x2 = saturate(specular) * saturate(specular);
    specular = x2 * (2.0 - x2);
    // NEAT `0b50429`: the material id in the albedo target's alpha (low 5 bits) says
    // where the specular target holds no coloured F0: skin, hair and SSS cloth (19, 21, 22) keep
    // a grey F0 from its red; kind 6 stores a scaled reflectance, decoded as the game's lighting
    // does (0.0464609563 * max(0.5, saturate(21.5234489 * x))).
    uint mat_id = ((uint)round(saturate(albedo_texel.a) * 255.0)) & 31u;
    if (mat_id == 19u || mat_id == 21u || mat_id == 22u) {
        specular = specular.rrr;
    } else if (mat_id == 6u) {
        specular = (0.0464609563 * max(0.5, saturate(21.5234489 * specular.x))).xxx;
    }
#endif
    float n_dot_v = view_angle(id.xy, n);
#if SPECULAR != 0
    specular = EnvBRDFApprox2(specular, roughness * roughness, n_dot_v);
#endif
    albedo_out[id.xy] = float4(albedo, 1.0);
    specular_out[id.xy] = float4(larp_valid3(specular), 1.0);
    normals_out[id.xy] = float4(n, roughness);
    if (larp_hit_later) {
        larp_hit_rough = roughness;
        return;
    }
    hit_out[id.xy] = larp_hit_distance(hit_in, depth_in, id.xy, uint2(width, height), uint2(hit_width, hit_height),
        roughness, (flags & 1u) != 0u, (flags & 4u) != 0u, (flags & 8u) != 0u, near_plane, far_plane);
}

// `main` with the group's reads of the hit distance in place of each pixel's own, where bit 10 of `flags` says that
// two texels each way lie over one of the snapshot.
[numthreads(8, 8, 1)]
void main_shared(uint3 id : SV_DispatchThreadID, uint3 group : SV_GroupID, uint3 at : SV_GroupThreadID, uint index : SV_GroupIndex) {
    larp_hit_later = true;
    main(id);
    float rough = larp_hit_rough;
    bool has_depth = (flags & 4u) != 0u;
    bool inverted = (flags & 8u) != 0u;
    float hit;
    [branch] if ((flags & 1024u) != 0u) {
        if (index == 0u) {
            larp_glossy = 0u;
        }
        GroupMemoryBarrierWithGroupSync();
        if (rough < LARP_ROUGH_CUTOFF) {
            InterlockedOr(larp_glossy, 1u);
        }
        GroupMemoryBarrierWithGroupSync();
        [branch] if (larp_glossy != 0u) {
            larp_taps[index] = larp_tap(hit_in, depth_in, int2(group.xy * 4u + at.xy) - 2, uint2(hit_width, hit_height),
                has_depth, inverted, near_plane, far_plane);
        }
        GroupMemoryBarrierWithGroupSync();
        float zc = 0.0;
        [branch] if (has_depth && rough < LARP_ROUGH_CUTOFF) {
            zc = larp_linear_depth(depth_in[id.xy], inverted, near_plane, far_plane);
        }
        hit = larp_hit_shared(at.xy, zc, rough, has_depth);
    } else {
        hit = larp_hit_distance(hit_in, depth_in, id.xy, uint2(width, height), uint2(hit_width, hit_height),
            rough, (flags & 1u) != 0u, has_depth, inverted, near_plane, far_plane);
    }
    if (rough <= 1.0) {
        hit_out[id.xy] = hit;
    }
}
"#;

/// The 32-bit root constants at `b0` (the `Constants` cbuffer).
const CONSTANTS: u32 = 21;
/// The table's shader resource views, `t0..t9`, from its start.
const SRVS: u32 = 10;
/// The table's unordered access views, `u0..u7`, after the SRVs.
const UAVS: u32 = 8;
/// Bits 6 and 7 of the shader's `flags`: the clean copy of the colour and of the motion vectors is written.
const FLAG_CLEAN: [u32; 2] = [1 << 6, 1 << 7];
/// Bit 8: a broken colour takes those around it in the clean copy, as in the copies' own pass.
const FLAG_FILL: u32 = 1 << 8;
/// Bit 9: the title's water is bound.
const FLAG_WATER: u32 = 1 << 9;

/// The root table's ranges, in the order the descriptor slot is filled.
fn ranges() -> [D3D12_DESCRIPTOR_RANGE; 2] {
    let range = |kind, count, at| D3D12_DESCRIPTOR_RANGE {
        RangeType: kind,
        NumDescriptors: count,
        BaseShaderRegister: 0,
        RegisterSpace: 0,
        OffsetInDescriptorsFromTableStart: at,
    };
    [range(D3D12_DESCRIPTOR_RANGE_TYPE_SRV, SRVS, 0), range(D3D12_DESCRIPTOR_RANGE_TYPE_UAV, UAVS, SRVS)]
}

/// Root parameter 0: the constants; 1: the table over `ranges`.
fn params(ranges: &[D3D12_DESCRIPTOR_RANGE; 2]) -> [D3D12_ROOT_PARAMETER; 2] {
    [
        crate::host::root_param_constants(0, CONSTANTS),
        D3D12_ROOT_PARAMETER {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
            Anonymous: D3D12_ROOT_PARAMETER_0 {
                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE {
                    NumDescriptorRanges: ranges.len() as u32,
                    pDescriptorRanges: ranges.as_ptr(),
                },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        },
    ]
}

fn root_signature(device: &ID3D12Device) -> windows::core::Result<ID3D12RootSignature> {
    let ranges = ranges();
    crate::host::root_signature_from_params(device, &params(&ranges))
}

/// Bit 10 of the shader's `flags`: a group's pixels share their reads of the hit distance ([`hit_shared`]).
const FLAG_HIT_SHARED: u32 = 1 << 10;

/// `LARP_RR_HIT_SHARED=1` (opt-in): the texels of the hit distance around an
/// 8x8 group's pixels, 8x8 in all, are read once for the group, and their
/// depths with them. Without it every pixel of a smooth surface reads its own
/// 25 and 24, the same ones as the three beside it.
fn hit_shared() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::renderopt::enabled("LARP_RR_HIT_SHARED");
        tracing::info!(on, "Ray Reconstruction: a group of pixels shares its reads of the hit distance (LARP_RR_HIT_SHARED)");
        on
    })
}

/// Whether a hit distance of `hit` texels lies under a scene of `render` as the shared reads take it.
fn half_each_way(render: [u32; 2], hit: [u32; 2]) -> bool {
    hit[0] > 0 && hit[1] > 0 && [hit[0] * 2, hit[1] * 2] == render
}

struct Made {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// It takes [`FLAG_HIT_SHARED`].
    hit_shared: bool,
}

unsafe impl Send for Made {}
unsafe impl Sync for Made {}

impl Made {
    fn new(device: &ID3D12Device, kinds: Kinds) -> Result<Made, String> {
        Made::with(device, kinds, hit_shared() || crate::abtest::names("LARP_RR_HIT_SHARED"))
    }

    fn with(device: &ID3D12Device, kinds: Kinds, hit_shared: bool) -> Result<Made, String> {
        let source = kinds.source();
        let entry = if hit_shared { windows::core::s!("main_shared") } else { windows::core::s!("main") };
        let code = crate::host::compile(&source, entry, windows::core::s!("cs_5_1"))
            .map_err(|e| format!("HLSL compile: {e}"))?;
        let root = root_signature(device).map_err(|e| format!("root signature: {e}"))?;
        // SAFETY: valid compiled DXBC blob; the root signature is live.
        unsafe {
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .map_err(|e| format!("CreateComputePipelineState: {e}"))?;
            Ok(Made { root, pso, hit_shared })
        }
    }
}

/// Something made once on a thread of its own, for callers that must not
/// wait for it. The conversion pass is first asked for on one of the title's
/// threads, and the driver can take longer to make its pipeline than the
/// title's watchdog (30 s) allows.
pub(super) struct Behind<T> {
    asked: AtomicBool,
    made: OnceLock<Result<T, String>>,
}

impl<T: Send + Sync + 'static> Behind<T> {
    pub(super) const fn new() -> Behind<T> {
        Behind { asked: AtomicBool::new(false), made: OnceLock::new() }
    }

    /// What `make` made, or why it failed (a panic is a failure too); `None`
    /// until it is done. The first call starts it, and no call waits for it.
    pub(super) fn get(&'static self, make: impl FnOnce() -> Result<T, String> + Send + 'static) -> Option<&'static Result<T, String>> {
        if let Some(made) = self.made.get() {
            return Some(made);
        }
        if !self.asked.swap(true, Ordering::Relaxed)
            && let Err(e) = crate::pipeline::worker_builder()
                .name("larp-rr-convert".into())
                .spawn(move || {
                    let made = std::panic::catch_unwind(std::panic::AssertUnwindSafe(make));
                    _ = self.made.set(made.unwrap_or_else(|_| Err("panicked while being made".to_owned())));
                })
        {
            _ = self.made.set(Err(format!("no thread to make it on: {e}")));
        }
        None
    }
}

static MADE: Behind<(Kinds, Made)> = Behind::new();

/// The pass for `kinds`. An error until it is made, so DLSS SR upscales
/// meanwhile ([`super::gather`]).
fn made(device: &ID3D12Device, kinds: Kinds) -> Result<&'static Made, String> {
    let entry = MADE.made.get().or_else(|| {
        let device = device.clone();
        MADE.get(move || {
            let res = Made::new(&device, kinds).map(|m| (kinds, m));
            match &res {
                Ok(_) => tracing::info!(?kinds, "Ray Reconstruction: G-buffer conversion pass ready"),
                Err(why) => tracing::warn!("Ray Reconstruction: conversion pass failed: {why}"),
            }
            res
        })
    });
    match entry {
        None => Err("G-buffer conversion pass still being made".to_owned()),
        Some(Ok((k, m))) if *k == kinds => Ok(m),
        Some(Ok((k, _))) => Err(format!("compiled for {k:?}, asked for {kinds:?}")),
        Some(Err(why)) => Err(why.clone()),
    }
}

/// Starts making the pass for `kinds` ahead of the first frame that needs it
/// ([`super::make_ahead`]).
pub(super) fn make_ahead(kinds: Kinds) {
    if let Some(host) = crate::host::host() {
        _ = made(&host.device, kinds);
    }
}

pub(super) struct Input<'a> {
    pub texture: &'a ID3D12Resource,
    pub view_format: u32,
}

/// The reflections' hit distance for the pass: a [`crate::rrhit`] snapshot
/// and its active region's size.
pub(super) struct HitInput<'a> {
    pub texture: &'a ID3D12Resource,
    pub size: [u32; 2],
}

/// The depth the hit distance filter stops at, its view format and the
/// planes that linearize it.
pub(super) struct DepthInput<'a> {
    pub texture: &'a ID3D12Resource,
    pub format: DXGI_FORMAT,
    pub planes: [f32; 2],
    pub inverted: bool,
}

pub(super) fn view_format(input: &Input<'_>) -> DXGI_FORMAT {
    // SAFETY: live D3D12 resource.
    let own = unsafe { input.texture.GetDesc() }.Format;
    if super::typeless(own.0 as u32) { DXGI_FORMAT(input.view_format as i32) } else { own }
}

/// The views of one conversion: the ten inputs', the seven outputs' and the water's.
const VIEWS: u32 = SRVS + UAVS;
/// The slots of views the ring starts with: a slot is taken each
/// conversion and free again once the list that named it has run, so a
/// slot per frame the card may still be on, with room to spare.
const RING_SLOTS: usize = 6;
/// The most slots a ring grows to; past it a conversion's views take a
/// heap of their own, as each frame's did before the ring.
const RING_MOST: usize = 48;

/// A shader-visible heap of views kept for the run, in slots of [`VIEWS`]:
/// a slot's token is held by the list that names its views
/// ([`HostList::hold`]) until the list has run and is reset, so a slot whose
/// token the ring alone holds is read by nothing on the card and may be
/// written again.
struct Ring<H> {
    heap: H,
    tokens: Vec<Arc<()>>,
    next: usize,
}

impl<H> Ring<H> {
    fn new(heap: H, slots: usize) -> Ring<H> {
        Ring { heap, tokens: (0..slots).map(|_| Arc::new(())).collect(), next: 0 }
    }

    /// The next slot no list holds, in turn from the one after the last
    /// taken, with its token.
    fn take(&mut self) -> Option<(usize, Arc<()>)> {
        let len = self.tokens.len();
        let slot = (0..len).map(|i| (self.next + i) % len).find(|&s| Arc::strong_count(&self.tokens[s]) == 1)?;
        // The list's release of the token (after its run) before our
        // writes to the slot's views.
        std::sync::atomic::fence(std::sync::atomic::Ordering::Acquire);
        self.next = (slot + 1) % len;
        Some((slot, self.tokens[slot].clone()))
    }
}

/// The descriptors of a ring of `slots` slots.
fn ring_descriptors(slots: usize) -> u32 {
    VIEWS * slots as u32
}

/// Where slot `slot`'s views start in the heap, for descriptors `step`
/// bytes apart.
fn slot_offset(slot: usize, step: usize) -> usize {
    slot * VIEWS as usize * step
}

/// A slot of `ring`: its heap, its index and its token. With every slot
/// held the ring grows to twice its slots in a new heap made by `make`
/// (the lists holding the old heap's slots keep that heap alive); `None`
/// past [`RING_MOST`].
fn ring_slot<H: Clone, E>(
    ring: &mut Option<Ring<H>>,
    make: impl FnOnce(usize) -> Result<H, E>,
) -> Result<Option<(H, usize, Arc<()>)>, E> {
    if let Some(r) = ring.as_mut()
        && let Some((slot, token)) = r.take()
    {
        return Ok(Some((r.heap.clone(), slot, token)));
    }
    let slots = ring.as_ref().map_or(RING_SLOTS, |r| r.tokens.len() * 2);
    if slots > RING_MOST {
        return Ok(None);
    }
    let r = ring.insert(Ring::new(make(slots)?, slots));
    Ok(r.take().map(|(slot, token)| (r.heap.clone(), slot, token)))
}

struct HeldRing(Option<Ring<ID3D12DescriptorHeap>>);
// SAFETY: a D3D12 descriptor heap is free-threaded; reached under `RING`'s lock.
unsafe impl Send for HeldRing {}
static RING: Mutex<HeldRing> = Mutex::new(HeldRing(None));

fn view_heap(device: &ID3D12Device, descriptors: u32) -> windows::core::Result<ID3D12DescriptorHeap> {
    // SAFETY: plain creation of a shader-visible heap.
    unsafe {
        device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: descriptors,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            ..Default::default()
        })
    }
    .inspect(|heap| crate::hostmem::descriptor_heap(device, heap))
}

/// The heap and slot this conversion writes its views to: a slot of the
/// ring, held by `list` until it has run.
fn views_slot(list: &HostList, device: &ID3D12Device) -> windows::core::Result<(ID3D12DescriptorHeap, usize)> {
    let mut ring = RING.lock().unwrap_or_else(|e| e.into_inner());
    let mut grown = None;
    let taken = ring_slot(&mut ring.0, |slots| {
        grown = Some(slots);
        view_heap(device, ring_descriptors(slots))
    })?;
    if let Some(slots) = grown {
        tracing::info!(slots, "Ray Reconstruction: a ring of {} guide views made", ring_descriptors(slots));
    }
    if let Some((heap, slot, token)) = taken {
        list.hold(Box::new(token));
        return Ok((heap, slot));
    }
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !SAID.swap(true, std::sync::atomic::Ordering::Relaxed) {
        tracing::warn!("Ray Reconstruction: all {RING_MOST} guide view slots are held by lists; a heap of their own (said once)");
    }
    Ok((view_heap(device, VIEWS)?, 0))
}

/// The conversion's outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Guide {
    Albedo,
    Specular,
    Normals,
    Hit,
    Reactive,
}

impl Guide {
    fn format(self) -> DXGI_FORMAT {
        match self {
            Guide::Albedo | Guide::Specular | Guide::Normals => FORMAT,
            Guide::Hit => HIT_FORMAT,
            Guide::Reactive => REACTIVE_FORMAT,
        }
    }
}

/// The targets made for one render size: the three guides always, the hit
/// distance and the reactive mask from the first frame that has their
/// input, then kept while the size holds (an input that comes and goes
/// makes nothing again).
struct Targets<T> {
    size: [u32; 2],
    guides: [T; 3],
    hit: Option<T>,
    reactive: Option<T>,
}

/// A conversion's outputs: the hit distance and the reactive mask only
/// where their input is.
pub(super) struct Outputs<T = ID3D12Resource> {
    pub albedo: T,
    pub specular: T,
    pub normals: T,
    pub hit: Option<T>,
    pub reactive: Option<T>,
}

/// This frame's targets from `held`, made with `make` where the size
/// changed or an output `want`ed (hit distance, reactive mask) has none.
fn fill<T: Clone, E>(
    held: &mut Option<Targets<T>>,
    size: [u32; 2],
    want: [bool; 2],
    mut make: impl FnMut(Guide) -> Result<T, E>,
) -> Result<Outputs<T>, E> {
    // The old size's go first: the card need not hold both sizes at once.
    let t = match held.take().filter(|t| t.size == size) {
        Some(t) => held.insert(t),
        None => {
            let guides = [make(Guide::Albedo)?, make(Guide::Specular)?, make(Guide::Normals)?];
            held.insert(Targets { size, guides, hit: None, reactive: None })
        }
    };
    if want[0] && t.hit.is_none() {
        t.hit = Some(make(Guide::Hit)?);
    }
    if want[1] && t.reactive.is_none() {
        t.reactive = Some(make(Guide::Reactive)?);
    }
    let [albedo, specular, normals] = t.guides.clone();
    Ok(Outputs {
        albedo,
        specular,
        normals,
        hit: t.hit.clone().filter(|_| want[0]),
        reactive: t.reactive.clone().filter(|_| want[1]),
    })
}

struct HeldTargets(Option<Targets<ID3D12Resource>>);
// SAFETY: D3D12 resources are free-threaded; reached under `TARGETS`' lock.
unsafe impl Send for HeldTargets {}
static TARGETS: Mutex<HeldTargets> = Mutex::new(HeldTargets(None));

pub(super) fn release_targets() {
    let targets = TARGETS.lock().unwrap_or_else(|e| e.into_inner()).0.take();
    drop(targets);
    // Lists that still name the ring's heap keep it.
    let ring = RING.lock().unwrap_or_else(|e| e.into_inner()).0.take();
    drop(ring);
    super::water::release();
}

const DEFAULT_HEAP: D3D12_HEAP_PROPERTIES = D3D12_HEAP_PROPERTIES {
    Type: D3D12_HEAP_TYPE_DEFAULT,
    CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_UNKNOWN,
    MemoryPoolPreference: D3D12_MEMORY_POOL_UNKNOWN,
    CreationNodeMask: 0,
    VisibleNodeMask: 0,
};

/// A guide texture, counted in the memory account until it is destroyed.
fn create_texture(device: &ID3D12Device, size: [u32; 2], format: DXGI_FORMAT) -> windows::core::Result<ID3D12Resource> {
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: committed texture created in `D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE` (`LAYOUT_SHADER_RESOURCE`).
    unsafe {
        device.CreateCommittedResource(
            &DEFAULT_HEAP,
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            },
            D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE,
            None,
            &mut texture,
        )?;
    }
    let texture = texture.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
    crate::hostmem::committed(crate::hostmem::Pool::RayReconstruction, &DEFAULT_HEAP, &texture);
    Ok(texture)
}

fn targets(device: &ID3D12Device, size: [u32; 2], want: [bool; 2]) -> Result<Outputs, String> {
    let mut held = TARGETS.lock().unwrap_or_else(|e| e.into_inner());
    fill(&mut held.0, size, want, |guide| {
        let made = create_texture(device, size, guide.format());
        if made.is_ok() {
            tracing::info!(?size, ?guide, "Ray Reconstruction: guide texture made");
        }
        made
    })
    .map_err(|e| format!("failed creating {}x{} RR guide textures: {e}", size[0], size[1]))
}

/// Writes the conversion's views into slot `slot` of `heap`, a null view
/// for an output not made this frame (the shader's writes to it go
/// nowhere); the slot's start for the root table.
#[allow(clippy::too_many_arguments)]
fn make_views(
    device: &ID3D12Device,
    heap: &ID3D12DescriptorHeap,
    slot: usize,
    inputs: &[Input<'_>; 4],
    hit: Option<&HitInput<'_>>,
    color: Option<&ID3D12Resource>,
    depth: Option<&DepthInput<'_>>,
    masks: &crate::dlss::RrMasks,
    clean: Option<&crate::dlss::CleanPair>,
    water: Option<&ID3D12Resource>,
    outputs: &[Option<&ID3D12Resource>; 5],
) -> D3D12_GPU_DESCRIPTOR_HANDLE {
    let srv = |format: DXGI_FORMAT| D3D12_SHADER_RESOURCE_VIEW_DESC {
        Format: format,
        ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2D,
        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } },
    };
    // SAFETY: views of live resources into a slot no list on the card names ([`Ring`]).
    unsafe {
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let offset = slot_offset(slot, step);
        let start = heap.GetCPUDescriptorHandleForHeapStart().ptr + offset;
        let at = |i: usize| D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + i * step };
        for (i, input) in inputs.iter().enumerate() {
            device.CreateShaderResourceView(input.texture, Some(&srv(view_format(input))), at(i));
        }
        let hit_format = hit.map_or(DXGI_FORMAT_R32_FLOAT, |h| h.texture.GetDesc().Format);
        device.CreateShaderResourceView(hit.map(|h| h.texture), Some(&srv(hit_format)), at(4));
        let [clean_color, clean_vectors] = clean.map_or([None, None], |pair| pair.0.each_ref().map(Option::as_ref));
        // The copy's view format is typed even where the colour's own is not.
        let color = clean_color.map(|c| (&c.source, c.format)).or_else(|| color.map(|c| (c, c.GetDesc().Format)));
        device.CreateShaderResourceView(color.map(|c| c.0), Some(&srv(color.map_or(FORMAT, |c| c.1))), at(5));
        let depth_format = depth.map_or(DXGI_FORMAT_R32_FLOAT, |d| d.format);
        device.CreateShaderResourceView(depth.map(|d| d.texture), Some(&srv(depth_format)), at(6));
        for (i, mask) in masks.iter().enumerate() {
            let format = mask.as_ref().map_or(REACTIVE_FORMAT, |(_, f)| *f);
            device.CreateShaderResourceView(mask.as_ref().map(|(t, _)| t), Some(&srv(format)), at(7 + i));
        }
        let vectors_format = clean_vectors.map_or(FORMAT, |c| c.format);
        device.CreateShaderResourceView(clean_vectors.map(|c| &c.source), Some(&srv(vectors_format)), at(9));
        let guides = outputs.iter().zip(GUIDES).map(|(output, guide)| (*output, guide.format()));
        let copies = [clean_color, clean_vectors].map(|c| (c.map(|c| &c.out), c.map_or(FORMAT, |c| c.format)));
        for (i, (output, format)) in guides.chain(copies).enumerate() {
            let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_UAV_DIMENSION_TEXTURE2D,
                Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() },
            };
            device.CreateUnorderedAccessView(output, None, Some(&desc), at(SRVS as usize + i));
        }
        let raw = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV {
                    NumElements: water.map_or(1, |buffer| (buffer.GetDesc().Width / 4) as u32),
                    Flags: D3D12_BUFFER_UAV_FLAG_RAW,
                    ..Default::default()
                },
            },
        };
        device.CreateUnorderedAccessView(water, None, Some(&raw), at((VIEWS - 1) as usize));
        D3D12_GPU_DESCRIPTOR_HANDLE { ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + offset as u64 }
    }
}

/// The outputs in the order of the shader's `u0..u4`.
const GUIDES: [Guide; 5] = [Guide::Albedo, Guide::Specular, Guide::Normals, Guide::Hit, Guide::Reactive];

/// The pass's 21 root constants (the shader's `Constants`); the last, the water's, is [`record`]'s.
fn constants(
    render: [u32; 2],
    view: Option<super::View>,
    hit: Option<[u32; 2]>,
    reactive: bool,
    depth: Option<([f32; 2], bool)>,
) -> [u32; 21] {
    use crate::rrdecode::{FLAG_DEPTH, FLAG_DEPTH_INVERTED, FLAG_HIT, FLAG_REACTIVE};
    let camera = view.filter(|v| v.scale[0] > 0.0 && v.scale[1] > 0.0);
    let hit = hit.filter(|s| s[0] > 0 && s[1] > 0);
    let mut flags = if hit.is_some() { FLAG_HIT } else { 0 } | if reactive { FLAG_REACTIVE } else { 0 };
    if let Some((_, inverted)) = depth {
        flags |= FLAG_DEPTH | if inverted { FLAG_DEPTH_INVERTED } else { 0 };
    }
    let [near, far] = depth.map_or([0.0, 0.0], |(planes, _)| planes);
    let [hit_w, hit_h] = hit.unwrap_or([0, 0]);
    let mut words = [
        render[0], render[1], NOV.to_bits(), u32::from(camera.is_some()), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, flags,
        hit_w, hit_h, near.to_bits(), far.to_bits(), 0,
    ];
    if let Some(v) = camera {
        for (row, axis) in v.view_to_world.iter().take(3).enumerate() {
            words[4 + row * 4..7 + row * 4].copy_from_slice(&[axis[0], axis[1], axis[2]].map(f32::to_bits));
        }
        (words[7], words[11]) = (v.scale[0].to_bits(), v.scale[1].to_bits());
    }
    words
}

/// The barriers around the dispatch, for the outputs made this frame only.
fn barriers_for(outputs: &[Option<&ID3D12Resource>; 5]) -> (SmallVec<[Texture; 5]>, SmallVec<[Texture; 5]>) {
    outputs.iter().flatten().map(|t| srv_to_uav_around(t)).map(|[to_uav, to_srv]| (to_uav, to_srv)).unzip()
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record(
    list: &HostList,
    render: [u32; 2],
    kinds: Kinds,
    inputs: &[Input<'_>; 4],
    hit: Option<&HitInput<'_>>,
    color: Option<&ID3D12Resource>,
    view: Option<super::View>,
    depth: Option<&DepthInput<'_>>,
) -> Result<Outputs, String> {
    let Some(host) = crate::host::host() else {
        return Err("host device unavailable".to_owned());
    };
    let made = made(&host.device, kinds)?;
    // The hit distance is made and written every frame (`P1-RR1`): 64 m
    // where no snapshot was taken, never last frame's or an unwritten one.
    let masks = crate::dlss::take_rr_masks();
    let reactive = color.is_some() || masks[1].is_some();
    let outputs = targets(&host.device, render, [true, reactive])?;
    let present = [Some(&outputs.albedo), Some(&outputs.specular), Some(&outputs.normals), outputs.hit.as_ref(), outputs.reactive.as_ref()];
    let (heap, slot) =
        views_slot(list, &host.device).map_err(|e| format!("failed creating RR guide descriptor heap: {e}"))?;
    // Nothing below fails: copies taken here are written, and copies left are cleaned by their own pass.
    let clean = if kinds.fold_clean { crate::dlss::take_rr_clean() } else { None };
    let water = depth.filter(|d| kinds.water && d.inverted).and_then(|_| super::water::ask(list, render));
    let table = make_views(&host.device, &heap, slot, inputs, hit, color, depth, &masks, clean.as_ref(), water.as_ref(), &present);
    let mut words = constants(render, view, hit.map(|h| h.size), reactive, depth.map(|d| (d.planes, d.inverted)));
    if made.hit_shared
        && crate::abtest::pick("LARP_RR_HIT_SHARED", hit_shared())
        && hit.is_some_and(|h| half_each_way(render, h.size))
    {
        words[15] |= FLAG_HIT_SHARED;
    }
    // Bits 2 and 3 already describe Tequila's depth-aware hit filter.
    for (i, mask) in masks.iter().enumerate() {
        if let Some((tex, _)) = mask {
            words[15] |= 16 << i;
            list.keep(tex);
        }
    }
    if let Some(pair) = &clean {
        for (job, flag) in pair.0.iter().zip(FLAG_CLEAN) {
            words[15] |= if job.is_some() { flag } else { 0 };
        }
        words[15] |= if pair.fills() { FLAG_FILL } else { 0 };
        pair.made_on(list);
    }
    if let Some(kept) = &water {
        words[15] |= FLAG_WATER;
        words[20] = crate::rrhit::current_frame() as u32;
        list.keep(kept);
    }
    for tex in present.iter().flatten() {
        list.keep(*tex);
    }
    if let Some(h) = hit {
        list.keep(h.texture);
    }
    if let Some(d) = depth {
        list.keep(d.texture);
    }
    list.keep(&heap);

    let (to_uav, to_srv) = barriers_for(&present);
    crate::cardzones::own(list, "layer: Ray Reconstruction's guides");
    list.note_gpu_work();
    list.flush_pending_barriers();
    record_textures(&list.list, &to_uav);
    // The copies rest in a legacy state: a call of their own, with no work between it and the guides'.
    let copies = |back: bool| {
        if let Some(pair) = &clean {
            // SAFETY: an open host list; the copies are in the state the barrier starts from.
            unsafe { list.list.ResourceBarrier(&pair.barriers(back).collect::<SmallVec<[_; 2]>>()) };
        }
    };
    copies(false);
    // Behind the list that kept the water, and ahead of the one that keeps the next: this pass uses it up.
    let ordered = || {
        if let Some(kept) = &water {
            // SAFETY: an open host list and a live buffer, which the list holds.
            unsafe { list.list.ResourceBarrier(&[crate::host::uav_barrier_for(kept)]) };
        }
    };
    ordered();
    // SAFETY: open command list, the ring's shader-visible heap & compiled root signature/PSO.
    unsafe {
        list.list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.list.SetComputeRootSignature(&made.root);
        list.list.SetPipelineState(&made.pso);
        list.list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.list.SetComputeRootDescriptorTable(1, table);
        list.list.Dispatch(render[0].div_ceil(GROUP), render[1].div_ceil(GROUP), 1);
    }
    record_textures(&list.list, &to_srv);
    copies(true);
    ordered();
    Ok(outputs)
}

#[cfg(test)]
mod water_tests;

#[cfg(test)]
mod tests;
