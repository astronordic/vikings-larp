use std::time::{Duration, Instant};

use windows::core::Interface;

use super::*;

pub(in super::super) const READ: D3D12_RESOURCE_STATES =
    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;

pub(in super::super) struct Fixture {
    pub device: ID3D12Device,
    pub list: ID3D12GraphicsCommandList,
    queue: ID3D12CommandQueue,
    _allocator: ID3D12CommandAllocator,
    ring: Arc<DescriptorRing>,
    slots: Vec<DescriptorSlot>,
    uploads: Vec<ID3D12Resource>,
}

pub(in super::super) struct Readback {
    resource: ID3D12Resource,
    size: [u32; 2],
    bpp: usize,
}

pub(in super::super) fn packed(resource: &ID3D12Resource) -> PackedTarget<'_> {
    PackedTarget {
        resource,
        format: DXGI_FORMAT_R32_UINT,
    }
}

pub(in super::super) fn bytes_u32(words: impl IntoIterator<Item = u32>) -> Vec<u8> {
    words.into_iter().flat_map(u32::to_le_bytes).collect()
}

pub(in super::super) fn bytes_u16(words: impl IntoIterator<Item = u16>) -> Vec<u8> {
    words.into_iter().flat_map(u16::to_le_bytes).collect()
}

impl Fixture {
    pub fn new() -> Self {
        Self::on_device(crate::host::test_device().unwrap())
    }

    pub fn on_device(device: ID3D12Device) -> Self {
        let desc = D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
            ..Default::default()
        };
        let queue = unsafe { device.CreateCommandQueue(&desc).unwrap() };
        let allocator: ID3D12CommandAllocator = unsafe {
            device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap()
        };
        let list = unsafe {
            device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap()
        };
        let ring = DescriptorRing::new(&device).unwrap();
        Self {
            device,
            list,
            queue,
            _allocator: allocator,
            ring,
            slots: Vec::new(),
            uploads: Vec::new(),
        }
    }

    pub(in super::super) fn pass(
        &self,
        root: &str,
        helpers: &str,
        source: &str,
    ) -> ComputePass {
        ComputePass::new(&self.device, self.ring.clone(), root, helpers, source)
            .expect("raw RR PSO")
    }

    fn resource(
        &self,
        desc: D3D12_RESOURCE_DESC,
        heap: D3D12_HEAP_TYPE,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: heap,
            ..Default::default()
        };
        let mut res = None;
        unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut res,
                )
                .unwrap()
        };
        res.unwrap()
    }

    fn buffer(
        &self,
        heap: D3D12_HEAP_TYPE,
        bytes: u64,
        state: D3D12_RESOURCE_STATES,
    ) -> ID3D12Resource {
        self.resource(
            D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            },
            heap,
            state,
        )
    }

    pub fn texture(
        &mut self,
        size: [u32; 2],
        format: DXGI_FORMAT,
        bpp: usize,
        data: &[u8],
        state: D3D12_RESOURCE_STATES,
        writable: bool,
    ) -> ID3D12Resource {
        let flags = if writable {
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
        } else {
            D3D12_RESOURCE_FLAG_NONE
        };
        let texture = self.resource(
            D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(size[0]),
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                Flags: flags,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            },
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let row = size[0] as usize * bpp;
        let pitch = row.next_multiple_of(256);
        let buffer = self.buffer(
            D3D12_HEAP_TYPE_UPLOAD,
            (pitch * size[1] as usize) as u64,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        );
        assert_eq!(data.len(), row * size[1] as usize);
        unsafe {
            let mut ptr = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut ptr)).unwrap();
            for y in 0..size[1] as usize {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().add(y * row),
                    ptr.cast::<u8>().add(y * pitch),
                    row,
                );
            }
            buffer.Unmap(0, None);
            self.list.CopyTextureRegion(
                &subresource(&texture),
                0,
                0,
                0,
                &footprint(&buffer, size, format, pitch),
                None,
            );
            self.list.ResourceBarrier(&[crate::host::transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                state,
            )]);
        }
        self.uploads.push(buffer);
        texture
    }

    pub(in super::super) fn dispatch(
        &mut self,
        pass: &ComputePass,
        reads: &[ReadView<'_>],
        writes: &[WriteView<'_>],
        words: &[u32],
        groups: [u32; 2],
        state: OutputState,
    ) {
        self.slots.push(
            pass.record_on(&self.list, reads, writes, words, groups, state)
                .unwrap(),
        );
    }

    pub fn read(
        &self,
        texture: &ID3D12Resource,
        bpp: usize,
        state: D3D12_RESOURCE_STATES,
    ) -> Readback {
        let desc = unsafe { texture.GetDesc() };
        let size = [desc.Width as u32, desc.Height];
        let pitch = (size[0] as usize * bpp).next_multiple_of(256);
        let resource = self.buffer(
            D3D12_HEAP_TYPE_READBACK,
            (pitch * size[1] as usize) as u64,
            D3D12_RESOURCE_STATE_COPY_DEST,
        );
        let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
        unsafe {
            self.list
                .ResourceBarrier(&[crate::host::transition(texture, state, copy)]);
            self.list.CopyTextureRegion(
                &footprint(&resource, size, desc.Format, pitch),
                0,
                0,
                0,
                &subresource(texture),
                None,
            );
            self.list
                .ResourceBarrier(&[crate::host::transition(texture, copy, state)]);
        }
        Readback {
            resource,
            size,
            bpp,
        }
    }

    pub fn run(&self) {
        self.run_lists(&[&self.list]);
    }

    pub fn run_lists(&self, lists: &[&ID3D12GraphicsCommandList]) {
        unsafe {
            for list in lists {
                list.Close().unwrap();
                self.queue
                    .ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            }
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            self.queue.Signal(&fence, 1).unwrap();
            let deadline = Instant::now() + Duration::from_secs(5);
            while fence.GetCompletedValue() == 0 {
                assert!(Instant::now() < deadline, "raw RR test GPU fence timed out");
                std::thread::yield_now();
            }
            self.device.GetDeviceRemovedReason().unwrap();
        }
    }
}

fn footprint(
    buffer: &ID3D12Resource,
    size: [u32; 2],
    format: DXGI_FORMAT,
    pitch: usize,
) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                Offset: 0,
                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                    Format: format,
                    Width: size[0],
                    Height: size[1],
                    Depth: 1,
                    RowPitch: pitch as u32,
                },
            },
        },
    }
}

fn subresource(texture: &ID3D12Resource) -> D3D12_TEXTURE_COPY_LOCATION {
    D3D12_TEXTURE_COPY_LOCATION {
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: 0,
        },
    }
}

impl Readback {
    fn bytes(&self) -> Vec<u8> {
        let row = self.size[0] as usize * self.bpp;
        let pitch = row.next_multiple_of(256);
        let mut result = Vec::with_capacity(row * self.size[1] as usize);
        unsafe {
            let mut ptr = std::ptr::null_mut();
            self.resource.Map(0, None, Some(&mut ptr)).unwrap();
            for y in 0..self.size[1] as usize {
                result.extend_from_slice(std::slice::from_raw_parts(
                    ptr.cast::<u8>().add(y * pitch),
                    row,
                ));
            }
            self.resource.Unmap(0, None);
        }
        result
    }

    pub fn u32_words(&self) -> Vec<u32> {
        self.bytes()
            .chunks_exact(4)
            .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }

    pub fn u16_words(&self) -> Vec<u16> {
        self.bytes()
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes(b.try_into().unwrap()))
            .collect()
    }
}

pub(in super::super) fn r11g11b10_power(exponent: u32) -> u32 {
    ((exponent + 15) << 6) | ((exponent + 15) << 17) | ((exponent + 15) << 27)
}

struct EnergyTextures {
    samples: ID3D12Resource,
    rays: ID3D12Resource,
    material: ID3D12Resource,
    exposure: ID3D12Resource,
    targets: [ID3D12Resource; 2],
    extent: [u32; 2],
}

const SENTINEL: u32 = 0xdeadbeef;
const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

impl EnergyTextures {
    fn make(f: &mut Fixture, exponents: &[u32], rays: &[u32], roughness: &[f32]) -> Self {
        let extent = [exponents.len() as u32, 1];
        let samples = f.texture(
            extent,
            DXGI_FORMAT_R11G11B10_FLOAT,
            4,
            &bytes_u32(exponents.iter().copied().map(r11g11b10_power)),
            READ,
            false,
        );
        let ray_texture = f.texture(
            extent,
            DXGI_FORMAT_R32_UINT,
            4,
            &bytes_u32(rays.iter().copied()),
            READ,
            false,
        );
        let material =
            f.texture(
                extent,
                DXGI_FORMAT_R32G32B32A32_FLOAT,
                16,
                &bytes_u32(roughness.iter().flat_map(|&r| {
                    [1.0f32, 251.0 / 255.0, 127.0 / 255.0, r].map(f32::to_bits)
                })),
                READ,
                false,
            );
        let exposure = f.texture(
            [1, 1],
            DXGI_FORMAT_R32_FLOAT,
            4,
            &1.0f32.to_le_bytes(),
            READ,
            false,
        );
        let targets = std::array::from_fn(|_| {
            f.texture(
                extent,
                DXGI_FORMAT_R32_UINT,
                4,
                &bytes_u32(std::iter::repeat_n(SENTINEL, exponents.len())),
                UAV,
                true,
            )
        });
        Self {
            samples,
            rays: ray_texture,
            material,
            exposure,
            targets,
            extent,
        }
    }

    fn dispatch(
        &self,
        f: &mut Fixture,
        pass: &ComputePass,
        frame: [f32; 3],
        force_unit_factor: f32,
    ) {
        self.dispatch_with(
            f,
            pass,
            Params {
                scales: Constants::Cpu([1.0, 1.0]),
                frame: Constants::Cpu(frame),
                keep_mask: 0x444,
                force_unit_factor,
                tint: 1.0,
            },
        );
    }

    fn inputs(&self) -> Inputs<'_> {
        Inputs {
            samples: &self.samples,
            rays: &self.rays,
            ray_grid: self.extent,
            material: &self.material,
            material_srv: None,
            exposure: &self.exposure,
            exposure_srv: None,
        }
    }

    fn dispatch_with(&self, f: &mut Fixture, pass: &ComputePass, params: Params<'_>) {
        let target_views = self.targets.each_ref().map(packed);
        let (reads, writes, words) =
            bindings(self.inputs(), target_views, self.extent, params).unwrap();
        f.dispatch(
            pass,
            &reads,
            &writes,
            &words,
            groups(self.extent, 16),
            OutputState::Uav,
        );
    }

    fn read(&self, f: &Fixture) -> [Readback; 2] {
        self.targets.each_ref().map(|target| f.read(target, 4, UAV))
    }
}

fn red(word: u32) -> f32 {
    (word & 0x1ff) as f32 * 2.0f32.powi((word >> 27) as i32 - 24)
}

fn shuffle(mut x: u32) -> u32 {
    x = (x ^ (x >> 16)).wrapping_mul(0x7feb352d);
    x = (x ^ (x >> 15)).wrapping_mul(0x846ca68b);
    x ^ (x >> 16)
}

fn two_stage(values: &[f32], s1: f32, s2: f32, samples: usize) -> Vec<f32> {
    let w1 = |x: f32| 1.0 / (1.0 + s1 * x);
    let mut mean_w1 = Vec::new();
    let mut w2 = Vec::new();
    for (x, &center) in values.iter().enumerate() {
        let seed = shuffle((x as u32 * 1973) ^ 17);
        let start = seed % 81;
        let stride = 11 + 3 * ((seed >> 8) & 15);
        let neighbors = (0..81)
            .map(|step| (start + step * stride) % 81)
            .filter(|&tap| (36..45).contains(&tap) && tap != 40)
            .filter_map(|tap| values.get((x as isize + tap as isize - 40) as usize))
            .copied()
            .take(samples - 1);
        let window: Vec<_> = std::iter::once(center).chain(neighbors).collect();
        let total_w1: f32 = window.iter().map(|&y| w1(y)).sum();
        let weighted = window.iter().map(|&y| y * w1(y)).sum::<f32>() / total_w1;
        mean_w1.push(total_w1 / window.len() as f32);
        w2.push(1.0 / (1.0 + s2 * weighted));
    }
    values
        .iter()
        .enumerate()
        .map(|(x, &luma)| {
            let window = &w2[x.saturating_sub(4)..(x + 5).min(w2.len())];
            let mean_w2 = window.iter().sum::<f32>() / window.len() as f32;
            luma * (w1(luma) / mean_w1[x]) * (w2[x] / mean_w2)
        })
        .collect()
}

#[test]
fn rrraw_energy_two_stage_numerics_and_unit_factor_control() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, PACKING, SOURCE);
    let powers = [0, 0, 3, 0, 1, 2, 0, 3, 0];
    let frame = [0.7, 0.2, 2.0];
    let rays = [0x80000000; 9];
    let roughness = [0.5; 9];
    let fixture = EnergyTextures::make(&mut f, &powers, &rays, &roughness);
    fixture.dispatch(&mut f, &pass, frame, 0.0);
    let got = fixture.read(&f);
    fixture.dispatch(&mut f, &pass, frame, 1.0);
    let control = fixture.read(&f);
    let flat = EnergyTextures::make(&mut f, &[3; 9], &rays, &roughness);
    flat.dispatch(&mut f, &pass, frame, 0.0);
    let uniform = flat.read(&f);
    f.run();

    let original = powers.map(|n| (1u32 << n) as f32);
    let oracle = two_stage(&original, frame[0], frame[1], 3);
    let mean = |pixels: &[f32]| pixels.iter().sum::<f32>() / pixels.len() as f32;
    let check = |words: &[u32]| {
        let pixels: Vec<_> = words.iter().copied().map(red).collect();
        (mean(&pixels) - mean(&oracle)).abs() < 0.01
            && words
                .iter()
                .zip(pixels)
                .zip(&oracle)
                .all(|((&word, actual), expected)| {
                    let unit = 2.0f32.powi((word >> 27) as i32 - 24);
                    (actual - expected).abs() <= unit
                })
    };
    let words = got[0].u32_words();
    assert!(
        check(&words),
        "GPU {:?}, oracle {oracle:?}",
        words.iter().copied().map(red).collect::<Vec<_>>()
    );
    assert_eq!(got[1].u32_words(), words);
    let unweighted = control[0].u32_words();
    assert_eq!(
        unweighted.iter().copied().map(red).collect::<Vec<_>>(),
        original
    );
    assert!(!check(&unweighted));
    assert!(!check(&control[1].u32_words()));
    assert!(
        uniform
            .iter()
            .all(|read| read.u32_words().into_iter().all(|word| red(word) == 8.0))
    );
    assert!((mean(&oracle) - mean(&two_stage(&original, frame[0], 0.0, 3))).abs() > 0.01);
}

#[test]
fn rrraw_energy_blends_toward_unit_factor() {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut f = Fixture::on_device(host.device.clone());
    let helpers = format!("#define RR_BLEND_UNIT 1\n{PACKING}");
    let control_source = SOURCE.replace(
        "return factor * (1.0 - unit_factor_blend) + unit_factor_blend;",
        "return factor;",
    );
    assert_ne!(SOURCE, control_source);
    let control = f.pass(ROOT, &helpers, &control_source);
    let fixture = EnergyTextures::make(&mut f, &[0], &[0x80000000], &[0.5]);
    let params = |force_unit_factor, fallback| Params {
        scales: Constants::Cpu([1.0, 2.0]),
        frame: Constants::Cpu([0.7, if fallback { 0.0 } else { 0.2 }, 2.0]),
        keep_mask: if fallback { 0x442 } else { 0x444 },
        force_unit_factor,
        tint: 1.0,
    };
    for invalid in [f32::NAN, f32::INFINITY, -0.25, 1.25] {
        assert_eq!(
            plan(
                fixture.inputs(),
                fixture.targets.each_ref().map(packed),
                fixture.extent,
                params(invalid, false),
                None
            )
            .err(),
            Some("raw reflection unit-factor blend must be finite and in 0.0..=1.0"),
        );
    }
    let upload = std::mem::replace(&mut f.list, list.list.clone());
    let mut results = Vec::new();
    for fallback in [false, true] {
        for (blend, expected) in [(0.0, 0x8c020100), (0.25, 0x870381c0), (1.0, 0x84020100)] {
            plan(
                fixture.inputs(),
                fixture.targets.each_ref().map(packed),
                fixture.extent,
                params(blend, fallback),
                None,
            )
            .unwrap()
            .record(&list);
            results.push((fixture.read(&f), expected));
        }
    }
    fixture.dispatch_with(&mut f, &control, params(0.25, false));
    let ignored_blend = fixture.read(&f);
    f.run_lists(&[&upload, &f.list]);
    for (reads, expected) in results {
        assert!(reads.iter().all(|read| read.u32_words() == [expected]));
    }
    assert!(
        ignored_blend
            .iter()
            .all(|read| read.u32_words() == [0x8c020100])
    );
}

#[test]
fn rrraw_energy_tints_red_at_the_requested_scale() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, PACKING, SOURCE);
    let legacy_source = SOURCE.replace("rgb.r * tint_scale(flags)", "rgb.r * 1.3");
    assert_ne!(SOURCE, legacy_source);
    let legacy = f.pass(ROOT, PACKING, &legacy_source);
    let fixture = EnergyTextures::make(&mut f, &[0], &[0x80000000], &[0.5]);
    let params = |tint| Params {
        scales: Constants::Cpu([1.0, 1.0]),
        frame: Constants::Cpu([0.7, 0.2, 2.0]),
        keep_mask: 0x444,
        force_unit_factor: 0.0,
        tint,
    };
    for invalid in [f32::NAN, f32::NEG_INFINITY, 0.99, 1.31] {
        assert_eq!(
            plan(
                fixture.inputs(),
                fixture.targets.each_ref().map(packed),
                fixture.extent,
                params(invalid),
                None
            )
            .err(),
            Some("raw reflection tint must be finite and in 1.0..=1.3"),
        );
    }
    let mut results = Vec::new();
    for (pass, scale, expected) in [
        (&pass, 1.0, 0x84020100),
        (&pass, 1.125, 0x84020120),
        (&pass, 1.3, 0x8402014d),
        (&legacy, 1.0, 0x84020100),
        (&legacy, 1.125, 0x8402014d),
    ] {
        fixture.dispatch_with(&mut f, pass, params(scale));
        results.push((fixture.read(&f), expected));
    }
    f.run();
    for (reads, expected) in results {
        assert!(reads.iter().all(|read| read.u32_words() == [expected]));
    }
}

#[test]
fn rrraw_energy_store_coverage_and_early_return_control() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, PACKING, SOURCE);
    let original_early_return = SOURCE.replacen(
        "if (tile_has_traced == 0u || !valid_params || force_unit_factor) {",
        "if (tile_has_traced == 0u) return;\n    if (!valid_params || force_unit_factor) {",
        1,
    );
    assert_ne!(original_early_return, SOURCE);
    let control = f.pass(ROOT, PACKING, &original_early_return);
    let mut rays = [u32::MAX; 34];
    rays[0] = 0x80000000;
    rays[1] = 0x80000000;
    rays[2] = 0xa0000000;
    let mut roughness = [0.5; 34];
    roughness[1] = f32::NAN;
    let mut samples = [1; 34];
    samples[17] = 16;
    let active = EnergyTextures::make(&mut f, &samples, &rays, &roughness);
    active.dispatch(&mut f, &pass, [0.7, 0.2, 2.0], 0.0);
    let active_result = active.read(&f);
    let invalid = EnergyTextures::make(&mut f, &samples, &rays, &roughness);
    invalid.dispatch(&mut f, &pass, [0.7, 0.0, 2.0], 0.0);
    let invalid_result = invalid.read(&f);
    let missing = EnergyTextures::make(&mut f, &[1; 34], &rays, &roughness);
    missing.dispatch(&mut f, &control, [0.7, 0.2, 2.0], 0.0);
    let missing_result = missing.read(&f);
    f.run();
    for read in active_result.into_iter().chain(invalid_result) {
        let words = read.u32_words();
        assert!(!words.contains(&SENTINEL));
        assert_eq!(red(words[1]), 2.0);
        assert_eq!(red(words[2]), 0.0);
        assert_eq!(red(words[16]), 2.0);
        assert_eq!(words[17], u32::MAX);
    }
    for read in missing_result {
        let words = read.u32_words();
        assert_eq!(words[16..], [SENTINEL; 18]);
    }
}

#[test]
fn rrraw_rgb9e5_title_words_round_trip_and_carry_control() {
    const SHADER: &str = r#"
Texture2D<float4> colors : register(t0);
RWTexture2D<uint> packed : register(u0);
RWTexture2D<uint> round_trip : register(u1);
[RootSignature(RS)]
[numthreads(8, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint width, height;
    colors.GetDimensions(width, height);
    if (id.x >= width) return;
    uint word = pack_title_rgb9e5(colors[id.xy].rgb);
    packed[id.xy] = word;
    uint3 mantissas = (word >> uint3(0, 9, 18)) & 511u;
    float scale = asfloat((103u + (word >> 27u)) << 23u);
    round_trip[id.xy] = pack_title_rgb9e5(float3(mantissas) * scale);
}
"#;
    let vectors: [([f32; 4], u32); 8] = [
        ([0.0, -0.0, -1.0, 0.0], 0),
        ([2.0f32.powi(-25), 3.0 * 2.0f32.powi(-25), 0.0, 0.0], 0x400),
        ([1.0, 0.5, 0.25, 0.0], 0x81010100),
        ([1.0 + 0.5 / 256.0, 0.5, 0.25, 0.0], 0x81010100),
        ([511.5 / 256.0, 0.5, 0.25, 0.0], 0x88808100),
        ([65408.0, 32768.0, 16384.0, 0.0], 0xfa0201ff),
        ([f32::INFINITY, 65536.0, 65408.0, 0.0], u32::MAX),
        ([f32::NAN, 0.0, f32::NEG_INFINITY, 0.0], 0),
    ];
    let size = [vectors.len() as u32, 1];
    let mut f = Fixture::new();
    let root = "RootConstants(num32BitConstants=1, b0), DescriptorTable(SRV(t0), UAV(u0, numDescriptors=2))";
    let pass = f.pass(root, PACKING, SHADER);
    let no_carry = f.pass(root, &PACKING.replace("0x07804000u", "0x07800000u"), SHADER);
    let input = f.texture(
        size,
        DXGI_FORMAT_R32G32B32A32_FLOAT,
        16,
        &bytes_u32(
            vectors
                .into_iter()
                .flat_map(|(rgba, _)| rgba.map(f32::to_bits)),
        ),
        READ,
        false,
    );
    let outputs = std::array::from_fn(|_| {
        f.texture(
            size,
            DXGI_FORMAT_R32_UINT,
            4,
            &bytes_u32([SENTINEL; 8]),
            UAV,
            true,
        )
    });
    let writes = packed_outputs(outputs.each_ref().map(packed), size).unwrap();
    let reads = [ReadView::texture(&input, DXGI_FORMAT_R32G32B32A32_FLOAT)];
    f.dispatch(
        &pass,
        &reads,
        &writes,
        &[0],
        groups(size, 8),
        OutputState::Uav,
    );
    let result = outputs.each_ref().map(|t| f.read(t, 4, UAV));
    f.dispatch(
        &no_carry,
        &reads,
        &writes,
        &[0],
        groups(size, 8),
        OutputState::Uav,
    );
    let control = f.read(&outputs[0], 4, UAV);
    f.run();
    let title_words = vectors.map(|(_, word)| word);
    assert!(result.iter().all(|r| r.u32_words() == title_words));
    assert_ne!(control.u32_words()[4], title_words[4]);
}

#[test]
fn rrraw_energy_word_counts_both_nan_signs_and_rejects_non_uint_host_view() {
    let mut f = Fixture::new();
    let helpers = format!("#define RR_COUNT_WORDS 1\n{PACKING}");
    let pass = f.pass(COUNTS_ROOT, &helpers, SOURCE);
    let control_source = SOURCE.replace("own_word & 0x7fffffffu", "own_word & 0xffffffffu");
    assert_ne!(control_source, SOURCE);
    let control = f.pass(COUNTS_ROOT, &helpers, &control_source);
    let mut rays = [0x80000000; 18];
    rays[0] = 0xffffffff;
    rays[1] = 0x7fc00000;
    rays[15] = 0xffc00000;
    rays[16] = 0xffffffff;
    rays[17] = 0xffc00001;
    let textures = EnergyTextures::make(&mut f, &[0; 18], &rays, &[0.5; 18]);
    let targets = textures.targets.each_ref().map(packed);
    let invalid = PackedTarget {
        resource: targets[0].resource,
        format: DXGI_FORMAT_R16G16B16A16_FLOAT,
    };
    assert!(packed_outputs([invalid, targets[1]], textures.extent).is_err());
    let settings = Params {
        scales: Constants::Cpu([1.0, 1.0]),
        frame: Constants::Cpu([0.7, 0.2, 2.0]),
        keep_mask: 0x444,
        force_unit_factor: 0.0,
        tint: 1.0,
    };
    let inputs = Inputs {
        samples: &textures.samples,
        rays: &textures.rays,
        ray_grid: textures.extent,
        material: &textures.material,
        material_srv: None,
        exposure: &textures.exposure,
        exposure_srv: None,
    };
    let (reads, [first, second], words) =
        bindings(inputs, targets, textures.extent, settings).unwrap();
    let groups = groups(textures.extent, 16);
    let counters = WordBuffers::new(&f.device, groups).unwrap();
    f.dispatch(
        &pass,
        &reads,
        &[first, second, counters.view()],
        &words,
        groups,
        OutputState::Uav,
    );
    counters.copy(&f.list);
    let [first, second] = packed_outputs(targets, textures.extent).unwrap();
    let control_counters = WordBuffers::new(&f.device, groups).unwrap();
    f.dispatch(
        &control,
        &reads,
        &[first, second, control_counters.view()],
        &words,
        groups,
        OutputState::Uav,
    );
    control_counters.copy(&f.list);
    f.run();
    let counts = read_counts(&counters.readback, counters.count, 47).unwrap();
    assert_eq!(
        (counts.serial, counts.sentinel, counts.canon_nan),
        (47, 2, 2)
    );
    let broken = read_counts(&control_counters.readback, control_counters.count, 47).unwrap();
    assert_eq!((broken.sentinel, broken.canon_nan), (2, 1));
}

#[test]
fn rrraw_energy_half_grid_uses_active_extent_and_derived_rate() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, PACKING, SOURCE);
    let textures = EnergyTextures::make(&mut f, &[0; 5], &[0x80000000; 5], &[0.5; 5]);
    let owners = f.texture(
        [5, 1],
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([0x80000000, 0xa0000000, 0x80000000, 0xa0000000, 0xa0000000]),
        READ,
        false,
    );
    let inputs = |ray_grid| Inputs {
        samples: &textures.samples,
        rays: &owners,
        ray_grid,
        material: &textures.material,
        material_srv: None,
        exposure: &textures.exposure,
        exposure_srv: None,
    };
    let params = || Params {
        scales: Constants::Cpu([1.0, 1.0]),
        frame: Constants::Cpu([0.7, 0.0, 2.0]),
        keep_mask: 1,
        force_unit_factor: 0.0,
        tint: 1.0,
    };
    let targets = textures.targets.each_ref().map(packed);
    let run = |f: &mut Fixture, grid| {
        let (reads, writes, words) =
            bindings(inputs(grid), targets, textures.extent, params()).unwrap();
        f.dispatch(&pass, &reads, &writes, &words, [1, 1], OutputState::Uav);
        f.read(&textures.targets[0], 4, UAV)
    };
    assert!(bindings(inputs([4, 1]), targets, textures.extent, params()).is_err());
    let half = run(&mut f, [3, 1]);
    let wrong = run(&mut f, [5, 1]);
    f.run();
    assert_eq!(
        half.u32_words().into_iter().map(red).collect::<Vec<_>>(),
        [4.0, 4.0, 0.0, 0.0, 4.0]
    );
    assert_eq!(
        wrong.u32_words().into_iter().map(red).collect::<Vec<_>>(),
        [4.0, 0.0, 4.0, 0.0, 0.0]
    );
}

#[test]
fn rrraw_opaque_material_uses_title_low_x() {
    let mut f = Fixture::new();
    let helpers = SOURCE.split("[RootSignature(RS)]").next().unwrap();
    let source = r#"
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    uint3 b = uint3(saturate(material[id.xy].rgb) * 255.0 + 0.5);
    uint word = b.r | (b.g << 8u) | (b.b << 16u);
    lit[id.xy] = pack_n10(decode_normal(word));
}
"#;
    let prefix = format!("{PACKING}\n{helpers}");
    let correct = f.pass(ROOT, &prefix, source);
    let wrong_source = source.replace("decode_normal(word)", "decode_normal(word).yxz");
    let swapped = f.pass(ROOT, &prefix, &wrong_source);
    let textures = EnergyTextures::make(&mut f, &[0], &[0x80000000], &[0.5]);
    let reads = [
        ReadView::texture(&textures.samples, DXGI_FORMAT_R11G11B10_FLOAT),
        ReadView::texture(&textures.rays, DXGI_FORMAT_R32_UINT),
        ReadView::texture(&textures.material, DXGI_FORMAT_R32G32B32A32_FLOAT),
        ReadView::texture(&textures.exposure, DXGI_FORMAT_R32_FLOAT),
        ReadView::Raw(None),
        ReadView::Raw(None),
    ];
    let writes = packed_outputs(textures.targets.each_ref().map(packed), [1, 1]).unwrap();
    f.dispatch(
        &correct,
        &reads,
        &writes,
        &[0; 12],
        [1, 1],
        OutputState::Uav,
    );
    let a = f.read(&textures.targets[0], 4, UAV);
    f.dispatch(
        &swapped,
        &reads,
        &writes,
        &[0; 12],
        [1, 1],
        OutputState::Uav,
    );
    let b = f.read(&textures.targets[0], 4, UAV);
    f.run();
    let signed = |w: u32| ((w << 22) as i32) >> 22;
    let decode = |w| [signed(w), signed(w >> 10)];
    let [x, y] = decode(a.u32_words()[0]);
    assert!(x > 350 && y.abs() < 2);
    assert_eq!(decode(b.u32_words()[0]), [y, x]);
}

#[test]
fn rrraw_dispatch_preflight_refuses_aliases_and_releases_unrecorded_reservations() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, PACKING, SOURCE);
    let tex = f.texture(
        [1, 1],
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([SENTINEL]),
        UAV,
        true,
    );
    let ready = [WriteView::texture(&tex, [1, 1], DXGI_FORMAT_R32_UINT).unwrap()];
    let used = || {
        f.ring
            .free
            .lock()
            .unwrap()
            .1
            .iter()
            .filter(|&&free| !free)
            .count()
    };
    let reserved = pass.reserve(&[], &ready).unwrap();
    assert_eq!(used(), 1);
    assert!(
        pass.reserve(&[ReadView::texture(&tex, DXGI_FORMAT_R32_UINT)], &ready)
            .is_err()
    );
    assert_eq!(used(), 1);
    drop(reserved);
    assert_eq!(used(), 0);
}
