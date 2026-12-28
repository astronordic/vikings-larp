use super::*;

#[test]
fn a_slow_conversion_pass_is_made_behind_and_never_waited_for() {
    use std::sync::mpsc;
    use std::time::Duration;
    static SLOT: Behind<u32> = Behind::new();
    let (release, held) = mpsc::channel::<()>();
    let (done, finished) = mpsc::channel();
    // A driver that answers only once the caller has gone on: a caller
    // that waited for it would time out here.
    let first = SLOT.get(move || {
        done.send(held.recv_timeout(Duration::from_secs(5)).is_ok()).unwrap();
        Ok(7)
    });
    assert!(first.is_none(), "nothing is made yet");
    // Asked again meanwhile: not made twice, not waited for.
    assert!(SLOT.get(|| panic!("made twice")).is_none());
    release.send(()).unwrap();
    assert!(finished.recv().unwrap(), "the first caller waited for the pass");
    assert_eq!(SLOT.made.wait(), &Ok(7));
    assert_eq!(SLOT.get(|| panic!("made twice")), Some(&Ok(7)));

    // A failure is kept, not tried again every frame.
    static FAILED: Behind<u32> = Behind::new();
    assert!(FAILED.get(|| Err("refused".to_owned())).is_none());
    assert_eq!(FAILED.made.wait(), &Err("refused".to_owned()));
    assert_eq!(FAILED.get(|| panic!("made twice")), Some(&Err("refused".to_owned())));

    // A panic is told like a failure, not left "still being made".
    static PANICKED: Behind<u32> = Behind::new();
    assert!(PANICKED.get(|| panic!("on purpose")).is_none());
    assert_eq!(PANICKED.made.wait(), &Err("panicked while being made".to_owned()));
}

#[test]
fn convert_hlsl_compiles_for_default_kinds() {
    let map = Map::parse(super::super::BUILT_IN).unwrap();
    for (fold_clean, water) in [(false, false), (true, false), (false, true), (true, true)] {
        let source = Kinds { fold_clean, water, ..Kinds::of(&map) }.source();
        let code = crate::host::compile(&source, windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .unwrap_or_else(|e| panic!("RR convert HLSL (fold_clean {fold_clean}, water {water}) must compile under FXC cs_5_1: {e}"));
        assert!(!code.is_empty());
    }
}

#[test]
fn the_clean_copies_are_written_under_their_flags_before_any_return_for_the_sky() {
    use crate::rrdecode::{FLAG_DEPTH, FLAG_DEPTH_INVERTED, FLAG_HIT, FLAG_REACTIVE};
    let used = FLAG_HIT | FLAG_REACTIVE | FLAG_DEPTH | FLAG_DEPTH_INVERTED | 16 | 32;
    for (flag, write) in FLAG_CLEAN.into_iter().zip([
        "clean_color_out[id.xy] = larp_clean(color, true);",
        "clean_vectors_out[id.xy] = larp_clean(vectors_in[id.xy], false);",
    ]) {
        assert_eq!(flag & used, 0);
        assert!(block_after(&format!("if ((flags & {flag}u) != 0u) {{")).contains(write));
        assert_eq!(SOURCE.matches(write).count(), 1);
        // The sky has no surface but a colour and motion: the only way out before it is the size test.
        let before = &SOURCE[SOURCE.find("void main(").unwrap()..SOURCE.find(write).unwrap()];
        assert_eq!(before.matches("return").count(), 1);
    }
    assert_eq!(FLAG_FILL & (used | FLAG_CLEAN[0] | FLAG_CLEAN[1]), 0);
    let filled = format!("larp_texel(color_in, int2(id.xy), int2(width, height), (flags & {FLAG_FILL}u) != 0u)");
    assert_eq!(SOURCE.matches(&filled).count(), 1);
    let plain = Kinds { fold_clean: false, ..Kinds::of(&Map::parse(super::super::BUILT_IN).unwrap()) };
    assert!(plain.source().contains("#define FOLD_CLEAN 0") && !plain.source().contains("larp_clean(float4"));
}

#[test]
fn the_water_takes_the_place_of_the_scene_and_leaves_the_clean_copies_and_the_mask() {
    use crate::rrdecode::{FLAG_DEPTH, FLAG_DEPTH_INVERTED, FLAG_HIT, FLAG_REACTIVE};
    let used = FLAG_HIT | FLAG_REACTIVE | FLAG_DEPTH | FLAG_DEPTH_INVERTED | 16 | 32 | FLAG_CLEAN[0] | FLAG_CLEAN[1] | FLAG_FILL;
    assert_eq!(FLAG_WATER & used, 0);
    let test = format!("if ((flags & {FLAG_WATER}u) != 0u && water_guides(id.xy)) {{");
    assert_eq!(block_after(&test).trim(), "return;");
    let main = &SOURCE[SOURCE.find("void main(").unwrap()..];
    let at = |text: &str| main.find(text).unwrap_or_else(|| panic!("no `{text}` in the pass"));
    assert!(at("clean_vectors_out[id.xy] =") < at(&test) && at("reactive_out[id.xy] =") < at(&test));
    assert!(at(&test) < at("normals_in[id.xy]"));
    // Without the switch the shader is made as it was, without the buffer.
    let plain = Kinds { water: false, ..Kinds::of(&Map::parse(super::super::BUILT_IN).unwrap()) };
    assert!(plain.source().contains("#define WATER 0") && !plain.source().contains("uint larp_water_tile("));
}

/// The body of the first block in [`SOURCE`] opened by `header`, braces matched.
fn block_after(header: &str) -> &'static str {
    let start = SOURCE.find(header).unwrap_or_else(|| panic!("no `{header}` in the shader")) + header.len();
    let mut depth = 1;
    for (i, c) in SOURCE[start..].char_indices() {
        match c {
            '{' => depth += 1,
            '}' if depth == 1 => return &SOURCE[start..start + i],
            '}' => depth -= 1,
            _ => {}
        }
    }
    panic!("`{header}` block never closes")
}

#[test]
fn optional_guides_are_written_only_when_their_input_is_there() {
    // A frame without colour binds a null view for the reactive mask:
    // the shader writes it only under its flag.
    let (flag, write) = ("if ((flags & 2u) != 0u) {", "reactive_out[id.xy] =");
    assert_eq!(SOURCE.matches(write).count(), 1, "`{write}` once in the shader");
    assert!(block_after(flag).contains(write), "`{write}` sits under `{flag}`");
}

#[test]
fn the_hit_distance_is_written_on_every_path_and_the_sky_gets_64_m() {
    // P1-RR1: no early return leaves `hit_out` unwritten (the sky's was).
    let empty = block_after("if (!any(normal_texel.rgb) && !any(albedo) && !any(specular)) {");
    assert!(empty.contains("hit_out[id.xy] = LARP_SKY_HIT;") && empty.contains("return;"));
    assert_eq!(SOURCE.matches("hit_out[id.xy] =").count(), 3, "the sky's, every surface's and the shared reads'");
    assert!(SOURCE.contains("hit_out[id.xy] = larp_hit_distance(hit_in, depth_in,"));
    // Inputs are sanitized before NGX sees them.
    assert!(SOURCE.contains("albedo = larp_valid3(albedo);") && SOURCE.contains("specular = larp_valid3(specular);"));
    assert!(SOURCE.contains("all(isfinite(normal_texel))"));
}

#[test]
fn constants_carry_the_active_hit_size_depth_planes_and_flags() {
    use crate::rrdecode::{FLAG_DEPTH, FLAG_DEPTH_INVERTED, FLAG_HIT, FLAG_REACTIVE};
    let words = constants([1920, 1080], None, Some([960, 540]), true, Some(([0.1, 1000.0], true)));
    assert_eq!(words.len(), 21);
    assert_eq!(words[15], FLAG_HIT | FLAG_REACTIVE | FLAG_DEPTH | FLAG_DEPTH_INVERTED);
    assert_eq!((words[16], words[17]), (960, 540));
    assert_eq!((f32::from_bits(words[18]), f32::from_bits(words[19])), (0.1, 1000.0));
    let none = constants([1920, 1080], None, Some([0, 540]), false, None);
    assert_eq!(none[15], 0, "an empty snapshot is no snapshot");
    assert_eq!((none[16], none[17], none[18], none[19]), (0, 0, 0, 0));
}

/// VODKA #4047: no embedded root signature; the one made in code covers every constant and view the shader names.
#[test]
fn the_root_signature_is_made_in_code_and_matches_the_shader() {
    assert!(!SOURCE.contains("RootSignature"), "the root signature is made in code");
    assert_eq!(CONSTANTS as usize, constants([1920, 1080], None, None, false, None).len());
    for t in 0..SRVS {
        assert!(SOURCE.contains(&format!("register(t{t})")), "t{t}");
    }
    assert!(!SOURCE.contains(&format!("register(t{SRVS})")));
    for u in 0..UAVS {
        assert!(SOURCE.contains(&format!("register(u{u})")), "u{u}");
    }
    assert!(!SOURCE.contains(&format!("register(u{UAVS})")));
    let [srv, uav] = ranges();
    assert_eq!((srv.NumDescriptors, srv.OffsetInDescriptorsFromTableStart), (SRVS, 0));
    assert_eq!((uav.NumDescriptors, uav.OffsetInDescriptorsFromTableStart), (UAVS, SRVS));
    let Ok(device) = crate::host::test_device() else { return };
    let map = Map::parse(super::super::BUILT_IN).unwrap();
    assert!(Made::new(&device, Kinds::of(&map)).is_ok(), "the PSO takes the code-made root signature");
}

/// NEAT `0b50429`: the OCT24 unwritten test reads the whole normal texel, and the
/// F0-squared decode reads the material id from the albedo's alpha.
#[test]
fn oct24_unwritten_check_inspects_alpha_and_specular_decodes_material_ids() {
    assert!(SOURCE.contains("#if OCT24
    if (!any(normal_texel) && !any(albedo) && !any(specular)) {"));
    assert!(SOURCE.contains("#else
    if (!any(normal_texel.rgb) && !any(albedo) && !any(specular)) {"));
    let f0 = &SOURCE[SOURCE.find("#if SPECULAR == 2").unwrap()..];
    let f0 = &f0[..f0.find("#endif").unwrap()];
    assert!(f0.contains("uint mat_id = ((uint)round(saturate(albedo_texel.a) * 255.0)) & 31u;"));
    assert!(f0.contains("if (mat_id == 19u || mat_id == 21u || mat_id == 22u)"));
    assert!(f0.contains("0.0464609563 * max(0.5, saturate(21.5234489 * specular.x))"));
    for (oct24, specular) in [(false, 0), (true, 2), (false, 2), (true, 1)] {
        let kinds = Kinds { oct24, rough_channel: 3, gloss: false, specular, fold_clean: oct24, water: !oct24 };
        let code = crate::host::compile(&kinds.source(), windows::core::s!("main"), windows::core::s!("cs_5_1"))
            .unwrap_or_else(|e| panic!("RR convert HLSL (oct24 {oct24}, specular {specular}) must compile: {e}"));
        assert!(!code.is_empty());
    }
}

#[test]
fn only_a_hit_distance_of_half_the_size_each_way_is_shared() {
    assert!(half_each_way([2560, 1440], [1280, 720]) && half_each_way([2960, 1664], [1480, 832]));
    for hit in [[2560, 1440], [1280, 719], [1279, 720], [0, 0]] {
        assert!(!half_each_way([2560, 1440], hit), "{hit:?}");
    }
    assert!(!half_each_way([0, 0], [0, 0]));
}

/// The software device: what is compared here asks nothing of a card.
fn warp_device() -> Option<ID3D12Device> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a private software adapter and a live typed out-parameter.
    unsafe {
        let adapter = CreateDXGIFactory1::<IDXGIFactory4>().ok()?.EnumWarpAdapter::<IDXGIAdapter>().ok()?;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
    }
    device
}

/// A texture the processor reads and writes, as the software device can have it.
fn open_texture(
    device: &ID3D12Device,
    size: [u32; 2],
    format: DXGI_FORMAT,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size[0]),
        Height: size[1],
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a live device, whole descriptions and a live typed out-parameter.
    unsafe {
        device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made)?;
        let made = made.expect("a texture");
        made.Map(0, None, None)?;
        Ok(made)
    }
}

/// The guides of a made-up `size` scene with smooth and rough surfaces,
/// sky and steps in its depth, by the pass with or without shared reads: each output's bytes.
fn guides(device: &ID3D12Device, shared: bool, size: [u32; 2], hit_size: [u32; 2]) -> windows::core::Result<[Vec<u8>; 5]> {
    let _turn = crate::testwarp::turn();
    let mut seed = 7u32;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let sky = |x: u32, y: u32| (x / 13 + y / 9) % 11 == 0;
    let texels = |size: [u32; 2]| (0..size[1]).flat_map(move |y| (0..size[0]).map(move |x| (x, y)));
    let texture = |size: [u32; 2], format, words: Vec<u32>| {
        let made = open_texture(device, size, format, D3D12_RESOURCE_STATE_COMMON)?;
        // SAFETY: `words` holds every row of the texture's four bytes a texel.
        unsafe { made.WriteToSubresource(0, None, words.as_ptr().cast(), size[0] * 4, 0)? };
        Ok::<_, windows::core::Error>(made)
    };
    let mut colours = |smooth: bool| {
        let mut word = |x, y| match random() {
            _ if sky(x, y) => 0,
            w if smooth && w >> 31 == 0 => w | 0xff,
            w => w,
        };
        texture(size, DXGI_FORMAT_R8G8B8A8_UNORM, texels(size).map(|(x, y)| word(x, y)).collect())
    };
    let made = [colours(false)?, colours(true)?, colours(false)?];
    let (planes, inverted) = ([0.05, 8000.0], true);
    let depth_of = |(x, y): (u32, u32)| {
        let z = 0.3 + 3.0 * ((x / 17 + 2 * (y / 11)) % 7) as f32 + 0.01 * ((x * 7 + y * 3) % 23) as f32;
        if sky(x, y) { 0.0 } else { (planes[0] * planes[1] / z - planes[0]) / (planes[1] - planes[0]) }
    };
    let depth = texture(size, DXGI_FORMAT_R32_FLOAT, texels(size).map(|at| depth_of(at).to_bits()).collect())?;
    let mut hit_of = || match random() {
        w if w % 40 == 0 => f32::NAN,
        w if w % 41 == 0 => f32::INFINITY,
        w if w % 6 == 0 => 0.0,
        w => (w % 9001) as f32 / if w % 3 == 0 { -100.0 } else { 100.0 },
    };
    let hit = texture(hit_size, DXGI_FORMAT_R32_FLOAT, texels(hit_size).map(|_| hit_of().to_bits()).collect())?;

    let outs = GUIDES.map(|g| open_texture(device, size, g.format(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS).expect("an output"));
    let inputs = [0, 1, 1, 2].map(|i| Input { texture: &made[i], view_format: 0 });
    let hit = HitInput { texture: &hit, size: hit_size };
    let depth = DepthInput { texture: &depth, format: DXGI_FORMAT_R32_FLOAT, planes, inverted };
    let heap = view_heap(device, VIEWS)?;
    let present = outs.each_ref().map(Some);
    let table =
        make_views(device, &heap, 0, &inputs, Some(&hit), Some(&made[0]), Some(&depth), &[None, None], None, None, &present);
    let mut words = constants(size, None, Some(hit_size), true, Some((planes, inverted)));
    words[15] |= if shared && half_each_way(size, hit_size) { FLAG_HIT_SHARED } else { 0 };
    let kinds = Kinds { fold_clean: false, ..Kinds::of(&Map::parse(super::super::BUILT_IN).unwrap()) };
    let pass = Made::with(device, kinds, shared).expect("the pass");
    // SAFETY: every object lives through the blocking fence wait, and the
    // outputs are read in the state they were brought to.
    unsafe {
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: direct, ..Default::default() })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(direct)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, direct, &allocator, None)?;
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, table);
        list.Dispatch(size[0].div_ceil(GROUP), size[1].div_ceil(GROUP), 1);
        let (written, common) = (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON);
        list.ResourceBarrier(&outs.each_ref().map(|out| crate::host::transition(out, written, common)));
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list)?)]);
        queue.Signal(&fence, 1)?;
        fence.SetEventOnCompletion(1, Default::default())?;
        let mut read = [const { Vec::new() }; 5];
        for ((out, bytes), texel) in outs.iter().zip(&mut read).zip([8, 8, 8, 2, 1]) {
            let row = size[0] * texel;
            bytes.resize((row * size[1]) as usize, 0u8);
            out.ReadFromSubresource(bytes.as_mut_ptr().cast(), row, 0, 0, None)?;
        }
        Ok(read)
    }
}

#[test]
fn shared_reads_of_the_hit_distance_give_the_same_guides() {
    let Some(device) = warp_device() else { return };
    let of = |shared, size, hit_size| guides(&device, shared, size, hit_size).expect("the pass runs");
    // Groups cut by the edge, and a size that takes its own reads in both.
    for (size, hit_size) in [([150, 86], [75, 43]), ([90, 60], [60, 40])] {
        let (own, shared) = (of(false, size, hit_size), of(true, size, hit_size));
        for (own, shared, guide) in own.iter().zip(&shared).zip(GUIDES).map(|((a, b), g)| (a, b, g)) {
            assert!(own == shared, "{guide:?} of {size:?}");
        }
        // 64 m, what every texel without a filtered distance holds, is 0x5400.
        let filtered = own[3].chunks_exact(2).filter(|hit| **hit != [0x00, 0x54]).count();
        assert!(filtered > own[3].len() / 20, "{filtered} smooth texels of {size:?}");
    }
}

/// The decode of kind 6 in numbers: a floor of half the scale, saturating at 1 / 21.52.
#[test]
fn kind_6_specular_decodes_to_the_games_reflectance() {
    let decode = |x: f32| 0.046_460_956_f32 * (21.523_449_f32 * x).clamp(0.0, 1.0).max(0.5);
    assert!((decode(0.0) - 0.023_230_478).abs() < 1e-7);
    assert!((decode(1.0) - 0.046_460_956).abs() < 1e-7);
    assert!((decode(0.04) - 0.046_460_956 * 0.860_937_9).abs() < 1e-6);
}

#[test]
fn oct24_extracts_x_from_low_12_bits_and_y_from_high_12_bits() {
    assert!(SOURCE.contains("float2((float)(p & 0xfff), (float)((p >> 12) & 0xfff))"));
    let decode = |gba: [u8; 3]| -> [f32; 3] {
        let p = u32::from(gba[0]) | (u32::from(gba[1]) << 8) | (u32::from(gba[2]) << 16);
        let ex = (p & 0xfff) as f32 / 2047.5 - 1.0;
        let ey = ((p >> 12) & 0xfff) as f32 / 2047.5 - 1.0;
        let mut n = [ex, ey, 1.0 - ex.abs() - ey.abs()];
        let t = (-n[2]).clamp(0.0, 1.0);
        n[0] -= if n[0] >= 0.0 { t } else { -t };
        n[1] -= if n[1] >= 0.0 { t } else { -t };
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        [n[0] / len, n[1] / len, n[2] / len]
    };
    let xq = 3071u32; // ~+0.5 in [0, 4095]
    let yq = 1024u32; // ~-0.5 in [0, 4095]
    let p = xq | (yq << 12);
    let gba = [(p & 0xff) as u8, ((p >> 8) & 0xff) as u8, ((p >> 16) & 0xff) as u8];
    let n = decode(gba);
    assert!(n[0] > 0.4 && n[1] < -0.4 && n[2] < 0.1);
}

/// A ring slot from `ring`, its heap a count of the heaps `made` so far
/// with the slots it was made for.
fn slot(ring: &mut Option<Ring<(u32, usize)>>, made: &mut u32) -> Option<((u32, usize), usize, Arc<()>)> {
    ring_slot(ring, |slots| {
        *made += 1;
        Ok::<_, ()>((*made, slots))
    })
    .unwrap()
}

#[test]
fn ring_holds_eighteen_views_a_slot() {
    assert_eq!(VIEWS, 18);
    assert_eq!(ring_descriptors(RING_SLOTS), 18 * RING_SLOTS as u32);
    assert_eq!(ring_descriptors(2 * RING_SLOTS), 36 * RING_SLOTS as u32);
}

#[test]
fn a_slot_starts_a_whole_slot_of_views_after_the_one_before() {
    let step = 32;
    assert_eq!(slot_offset(0, step), 0);
    assert_eq!(slot_offset(1, step), 18 * 32);
    assert_eq!(slot_offset(RING_SLOTS - 1, step), (RING_SLOTS - 1) * 18 * 32);
}

#[test]
fn one_heap_serves_every_frame_once_each_list_has_run() {
    let (mut ring, mut made) = (None, 0);
    let mut slots = Vec::new();
    for _ in 0..40 {
        let (heap, at, token) = slot(&mut ring, &mut made).expect("a slot");
        assert_eq!(heap, (1, RING_SLOTS), "the ring's one heap, never another");
        slots.push(at);
        // The list ran and was reset: its hold on the slot goes.
        drop(token);
    }
    assert_eq!(made, 1);
    let walk: Vec<usize> = (0..40).map(|i| i % RING_SLOTS).collect();
    assert_eq!(slots, walk, "slots taken in turn, wrapping past the last");
}

#[test]
fn a_slot_a_list_still_holds_is_never_handed_out() {
    let (mut ring, mut made) = (None, 0);
    let mut flying: Vec<(usize, Arc<()>)> = Vec::new();
    for _ in 0..RING_SLOTS * 4 {
        let (_, at, token) = slot(&mut ring, &mut made).expect("a slot");
        assert!(flying.iter().all(|(s, _)| *s != at), "slot {at} handed out while a list holds it");
        flying.push((at, token));
        // Three lists in flight: the oldest finishes as the next records.
        if flying.len() > 3 {
            flying.remove(0);
        }
    }
    assert_eq!(made, 1);
}

#[test]
fn every_slot_held_grows_the_ring_into_a_new_heap() {
    let (mut ring, mut made) = (None, 0);
    let held: Vec<_> = (0..RING_SLOTS).map(|_| slot(&mut ring, &mut made).expect("a slot")).collect();
    assert!(held.iter().all(|(heap, _, _)| *heap == (1, RING_SLOTS)));
    let (heap, at, _token) = slot(&mut ring, &mut made).expect("a slot of a grown ring");
    assert_eq!(heap, (2, 2 * RING_SLOTS));
    assert_eq!(at, 0);
    // The old heap's slots stay held by their lists, untouched.
    assert!(held.iter().all(|(_, _, token)| Arc::strong_count(token) == 1));
}

#[test]
fn the_ring_stops_growing_at_its_most() {
    let (mut ring, mut made) = (None, 0);
    let mut held = Vec::new();
    while let Some(taken) = slot(&mut ring, &mut made) {
        held.push(taken);
        assert!(held.len() <= 2 * RING_MOST, "the ring grows without end");
    }
    let largest = held.iter().map(|((_, slots), _, _)| *slots).max();
    assert_eq!(largest, Some(RING_MOST));
}

#[test]
#[ignore = "requires D3D12; real guide textures and the ring's heap, no title"]
fn conversions_on_one_list_share_the_ring_heap_until_the_list_is_released() {
    let host = crate::host::host().unwrap();
    let size = [64, 32];
    let textures: Vec<_> = (0..4).map(|_| create_texture(&host.device, size, FORMAT).unwrap()).collect();
    let inputs: [Input<'_>; 4] = std::array::from_fn(|i| Input { texture: &textures[i], view_format: 0 });
    let kinds = Kinds::of(&Map::parse(super::super::BUILT_IN).unwrap());
    let list = host.new_list().unwrap();
    // Production falls back to SR until compilation finishes. This
    // isolated test needs two recorded dispatches on the same list.
    let _ = made(&host.device, kinds);
    MADE.made.wait().as_ref().expect("background RR conversion pipeline");
    let first = record(&list, size, kinds, &inputs, None, None, None, None).unwrap();
    let second = record(&list, size, kinds, &inputs, None, Some(&textures[0]), None, None).unwrap();
    assert!(first.hit.is_some(), "the hit distance is made and written every frame");
    assert!(first.reactive.is_none());
    assert!(second.reactive.is_some(), "a colour input makes the reactive mask");
    assert_eq!(first.albedo, second.albedo, "the guides are kept, not made again");
    let held = |ring: &Ring<ID3D12DescriptorHeap>| ring.tokens.iter().filter(|t| Arc::strong_count(t) > 1).count();
    {
        let ring = RING.lock().unwrap();
        let ring = ring.0.as_ref().expect("the ring is made");
        assert_eq!(ring.tokens.len(), RING_SLOTS, "two conversions fit the first ring");
        assert!(list.kept_for_test(&ring.heap), "the list keeps the ring's heap");
        assert_eq!(held(ring), 2, "each conversion holds its own slot");
    }
    list.close();
    list.release();
    {
        let ring = RING.lock().unwrap();
        assert_eq!(held(ring.0.as_ref().unwrap()), 0, "a released list holds no slot");
    }
    release_targets();
}

fn fill_counted(
    held: &mut Option<Targets<(Guide, u32)>>,
    size: [u32; 2],
    want: [bool; 2],
    made: &mut Vec<Guide>,
) -> Outputs<(Guide, u32)> {
    fill(held, size, want, |g| {
        made.push(g);
        Ok::<_, ()>((g, made.len() as u32))
    })
    .unwrap()
}

#[test]
fn no_hit_distance_or_colour_makes_only_the_three_guides() {
    let (mut held, mut made) = (None, Vec::new());
    let out = fill_counted(&mut held, [1920, 1080], [false, false], &mut made);
    assert_eq!(made, [Guide::Albedo, Guide::Specular, Guide::Normals]);
    assert!(out.hit.is_none() && out.reactive.is_none());
}

#[test]
fn an_optional_target_is_made_when_first_asked_and_kept_while_unasked() {
    let (mut held, mut made) = (None, Vec::new());
    fill_counted(&mut held, [1920, 1080], [false, false], &mut made);
    let asked = fill_counted(&mut held, [1920, 1080], [true, true], &mut made);
    assert_eq!(made[3..], [Guide::Hit, Guide::Reactive]);
    let unasked = fill_counted(&mut held, [1920, 1080], [false, false], &mut made);
    assert!(unasked.hit.is_none() && unasked.reactive.is_none(), "not bound when its input is absent");
    let again = fill_counted(&mut held, [1920, 1080], [true, false], &mut made);
    assert_eq!(made.len(), 5, "nothing made again for a hit distance that comes back");
    assert_eq!(again.hit, asked.hit);
    assert!(again.reactive.is_none());
}

#[test]
fn a_new_render_size_makes_the_targets_again() {
    let (mut held, mut made) = (None, Vec::new());
    let first = fill_counted(&mut held, [1920, 1080], [true, false], &mut made);
    let second = fill_counted(&mut held, [2560, 1440], [false, false], &mut made);
    assert_eq!(made[4..], [Guide::Albedo, Guide::Specular, Guide::Normals]);
    assert_ne!(first.albedo, second.albedo);
    let third = fill_counted(&mut held, [2560, 1440], [true, false], &mut made);
    assert_eq!(made.last(), Some(&Guide::Hit), "the hit target of the old size went with it");
    assert_ne!(third.hit, first.hit);
}
