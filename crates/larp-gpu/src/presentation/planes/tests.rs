use super::*;

#[test]
fn the_view_of_a_planes_alpha_reads_it_in_every_channel() {
    let read = |mapping: u32| [0, 3, 6, 9].map(|at| mapping >> at & 7);
    assert_eq!(read(D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING), [0, 1, 2, 3], "how a mapping is laid out");
    assert_eq!(read(ALPHA_ALONE), [3; 4]);
    assert_eq!(ALPHA_ALONE >> 12, D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING >> 12, "the bit that marks one");
}

#[test]
fn light_is_the_titles_own_way_at_4k_and_asked_for_elsewhere() {
    for (value, at_4k, at_1440p) in [
        (None, true, false),
        (Some("1"), true, true),
        (Some(" on "), true, true),
        (Some("0"), false, false),
        (Some("off"), false, false),
        (Some(""), true, false),
    ] {
        let asked = light_asked(value);
        assert_eq!(light_at([3840, 2160], asked), at_4k, "{value:?}");
        assert_eq!(light_at([2560, 1440], asked), at_1440p, "{value:?}");
    }
}

const SIDE: usize = 16;
type Texels = [[u32; SIDE]; SIDE];

/// What `plane` (RGBA8) laid over `scene` leaves in a target of `format`
/// that held the scene (a cover: nothing), by the passes themselves on
/// the software device; white at `white` nits. `None` without one.
fn laid_over(laid: Laid, format: DXGI_FORMAT, plane: &Texels, scene: &Texels, flags: u32, white: f32) -> Option<Texels> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    use windows::core::Interface;
    let _turn = crate::testwarp::turn();
    // SAFETY: every object lives through the blocking fence wait; the
    // textures are SIDE rows of SIDE texels, as are what they are filled from
    // and read into.
    unsafe {
        let adapter = CreateDXGIFactory1::<IDXGIFactory4>().ok()?.EnumWarpAdapter::<IDXGIAdapter>().ok()?;
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
        let device = device?;
        let pass = Pass::new(&device).expect("the pass");
        // (The software device's textures can lie in memory the test reads.)
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let cover = format == DXGI_FORMAT_R8_UNORM;
        let texture = |format, state, target: bool, from: Option<&Texels>| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: SIDE as u64,
                Height: SIDE as u32,
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: if target { D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET } else { D3D12_RESOURCE_FLAG_NONE },
                ..Default::default()
            };
            let mut made: Option<ID3D12Resource> = None;
            device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut made).unwrap();
            let made = made.unwrap();
            made.Map(0, None, None).unwrap();
            if let Some(from) = from {
                made.WriteToSubresource(0, None, from.as_ptr().cast(), 4 * SIDE as u32, 0).unwrap();
            }
            made
        };
        let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        let under = texture(if cover { DXGI_FORMAT_R10G10B10A2_UNORM } else { format }, read, false, Some(scene));
        let plane = texture(DXGI_FORMAT_R8G8B8A8_UNORM, read, false, Some(plane));
        let back = texture(format, D3D12_RESOURCE_STATE_RENDER_TARGET, true, (!cover).then_some(scene));
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: direct, ..Default::default() }).unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(direct).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, direct, &allocator, None).unwrap();
        let targets: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 1,
                ..Default::default()
            })
            .unwrap();
        let target = targets.GetCPUDescriptorHandleForHeapStart();
        device.CreateRenderTargetView(&back, None, target);
        if cover {
            list.ClearRenderTargetView(target, &[0.0; 4], None);
        }
        let constants = [white.to_bits(), flags];
        let scene = (laid == Laid::InLight).then_some(&under);
        let of = (&plane, DXGI_FORMAT_R8G8B8A8_UNORM);
        assert!(draw(&pass, &device, &list, target, [SIDE as u32; 2], format, laid, of, scene, constants));
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, Default::default()).unwrap();
        let mut out: Texels = [[0; SIDE]; SIDE];
        if cover {
            let mut bytes = [[0u8; SIDE]; SIDE];
            back.ReadFromSubresource(bytes.as_mut_ptr().cast(), SIDE as u32, 0, 0, None).unwrap();
            out = bytes.map(|row| row.map(u32::from));
        } else {
            back.ReadFromSubresource(out.as_mut_ptr().cast(), 4 * SIDE as u32, 0, 0, None).unwrap();
        }
        Some(out)
    }
}

/// The interface's texels, one to a column (red, green, blue and alpha,
/// multiplied by the alpha), and the scene's light, one to a row.
const PLANE: [[u8; 4]; SIDE] = [
    [0, 0, 0, 0],
    [255, 255, 255, 255],
    [0, 0, 0, 255],
    [0, 0, 0, 128],
    [0, 0, 0, 64],
    [0, 0, 0, 1],
    [1, 0, 0, 1],
    [128, 128, 128, 128],
    [255, 40, 0, 255],
    [0, 60, 200, 230],
    [20, 24, 30, 180],
    [90, 30, 60, 100],
    [40, 40, 40, 0],
    [10, 10, 10, 191],
    [200, 200, 200, 240],
    [5, 0, 9, 20],
];
const SCENE: [[f64; 3]; SIDE] = [
    [0.0, 0.0, 0.0],
    [0.01, 0.01, 0.01],
    [0.2, 0.1, 0.05],
    [1.0, 1.0, 1.0],
    [4.0, 5.0, 9.0],
    [20.0, 20.0, 20.0],
    [50.0, 50.0, 50.0],
    [100.0, 100.0, 100.0],
    [100.0, 0.0, 0.0],
    [30.0, 120.0, 10.0],
    [200.0, 180.0, 160.0],
    [400.0, 400.0, 400.0],
    [0.0, 3.0, 300.0],
    [1000.0, 1000.0, 1000.0],
    [1499.0, 900.0, 200.0],
    [10000.0, 10000.0, 10000.0],
];
const WHITE: f32 = 465.0;

/// The nits of a code of the display's encoding (0 to 1).
fn nits(code: f64) -> f64 {
    let p = code.powf(1.0 / 78.84375);
    10000.0 * ((p - 0.8359375).max(0.0) / (18.8515625 - 18.6875 * p)).powf(1.0 / 0.1593017578125)
}

/// The three codes of a 10-bit texel.
fn codes(texel: u32) -> [f64; 3] {
    [0, 10, 20].map(|at| f64::from(texel >> at & 1023))
}

/// How the title lays `ui` over the light `scene` itself: shader
/// 6cf64d35bc433830's colour and alpha, blended by one and one minus
/// that alpha, and encoded behind it. In codes, not rounded.
fn as_the_title(ui: [u8; 4], scene: [f64; 3]) -> [f64; 3] {
    let of = ui.map(|c| f64::from(c) / 255.0);
    let light = [of[0], of[1], of[2]].map(|c| c.powf(2.2));
    let through = 1.0 - of[3].powf(0.65);
    std::array::from_fn(|i| {
        let row = crate::hdr::P709_TO_P2020[i];
        let own = (row[0] * light[0] + row[1] * light[1] + row[2] * light[2]) * f64::from(WHITE);
        crate::hdr::pq_encode(own + through * scene[i]) * 1023.0
    })
}

fn planes() -> (Texels, Texels) {
    let word = |light: [f64; 3]| {
        let [r, g, b] = light.map(|l| (crate::hdr::pq_encode(l) * 1023.0).round() as u32);
        r | g << 10 | b << 20 | 3 << 30
    };
    ([PLANE.map(u32::from_le_bytes); SIDE], SCENE.map(|light| [word(light); SIDE]))
}

#[test]
fn in_light_the_interface_is_laid_over_as_the_title_does_it() {
    let (plane, scene) = planes();
    let Some(seen) = laid_over(Laid::InLight, DXGI_FORMAT_R10G10B10A2_UNORM, &plane, &scene, 2, WHITE) else { return };
    for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
        let (ui, under) = (PLANE[x], codes(scene[y][x]));
        if ui == [0; 4] {
            assert_eq!(seen[y][x], scene[y][x], "nothing of the interface there");
            continue;
        }
        let wanted = as_the_title(ui, under.map(|c| nits(c / 1023.0)));
        for (seen, wanted) in codes(seen[y][x]).into_iter().zip(wanted) {
            assert!((seen - wanted).abs() < 0.6, "{ui:?} over {:?}: {seen}, the title {wanted}", SCENE[y]);
        }
    }
}

#[test]
fn the_cover_takes_the_interface_and_the_scene_apart_by_their_codes() {
    let (plane, scene) = planes();
    let ten = DXGI_FORMAT_R10G10B10A2_UNORM;
    let Some(cover) = laid_over(Laid::InLight, DXGI_FORMAT_R8_UNORM, &plane, &scene, 0, WHITE) else { return };
    let shown = laid_over(Laid::InLight, ten, &plane, &scene, 2, WHITE).unwrap();
    // How far a generated pixel is off where the scene under the black
    // half-transparent panel has become a third brighter: by this cover,
    // and by the panel's alpha.
    let mut off = [0.0f64; 2];
    for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
        let (ui, of) = (PLANE[x], cover[y][x]);
        match ui {
            [0, 0, 0, 0] => assert_eq!(of, 0),
            [.., 255] => assert_eq!(of, 255, "{ui:?}"),
            _ => assert!(of > 0, "{ui:?}: told to be no interface"),
        }
        let (shown, under) = (codes(shown[y][x]), codes(scene[y][x]));
        for (shown, under) in shown.into_iter().zip(under) {
            let left = shown - (1.0 - f64::from(of) / 255.0) * under;
            assert!(left > -1.0, "{ui:?} over {:?}: {left} left to the interface", SCENE[y]);
        }
        if ui == [0, 0, 0, 128] && (1.0..=400.0).contains(&SCENE[y][0]) && SCENE[y][1] >= 1.0 {
            let light = SCENE[y].map(|l| l * 4.0 / 3.0);
            let wanted = as_the_title(ui, light);
            for (off, cover) in off.iter_mut().zip([f64::from(of) / 255.0, 128.0 / 255.0]) {
                for i in 0..3 {
                    let later = crate::hdr::pq_encode(light[i]) * 1023.0;
                    let made = shown[i] - (1.0 - cover) * under[i] + (1.0 - cover) * later;
                    *off = off.max((made - wanted[i]).abs());
                }
            }
        }
    }
    assert!(off[0] < 6.0 && off[1] > 2.0 * off[0], "{off:?} codes");
}

#[test]
fn on_an_sdr_output_the_interface_is_blended_as_the_title_does_it() {
    let (plane, _) = planes();
    let grey = |y: usize| u32::from_le_bytes([17 * y as u8, 255 - 17 * y as u8, 128, 255]);
    let scene: Texels = std::array::from_fn(|y| [grey(y); SIDE]);
    let Some(seen) = laid_over(Laid::Blended, DXGI_FORMAT_R8G8B8A8_UNORM, &plane, &scene, 0, WHITE) else { return };
    for (y, x) in (0..SIDE).flat_map(|y| (0..SIDE).map(move |x| (y, x))) {
        let (ui, under, seen) = (PLANE[x], scene[y][x].to_le_bytes(), seen[y][x].to_le_bytes());
        for i in 0..3 {
            let wanted = f64::from(ui[i]) + (1.0 - f64::from(ui[3]) / 255.0) * f64::from(under[i]);
            assert!((f64::from(seen[i]) - wanted.min(255.0)).abs() < 0.6, "{ui:?} over {under:?}: {seen:?}");
        }
    }
}
