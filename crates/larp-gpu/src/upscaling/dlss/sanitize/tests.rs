use super::*;

#[test]
fn sanitize_shader_compiles() {
    if let Err(e) = crate::host::compile(&source(), s!("larp_dlss_sanitize"), s!("cs_5_1")) {
        panic!("sanitize compile failed: {e}");
    }
}

#[test]
fn only_float_formats_are_copied() {
    assert_eq!(float_format(DXGI_FORMAT_R11G11B10_FLOAT), Some(DXGI_FORMAT_R11G11B10_FLOAT));
    assert_eq!(float_format(DXGI_FORMAT_R16G16B16A16_TYPELESS), Some(DXGI_FORMAT_R16G16B16A16_FLOAT));
    assert_eq!(float_format(DXGI_FORMAT_R16G16_FLOAT), Some(DXGI_FORMAT_R16G16_FLOAT));
    assert_eq!(float_format(DXGI_FORMAT_R8G8B8A8_UNORM), None);
    assert_eq!(float_format(DXGI_FORMAT_R10G10B10A2_UNORM), None);
}

#[test]
fn one_copy_where_a_list_type_has_one_queue_else_more_than_the_frames_in_flight() {
    assert_eq!(copies(true), 1);
    // DLSS FG 3x or a submit-ahead queue keeps three frames in flight.
    assert!(copies(false) > 3);
    let key = |kind, compute| Key { kind, compute, format: DXGI_FORMAT_R16G16_FLOAT, size: [8, 8] };
    assert!(key(Kind::Color, false).of(key(Kind::Color, false)));
    assert!(!key(Kind::Color, false).of(key(Kind::Vectors, false)));
    assert!(!key(Kind::Color, false).of(key(Kind::Color, true)));
    assert_eq!(VIEWS as usize, 2 * PASS_VIEWS, "one pass's views each for colour and vectors");
}

#[test]
fn a_smaller_input_reuses_copies_but_not_far_larger_ones() {
    // The same size, or a smaller input (a lower output resolution), keeps the copies.
    assert!(reusable([3840, 2160], [3840, 2160]));
    assert!(reusable([3840, 2160], [3440, 1440]));
    // A larger input in either direction makes new copies.
    assert!(!reusable([2560, 1440], [3840, 2160]));
    assert!(!reusable([3840, 1440], [3440, 1600]));
    // More than twice the texels: VRAM goes back rather than being held.
    assert!(!reusable([3840, 2160], [1920, 1080]));
}

#[test]
fn the_area_stays_inside_the_source() {
    assert_eq!(area([2288, 960], [3440, 1440]), [2288, 960]);
    assert_eq!(area([4000, 2000], [3440, 1440]), [3440, 1440]);
}

#[test]
fn non_finite_and_negative_colour_is_zeroed_on_d3d12() {
    let Ok(device) = crate::host::test_device() else { return };
    assert!(make_for_device(&device).is_some(), "sanitize PSO");
}

#[test]
fn only_the_colour_is_filled() {
    assert_eq!(flags(Kind::Color, true), NON_NEGATIVE | FILL);
    assert_eq!(flags(Kind::Color, false), NON_NEGATIVE);
    assert_eq!(flags(Kind::Vectors, true), 0);
}

/// The software device: the pass asks nothing of a card.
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

const SIDE: usize = 8;
type Picture = [[[f32; 4]; SIDE]; SIDE];

/// `picture` through the pass, as RGBA32F.
fn cleaned(device: &ID3D12Device, picture: &Picture, flags: u32) -> windows::core::Result<Picture> {
    use std::mem::ManuallyDrop;
    const ROW: usize = 256;
    let _turn = crate::testwarp::turn();
    let pass = make_for_device(device).expect("sanitize pass");
    // SAFETY: every object lives through the blocking fence wait; the
    // buffers hold SIDE rows of ROW bytes, which the copies name.
    unsafe {
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: direct, ..Default::default() })?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(direct)?;
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, direct, &allocator, None)?;
        let make = |heap, desc: &D3D12_RESOURCE_DESC, state| {
            let heap = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
            let mut made: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made)
                .map(|()| made.expect("a resource"))
        };
        let format = DXGI_FORMAT_R32G32B32A32_FLOAT;
        let texture = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: SIDE as u64,
            Height: SIDE as u32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let bytes = D3D12_RESOURCE_DESC {
            Flags: D3D12_RESOURCE_FLAG_NONE,
            ..crate::poolheap::buffer_desc((ROW * SIDE) as u64)
        };
        let (copied, ua) = (D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        let source = make(D3D12_HEAP_TYPE_DEFAULT, &texture, copied)?;
        let out = make(D3D12_HEAP_TYPE_DEFAULT, &texture, ua)?;
        let upload = make(D3D12_HEAP_TYPE_UPLOAD, &bytes, D3D12_RESOURCE_STATE_GENERIC_READ)?;
        let back = make(D3D12_HEAP_TYPE_READBACK, &bytes, copied)?;

        let mut data = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut data))?;
        for (y, row) in picture.iter().enumerate() {
            data.cast::<u8>().add(y * ROW).cast::<[[f32; 4]; SIDE]>().write_unaligned(*row);
        }
        upload.Unmap(0, None);

        let copy = |to: &ID3D12Resource, from: &ID3D12Resource, upload: bool| {
            let buffer = |of: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(of.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: format,
                            Width: SIDE as u32,
                            Height: SIDE as u32,
                            Depth: 1,
                            RowPitch: ROW as u32,
                        },
                    },
                },
            };
            let picture = |of: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(of.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let (dst, src) = if upload { (picture(to), buffer(from)) } else { (buffer(to), picture(from)) };
            list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            drop(ManuallyDrop::into_inner(dst.pResource));
            drop(ManuallyDrop::into_inner(src.pResource));
        };
        copy(&source, &upload, true);
        list.ResourceBarrier(&[crate::host::transition(&source, copied, REST)]);
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: PASS_VIEWS as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let at = heap.GetCPUDescriptorHandleForHeapStart();
        device.CreateShaderResourceView(&source, None, at);
        let next = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at.ptr + step };
        device.CreateUnorderedAccessView(&out, None::<&ID3D12Resource>, None, next);
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        list.SetComputeRootSignature(&pass.root);
        list.SetPipelineState(&pass.pso);
        let words = [SIDE as u32, SIDE as u32, flags];
        list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
        list.SetComputeRootDescriptorTable(1, heap.GetGPUDescriptorHandleForHeapStart());
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[crate::host::transition(&out, ua, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        copy(&back, &out, false);
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        queue.Signal(&fence, 1)?;
        fence.SetEventOnCompletion(1, Default::default())?;

        let mut data = std::ptr::null_mut();
        back.Map(0, None, Some(&mut data))?;
        let read = std::array::from_fn(|y| data.cast::<u8>().add(y * ROW).cast::<[[f32; 4]; SIDE]>().read_unaligned());
        back.Unmap(0, None);
        Ok(read)
    }
}

#[test]
fn a_broken_colour_takes_its_surroundings_and_makes_no_black_dot() {
    let Some(device) = warp_device() else { return };
    let road = [40.0, 30.0, 20.0, 1.0];
    let mut picture: Picture = [[road; SIDE]; SIDE];
    picture[2][2] = [f32::INFINITY, 30.0, 20.0, 1.0];
    // A lone spark beside it.
    picture[2][3] = [65504.0, 65504.0, 65504.0, 1.0];
    picture[0][7] = [f32::NAN; 4];
    picture[5][5] = [-1.0, 30.0, 20.0, 1.0];
    // Three by three: the middle one has no finite neighbour.
    for row in &mut picture[5..8] {
        row[0..3].fill([f32::NAN, 1.0, 1.0, 1.0]);
    }
    let seen = cleaned(&device, &picture, NON_NEGATIVE | FILL).expect("the pass runs");
    assert_eq!(seen[2][2], road, "as bright as the road beside it, not as the spark");
    assert_eq!(seen[0][7], [40.0, 30.0, 20.0, 0.0], "in the corner of the picture");
    assert_eq!(seen[6][1], road, "in the middle of a broken block");
    assert_eq!(seen[5][5], [0.0, 30.0, 20.0, 1.0]);
    assert_eq!(seen[2][3], picture[2][3], "a finite colour passes as it is");
    assert_eq!(seen[4][4], road);
    assert!(seen.iter().flatten().flatten().all(|v| v.is_finite()));

    // Too dark to be left of a sum that had the spark in it.
    let dark = [1.0 / 1024.0, 1.0 / 2048.0, 0.0, 1.0];
    let mut night: Picture = [[dark; SIDE]; SIDE];
    night[2][2] = [f32::NAN, 0.0, 0.0, 1.0];
    night[2][3] = [65504.0, 65504.0, 65504.0, 1.0];
    let seen = cleaned(&device, &night, NON_NEGATIVE | FILL).expect("the pass runs");
    assert_eq!(seen[2][2], dark, "as dark as the road beside it");

    let black = cleaned(&device, &picture, NON_NEGATIVE).expect("the pass runs");
    assert_eq!(black[2][2], [0.0, 30.0, 20.0, 1.0], "with the fill off");

    let nothing = cleaned(&device, &[[[f32::NAN; 4]; SIDE]; SIDE], NON_NEGATIVE | FILL).expect("the pass runs");
    assert_eq!(nothing, [[[0.0; 4]; SIDE]; SIDE], "nothing finite to take");
}

#[test]
fn a_broken_vector_is_still_and_a_negative_one_is_kept() {
    let Some(device) = warp_device() else { return };
    let mut picture: Picture = [[[-3.0, 2.0, 0.0, 0.0]; SIDE]; SIDE];
    picture[3][3] = [f32::NAN, 2.0, 0.0, 0.0];
    let seen = cleaned(&device, &picture, flags(Kind::Vectors, true)).expect("the pass runs");
    assert_eq!(seen[3][3], [0.0, 2.0, 0.0, 0.0]);
    assert_eq!(seen[3][4], [-3.0, 2.0, 0.0, 0.0]);
}
