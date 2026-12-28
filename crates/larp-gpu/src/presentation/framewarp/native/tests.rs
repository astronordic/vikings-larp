use super::*;

#[test]
fn depth_views_reject_typed_dsv_and_accept_plane_zero() {
    assert_eq!(depth_srv(DXGI_FORMAT_D32_FLOAT), None);
    assert_eq!(
        depth_srv(DXGI_FORMAT_R24G8_TYPELESS),
        Some(DXGI_FORMAT_R24_UNORM_X8_TYPELESS)
    );
    assert_eq!(
        depth_srv(DXGI_FORMAT_R32_TYPELESS),
        Some(DXGI_FORMAT_R32_FLOAT)
    );
}

#[test]
fn hud_delta_preserves_identity_and_premultiplication() {
    let composite = |b, h, w, a| b + (1.0_f32 - a) * (w - h);
    let h = 0.25;
    let w = 0.75;
    let color = 0.5;
    for alpha in [0.0, 0.25, 0.5, 1.0] {
        let b = color * alpha + h * (1.0 - alpha);
        assert_eq!(composite(b, h, h, alpha).to_bits(), b.to_bits());
        assert_eq!(composite(b, h, w, alpha), color * alpha + w * (1.0 - alpha));
    }
}

#[test]
fn d3d12_accepts_all_frame_warp_pipelines() {
    let pipelines = Pipelines::new(&test_device()).unwrap();
    assert_eq!(pipelines.passes.len(), PASSES.len());
}

#[test]
fn d3d12_scene_moves_but_hud_stays_fixed_on_both_paths() -> windows::core::Result<()> {
    use super::super::tests::test_view;
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Dxgi::{
        CreateDXGIFactory1, IDXGIAdapter1, IDXGIFactory4,
    };
    use windows::core::Interface;
    let _turn = crate::testwarp::turn();
    // SAFETY: try an independent hardware device. Software WARP
    // remains available for headless test runners.
    let device = unsafe {
        let factory = CreateDXGIFactory1::<IDXGIFactory4>()?;
        let device = crate::host::test_device().unwrap_or_else(|_| test_device());
        if let Ok(adapter) =
            factory.EnumAdapterByLuid::<IDXGIAdapter1>(device.GetAdapterLuid())
        {
            let name = String::from_utf16_lossy(&adapter.GetDesc1()?.Description);
            eprintln!("frame warp readback on {}", name.trim_end_matches('\0'));
        }
        device
    };
    let size = [65, 37];
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    // SAFETY: the resources, descriptor leases and readbacks live until
    // the private direct queue has completed this command list.
    unsafe {
        let rt = D3D12_RESOURCE_STATE_RENDER_TARGET;
        let make = |fmt| {
            let mut resource: Option<ID3D12Resource> = None;
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: size[0] as u64,
                Height: size[1],
                DepthOrArraySize: 1,
                MipLevels: 1,
                Format: fmt,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_DEFAULT,
                ..Default::default()
            };
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    rt,
                    None,
                    &mut resource,
                )
                .unwrap();
            resource.unwrap()
        };
        let scene = make(format);
        let shown = make(format);
        let depth = make(DXGI_FORMAT_R32_FLOAT);
        let output = texture(&device, size, format, true, UAV).unwrap();
        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())?;
        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, kind, &allocator, None)?;
        let heap: ID3D12DescriptorHeap =
            device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: 3,
                ..Default::default()
            })?;
        let step = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV)
            as usize;
        for (i, tex) in [&scene, &shown, &depth].into_iter().enumerate() {
            let rtv = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + i * step,
            };
            device.CreateRenderTargetView(tex, None, rtv);
            // Blue scene, red right half, and an opaque green one-pixel HUD.
            if i == 2 {
                list.ClearRenderTargetView(rtv, &[0.01; 4], None);
            } else {
                list.ClearRenderTargetView(rtv, &[0.0, 0.0, 1.0, 1.0], None);
                list.ClearRenderTargetView(
                    rtv,
                    &[1.0, 0.0, 0.0, 1.0],
                    Some(&[RECT {
                        left: 32,
                        top: 0,
                        right: 65,
                        bottom: 37,
                    }]),
                );
                if i == 1 {
                    list.ClearRenderTargetView(
                        rtv,
                        &[0.0, 1.0, 0.0, 1.0],
                        Some(&[RECT {
                            left: 30,
                            top: 18,
                            right: 31,
                            bottom: 19,
                        }]),
                    );
                }
            }
            list.ResourceBarrier(&[transition(
                tex,
                rt,
                if i == 0 { COPY_SOURCE } else { READ },
            )]);
        }
        let mut inputs = WarpFrameInputs {
            depth,
            depth_size: size,
            depth_inverted: true,
            reset: false,
            view: test_view([0.0; 3], 0.0, 0.0),
            consumed: ConsumedInput::default(),
        };
        let mut state = None;
        let mut holds = Vec::new();
        let mut copies = Vec::new();
        for (i, parallax) in [false, true, true, false].into_iter().enumerate() {
            let mut target = test_view([0.0; 3], 0.1, 0.0);
            if parallax {
                pose::translate(&mut target, [0.05, 0.0, 0.0]);
            }
            inputs.consumed.frame_ns = i as u64 + 1;
            let full = (i != 3).then_some(&shown);
            holds.push(
                record(
                    &mut state, &device, &list, &scene, full, &output, &inputs, &target,
                    i as u64, parallax,
                )
                .unwrap(),
            );
            list.ResourceBarrier(&[transition(&output, UAV, COPY_SOURCE)]);
            copies.push(crate::capture::read_back(&device, &list, &output).unwrap());
            list.ResourceBarrier(&[transition(&output, COPY_SOURCE, UAV)]);
        }
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        queue.Signal(&fence, 1)?;
        fence.SetEventOnCompletion(1, Default::default())?;
        assert_eq!(fence.GetCompletedValue(), 1);
        for (i, (buffer, footprint)) in copies.iter().enumerate() {
            let mut data = std::ptr::null_mut();
            buffer.Map(0, None, Some(&mut data))?;
            let pixel = |x: usize, y: usize| {
                let offset = y * footprint.Footprint.RowPitch as usize + x * 4;
                data.cast::<u8>().add(offset).cast::<[u8; 4]>().read()
            };
            let red = [255, 0, 0, 255];
            assert_eq!(pixel(30, 17), red, "scene did not move on pass {i}");
            assert_eq!(
                pixel(30, 18),
                if i == 3 { red } else { [0, 255, 0, 255] },
                "HUD on pass {i}"
            );
            assert_eq!(pixel(27, 18), [0, 0, 255, 255], "HUD ghost on pass {i}");
            buffer.Unmap(0, Some(&D3D12_RANGE::default()));
        }
    }
    Ok(())
}

#[test]
fn d3d12_splat_preserves_rounded_sky_depth_and_subpixel_motion() {
    use windows::core::Interface;

    let shader = format!(
        r#"{HLSL}
RWByteAddressBuffer Results : register(u0, space1);
[numthreads(1, 1, 1)]
void TestSplat() {{
    uint offset = (Flags & INVERTED) != 0 ? 16 : 0;
    Results.Store4(offset, uint4(SplatKey(-1e-6), SplatKey(0), SplatKey(1.000001),
        uint(SubpixelSplat(float2(0.49, 0))) + 2 * uint(SubpixelSplat(float2(0.5, 0)))));
}}
"#
    );
    let code = crate::host::compile(&shader, s!("TestSplat"), s!("cs_5_1")).unwrap();
    let _turn = crate::testwarp::turn();
    // SAFETY: a private D3D12 device and queue with a bounded fence wait before readback.
    unsafe {
        let device = test_device();
        let mut uav = crate::host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0);
        uav.Anonymous.Descriptor.RegisterSpace = 1;
        let parameters = [crate::host::root_param_constants(1, 8), uav];
        let desc = D3D12_ROOT_SIGNATURE_DESC {
            NumParameters: parameters.len() as u32,
            pParameters: parameters.as_ptr(),
            ..Default::default()
        };
        let mut blob = None;
        D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &mut blob, None)
            .unwrap();
        let blob = blob.unwrap();
        let bytes = std::slice::from_raw_parts(
            blob.GetBufferPointer().cast::<u8>(),
            blob.GetBufferSize(),
        );
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
        let pipeline: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })
            .unwrap();
        let buffer = |heap, flags, state| {
            let heap = D3D12_HEAP_PROPERTIES {
                Type: heap,
                ..Default::default()
            };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 32,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut out,
                )
                .unwrap();
            out.unwrap()
        };
        let gpu = buffer(
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            UAV,
        );
        let cpu = buffer(
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_FLAG_NONE,
            COPY_DEST,
        );
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .unwrap();
        let allocator: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, &pipeline)
            .unwrap();
        list.SetComputeRootSignature(&root);
        list.SetComputeRootUnorderedAccessView(1, gpu.GetGPUVirtualAddress());
        for flags in [0, INVERTED] {
            let constants = [0, 0, 0, 0, flags, 0, 0, 0];
            list.SetComputeRoot32BitConstants(0, 8, constants.as_ptr().cast(), 0);
            list.Dispatch(1, 1, 1);
        }
        list.ResourceBarrier(&[transition(&gpu, UAV, COPY_SOURCE)]);
        list.CopyBufferRegion(&cpu, 0, &gpu, 0, 32);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        let start = std::time::Instant::now();
        while fence.GetCompletedValue() < 1 {
            assert!(
                start.elapsed() < std::time::Duration::from_secs(5),
                "splat shader did not finish"
            );
            std::thread::yield_now();
        }
        let mut mapped = std::ptr::null_mut();
        cpu.Map(
            0,
            Some(&D3D12_RANGE { Begin: 0, End: 32 }),
            Some(&mut mapped),
        )
        .unwrap();
        let result = mapped.cast::<[u32; 8]>().read();
        cpu.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
        let near = 1.0_f32.to_bits() + 1;
        assert_eq!(result, [near, near, 1, 1, 1, 1, near, 1]);
    }
}

#[test]
fn d3dcompile_accepts_every_frame_warp_entry_point() {
    for entry in PASSES {
        assert!(
            crate::host::compile(HLSL, entry, s!("cs_5_1")).is_ok(),
            "{entry:?}"
        );
    }
}
