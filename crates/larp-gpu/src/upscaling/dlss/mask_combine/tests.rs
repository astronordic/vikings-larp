use super::*;

#[test]
fn mask_combiner_shader_compiles_and_maps_formats() {
    if let Err(e) = crate::host::compile(&source(), s!("larp_dlss_mask_combine"), s!("cs_5_1")) {
        panic!("mask combiner compile failed: {e}");
    }
    assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R8_UNORM), Some((DXGI_FORMAT_R8_UNORM, false)));
    assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R8_TYPELESS), Some((DXGI_FORMAT_R8_UNORM, false)));
    assert_eq!(srv_format_and_alpha(DXGI_FORMAT_R16_FLOAT), Some((DXGI_FORMAT_R16_FLOAT, false)));
    assert_eq!(
        srv_format_and_alpha(DXGI_FORMAT_R8G8B8A8_TYPELESS),
        Some((DXGI_FORMAT_R8G8B8A8_UNORM, true))
    );
    assert_eq!(srv_format_and_alpha(DXGI_FORMAT_UNKNOWN), None);
}

#[test]
fn mask_combiner_writes_a_binary_mask_from_one_or_both_inputs_on_d3d12() {
    let device = crate::host::test_device().unwrap();
    let pass = make_for_device(&device).expect("mask combiner PSO");

    unsafe {
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let alloc: ID3D12CommandAllocator = device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .unwrap();
        let heaps: [ID3D12DescriptorHeap; 3] = std::array::from_fn(|_| {
            device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: VIEWS,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap()
        });

        let make_tex = |fmt: DXGI_FORMAT, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let mut tex: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                        Width: 4,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: fmt,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut tex,
                )
                .unwrap();
            tex.unwrap()
        };
        let reactive = make_tex(DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        let transparency = make_tex(DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_STATE_COPY_DEST);
        let outs: [ID3D12Resource; 3] = std::array::from_fn(|_| make_mask_texture(&device, [4, 1], false).unwrap());

        let make_buf = |heap_type: D3D12_HEAP_TYPE, size: u64, state: D3D12_RESOURCE_STATES| -> ID3D12Resource {
            let mut buf: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: heap_type, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: size,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        Format: DXGI_FORMAT_UNKNOWN,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut buf,
                )
                .unwrap();
            buf.unwrap()
        };
        let upload = make_buf(D3D12_HEAP_TYPE_UPLOAD, 1024, D3D12_RESOURCE_STATE_GENERIC_READ);
        let readback = make_buf(D3D12_HEAP_TYPE_READBACK, 2048, D3D12_RESOURCE_STATE_COPY_DEST);

        let mut ptr = std::ptr::null_mut();
        upload.Map(0, None, Some(&mut ptr)).unwrap();
        let slice = std::slice::from_raw_parts_mut(ptr.cast::<u8>(), 1024);
        slice.fill(0);
        slice[0..4].copy_from_slice(&[127, 200, 50, 128]);
        slice[512..528].copy_from_slice(&[
            100, 0, 0, 0,
            80, 0, 0, 40,
            10, 0, 0, 180,
            0, 0, 0, 0,
        ]);
        upload.Unmap(0, None);

        let copy_row = |dst: &ID3D12Resource, fmt: DXGI_FORMAT, offset: u64| {
            let dst_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(dst),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src_loc = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: offset,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: fmt,
                            Width: 4,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            list.CopyTextureRegion(&dst_loc, 0, 0, 0, &src_loc, None);
        };
        copy_row(&reactive, DXGI_FORMAT_R8_UNORM, 0);
        copy_row(&transparency, DXGI_FORMAT_R8G8B8A8_UNORM, 512);
        list.ResourceBarrier(&[
            crate::host::transition(&reactive, D3D12_RESOURCE_STATE_COPY_DEST, REST),
            crate::host::transition(&transparency, D3D12_RESOURCE_STATE_COPY_DEST, REST),
        ]);

        let inputs = [
            (Some(&reactive), Some(&transparency)),
            (Some(&reactive), None),
            (None, Some(&transparency)),
        ];
        for (((r, t), heap), out_tex) in inputs.into_iter().zip(&heaps).zip(&outs) {
            assert!(dispatch_into(&device, &list, &pass, heap, r, t, out_tex, [4, 1]));
        }
        assert!(!dispatch_into(&device, &list, &pass, &heaps[0], None, None, &outs[0], [4, 1]));

        for (row, out_tex) in outs.iter().enumerate() {
            list.ResourceBarrier(&[crate::host::transition(out_tex, REST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            let rb_dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&readback),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: row as u64 * 512,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: DXGI_FORMAT_R8_UNORM,
                            Width: 4,
                            Height: 1,
                            Depth: 1,
                            RowPitch: 256,
                        },
                    },
                },
            };
            let rb_src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(out_tex),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            list.CopyTextureRegion(&rb_dst, 0, 0, 0, &rb_src, None);
        }
        list.Close().unwrap();

        let cmd: ID3D12CommandList = list.cast().unwrap();
        queue.ExecuteCommandLists(&[Some(cmd)]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        while fence.GetCompletedValue() < 1 {
            std::thread::yield_now();
        }

        let mut out_ptr = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut out_ptr)).unwrap();
        let got = std::slice::from_raw_parts(out_ptr.cast::<u8>(), 2048);
        assert_eq!(&got[0..4], &[0, 255, 255, 255], "max(reactive, transparency r/a) thresholded at 0.5");
        assert_eq!(&got[512..516], &[0, 255, 0, 255], "reactive alone is thresholded too");
        assert_eq!(&got[1024..1028], &[0, 0, 255, 0], "transparency alone keeps its alpha and is thresholded");
        readback.Unmap(0, None);
    }
}
