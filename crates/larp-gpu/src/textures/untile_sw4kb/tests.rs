use super::*;
use larp_formats::texture::Desc;
use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

const FORMATS: &[(DXGI_FORMAT, u32, u32)] = &[
    (DXGI_FORMAT_R8_UNORM, 1, 1),
    (DXGI_FORMAT_R16_UNORM, 2, 1),
    (DXGI_FORMAT_R8G8B8A8_UNORM, 4, 1),
    (DXGI_FORMAT_R16G16B16A16_FLOAT, 8, 1),
    (DXGI_FORMAT_R32G32B32A32_FLOAT, 16, 1),
    (DXGI_FORMAT_BC1_UNORM, 8, 4),
    (DXGI_FORMAT_BC2_UNORM, 16, 4),
    (DXGI_FORMAT_BC3_UNORM, 16, 4),
    (DXGI_FORMAT_BC4_UNORM, 8, 4),
    (DXGI_FORMAT_BC5_UNORM, 16, 4),
    (DXGI_FORMAT_BC6H_UF16, 16, 4),
    (DXGI_FORMAT_BC7_UNORM, 16, 4),
];

fn next(seed: &mut u32) -> u32 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 17;
    *seed ^= *seed << 5;
    *seed
}

#[test]
#[ignore = "requires a native NVIDIA D3D12 adapter"]
fn sw4kb_bit_exact() {
    compare_with_cpu(false);
}

#[test]
#[ignore = "requires LARP_CVV=1 and an NVIDIA adapter supporting CreateHeap2"]
fn nvapi_create_heap2_sw4kb_bit_exact() {
    assert!(crate::nvapi::cvv_asked());
    compare_with_cpu(true);
}

fn compare_with_cpu(cvv: bool) {
    let device = crate::host::test_device().expect("a D3D12 NVIDIA adapter");
    if cvv {
        // On native GPU_UPLOAD drivers the CVV query can be unsupported.
        // Exercise CreateHeap2 and the mapping directly in that case.
        println!(
            "NVAPI reported CVV bytes: {:?}",
            crate::nvapi::cpu_visible_vidmem(&device)
        );
    }
    let pipeline = Arc::new(Pipeline::new(&device).expect("cs_5_1 pipeline"));
    // SAFETY: the device is live and the handles and resources are retained
    // through each fence. The CPU only reads mapped output after completion.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let allocator: ID3D12CommandAllocator =
            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
            .unwrap();
        list.Close().unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        let mut seed = 0x94c4_af43;
        let (mut surfaces, mut subresources, mut tails, mut compared) = (0u64, 0u64, 0u64, 0u64);
        for &(format, element_bytes, block) in FORMATS {
            // Tiny, odd, rectangular, and larger arrays. BC mip 0 is
            // block-aligned, while later mips reach partial blocks.
            for (width, height, depth) in [(1, 1, 1), (23, 67, 2), (271, 131, 3), (641, 259, 1)] {
                let width = (width + next(&mut seed) % 5).next_multiple_of(block);
                let height = (height + next(&mut seed) % 5).next_multiple_of(block);
                let levels = width.max(height).ilog2() + 1;
                let layout = Layout::new(&Desc {
                    dimension: Dimension::Tex2d,
                    width,
                    height,
                    depth,
                    mips: levels,
                    element_bytes,
                    block,
                    samples: 1,
                    swizzle: Swizzle::SW_4KB_S,
                })
                .unwrap();
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                    Width: u64::from(width),
                    Height: height,
                    DepthOrArraySize: depth as u16,
                    MipLevels: levels as u16,
                    Format: format,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    ..Default::default()
                };
                let mut bytes = vec![0; layout.size as usize];
                for byte in &mut bytes {
                    *byte = next(&mut seed) as u8;
                }
                let mut mips = Vec::new();
                for slice in 0..depth {
                    for level in 0..levels {
                        let subresource = slice * levels + level;
                        let (mut footprint, mut rows, mut row_bytes, mut total) = Default::default();
                        device.GetCopyableFootprints(
                            &desc,
                            subresource,
                            1,
                            0,
                            Some(&mut footprint),
                            Some(&mut rows),
                            Some(&mut row_bytes),
                            Some(&mut total),
                        );
                        assert_ne!(total, u64::MAX);
                        let mip = Mip::plan(
                            &layout,
                            level,
                            slice,
                            0,
                            bytes.len(),
                            subresource,
                            footprint,
                            rows,
                            row_bytes,
                        )
                        .expect("supported test subresource");
                        tails += u64::from(layout.mips[level as usize].tail.is_some());
                        mips.push(mip);
                    }
                }
                let packed = PackedMips::new(mips).unwrap();
                // Match a release upload arena with earlier allocations before
                // this batch. A zero-offset copy would read the wrong bytes.
                const UPLOAD_OFFSET: u64 = 4096;
                let buffer =
                    |size, heap, state, flags| committed_buffer(&device, size, heap, state, flags).unwrap().1;
                let (staged, upload) = if cvv {
                    let (staged, at) = crate::nvapi::mapped_buffer(
                        &device,
                        &buffer_desc(packed.upload_len, D3D12_RESOURCE_FLAG_NONE),
                    )
                    .expect("NVAPI CVV mapped buffer");
                    packed.fill_upload(at, &bytes);
                    (staged, None)
                } else {
                    let upload = buffer(
                        UPLOAD_OFFSET + packed.upload_len,
                        D3D12_HEAP_TYPE_UPLOAD,
                        D3D12_RESOURCE_STATE_GENERIC_READ,
                        D3D12_RESOURCE_FLAG_NONE,
                    );
                    let mut mapped = std::ptr::null_mut();
                    upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut mapped)).unwrap();
                    packed.fill_upload(mapped.cast::<u8>().add(UPLOAD_OFFSET as usize), &bytes);
                    upload.Unmap(0, None);
                    let staged = buffer(
                        packed.upload_len,
                        D3D12_HEAP_TYPE_DEFAULT,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_FLAG_NONE,
                    );
                    (staged, Some(upload))
                };
                let output = buffer(
                    packed.output_len,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                );
                let texture_offset = packed.output_len.next_multiple_of(512);
                let readback_len = texture_offset + packed.output_len;
                let readback = buffer(
                    readback_len,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_FLAG_NONE,
                );
                let mut mapped = std::ptr::null_mut();
                allocator.Reset().unwrap();
                list.Reset(&allocator, None).unwrap();
                let mut texture: Option<ID3D12Resource> = None;
                device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &desc,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut texture,
                    )
                    .unwrap();
                let texture = texture.unwrap();
                let batch = Batch {
                    pipeline: pipeline.clone(),
                    upload: upload.map(|buffer| (buffer, UPLOAD_OFFSET)),
                    staged,
                    output,
                    packed,
                };
                batch.record_into(&list, &texture);
                list.ResourceBarrier(&[transition(
                    &texture,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
                let packed = &batch.packed;
                // Check both the entire padded output and the real texture copy.
                list.CopyBufferRegion(&readback, 0, &batch.output, 0, packed.output_len);
                for (subresource, mut footprint) in batch.copies() {
                    footprint.Offset += texture_offset;
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            SubresourceIndex: subresource,
                        },
                    };
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&readback),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: footprint,
                        },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
                list.Close().unwrap();
                queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                surfaces += 1;
                queue.Signal(&fence, surfaces).unwrap();
                fence.SetEventOnCompletion(surfaces, event).unwrap();
                assert_eq!(WaitForSingleObject(event, 30_000), WAIT_OBJECT_0);
                device.GetDeviceRemovedReason().unwrap();

                readback.Map(0, None, Some(&mut mapped)).unwrap();
                let actual = std::slice::from_raw_parts(mapped.cast::<u8>(), readback_len as usize);
                for mip in &packed.mips {
                    let (level, slice) = (mip.subresource % levels, mip.subresource / levels);
                    let start = mip.footprint.Offset as usize;
                    let len = mip.output_len() as usize;
                    let mut expected = vec![0; len];
                    layout
                        .detile(
                            &bytes,
                            level,
                            slice,
                            &mut expected,
                            mip.constants.row_pitch as usize,
                            len,
                        )
                        .unwrap();
                    if let Some(first) = actual[start..start + len]
                        .iter()
                        .zip(&expected)
                        .position(|(a, b)| a != b)
                    {
                        panic!(
                            "{format:?} {width}x{height} slice {slice} mip {level} offset {first:#x}: GPU {:02x}, CPU {:02x}",
                            actual[start + first],
                            expected[first],
                        );
                    }
                    let pitch = mip.constants.row_pitch as usize;
                    let active = (mip.constants.width * mip.constants.element_bytes) as usize;
                    let base = texture_offset as usize + start;
                    for row in (0..len).step_by(pitch) {
                        assert_eq!(
                            &actual[base + row..base + row + active],
                            &expected[row..row + active],
                            "texture copy {format:?} mip {level} slice {slice} row {}",
                            row / pitch,
                        );
                    }
                    compared += len as u64;
                    subresources += 1;
                }
                readback.Unmap(0, Some(&D3D12_RANGE::default()));
            }
        }
        CloseHandle(event).unwrap();
        assert!(tails > 0 && compared > 0);
        println!(
            "SW_4KB_S 100.0% equal: {} formats, {surfaces} surfaces, {subresources} subresources, {tails} mip tails, {compared} bytes",
            FORMATS.len()
        );
    }
}

#[test]
fn partial_streamed_mip_requires_a_whole_tile_range_and_meets_threshold() {
    let layout = Layout::new(&Desc {
        dimension: Dimension::Tex2d,
        width: 512,
        height: 512,
        depth: 2,
        mips: 3,
        element_bytes: 4,
        block: 1,
        samples: 1,
        swizzle: Swizzle::SW_4KB_S,
    })
    .unwrap();
    let plan = |level: u32, extra: u64, short: usize| {
        let mip = layout.mips[level as usize];
        let (offset, size, ..) = address(&layout, level, 1).unwrap();
        let row_bytes = mip.width * layout.desc.element_bytes;
        let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                Width: mip.width,
                Height: mip.height,
                Depth: 1,
                RowPitch: row_bytes.next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT),
                Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            },
            ..Default::default()
        };
        assert!(offset > 0);
        Mip::new(
            &layout,
            level,
            1,
            offset + extra,
            size as usize - short,
            level + 3,
            footprint,
            mip.height,
            u64::from(row_bytes),
        )
    };
    let at_threshold = plan(1, 0, 0).expect("256 KiB fits");
    assert_eq!(at_threshold.source, 0..MIN_BYTES as usize);
    assert!(plan(1, 0, 1).is_none(), "one source byte missing");
    assert!(plan(1, 1, 0).is_none(), "the read starts after the first tile");
    assert!(plan(2, 0, 0).is_none(), "64 KiB stays on the CPU");
}
