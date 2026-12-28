use super::*;

#[test]
fn linear_layout_only_expands_matching_padded_rows_without_overflow() {
    assert_eq!(linear_layout_pitches(3456, 536, 3584, 536), Some((3584, 1_921_024)));
    assert_eq!(linear_layout_pitches(3840, 536, 3840, 536), None);
    assert_eq!(linear_layout_pitches(3840, 536, 3584, 536), None);
    assert_eq!(linear_layout_pitches(3456, 536, 3584, 134), None);
    assert_eq!(linear_layout_pitches(3456, 0, 3584, 0), None);
    assert_eq!(linear_layout_pitches(1, 2, 1 << 31, 2), None);
    assert_eq!(linear_layout_pitches(1, 1, u32::MAX, 1), Some((u32::MAX, u32::MAX)));
    assert_eq!(item_pitch_and_rows(0), None);
    assert_eq!(item_pitch_and_rows(usize::MAX), None);
}

#[test]
#[ignore = "requires a hardware D3D12 adapter with enhanced barriers"]
fn mixed_copyback_on_graphics_and_compute() {
    use crate::{barriers, copyback, hostmem::Pool, regions, shadow, wcheap};
    use windows::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
    use windows::core::Interface;

    let host = crate::host::host().unwrap();
    let mut guest = vec![0u8; 65536];
    let start = guest.as_mut_ptr() as usize;
    regions::reserved(start, guest.len(), 0x2000, 0x183, 0x22004, false);
    wcheap::creating(0x80, 0x10, true, false);
    shadow::register(1, start as u64, guest.len() as u64);
    wcheap::create_ended(true);
    let shadow = shadow::find(start as u64, guest.len() as u64).unwrap();
    assert!(shadow.readback().is_some());
    for compute in [false, true] {
        let byte = if compute { 0x92 } else { 0x37 };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 256, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            Format: DXGI_FORMAT_R8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut texture = None;
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let (upload, data) = host.upload_buffer(Pool::Upload, 256).unwrap();
        // SAFETY: single 256-byte row and a live mapped upload of that size.
        unsafe {
            host.device.CreateCommittedResource(
                &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture,
            ).unwrap();
            host.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&raw mut footprint), None, None, None);
            data.write_bytes(byte, 256);
            upload.Unmap(0, None);
        }
        let source = Arc::new(HostTexture::own(texture.unwrap(), D3D12_RESOURCE_STATE_COPY_DEST.0 as u32));
        source.stated(barriers::WHOLE, barriers::LAYOUT_COPY_DEST);
        // Two owed destinations, one source transition and two dense
        // buffer ranges with a gap that must not land in guest memory.
        let targets = [(); 2].map(|_| {
            let block = Block::make(256).unwrap();
            let k = Arc::new(Kept {
                case: Case::ReadMap, buffer: block.buffer, data: block.data, size: block.size,
                footprint,
                #[cfg(feature = "diagnostics")]
                in_air: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                ran_sent: AtomicU64::new(0),
                #[cfg(feature = "diagnostics")]
                checked: AtomicU64::new(0),
            });
            let mut all = kept_mut();
            all.by_resource.insert(k.data, k.clone());
            all.first.push((k.clone(), source.clone()));
            k
        });
        let list = host.new_list_for(compute).unwrap();
        // SAFETY: both destinations and the shared upload remain live through the fence.
        unsafe {
            let dst = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&source.texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let src = D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&upload),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
            };
            list.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
            // Give the gap a nonzero value on the GPU so an accidental
            // landing of the padded staging span is observable.
            list.list.CopyBufferRegion(&shadow.buffer, 0, &upload, 0, 72);
        }
        shadow.gpu_writes(&list, start as u64, 4);
        shadow.gpu_writes(&list, (start + 8) as u64, 64);
        barriers::wait(&list, barriers::Wait::CopyAfter);
        list.close();
        let number = 1 + u64::from(compute);
        let mut tail = None;
        let mut moved = Vec::new();
        barriers::copyback_scope(compute, || {
            copyback::behind(host, &[&list], number, &mut moved, &mut tail, None);
        });
        assert_eq!(moved, [Arc::as_ptr(&source) as usize]);
        let mut commands = vec![Some(list.list.cast().unwrap())];
        tail.unwrap().close(number, &mut commands);
        // SAFETY: closed lists of the same type, owned until the fence completes.
        unsafe {
            let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: list.list.GetType(), ..Default::default()
            }).unwrap();
            let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            queue.ExecuteCommandLists(&commands);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            let result = WaitForSingleObject(event, 10_000);
            CloseHandle(event).unwrap();
            assert_eq!(result, WAIT_OBJECT_0);
            assert_eq!(fence.GetCompletedValue(), 1);
            host.device.GetDeviceRemovedReason().unwrap();
        }
        list.land_readbacks_for_test();
        assert_eq!(&guest[..4], &[byte; 4]);
        assert_eq!(&guest[4..8], &[0; 4]);
        assert_eq!(&guest[8..72], &[byte; 64]);
        assert_eq!(guest[72], 0);
        for k in targets {
            // SAFETY: committed readback mapping still owned by k, GPU fence completed.
            assert_eq!(unsafe { std::slice::from_raw_parts(k.data as *const u8, 256) }, &[byte; 256]);
            #[cfg(feature = "diagnostics")]
            assert!(k.in_air.lock().unwrap().is_empty());
            forget(k.data);
        }
    }
    wcheap::released(start, 2);
}

/// The water's targets of a frame, straight and by way of the card's
/// memory (`copyback::staged`): the same bytes arrive. Prints how long
/// either holds the host queue, with nothing else on the card; it is at
/// full speed once the straight way takes what the bus needs for 3 MB.
#[test]
#[ignore = "run alone with LARP_COPYBACK_STAGED=1 on a hardware D3D12 adapter"]
fn copies_by_way_of_the_cards_memory_bring_the_same_bytes() {
    use crate::{copyback::staged, host::transition, hostmem::Pool};
    use windows::Win32::Graphics::Dxgi::Common::*;
    use windows::core::Interface;

    const ROUNDS: usize = 200;
    let host = crate::host::host().unwrap();
    staged::prewarm();
    let map = (DXGI_FORMAT_R32_FLOAT, 256, 256);
    let small = (DXGI_FORMAT_R32G32_FLOAT, 64, 64);
    let wide = (DXGI_FORMAT_R8_UINT, 4096, 64);
    let targets = [
        map, map, map, map, (DXGI_FORMAT_R32G32_FLOAT, 256, 256), (DXGI_FORMAT_R8_UINT, 2048, 128),
        (DXGI_FORMAT_R16G16_UINT, 128, 128), wide, small, wide, small, (DXGI_FORMAT_R16_UINT, 4096, 64), small,
    ];
    let filled = host.new_list().unwrap();
    // Per target its readback buffer, its texture, filled, and its
    // bytes, with the buffer they go up from.
    let (work, bytes): (Vec<_>, Vec<_>) = targets
        .into_iter()
        .enumerate()
        .map(|(n, (format, width, height))| {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: width, Height: height, DepthOrArraySize: 1, MipLevels: 1,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
                ..Default::default()
            };
            let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut texture, mut size) = (None, 0u64);
            // SAFETY: plain creation and a query; the bytes written and
            // copied are the footprint's of a mapped buffer of its size.
            unsafe {
                host.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&raw mut footprint), None, None, Some(&mut size));
                host.device.CreateCommittedResource(
                    &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut texture,
                ).unwrap();
                let texture: ID3D12Resource = texture.unwrap();
                let bytes: Vec<u8> = (0..size as usize).map(|i| 0x40 | ((i * 7 + i / 256 + n) & 0x1f) as u8).collect();
                let (upload, data) = host.upload_buffer(Pool::Upload, size).unwrap();
                data.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
                let dst = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let src = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&upload),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                filled.list.CopyTextureRegion(&dst, 0, 0, 0, &src, None);
                filled.list.ResourceBarrier(&[transition(
                    &texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON,
                )]);
                let block = Block::make(size).unwrap();
                let k = Arc::new(Kept {
                    case: Case::ReadMap, buffer: block.buffer, data: block.data, size: block.size,
                    footprint,
                    #[cfg(feature = "diagnostics")]
                    in_air: Mutex::default(),
                    #[cfg(feature = "diagnostics")]
                    ran_sent: AtomicU64::new(0),
                    #[cfg(feature = "diagnostics")]
                    checked: AtomicU64::new(0),
                });
                let source = Arc::new(HostTexture::own(texture, D3D12_RESOURCE_STATE_COMMON.0 as u32));
                ((k, source), (bytes, upload))
            }
        })
        .unzip();
    // SAFETY: plain creation on the live device.
    let (queue, fence, stamps) = unsafe {
        let queue: ID3D12CommandQueue = host.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
        let fence: ID3D12Fence = host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let mut stamps: Option<ID3D12QueryHeap> = None;
        let desc = D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 };
        host.device.CreateQueryHeap(&desc, &mut stamps).unwrap();
        (queue, fence, stamps.unwrap())
    };
    let mut sent = 0;
    let mut run = |list: &crate::host::HostList, batch: Option<staged::Batch>| {
        list.close();
        sent += 1;
        // SAFETY: a closed list of the queue's type; it, the copy
        // queue's and all they name are held until both have run.
        unsafe {
            queue.ExecuteCommandLists(&[Some(list.list.cast().unwrap())]);
            queue.Signal(&fence, sent).unwrap();
            let on = batch.map(|batch| batch.send(&fence, sent).unwrap());
            let (fence, value) = on.as_ref().map_or((&fence, sent), |(value, _)| (staged::fence(), *value));
            while fence.GetCompletedValue() < value {
                std::thread::yield_now();
            }
            host.device.GetDeviceRemovedReason().unwrap();
        }
    };
    run(&filled, None);
    let moved = |from, to| work.iter().map(|(_, source)| transition(&source.texture, from, to)).collect::<Vec<_>>();
    let [common, source] = [D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE];
    let ticks = Block::make(16).unwrap();
    // SAFETY: a plain query.
    let hz = unsafe { queue.GetTimestampFrequency() }.unwrap() as f64;
    for pass in 0..10 {
        for by_way in [false, true] {
            let batch = by_way.then(|| {
                staged::plan(host, crate::queues::GRAPHICS, destinations(&work)).expect("LARP_COPYBACK_STAGED=1 and a place")
            });
            let list = host.new_list().unwrap();
            // SAFETY: an open list, live buffers and textures; nothing
            // runs, so the readback buffers are the CPU's.
            unsafe {
                for (k, _) in &work {
                    (k.data as *mut u8).write_bytes(0, k.size as usize);
                }
                list.list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                for _ in 0..ROUNDS {
                    list.list.ResourceBarrier(&moved(common, source));
                    record(&list.list, &work, batch.as_ref());
                    list.list.ResourceBarrier(&moved(source, common));
                }
                list.list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                list.list.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &ticks.buffer, 0);
            }
            run(&list, batch);
            // SAFETY: mapped buffers of these sizes, and all copies have run.
            unsafe {
                let [from, to] = (ticks.data as *const [u64; 2]).read();
                let us = (to - from) as f64 * 1e6 / hz / ROUNDS as f64;
                eprintln!("pass {pass}: {us:.1} us {}", if by_way { "first into the card's memory" } else { "straight" });
                for (n, ((k, _), (want, _))) in work.iter().zip(&bytes).enumerate() {
                    let got = std::slice::from_raw_parts(k.data as *const u8, k.size as usize);
                    assert!(got == want, "pass {pass}, target {n}, by way of the card's memory: {by_way}");
                }
            }
        }
    }
}

#[test]
fn newest_writes_supersede_retries_without_losing_other_destinations() {
    let a = Arc::new(1);
    let b = Arc::new(2);
    let buffered = HashMap::from([(7, a.clone()), (8, b.clone())]);
    let newest = Arc::new(42);
    let writes = [(7, newest.clone()), (9, Arc::new(3)), (7, Arc::new(4)), (8, newest.clone())];
    let mut work = collect_writes(&buffered, writes.into_iter().chain(std::iter::from_fn(|| panic!("older list"))));
    assert_eq!(work.len(), 2);
    assert!(work.iter().all(|(_, src)| Arc::ptr_eq(src, &newest)));
    let reused = Arc::new(1);
    let owed = vec![(a, Arc::new(5)), (reused.clone(), Arc::new(6)), (b, Arc::new(7))];
    assert_eq!(merge_owed(&mut work, owed), 1);
    assert_eq!(work.len(), 3);
    assert!(Arc::ptr_eq(&work[2].0, &reused));
    assert_eq!(*work[2].1, 6);
}

#[test]
fn readback_includes_owed_copies_and_only_buffered_writes() {
    let buffered = HashMap::from([(7, ())]);
    // A first copy or a retry is due even with no writes in this call.
    assert!(copies_written(&[], &buffered, true));
    assert!(copies_written(&[2, 3], &buffered, true));
    assert!(copies_written(&[2, 7], &buffered, false));
    assert!(!copies_written(&[2, 3], &buffered, false));
    assert!(!copies_written(&[], &buffered, false));
    assert!(!copies_written(&[7], &HashMap::<usize, ()>::new(), false));
}
