use super::*;

#[test]
fn rrraw_resolve_output_accepts_uav_layouts_and_refuses_srv_layouts_and_counters() {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut fixture = energy::tests::Fixture::on_device(host.device.clone());
    let texture = fixture.texture([4, 4], DXGI_FORMAT_R32_UINT, 4, &[0; 64], energy::GUIDES_READ, true);
    let read_only = stable_texture([4, 4], DXGI_FORMAT_R32_UINT).unwrap();
    for (layout, opaque) in [
        (D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS, true),
        (D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS, true),
        (D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, false),
        (D3D12_BARRIER_LAYOUT_COMMON, false),
        (D3D12_BARRIER_LAYOUT_UNDEFINED, false),
    ] {
        let resolve = |_| Some(Bound {
            copy: Arc::new(HostTexture::new_for_test(texture.clone(), layout.0 as u32)),
            words: None, title: std::ptr::null(),
        });
        assert_eq!(output_view(&list, View::Unordered(1, 0, None), resolve, false).is_ok(), opaque);
        assert_eq!(output_view(&list, View::Unordered(1, 0, None), resolve, true).map(|(_, layout)| layout),
            if layout == D3D12_BARRIER_LAYOUT_UNDEFINED { Err("UAV layout is UNDEFINED") } else { Ok(layout.0 as u32) });
        assert_eq!(output_view(&list, View::Shader(1, None), resolve, true).err(), Some("descriptor is an SRV"));
        assert_eq!(output_view(&list, View::Unordered(1, 2, None), resolve, true).err(), Some("UAV has a counter"));
    }
    let forged = |_| Some(Bound {
        copy: Arc::new(HostTexture::new_for_test(read_only, crate::barriers::LAYOUT_COMMON)),
        words: None, title: std::ptr::null(),
    });
    assert_eq!(
        output_view(&list, View::Unordered(1, 0, None), forged, true).err(),
        Some("host texture lacks ALLOW_UNORDERED_ACCESS")
    );
    list.close();
}

#[test]
fn rrraw_layer_prefers_local_then_ordered_then_tracked_uav_layout() {
    use crate::barriers::{ACCESS_SHADER_RESOURCE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, around};
    let shader_resource = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut fixture = energy::tests::Fixture::on_device(host.device.clone());
    let texture = fixture.texture([4, 4], DXGI_FORMAT_R32_UINT, 4, &[0; 64], energy::GUIDES_READ, true);
    let copy = Arc::new(HostTexture::new_for_test(texture, shader_resource));
    let layout = || {
        output_view(&list, View::Unordered(1, 0, None), |_| Some(Bound {
            copy: copy.clone(), words: None, title: std::ptr::null(),
        }), true)
    };
    assert_eq!(layout().unwrap().1, shader_resource);
    let prefix = Arc::new(vec![(copy.clone(), Some(LAYOUT_UNORDERED_ACCESS))]);
    let key = surfaces::FrameKey::Legacy(1);
    surfaces::submitted(key, prefix.clone(), || {
        let packed = layout().unwrap();
        assert_eq!(packed.1, LAYOUT_UNORDERED_ACCESS);
        let [a, b] = layer_outputs([Err("descriptor is an SRV"), Ok(packed)]).unwrap();
        assert!(Arc::ptr_eq(&a.0.copy, &b.0.copy), "write only the packed UAV");
    });

    let [mut barrier, _] = around(&copy.texture, [0; 6], shader_resource, ACCESS_SHADER_RESOURCE);
    barrier.layout = [LAYOUT_UNORDERED_ACCESS, shader_resource];
    list.stated_all(std::slice::from_ref(&copy), &[barrier], &[(0, false)], false);
    assert_eq!(layout().unwrap().1, shader_resource);
    surfaces::submitted(key, prefix.clone(), || assert_eq!(layout().unwrap().1, shader_resource));

    barrier.layout = [shader_resource, LAYOUT_UNDEFINED];
    list.stated_all(std::slice::from_ref(&copy), &[barrier], &[(0, false)], false);
    surfaces::submitted(key, prefix, || assert_eq!(layout().err(), Some("UAV layout is UNDEFINED")));
    list.close();
}

#[test]
fn a_pooled_layer_output_refuses_even_with_one_usable_output() {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut fixture = energy::tests::Fixture::on_device(host.device.clone());
    let resource = fixture.texture([4, 4], DXGI_FORMAT_R32_UINT, 4, &[0; 64], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);
    let target = |pooled| Bound {
        copy: Arc::new(if pooled {
            HostTexture::new_pooled_for_test(resource.clone(), crate::barriers::LAYOUT_UNORDERED_ACCESS)
        } else {
            HostTexture::new_for_test(resource.clone(), crate::barriers::LAYOUT_UNORDERED_ACCESS)
        }),
        words: None, title: std::ptr::null(),
    };
    for pooled_slot in LAYER_OUTPUTS {
        let outputs = LAYER_OUTPUTS.map(|slot| {
            output_view(&list, View::Unordered(1, 0, None), |_| Some(target(slot == pooled_slot)), true)
        });
        assert_eq!(layer_outputs(outputs).err(), Some(SHARED_BINDING));
    }
    assert!(list.untouched());
    list.close();
}

#[test]
fn rrraw_resolves_placed_input_to_live_producer_and_refuses_shared_backing() {
    use crate::resource::{Memory, placed_view_for_test, release_paging_test_texture, texture_at_address_for_test};

    let extent = [64, 48];
    let memory = Memory::zeroed(1 << 16, 1 << 16).expect("title memory");
    let format = DXGI_FORMAT_R32_UINT.0 as u32;
    let producer = texture_at_address_for_test(memory.address(), format, 4, extent);
    let alias = placed_view_for_test(memory.address(), format, extent);
    assert_eq!(crate::resource::alias_of(alias), Some(producer));

    let producer_copy = crate::resource::host_copy(producer).unwrap();
    let input = texture(View::Shader(alias as usize, None)).unwrap();
    assert!(!Arc::ptr_eq(&input.copy, &producer_copy));
    let resolved = input.clone().into_input(crate::resource::host_copy).unwrap();
    assert!(Arc::ptr_eq(&resolved.copy, &producer_copy));
    assert_eq!(resolved.title, producer);

    let pooled = Arc::new(HostTexture::new_pooled_for_test(
        producer_copy.texture.clone(), crate::barriers::LAYOUT_UNORDERED_ACCESS,
    ));
    assert_eq!(input.into_input(|title| {
        assert_eq!(title, producer);
        Some(pooled)
    }).err(), Some(SHARED_BINDING));
    release_paging_test_texture(producer);
    // The title's placed view is retained in its address cache.
    std::mem::forget(memory);
}

#[test]
fn rrraw_refuses_an_alias_view_the_typed_producer_cannot_cast() {
    use crate::resource::{Memory, placed_view_for_test, release_paging_test_texture, texture_at_address_for_test};
    let extent = [64, 48];
    let memory = Memory::zeroed(1 << 16, 1 << 16).unwrap();
    let producer = texture_at_address_for_test(memory.address(), DXGI_FORMAT_R32_UINT.0 as u32, 4, extent);
    for format in [DXGI_FORMAT_R32_FLOAT, DXGI_FORMAT_R16G16_FLOAT] {
        let alias = placed_view_for_test(memory.address(), format.0 as u32, extent);
        assert_eq!(crate::resource::alias_of(alias), Some(producer));
        let mut words = [0; 10];
        words[0] = format.0 as u32;
        assert_eq!(
            input(&|_, _| Some(View::Shader(alias as usize, Some(words))), SAMPLES, "missing").err(),
            Some("raw reflection alias view format is incompatible with its producer")
        );
    }
    release_paging_test_texture(producer);
    // The placed views remain in the address cache.
    std::mem::forget(memory);
}

#[test]
fn rrraw_boot_copies_once_after_cull_and_resolve_uses_live_rays_if_cull_is_skipped() {
    const CASE: &str = "LARP_TEST_RR_RAW_BOOT_RAYS";
    if std::env::var_os(CASE).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CASE, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed;"),
            "{stdout}{}", String::from_utf8_lossy(&output.stderr));
        return;
    }

    use crate::resource::{Memory, release_paging_test_texture, texture_at_address_for_test};
    let render = [128, 96];
    let grid = trace_grid(render);
    let memory = Memory::zeroed(1 << 16, 1 << 16).unwrap();
    let producer = texture_at_address_for_test(memory.address(), DXGI_FORMAT_R32_UINT.0 as u32, 4, grid);
    let source = crate::resource::host_copy(producer).unwrap();
    let lookup = |table, word| ((table, word) == RAYS).then_some(View::Unordered(producer as usize, 0, None));
    let frame = BootFrame { generation: state::boot_generation(), sequence: 1, id: 1, token: Token::STOCK };
    let next = BootFrame { sequence: 2, id: 2, ..frame };
    let later = BootFrame { sequence: 3, id: 3, ..frame };
    let host = crate::host::host().unwrap();

    remember_boot_prepass(frame, render, &lookup).unwrap();
    assert!(seen().boot_rays.is_none(), "Prepass keeps only the pending title source");
    let other = host.new_list().unwrap();
    assert!(!boot_dispatched(&other, later, Role::Cull, &forbidden));
    assert!(other.untouched(), "Cull on another frame leaves the pending source alone");
    let stale = BootFrame { generation: frame.generation + 1, ..next };
    assert!(seen().take_boot_prepass_rays(stale).is_none(), "another generation leaves it alone too");

    let cull = host.new_list().unwrap();
    assert!(!boot_dispatched(&cull, frame, Role::Cull, &forbidden));
    assert!(!cull.untouched(), "the matching Cull records the copy");
    assert!(seen().boot_prepass_rays.is_none());
    let (snapshot, title) = boot_opaque_rays(&cull, frame, render).unwrap();
    assert_ne!(snapshot, source.texture);
    assert!(title.is_none());
    assert!(!boot_dispatched(&other, frame, Role::Cull, &forbidden));
    assert!(other.untouched(), "the second Cull records no work");

    remember_boot_prepass(next, render, &lookup).unwrap();
    let (live, title) = boot_opaque_rays(&other, next, render).unwrap();
    assert_eq!(live, source.texture);
    assert!(Arc::ptr_eq(&title.unwrap(), &source));
    assert!(seen().boot_prepass_rays.is_none(), "Resolve consumes the pending source");
    assert!(!boot_dispatched(&other, next, Role::Cull, &forbidden));
    assert!(other.untouched(), "Resolve avoids a snapshot when Cull was skipped");

    remember_boot_prepass(frame, render, &lookup).unwrap();
    let presented = host.new_list().unwrap();
    assert!(!boot_dispatched(&presented, next, Role::Cull, &forbidden));
    assert!(!presented.untouched(), "a present between Prepass and Cull does not lose the copy");
    assert!(seen().boot_prepass_rays.is_none());
    presented.close();
    cull.close();
    other.close();
    release_paging_test_texture(producer);
}

#[test]
#[ignore = "requires an isolated D3D12 device"]
fn rrraw_gpu_water_bias_uses_a_dedicated_snapshot() {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let size = surfaces::BIAS_BYTES as u64;
    let source = hit::make_buffer(
        &host.device, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        D3D12_RESOURCE_STATE_COMMON,
    ).unwrap();
    let (upload, mapped) = host.upload_buffer(crate::hostmem::Pool::Bind, size).unwrap();
    let bias_at = size - 4;
    unsafe {
        mapped.add(bias_at as usize).cast::<u32>().write_unaligned(0.375f32.to_bits());
        list.list.CopyBufferRegion(&source, 0, &upload, 0, size);
    }
    let snapshot = snapshot_water_bias(&list, energy::BufferSlice {
        resource: &source, offset: 0, size: size as u32,
    }).unwrap();
    assert_ne!(snapshot, source);
    let readback = hit::make_buffer(
        &host.device, 4, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    ).unwrap();
    let barrier = crate::barriers::Buffer::whole(
        [crate::barriers::SYNC_ALL, crate::barriers::SYNC_COPY],
        [crate::barriers::ACCESS_SHADER_RESOURCE, crate::barriers::ACCESS_COPY_SOURCE],
        &snapshot,
    );
    crate::barriers::record_buffers(&list, &[barrier]);
    unsafe { list.list.CopyBufferRegion(&readback, 0, &snapshot, bias_at, 4) };
    list.close();
    host.wait_for_t4_test(&[&list]);
    let mut mapped = std::ptr::null_mut();
    unsafe {
        readback.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 4 }), Some(&mut mapped)).unwrap();
        assert_eq!(mapped.cast::<u32>().read_unaligned(), 0.375f32.to_bits());
        readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
    }
}

fn forbidden(_: usize, _: u64) -> Option<View> {
    panic!("an unarmed boot looked a binding up");
}

#[test]
fn rr_raw_unset_flag_makes_every_wired_entry_a_false_branch() {
    assert!(!armed());
    assert_eq!(state::role_of(state::RESOLVE), None);
    present_with(armed(), || panic!("an unarmed boot ran the present work"));
    clear();
    assert_eq!(PREPARED.load(Relaxed), false);
    assert_eq!(BLOCKS.load(Relaxed), 0);
    assert_eq!(state::evaluating(), Token::STOCK);
    let looked = std::panic::catch_unwind(|| frame_value(&forbidden));
    assert!(looked.is_err(), "the control: the lookup an armed entry makes does panic here");

    let mut ran = false;
    present_with(true, || ran = true);
    assert!(ran, "the control: the same call runs the present work when armed");
}

#[test]
fn rr_raw_drawn_trace_is_recognized_by_its_vertex_and_either_pixel_program() {
    for pixel in TRACE_PIXEL {
        assert!(trace_stages([TRACE_VERTEX, pixel].into_iter()));
        assert!(trace_stages([pixel, TRACE_VERTEX].into_iter()));
        assert!(!trace_stages([pixel].into_iter()), "the control: the pixel program alone is another draw");
    }
    assert!(!trace_stages([TRACE_VERTEX, state::RESOLVE].into_iter()));
    assert!(!trace_stages([TRACE_VERTEX].into_iter()));
}

#[test]
fn rr_raw_fence_delayed_stamp_reports_the_original_serial() {
    use hit::Stamp::{Matched, Mismatched};
    let mut reports = [
        Ok(Some((65_539, Mismatched))), Ok(Some((65_540, Matched))),
        Err((65_541, "lost")), Ok(None), Ok(Some((65_542, Mismatched))),
    ].into_iter();
    let mut verdicts = Vec::new();
    drain_stamps(|| reports.next().unwrap(), |serial, matched, lost| verdicts.push((serial, matched, lost)));
    assert_eq!(verdicts, [(65_539, false, None), (65_540, true, None), (65_541, false, Some("lost"))]);
    let mut count = 0;
    drain_stamps(|| Err((1, "lost")), |_, _, _| count += 1);
    assert_eq!(count, STAMP_POLLS);
}

#[test]
fn rr_raw_taken_constant_range_uses_live_gpu_backing_at_the_bound_offset() {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let title = Box::new([0u32; 512]);
    let address = title.as_ptr() as usize;
    let len = size_of_val(&*title);
    assert!(crate::regions::take(address, len));
    crate::shadow::register(address, address as u64, len as u64);
    struct Registered(usize);
    impl Drop for Registered {
        fn drop(&mut self) {
            crate::regions::untake(self.0);
            crate::shadow::unregister(self.0, self.0 as u64);
        }
    }
    let _registration = Registered(address);
    let view = || Some(View::Constant(address as u64 + 12, 0x340));
    assert!(constants::<FRAME_BYTES>(view()).is_none());
    let frame = resolve_gpu_constant_slice::<FRAME_BYTES>(&list, view()).unwrap();
    assert!(matches!(frame.energy([0x190, 0x90, 0x74]), energy::Constants::Gpu(_)));
    let slice = frame.gpu().unwrap();
    let backing = crate::shadow::find_ahead(address as u64 + 12, FRAME_BYTES as u64).unwrap();
    assert_eq!(slice.resource, &backing.buffer);
    assert_eq!(slice.offset, backing.offset_in(address as u64 + 12).unwrap());
    assert_eq!(slice.size, FRAME_BYTES as u32);
    assert!(resolve_gpu_constant_slice::<FRAME_BYTES>(&list, Some(View::Constant(address as u64 + 1, 0x340))).is_none());
    assert!(resolve_gpu_constant_slice::<FRAME_BYTES>(&list, Some(View::Constant(address as u64, 8))).is_none());
    list.close();
    list.release();
}

#[test]
fn rr_raw_secondary_no_record_does_not_read_descriptors_or_revoke_primary() {
    let render = [2560, 1440];
    let primary = [0.0, 0.0, 2560.0, 1440.0];
    assert!(matches_viewport(render, primary));
    let mut active = Some("primary");
    for viewport in [[0.0, 0.0, 1280.0, 720.0], [0.0, 4.0, 2560.0, 1440.0], [0.0, 0.0, f32::NAN, 1440.0]] {
        if matches_viewport(render, viewport) {
            active = None;
        }
    }
    assert_eq!(active, Some("primary"));
}

#[test]
fn rr_raw_fault_magnitudes_are_the_exact_off_values_without_a_fault() {
    assert_eq!((unit_factor(None).to_bits(), tint(None).to_bits()), (0.0f32.to_bits(), 1.0f32.to_bits()));
    assert_eq!((unit_factor(Some(Fault::Tint)), tint(Some(Fault::Energy))), (0.0, 1.0));
    assert_eq!((unit_factor(Some(Fault::Energy)), tint(Some(Fault::Tint))), (1.0, 1.3), "the control: each fault moves its own value");
}

#[test]
fn rr_raw_constants_are_read_as_words_and_floats_at_their_offsets() {
    let mut bytes = [0u8; FRAME_BYTES];
    bytes[FRAME_VALUE..FRAME_VALUE + 4].copy_from_slice(&0xdead_beefu32.to_le_bytes());
    bytes[0x190..0x194].copy_from_slice(&1.5f32.to_le_bytes());
    bytes[0x90..0x94].copy_from_slice(&0.25f32.to_le_bytes());
    bytes[0x74..0x78].copy_from_slice(&9u32.to_le_bytes());
    assert_eq!(word(&bytes, FRAME_VALUE), 0xdead_beef);
    assert_eq!([float(&bytes, 0x190), float(&bytes, 0x90)], [1.5, 0.25]);
    assert_eq!(float(&bytes, 0x74).to_bits(), 9, "an integer word survives the float carrier bit for bit");
    assert_ne!(word(&bytes, FRAME_VALUE - 4), 0xdead_beef, "the control: the neighbouring word is not the frame value");
}
