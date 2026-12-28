use super::*;
use crate::rrraw::energy::tests::Fixture;

pub(in crate::raytracing::rrraw) fn camera_fixture() -> [u8; 480] {
    let mut words = [0u32; 120];
    for offset in [0, 16, 32] {
        for i in 0..4 {
            words[offset + i * 5] = 1.0f32.to_bits();
        }
    }
    words[24] = (-0.25f32 / 640.0).to_bits();
    words[25] = (-0.125f32 / 360.0).to_bits();
    words[26] = 0;
    words[27] = (-1.0f32).to_bits();
    words[30] = 1.0f32.to_bits();
    words[31] = 0;
    words
        .into_iter()
        .flat_map(u32::to_le_bytes)
        .collect::<Vec<_>>()
        .try_into()
        .unwrap()
}

pub(in crate::raytracing::rrraw) fn timeline_fixture(device: &ID3D12Device) -> Timeline {
    Timeline {
        clock: buffer(device).unwrap(),
        routes: Mutex::default(),
    }
}

#[test]
fn rrraw_finish_reports_serial_when_the_list_drops_after_signal_hooks() {
    let host = crate::host::host().unwrap();
    let ring = mismatch_ring().unwrap();
    let before = gpu_stamp_mismatches();
    let list = host.new_list().unwrap();
    list.after_signal(ring.acquire().unwrap().finish(&list.list, 167));
    assert_eq!(poll_stamp(), Ok(None));
    list.close();
    list.release();
    assert_eq!(poll_stamp(), Ok(Some((167, Stamp::Mismatched))));
    assert_eq!(gpu_stamp_mismatches(), before + 1);
    assert_eq!(poll_stamp(), Ok(None));
}

#[test]
fn rrraw_every_completed_readback_is_reported_once_with_its_serial_and_verdict() {
    let f = Fixture::new();
    let ring = MismatchRing::new(&f.device).unwrap();
    for (serial, value) in [(71, 7), (72, 7), (73, 8)] {
        ring.acquire()
            .unwrap()
            .submitted(serial, QueueFence { queue: 0, value });
    }
    let second_differs = |index: usize| Ok(index == 1);
    assert_eq!(
        ring.poll_with(|_| 6, second_differs),
        Ok(None),
        "the control: nothing is reported before its fence"
    );
    assert_eq!(
        ring.poll_with(|_| 7, second_differs),
        Ok(Some((71, Stamp::Matched)))
    );
    assert_eq!(
        ring.count.load(Ordering::Relaxed),
        0,
        "a match is not counted as a mismatch"
    );
    assert_eq!(
        ring.poll_with(|_| 7, second_differs),
        Ok(Some((72, Stamp::Mismatched)))
    );
    assert_eq!(ring.count.load(Ordering::Relaxed), 1);
    assert_eq!(
        ring.poll_with(|_| 7, second_differs),
        Ok(None),
        "the third waits for its own fence"
    );
    assert_eq!(
        ring.poll_with(|_| 8, second_differs),
        Ok(Some((73, Stamp::Matched)))
    );
    assert_eq!(ring.poll_with(|_| 8, second_differs), Ok(None));
}

#[test]
fn rrraw_readback_errors_keep_the_serial() {
    let f = Fixture::new();
    let ring = MismatchRing::new(&f.device).unwrap();
    for serial in [71, 72] {
        ring.acquire()
            .unwrap()
            .submitted(serial, QueueFence { queue: 0, value: 7 });
    }
    assert_eq!(
        ring.poll_with(|_| 7, |_| Err("fixture map failed")),
        Err((71, "fixture map failed"))
    );
    assert_eq!(
        ring.poll_with(|_| u64::MAX, |_| panic!("mapped a removed device")),
        Err((72, "raw reflection stamp readback device was removed"))
    );
    assert_eq!(ring.poll(|_| u64::MAX), Ok(None));
}

#[test]
fn rrraw_present_prunes_routes_past_eight_frames() {
    use crate::rrraw::energy::tests::{READ, bytes_u32};
    let host = crate::host::host().unwrap();
    let mut f = Fixture::on_device(host.device.clone());
    let list = host.new_list().unwrap();
    let render = [1, 1];
    let distance = f.texture(
        render,
        DXGI_FORMAT_R16G16_FLOAT,
        4,
        &bytes_u32([0]),
        READ,
        false,
    );
    let owners = f.texture(
        render,
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([0]),
        READ,
        false,
    );
    let view = View {
        frame: 51,
        depth_serial: 39,
        render,
    };
    note(
        &list,
        view,
        render,
        &distance,
        &owners,
        &camera_fixture(),
        false,
    )
    .unwrap();
    let count = || timeline().unwrap().routes.lock().unwrap().len();
    assert_eq!(count(), 1);
    present(&list, 59).unwrap();
    assert_eq!(count(), 1);
    present(&list, 60).unwrap();
    assert_eq!(count(), 0);
    list.close();
}

#[test]
fn rrraw_drawn_routes_use_viewport_and_choose_the_latest_compatible_note() {
    use crate::rrraw::energy::tests::{READ, bytes_u32};
    let mut f = Fixture::new();
    let view = View::from_drawn_viewport(71, 3, [1279.6, 720.0]).unwrap();
    assert_eq!(view.render, [1280, 720]);
    assert!(View::from_drawn_viewport(71, 3, [f32::INFINITY, 720.0]).is_err());
    let small = View::from_drawn_viewport(71, 3, [5.0, 3.0]).unwrap();
    let grid = [3, 2];
    let alloc = [8, 4];
    let distance = f.texture(
        alloc,
        DXGI_FORMAT_R16G16_FLOAT,
        4,
        &bytes_u32([0; 32]),
        READ,
        false,
    );
    let other_distance = f.texture(
        alloc,
        DXGI_FORMAT_R16G16_FLOAT,
        4,
        &bytes_u32([0; 32]),
        READ,
        false,
    );
    let owners = f.texture(
        alloc,
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([0; 32]),
        READ,
        false,
    );
    let other_owners = f.texture(
        alloc,
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([0; 32]),
        READ,
        false,
    );
    let bytes = camera_fixture();
    let camera = Camera::of_bytes(&bytes).unwrap();
    assert_eq!(camera.view_to_world[0], [1.0, 0.0, 0.0, 0.0]);
    assert_eq!(camera.projection[3][2], 1.0);
    assert_eq!(camera.jitter_pixels(view.render), [0.25, -0.125]);
    let timeline = Timeline {
        clock: buffer(&f.device).unwrap(),
        routes: Mutex::new(VecDeque::new()),
    };
    let list = list2(&f.list).unwrap();
    let mismatches = AtomicU64::new(0);
    let jitter = camera.jitter_pixels(small.render);
    let a = note_on(
        &list, &timeline, small, grid, &distance, &owners, &bytes, false,
    )
    .unwrap();
    let b = note_on(
        &list, &timeline, small, grid, &distance, &owners, &bytes, false,
    )
    .unwrap();
    assert!(a == b);
    assert_eq!(timeline.routes.lock().unwrap().len(), 1);
    let first = take_from(&timeline, small, jitter, &mismatches).unwrap();
    assert!(first.distance == distance && first.owners == owners);
    assert_eq!(first.view.render, [5, 3]);
    assert_eq!(first.grid, grid);
    let c = note_on(
        &list,
        &timeline,
        small,
        grid,
        &other_distance,
        &other_owners,
        &bytes,
        false,
    )
    .unwrap();
    assert!(a != c);
    let second = take_from(&timeline, small, jitter, &mismatches).unwrap();
    assert!(second.distance == other_distance && second.owners == other_owners);
    let future = View { frame: 72, ..small };
    let future_stamp = note_on(
        &list,
        &timeline,
        future,
        grid,
        &other_distance,
        &other_owners,
        &bytes,
        false,
    )
    .unwrap();
    assert!(future_stamp == c);
    assert!(take_from(&timeline, small, jitter, &mismatches).is_ok());
    assert!(
        take_from(&timeline, small, jitter, &mismatches)
            .unwrap()
            .stamp
            == future_stamp
    );
    assert_eq!(mismatches.load(Ordering::Relaxed), 0);
    prune(&mut timeline.routes.lock().unwrap(), 80);
    assert_eq!(timeline.routes.lock().unwrap().len(), 1);
    prune(&mut timeline.routes.lock().unwrap(), 81);
    assert!(timeline.routes.lock().unwrap().is_empty());
}

#[test]
fn rrraw_hit_route_matches_depth_size_frame_and_jitter_and_counts_stale_stamp() {
    let f = Fixture::new();
    let clock = buffer(&f.device).unwrap();
    let view = View {
        frame: u64::from(u32::MAX) + 2,
        depth_serial: 32,
        render: [1280, 720],
    };
    let jitter = [0.25, -0.125];
    let bytes = camera_fixture();
    let camera = Camera::of_bytes(&bytes).unwrap();
    assert_eq!(camera.jitter_pixels(view.render), jitter);
    let timeline = Timeline {
        clock,
        routes: Mutex::new(VecDeque::from([Route {
            view,
            grid: view.render,
            distance: buffer(&f.device).unwrap(),
            owners: buffer(&f.device).unwrap(),
            camera,
            stamp: buffer(&f.device).unwrap(),
            stale: false,
        }])),
    };
    let mismatches = AtomicU64::new(0);
    assert!(take_from(&timeline, view, jitter, &mismatches).is_ok());
    assert!(take_from(&timeline, view, [jitter[0] + 0.014, jitter[1]], &mismatches).is_ok());
    assert_eq!(mismatches.load(Ordering::Relaxed), 0);
    let old_epoch = View { frame: 1, ..view };
    let other_depth = View {
        depth_serial: 33,
        ..view
    };
    let other_size = View {
        render: [1281, 720],
        ..view
    };
    for wrong in [old_epoch, other_depth, other_size] {
        assert!(take_from(&timeline, wrong, jitter, &mismatches).is_err());
    }
    assert!(take_from(&timeline, view, [jitter[0] + 0.016, jitter[1]], &mismatches).is_err());
    timeline.routes.lock().unwrap()[0].stale = true;
    assert_eq!(
        take_from(&timeline, view, jitter, &mismatches).err(),
        Some("raw reflection trace stamp is stale")
    );
    assert_eq!(mismatches.load(Ordering::Relaxed), 5);
}
