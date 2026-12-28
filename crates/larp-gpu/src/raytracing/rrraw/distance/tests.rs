use super::*;
use crate::rrraw::energy::{
    GUIDES_READ,
    tests::{Fixture, READ, bytes_u16, bytes_u32},
};
use crate::rrraw::hit::{
    Camera, MismatchRing, MismatchSlot, View, buffer, list2, mark_on, note_on, present_on,
    take_from,
    tests::{camera_fixture, timeline_fixture},
};
use std::sync::atomic::{AtomicU64, Ordering};

#[test]
fn rrraw_distance_fill_rejects_bad_normals_and_maps_sky() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, "", SOURCE);
    let no_normal_gate = SOURCE.replace("dot(n, sm_n[at.y * 12u + at.x]) > 0.95", "true");
    assert_ne!(no_normal_gate, SOURCE);
    let control = f.pass(ROOT, "", &no_normal_gate);
    let render = [7, 1];
    let fixture = DistanceFixture::new(
        &mut f,
        render,
        render,
        &[0, 0x4000, 0, 0x4a00, 0, 0xbc00, 0],
        &[
            u32::MAX,
            0x80000000,
            0xa0000000,
            0x80000000,
            u32::MAX,
            0x80000000,
            0x80000000,
        ],
        &[
            [0; 4],
            [0x3c00, 0, 0, 0],
            [0, 0, 0x3c00, 0],
            [0, 0, 0x3c00, 0],
            [0, 0, 0x3c00, 0],
            [0, 0, 0x3c00, 0],
            [0, 0, 0x3c00, 0],
        ],
    );
    fixture.mark(&f, None);
    fixture.dispatch(&mut f, &pass, [0.0; 2]);
    let got = f.read(&fixture.output, 2, GUIDES_READ);
    fixture.dispatch(&mut f, &control, [0.0; 2]);
    let falsified = f.read(&fixture.output, 2, GUIDES_READ);
    f.run();
    assert_eq!(
        got.u16_words(),
        [0x7bff, 0x4000, 0x4a00, 0x4a00, 0, 0x7bff, 0x7bff]
    );
    assert_eq!(falsified.u16_words()[2], 0x4000);
}

#[test]
fn rrraw_distance_gpu_stamp_rejects_stale_frame_and_wrong_jitter() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, "", SOURCE);
    let drop_sky_source = SOURCE.replace(
        "unwritten_normal(dot(normal, normal)) ? 65504.0 : 0.0",
        "0.0",
    );
    assert_ne!(drop_sky_source, SOURCE);
    let drop_sky = f.pass(ROOT, "", &drop_sky_source);
    let render = [3, 1];
    let fixture = DistanceFixture::new(
        &mut f,
        render,
        [2, 1],
        &[0x4000, 0x4a00],
        &[0x80000000, 0x80000000],
        &[[0, 0, 0x3c00, 0], [0, 0, 0x3c00, 0], [0; 4]],
    );
    fixture.mark(&f, None);
    fixture.dispatch(&mut f, &pass, [0.014, 0.0]);
    let hit = f.read(&fixture.output, 2, GUIDES_READ);
    fixture.dispatch(&mut f, &pass, [0.015, 0.0]);
    let wrong_jitter = f.read(&fixture.output, 2, GUIDES_READ);
    fixture.mark(&f, Some(fixture.trace.view.frame.wrapping_sub(1) as u32));
    fixture.dispatch(&mut f, &pass, [0.0; 2]);
    let stale = f.read(&fixture.output, 2, GUIDES_READ);
    fixture.dispatch(&mut f, &drop_sky, [0.0; 2]);
    let control = f.read(&fixture.output, 2, GUIDES_READ);
    f.run();
    assert_eq!(hit.u16_words(), [0x4000, 0x4000, 0x7bff]);
    assert_eq!(wrong_jitter.u16_words(), [0, 0, 0x7bff]);
    assert_eq!(stale.u16_words(), [0, 0, 0x7bff]);
    assert_eq!(control.u16_words(), [0; 3]);
}

#[test]
fn rrraw_distance_future_draw_cannot_impersonate_the_current_clock() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, "", SOURCE);
    let omit_producer_check = SOURCE.replace(" && tile_stamp.Load(16) == frame", "");
    assert_ne!(omit_producer_check, SOURCE);
    let control = f.pass(ROOT, "", &omit_producer_check);
    let render = [1, 1];
    let fixture = DistanceFixture::new(
        &mut f,
        render,
        render,
        &[0x4000],
        &[0x80000000],
        &[[0, 0, 0x3c00, 0]],
    );
    let list = list2(&f.list).unwrap();
    let frame = fixture.trace.view.frame;
    present_on(&list, &fixture.trace.clock, frame);
    mark_on(
        &list,
        &fixture.trace.stamp,
        &fixture.trace.clock,
        [0.0; 2],
        frame + 1,
        None,
    );
    fixture.dispatch(&mut f, &pass, [0.0; 2]);
    let got = f.read(&fixture.output, 2, GUIDES_READ);
    fixture.dispatch(&mut f, &control, [0.0; 2]);
    let wrong_pair = f.read(&fixture.output, 2, GUIDES_READ);
    f.run();
    assert_eq!(got.u16_words(), [0]);
    assert_eq!(wrong_pair.u16_words(), [0x4000]);
}

#[test]
fn rrraw_distance_can_record_before_the_boot_producer() {
    use crate::rrraw::hit::{Stamp, boot_stamp, mark_boot_on};
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, "", SOURCE);
    let mut fixture = DistanceFixture::new(
        &mut f, [1, 1], [1, 1], &[0x4000], &[0x80000000], &[[0, 0, 0x3c00, 0]],
    );
    fixture.trace.stamp = boot_stamp(&f.device).unwrap();
    let producer_view = View { frame: fixture.trace.view.frame + 1, ..fixture.trace.view };
    let camera = fixture.trace.camera;
    // The evaluate uses the producer projection even if its own frame estimate
    // and projection were obtained before the preceding present.
    fixture.trace.camera.projection[3][2] = f32::NAN;
    let alloc: ID3D12CommandAllocator = unsafe {
        f.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap()
    };
    let mut producer: ID3D12GraphicsCommandList = unsafe {
        f.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None).unwrap()
    };
    std::mem::swap(&mut f.list, &mut producer);
    let slot = fixture.feedback.acquire().unwrap();
    fixture.dispatch_with_slot(&mut f, &pass, [0.0; 2], &slot);
    slot.finish(&f.list, 65_541)(crate::host::QueueFence { queue: 0, value: 7 });
    let result = f.read(&fixture.output, 2, GUIDES_READ);
    assert_eq!(fixture.feedback.poll(|_| 6), Ok(None));

    let producer_native = list2(&producer).unwrap();
    present_on(&producer_native, &fixture.trace.clock, producer_view.frame);
    mark_boot_on(&producer_native, &fixture.trace.stamp, &fixture.trace.clock, camera, producer_view, false);
    f.run_lists(&[&producer, &f.list]);
    assert_eq!(fixture.feedback.poll(|_| 7), Ok(Some((65_541, Stamp::Matched))));
    assert_eq!(result.u16_words(), [0x4000]);
}

#[test]
fn rrraw_distance_accepts_interleaved_notes_for_both_consuming_frames() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, "", SOURCE);
    let render = [1, 1];
    let mut fixture = DistanceFixture::new(
        &mut f,
        render,
        render,
        &[0x4000],
        &[0x80000000],
        &[[0, 0, 0x3c00, 0]],
    );
    let timeline = timeline_fixture(&f.device);
    let alloc: ID3D12CommandAllocator = unsafe {
        f.device
            .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
            .unwrap()
    };
    let mut next_list: ID3D12GraphicsCommandList = unsafe {
        f.device
            .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
            .unwrap()
    };
    let first = fixture.trace.view;
    let second = View {
        frame: first.frame + 1,
        ..first
    };
    let constants = camera_fixture();
    let note = |list, view| {
        note_on(
            &list2(list).unwrap(),
            &timeline,
            view,
            render,
            &fixture.trace.distance,
            &fixture.trace.owners,
            &constants,
            false,
        )
        .unwrap()
    };
    present_on(&list2(&f.list).unwrap(), &timeline.clock, first.frame);
    let first_stamp = note(&f.list, first);
    let next_stamp = note(&next_list, second);
    assert!(first_stamp == next_stamp);

    let cpu_mismatches = AtomicU64::new(0);
    let mut hits = Vec::new();
    for (view, serial) in [(first, 19), (second, 20)] {
        if view == second {
            std::mem::swap(&mut f.list, &mut next_list);
        }
        let jitter = fixture.trace.camera.jitter_pixels(render);
        fixture.trace = take_from(&timeline, view, jitter, &cpu_mismatches).unwrap();
        let slot = fixture.feedback.acquire().unwrap();
        fixture.dispatch_with_slot(&mut f, &pass, jitter, &slot);
        slot.finish(&f.list, serial)(crate::host::QueueFence {
            queue: 0,
            value: serial.into(),
        });
        hits.push(f.read(&fixture.output, 2, GUIDES_READ));
        if view == first {
            present_on(&list2(&f.list).unwrap(), &timeline.clock, second.frame);
        }
    }
    f.run_lists(&[&next_list, &f.list]);
    assert_eq!(cpu_mismatches.load(Ordering::Relaxed), 0);
    use crate::rrraw::hit::Stamp;
    assert_eq!(
        fixture.feedback.poll(|_| 20),
        Ok(Some((19, Stamp::Matched)))
    );
    assert_eq!(
        fixture.feedback.poll(|_| 20),
        Ok(Some((20, Stamp::Matched)))
    );
    assert_eq!(fixture.feedback.poll(|_| 20), Ok(None));
    for hit in hits {
        assert_eq!(hit.u16_words(), [0x4000]);
    }
}

#[test]
fn rrraw_distance_gpu_readback_is_fenced_and_tags_the_token() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, "", SOURCE);
    let silent_source = SOURCE.replace(
        "stamp_mismatch[0] = 1u - valid_stamp",
        "stamp_mismatch[0] = 0u",
    );
    assert_ne!(silent_source, SOURCE);
    let silent = f.pass(ROOT, "", &silent_source);
    let render = [1, 1];
    let fixture = DistanceFixture::new(
        &mut f,
        render,
        render,
        &[0x4000],
        &[0x80000000],
        &[[0, 0, 0x3c00, 0]],
    );
    for (pass, serial, stale) in [
        (&pass, 19, None),
        (&pass, 30, Some(70)),
        (&silent, 44, Some(70)),
    ] {
        fixture.mark(&f, stale);
        let slot = fixture.feedback.acquire().unwrap();
        fixture.dispatch_with_slot(&mut f, pass, [0.0; 2], &slot);
        let submitted = slot.finish(&f.list, serial);
        submitted(crate::host::QueueFence {
            queue: 0,
            value: u64::from(serial),
        });
    }
    assert_eq!(fixture.feedback.poll(|_| 0).unwrap(), None);
    f.run();
    use crate::rrraw::hit::Stamp;
    assert_eq!(
        fixture.feedback.poll(|_| 19).unwrap(),
        Some((19, Stamp::Matched))
    );
    assert_eq!(fixture.feedback.poll(|_| 19).unwrap(), None);
    assert_eq!(
        fixture.feedback.poll(|_| 30).unwrap(),
        Some((30, Stamp::Mismatched))
    );
    assert_eq!(
        fixture.feedback.poll(|_| 44).unwrap(),
        Some((44, Stamp::Matched))
    );
    assert_eq!(fixture.feedback.poll(|_| 44).unwrap(), None);
}

struct DistanceFixture {
    trace: Matched,
    depth: ID3D12Resource,
    normals: ID3D12Resource,
    output: ID3D12Resource,
    feedback: MismatchRing,
}

impl DistanceFixture {
    fn new(
        f: &mut Fixture,
        render: [u32; 2],
        grid: [u32; 2],
        distances: &[u16],
        owners: &[u32],
        normals: &[[u16; 4]],
    ) -> Self {
        let pixels = (render[0] * render[1]) as usize;
        let distance = f.texture(
            grid,
            DXGI_FORMAT_R16G16_FLOAT,
            4,
            &bytes_u16(distances.iter().flat_map(|&d| [d, 0])),
            READ,
            false,
        );
        let owners = f.texture(
            grid,
            DXGI_FORMAT_R32_UINT,
            4,
            &bytes_u32(owners.iter().copied()),
            READ,
            false,
        );
        let depth = f.texture(
            render,
            DXGI_FORMAT_R32_FLOAT,
            4,
            &bytes_u32(std::iter::repeat_n(0.5f32.to_bits(), pixels)),
            READ,
            false,
        );
        let normals = f.texture(
            render,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            8,
            &bytes_u16(normals.iter().flatten().copied()),
            READ,
            false,
        );
        let output = f.texture(
            render,
            DXGI_FORMAT_R16_FLOAT,
            2,
            &bytes_u16(std::iter::repeat_n(0x1234, pixels)),
            GUIDES_READ,
            true,
        );
        let identity =
            std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
        let projection = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 0.0],
        ];
        let camera = Camera {
            world_to_view: identity,
            view_to_world: identity,
            position: [0.0; 3],
            jitter: [0.0; 2],
            projection,
        };
        let trace = Matched {
            distance,
            owners,
            grid,
            camera,
            view: View {
                frame: 71,
                depth_serial: 3,
                render,
            },
            clock: buffer(&f.device).unwrap(),
            stamp: buffer(&f.device).unwrap(),
        };
        Self {
            trace,
            depth,
            normals,
            output,
            feedback: MismatchRing::new(&f.device).unwrap(),
        }
    }

    fn mark(&self, f: &Fixture, stale: Option<u32>) {
        let list = list2(&f.list).unwrap();
        present_on(&list, &self.trace.clock, self.trace.view.frame);
        mark_on(
            &list,
            &self.trace.stamp,
            &self.trace.clock,
            [0.0; 2],
            self.trace.view.frame,
            stale,
        );
    }

    fn dispatch(&self, f: &mut Fixture, pass: &ComputePass, jitter: [f32; 2]) {
        let slot = self.feedback.acquire().unwrap();
        self.dispatch_with_slot(f, pass, jitter, &slot);
    }

    fn dispatch_with_slot(
        &self,
        f: &mut Fixture,
        pass: &ComputePass,
        jitter: [f32; 2],
        slot: &MismatchSlot<'_>,
    ) {
        let render = self.trace.view.render;
        let (reads, [output], words) = bindings(
            &self.trace,
            &self.depth,
            &self.normals,
            &self.output,
            render,
            jitter,
        )
        .unwrap();
        f.dispatch(
            pass,
            &reads,
            &[output, slot.view()],
            &words,
            groups(render, 8),
            OutputState::Read,
        );
    }
}
