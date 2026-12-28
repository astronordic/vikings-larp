use super::{plain_buffers, prepend_batch, split_sends, submission_marks};

#[test]
#[ignore = "requires an isolated D3D12 adapter"]
fn upload_barrier_and_readback_share_one_native_recording() {
    use super::*;
    use crate::queues::GRAPHICS;
    let device = host().expect("D3D12 host");
    let (src, input) = device.upload_buffer(Pool::Bind, 256).unwrap();
    let scratch = device.uav_buffer(Pool::Bind, 256).unwrap();
    let (dst, output) = device.shared_buffer(Pool::Bind, 256).unwrap();
    let mut submitted = device.submitted.lock().unwrap();
    let number = started() + 1;
    let mut batch = PreludeSends { number, ..Default::default() };
    // SAFETY: mapped test buffers and one private DIRECT recording.
    // All resources stay alive through the wait on the graphics signal.
    unsafe {
        input.cast::<u32>().write_volatile(0x1234_abcd);
        let mut identity = None;
        for step in 0..3 {
            let small = device.upload_list(Some(&mut batch)).unwrap();
            let list = &small.1;
            assert_eq!(*identity.get_or_insert(list.as_raw()), list.as_raw());
            match step {
                0 => list.CopyBufferRegion(&scratch, 0, &src, 0, 4),
                1 => list.ResourceBarrier(&[transition(
                    &scratch, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]),
                _ => list.CopyBufferRegion(&dst, 0, &scratch, 0, 4),
            }
            device.finish_upload(number, small, Some(&mut batch));
            assert!(batch.lists.is_empty());
        }
        batch.seal();
        assert_eq!(batch.lists.len(), 1);
        device.flush_prelude_sends(&mut submitted, &mut batch);
        assert!(batch.is_empty());
        let value = device.signal(&mut submitted, GRAPHICS).unwrap();
        if arm_if_pending(&device.fences[GRAPHICS], value, device.event).unwrap() {
            assert_eq!(WaitForSingleObject(device.event, 10_000), windows::Win32::Foundation::WAIT_OBJECT_0);
        }
        device.device.GetDeviceRemovedReason().unwrap();
        assert_eq!(output.cast::<u32>().read_volatile(), 0x1234_abcd);
    }
}

#[test]
fn mip_shows_skip_only_when_no_copy_or_transition_is_due() {
    use windows::Win32::Graphics::Direct3D12::*;
    use super::mip_needs_list;
    let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE;
    let copy = D3D12_RESOURCE_STATE_COPY_DEST;
    assert!(!mip_needs_list(0, std::iter::empty()));
    assert!(!mip_needs_list(0, [(read, read), (read, D3D12_RESOURCE_STATE_COPY_SOURCE)].into_iter()));
    assert!(mip_needs_list(0, [(read, read), (copy, read)].into_iter()));
    assert!(mip_needs_list(1, [(read, read)].into_iter()));
}

#[test]
fn combined_helpers_keep_empty_marks_and_title_writes_in_order() {
    use super::{GroupAction, plan_group_actions};
    let helpers = vec!["objects", "scatter", "readback", "mips", "textures"];
    for split in [false, true] {
        let mut prefix = vec![helpers.clone()];
        let mut lists = vec![vec!["sync", "fills", "barriers"], vec!["title"], vec!["compare"]];
        let mut ends = vec![0, 0, 2, 2];
        assert_eq!(prepend_batch(&mut prefix, &mut lists, &mut ends, split), split);
        let mut commands = Vec::new();
        let mut marks = Vec::new();
        let mut start = 0;
        for action in plan_group_actions(&ends) {
            match action {
                GroupAction::ExecuteAndSignal(a, b) => {
                    assert_eq!(start, a);
                    commands.extend(lists[a..b].iter().flatten().copied());
                    start = b;
                }
                GroupAction::ReusePreviousMark => {}
                GroupAction::SignalEmpty => panic!("the upload prefix precedes the first empty mark"),
            }
            marks.push(commands.len() as u64);
        }
        commands.extend(lists[start..].iter().flatten().copied());
        assert_eq!(commands, ["objects", "scatter", "readback", "mips", "textures",
            "sync", "fills", "barriers", "title", "compare"]);
        assert_eq!(submission_marks(&marks, commands.len() as u64, split), (5, &[5, 5, 9, 9][..]));
    }
}

#[test]
fn async_prelude_exposes_upload_mark_without_advancing_title_writes() {
    for active in [true, false] {
        let mut prefix = vec![0; 2];
        let mut target = vec![1; 8];
        let mut ends = vec![5];
        let split = prepend_batch(&mut prefix, &mut target, &mut ends, active);
        assert_eq!(split, active);
        if active {
            assert_eq!(ends, [2, 7]);
            assert_eq!(submission_marks(&[41, 42], 43, split), (41, &[42][..]));
            assert_eq!(submission_marks(&[41], 42, split), (41, &[][..]));
        } else {
            assert_eq!(ends, [7]);
            assert_eq!(submission_marks(&[42], 43, split), (42, &[42][..]));
            assert_eq!(submission_marks(&[], 42, split), (42, &[][..]));
        }
    }
    let mut ends = vec![0, 0];
    assert!(prepend_batch(&mut vec![1], &mut vec![2], &mut ends, true));
    assert_eq!(ends, [1, 1, 1]);
}

#[test]
fn swap_count_defaults_to_three_and_clamps_overrides() {
    for (raw, count) in [(None, 3), (Some("auto"), 3), (Some("-1"), 2), (Some(" 2 "), 2), (Some("5"), 4)] {
        assert_eq!(plain_buffers(raw), count);
    }
}

#[test]
fn early_signal_only_splits_uploads_before_a_nonempty_group() {
    assert!(split_sends(true, 1, 2, &[]));
    assert!(split_sends(true, 2, 3, &[1]));
    assert!(!split_sends(true, 1, 2, &[0]));
    assert!(!split_sends(true, 0, 2, &[]));
    assert!(!split_sends(false, 1, 2, &[]));
}

#[test]
fn loaded_mip_reads_preserve_shader_access_and_only_shared_changes_wait() {
    use windows::Win32::Graphics::Direct3D12::*;
    use super::{mip_transition_needed, mip_needs_wait};
    let read = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    let src = D3D12_RESOURCE_STATE_COPY_SOURCE;
    assert!(!mip_transition_needed(read | src, src));
    assert!(mip_transition_needed(read, src));
    assert!(mip_transition_needed(src, read | src));
    assert!(mip_transition_needed(read | src, D3D12_RESOURCE_STATE_COPY_DEST));
    assert!(!mip_needs_wait(false, true, true));
    // Texture flicker #5: an exposed texture's first upload waits for
    // async compute even when no texture enters the copy state.
    assert!(super::upload_conflicts(false, [false, true].into_iter()));
    assert!(super::upload_conflicts(true, std::iter::empty()));
    assert!(!super::upload_conflicts(false, [false, false].into_iter()));
    assert!(!mip_needs_wait(true, false, false));
    assert!(mip_needs_wait(true, false, true));
    assert!(mip_needs_wait(true, true, false));
}

#[test]
fn prepend_batch_preserves_order_and_shifts_group_ends() {
    let mut prefix = vec!["obj", "mip"];
    let mut target = vec!["title0", "title1", "title2", "copyback"];
    let mut ends = vec![2, 4];

    assert!(!prepend_batch(&mut prefix, &mut target, &mut ends, false));

    assert!(prefix.is_empty());
    assert_eq!(target, ["obj", "mip", "title0", "title1", "title2", "copyback"]);
    assert_eq!(ends, [4, 6]);
}

#[test]
fn prepend_batch_noop_when_prefix_empty() {
    let mut prefix: Vec<&str> = Vec::new();
    let mut target = vec!["title0", "title1"];
    let mut ends = vec![1];

    assert!(!prepend_batch(&mut prefix, &mut target, &mut ends, false));

    assert!(prefix.is_empty());
    assert_eq!(target, ["title0", "title1"]);
    assert_eq!(ends, [1]);
}

#[test]
fn prepend_batch_handles_empty_target_lists() {
    let mut prefix = vec!["obj"];
    let mut target: Vec<&str> = Vec::new();
    let mut ends: Vec<usize> = Vec::new();

    assert!(!prepend_batch(&mut prefix, &mut target, &mut ends, true));

    assert!(prefix.is_empty());
    assert_eq!(target, ["obj"]);
    assert!(ends.is_empty());
}
