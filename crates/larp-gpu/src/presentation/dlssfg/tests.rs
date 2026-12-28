use super::{Arc, AtomicBool, COPY_SLOTS, CopySlot, continuous_interval, copy_slot, dlss_status, recent_presents};

#[test]
fn viewport_pose_puts_the_eye_at_the_origin_and_forward_on_positive_z() {
    let (sin, cos) = 0.6f32.sin_cos();
    let camera = super::Camera {
        matrix: [[cos, sin, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [sin, -cos, 0.0, 0.0], [10.0, -20.0, 5.0, 1.0]],
        near: 0.1, far: 5000.0, fov_degrees: 50.0, aspect: 2.4,
    };
    let fov = 50f32.to_radians();
    let (rotation, position, scale) = super::pose_of(&camera, [5000.0, 0.1], fov).unwrap();
    let lh = crate::rrhit::GpuCamera::from_rh_pose(rotation, position, scale).unwrap().world_to_view_lh;
    let at = |p: [f32; 3]| -> [f32; 3] { std::array::from_fn(|j| (0..3).map(|i| p[i] * lh[i][j]).sum::<f32>() + lh[3][j]) };
    assert!(at(position).iter().all(|v| v.abs() < 1e-4));
    // One unit ahead is against the record's `back` row; one unit right is along its first.
    let ahead = at([10.0 - sin, -20.0 + cos, 5.0]);
    assert!(ahead[0].abs() < 1e-4 && ahead[1].abs() < 1e-4 && (ahead[2] - 1.0).abs() < 1e-4, "{ahead:?}");
    let right = at([10.0 + cos, -20.0 + sin, 5.0]);
    assert!((right[0] - 1.0).abs() < 1e-4 && right[2].abs() < 1e-4, "{right:?}");
    assert!((scale[1] / scale[0] - 2.4).abs() < 1e-4);
    assert!(super::pose_of(&camera, [5000.0, 0.1], fov * 1.1).is_none(), "another lens");
}

#[test]
fn stretched_teardown_retires_once_and_preserves_in_flight_references() {
    let in_flight = Arc::new(7);
    let mut cache = Some((in_flight.clone(), [3840, 2160], 28));
    let mut retired = Vec::new();
    super::retire_stretched(&mut cache, |picture| retired.push(picture));
    assert!(cache.is_none());
    super::retire_stretched(&mut cache, |_| panic!("retired twice"));
    assert_eq!(retired.len(), 1);
    assert!(Arc::ptr_eq(&retired[0], &in_flight));
    drop(retired);
    assert_eq!(Arc::strong_count(&in_flight), 1);
}

// Streamline may take what it is given out of its state of rest on a
// compute queue, which knows no pixel shader state.
#[test]
fn what_streamline_reads_rests_where_any_queue_takes_it() {
    use super::*;
    for rest in [INPUT_REST, HUDLESS_REST] {
        assert_ne!(rest.0 & D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0, 0);
        assert_eq!(rest.0 & D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0, 0);
    }
    // The present copies a warped picture out of it as it rests.
    assert_ne!(HUDLESS_REST.0 & D3D12_RESOURCE_STATE_COPY_SOURCE.0, 0);
}

#[test]
fn resize_requires_the_last_list_before_any_commit() {
    use super::{Finished, ResizeError, preflight, retire_completed};
    use std::time::{Instant, Duration};
    let now = Instant::now();
    for (sent, seen, error) in [
        (7, 6, ResizeError::TimedOut(6)),
        (7, u64::MAX, ResizeError::Removed),
        (0, u64::MAX, ResizeError::Removed),
    ] {
        let mut holds = vec![(7, Arc::new(7))];
        let weak = Arc::downgrade(&holds[0].1);
        let mut commit = |done: Finished| retire_completed(&mut holds, done);
        let first = preflight(sent, now, || now, || seen, |_| panic!()).map(&mut commit);
        assert_eq!(first, Err(error));
        assert!(weak.upgrade().is_some());
        preflight(sent, now, || now, || 7, |_| panic!()).map(commit).unwrap();
        assert!(weak.upgrade().is_none());
    }
    for sent in [0, 7] {
        assert_eq!(preflight(sent, now, || now, || sent, |_| panic!()), Ok(Finished(sent)));
    }
    let t = std::cell::Cell::new(now);
    let deadline = now + Duration::from_micros(250);
    let mut sleeps = Vec::new();
    let done = preflight(7, deadline, || t.get(),
        || if t.get() == deadline { 7 } else { 6 },
        |d| { sleeps.push(d.as_micros()); t.set(t.get() + d); });
    assert_eq!(sleeps, [200, 50]);
    assert_eq!(done, Ok(Finished(7)));
}

#[test]
fn stopped_lists_drain_once_before_nonblocking_pool_trim() {
    use super::{completion, next_signal, retire_completed, trim_copies, Relaxed};
    use std::sync::Mutex;
    let retry = AtomicBool::new(true);
    let pair = Arc::new(7);
    let pool = Mutex::new(vec![pair.clone()]);
    let mut retiring = vec![(7, pair.clone())];
    let weak = Arc::downgrade(&pair);
    for value in [6, 6, u64::MAX, 7, 7, 8] {
        if let Some(done) = completion(value) {
            retire_completed(&mut retiring, done);
            assert_eq!(done.0 >= 7, retiring.is_empty());
        } else {
            assert_eq!(retiring.len(), 1);
        }
        trim_copies(&pool, &retry, || true);
        assert!(retry.load(Relaxed));
    }
    drop(pair);
    let guard = pool.lock().unwrap();
    trim_copies(&pool, &retry, || panic!());
    assert!(retry.load(Relaxed));
    drop(guard);
    trim_copies(&pool, &retry, || false);
    assert!(weak.upgrade().is_some());
    trim_copies(&pool, &retry, || true);
    assert!(weak.upgrade().is_none());
    assert!(!retry.load(Relaxed));
    assert_eq!(next_signal(6), Some(7));
    assert_eq!(next_signal(u64::MAX - 1), None);
    assert_eq!(next_signal(u64::MAX), None);
}

#[test]
fn transitions_and_shared_only_capture_preserve_live_readers() {
    use super::keep_inputs;
    for requested in [0, 1] {
        assert!(keep_inputs(true, 0, true, requested));
        assert!(!keep_inputs(true, 0, false, requested));
        assert!(keep_inputs(false, 1, false, requested));
        assert_eq!(keep_inputs(false, 0, false, requested), requested > 0);
    }
}

#[test]
fn stale_success_or_miss_cannot_overwrite_a_new_pose() {
    use super::{AtomicU64, Publication, Release, current_inputs, publish_current};
    use std::sync::Mutex;
    let epoch = AtomicU64::new(7);
    let pending = Mutex::new((None, None));
    let pool = Mutex::new(Vec::<u8>::new());
    let publish = |captured, key, pose| publish_current(&pending, &epoch, captured, || true, |state| {
        if key != 0 { state.0 = pose; }
        state.1 = pose;
        pose.is_none()
    });
    assert_eq!(publish(7, 1, Some(1)), Publication::Accepted { cut: false });
    {
        let mut queue = pending.lock().unwrap();
        epoch.fetch_add(1, Release);
        *queue = (None, None);
    }
    assert_eq!(publish(8, 2, Some(2)), Publication::Accepted { cut: false });
    assert!(current_inputs(&pool, &epoch, 7).is_none());
    for (key, pose) in [(1, Some(1)), (1, None), (0, None)] {
        assert_eq!(publish(7, key, pose), Publication::Stale);
        assert_eq!(*pending.lock().unwrap(), (Some(2), Some(2)));
    }
    assert_eq!(publish(8, 0, None), Publication::Accepted { cut: true });
    assert_eq!(*pending.lock().unwrap(), (Some(2), None));
}

#[test]
fn guide_copy_brackets_queue_specific_srvs_on_the_recording_list() {
    use crate::barriers::{ACCESS_SHADER_RESOURCE, holds, resolve_subresource_layout};
    let shape = [2, 2, 2];
    let entries = [([1, 0, 0, 0, 0, 0], 21), ([7, 0, 0, 0, 0, 0], 27)];
    let mut changes = Vec::new();
    super::guide_transitions(
        shape,
        |i| resolve_subresource_layout(shape, if i < 4 { 19 } else { 25 }, entries, i),
        |sub, layout| changes.push((sub[0], layout)),
    ).unwrap();
    assert_eq!(changes, [(1, 21), (7, 27)]);
    assert!(changes.iter().all(|&(_, layout)| holds(layout, ACCESS_SHADER_RESOURCE)));
}

#[test]
fn frame_history_ignores_the_old_camera_on_reset_then_resumes_motion() {
    use super::View;
    let translation = |x| [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [x, 0.0, 0.0, 1.0]];
    let camera = |x: f64| View {
        to_world: translation(x),
        from_world: translation(-x),
        to_clip: translation(0.0),
        from_clip: translation(0.0),
        near: 0.1,
        far: 100.0,
        fov: 1.0,
        aspect: 1.0,
    };
    let mut constants = crate::streamline::Constants::default();
    let mut earlier = None;
    for (x, requested, expected_reset, motion) in [
        (2.0, false, true, 0.0),
        (5.0, false, false, 3.0),
        (90.0, true, true, 0.0),
        (91.0, false, false, 1.0),
    ] {
        let current = camera(x);
        assert_eq!(current.set_history(&mut constants, earlier.as_ref(), requested), expected_reset);
        assert_eq!(constants.reset, u8::from(expected_reset));
        assert_eq!(constants.clip_to_prev_clip, super::single(&translation(motion)));
        assert_eq!(constants.prev_clip_to_clip, super::single(&translation(-motion)));
        earlier = Some(current);
    }
}

#[test]
fn rotating_guide_pairs_reuse_metadata_without_allocating_or_retaining_textures() {
    let mut cache = [const { None }; 4];
    let depth = Arc::new(1);
    let vectors = [Arc::new(2), Arc::new(3), Arc::new(4)];
    let mut queries = 0;
    let (_, allocations) = crate::pacing::counting::allocations(|| {
        for v in vectors.iter().cycle().take(120) {
            let (descs, distinct) = super::guide_pair(&mut cache, &depth, v, || {
                queries += 1;
                let mut descs = [super::D3D12_RESOURCE_DESC::default(); 2];
                descs[1].Width = **v;
                (descs, true)
            });
            assert!(distinct);
            assert_eq!(descs[1].Width, **v);
        }
    });
    assert_eq!((queries, allocations), (3, 0));
    assert_eq!(Arc::strong_count(&depth), 1);
    let old = Arc::downgrade(&depth);
    drop(depth);
    assert!(old.upgrade().is_none());
    let (_, distinct) = super::guide_pair(&mut cache, &vectors[0], &vectors[0], || {
        (Default::default(), false)
    });
    assert!(!distinct);
}

#[test]
fn nr_snapshot_pins_the_slot_after_fg_takes_the_same_submission() {
    let pool = [Arc::new(7)];
    let mut slot = Some(Some(pool[0].clone()));
    let snapshot = super::read_nr(&mut slot, true, |pair| Some(pair.clone())).unwrap();
    let fg = slot.take().flatten().unwrap();
    assert!(Arc::ptr_eq(&fg, &snapshot));
    drop(fg);
    assert_eq!(copy_slot(&pool, |_| true), Some(CopySlot::New));
    drop(snapshot);
    assert_eq!(copy_slot(&pool, |_| true), Some(CopySlot::Reuse(0)));
}

#[test]
fn nr_preserves_warp_only_inputs_and_explicit_misses() {
    for value in [Some(7), None] {
        let mut slot = Some(value);
        assert_eq!(super::read_nr(&mut slot, true, |i| Some(*i)), value);
        assert_eq!(slot, Some(value));
        assert_eq!(super::read_nr(&mut slot, false, |i| Some(*i)), value);
        assert_eq!(slot, None);
        assert_eq!(super::read_nr(&mut slot, false, |i| Some(*i)), None);
    }
}

#[test]
fn distortion_field_and_warped_picture_are_paired() {
    use crate::framewarp::WarpPath::{FrameGeneration, RotationField};
    for recorded in [false, true] {
        assert!(!super::use_warped_picture(None, true, recorded));
        assert!(!super::use_warped_picture(Some(RotationField), false, recorded));
        assert!(!super::use_warped_picture(Some(FrameGeneration), false, recorded));
        assert!(super::use_warped_picture(Some(FrameGeneration), true, recorded));
        assert_eq!(super::use_warped_picture(Some(RotationField), true, recorded), recorded);
    }
}

#[test]
fn dlss_support_status_fits_f10_and_preserves_other_failures() {
    // settings/menu.rs reserves one column at each edge of its 76-column panel.
    for code in [2, 3, 4, 6, 7, 42, i32::MIN, i32::MAX] {
        let text = super::unavailable_status(&crate::streamline::support_error(code));
        assert!(text.starts_with(&format!("DLSS error {code} - ")));
        assert!(text.chars().count() <= 74, "{text}");
    }
    assert_eq!(super::unavailable_status("no camera"), "Not there: no camera.");
}

#[test]
fn a_later_lower_report_never_takes_back_an_offered_multiplier() {
    use super::{MOST_GENERATED, most_of};
    assert_eq!(most_of(1, 0), 1);
    assert_eq!(most_of(1, 3), 3);
    assert_eq!(most_of(3, 1), 3);
    assert_eq!(most_of(3, 5), MOST_GENERATED);
}

#[test]
fn abandoned_recording_cannot_clear_or_replay_inputs_after_pointer_reuse() {
    use super::{This, discard_pending, record_pending, submit_pending};
    let ids = [0u32; 2];
    let [a, b]: [This; 2] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
    for stale in [None, Some("discarded")] {
        let mut pending = Vec::new();
        record_pending(&mut pending, a as usize, stale);
        record_pending(&mut pending, b as usize, Some("valid"));
        discard_pending(&mut pending, a as usize);
        let mut seen = Vec::new();
        submit_pending(&mut pending, &[b, a], |input| seen.push(input));
        assert_eq!(seen, [Some("valid")]);
    }
}

#[test]
fn frame_history_recovers_after_a_missed_copy_with_one_reset() {
    use super::{This, carry_reset, discard_pending, record_pending, submit_pending};

    let ids = [0u32; 2];
    let [a, b]: [This; 2] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
    // The bool represents the input's reset flag, without GPU resources.
    let mut pending = Vec::new();
    let record = |p: &mut Vec<(usize, Option<bool>)>, list: This, mut next: Option<bool>| {
        let key = list as usize;
        let prior = p.iter_mut().find(|(k, _)| *k == key).map(|(_, input)| input);
        carry_reset(prior, &mut next, |flag| flag);
        record_pending(p, key, next);
    };
    let present = |p: &mut Vec<(usize, Option<bool>)>, lists: &[This]| {
        let mut submitted: Option<Option<bool>> = None;
        for list in lists {
            submit_pending(p, std::slice::from_ref(list), |mut input| {
                carry_reset(submitted.as_mut(), &mut input, |flag| flag);
                submitted = Some(input);
            });
        }
        submitted.flatten()
    };
    for previous in [None, Some(true), Some(false)] {
        for same in [true, false] {
            record(&mut pending, a, previous);
            record(&mut pending, if same { a } else { b }, Some(false));
            assert_eq!(present(&mut pending, &[a, b]), Some(previous.unwrap_or(true)));
            record(&mut pending, b, Some(false));
            assert_eq!(present(&mut pending, &[b]), Some(false));
        }
    }
    record(&mut pending, a, None);
    discard_pending(&mut pending, a as usize);
    record(&mut pending, a, Some(false));
    assert_eq!(present(&mut pending, &[a]), Some(false));
    record(&mut pending, a, Some(true));
    record(&mut pending, b, None);
    assert_eq!(present(&mut pending, &[a, b]), None);
    let others = [0u32; COPY_SLOTS];
    record(&mut pending, a, None);
    for id in &others {
        record(&mut pending, std::ptr::from_ref(id).cast(), Some(false));
    }
    record(&mut pending, b, Some(false));
    assert_eq!(present(&mut pending, &[a, b]), Some(true));
    assert_eq!(pending.len(), COPY_SLOTS);
    record(&mut pending, a, None);
    record(&mut pending, b, Some(false));
    assert_eq!(present(&mut pending, &[b, a]), None);
}

#[test]
fn missed_upscale_invalidates_only_the_matching_submission() {
    use super::{This, record_pending, submit_pending};

    // Only addresses are compared. No command list or GPU resources are needed.
    let ids = [0u32; 3];
    let [a, b, unrelated]: [This; 3] = ids.each_ref().map(|id| std::ptr::from_ref(id).cast());
    let mut pending = Vec::new();
    let mut submitted = Some("previous");
    record_pending(&mut pending, a as usize, Some("stale"));
    record_pending(&mut pending, b as usize, Some("other"));
    record_pending(&mut pending, a as usize, None);
    submit_pending(&mut pending, &[unrelated], |input| submitted = input);
    assert_eq!(submitted, Some("previous"));
    submit_pending(&mut pending, &[b], |input| submitted = input);
    assert_eq!(submitted, Some("other"));
    submit_pending(&mut pending, &[a], |input| submitted = input);
    assert_eq!(submitted, None);
    assert!(pending.is_empty());

    // A later success on the same list supersedes a miss. Submission order wins.
    record_pending(&mut pending, a as usize, None);
    record_pending(&mut pending, a as usize, Some("recovered"));
    record_pending(&mut pending, b as usize, None);
    let mut events = Vec::new();
    submit_pending(&mut pending, &[b, a, b], |input| events.push(input));
    assert_eq!(events, [None, Some("recovered")]);
    assert!(pending.is_empty());
}

#[test]
fn dlss_status_separates_configured_and_reported_frames() {
    assert_eq!(dlss_status(3, 1, None), "DLSS: taken at the title's next present. 4x requested, cap 2x.");
    let mut seen = 0;
    assert!(dlss_status(1, 3, Some(seen)).contains("waiting for samples"));
    // A reported 1 stays 1 even during F9's five-present grace period.
    for _ in 0..5 {
        seen = recent_presents(seen, true, Some((0, 1, 1)));
    }
    assert_eq!(dlss_status(1, 3, Some(seen)), "DLSS 2x configured, recent average 1.0x.");
    assert_eq!(
        dlss_status(3, 1, Some(seen)),
        "DLSS 2x configured, recent average 1.0x. 4x requested, cap 2x."
    );
    for _ in 0..4 {
        seen = recent_presents(seen, true, Some((0, 2, 1)));
    }
    assert!(dlss_status(1, 3, Some(seen)).ends_with("1.5x."));
    for _ in 0..4 {
        seen = recent_presents(seen, true, Some((0, 2, 1)));
    }
    assert!(dlss_status(1, 3, Some(seen)).ends_with("2.0x."));
}

#[test]
fn reset_present_is_discarded_when_its_count_arrives() {
    let skip = AtomicBool::new(false);
    let mut history = 0;
    for (reset, count, expected) in [(false, 3, 3), (true, 3, 0), (false, 1, 0), (false, 3, 3)] {
        history = recent_presents(history, continuous_interval(&skip, reset), Some((0, count, 3)));
        assert_eq!(history, expected);
    }
}

#[test]
fn dlss_status_discards_stale_and_unavailable_counts() {
    let prior = recent_presents(0, true, Some((0, 4, 3)));
    assert!(dlss_status(3, 3, Some(prior)).ends_with("4.0x."));
    assert_eq!(recent_presents(prior, false, Some((0, 4, 3))), 0);
    for invalid in [None, Some((1, 2, 1)), Some((0, 0, 1)), Some((0, u32::MAX, 1))] {
        assert_eq!(recent_presents(prior, true, invalid), 0);
    }
}

#[test]
fn input_copy_pool_uses_only_idle_slots() {
    let pool: Vec<_> = (0..COPY_SLOTS).map(Arc::new).collect();
    let mut in_flight = pool.clone();
    assert_eq!(copy_slot(&pool[..COPY_SLOTS - 1], |_| true), Some(CopySlot::New));
    assert_eq!(copy_slot(&pool, |_| true), None);

    let last = COPY_SLOTS - 1;
    in_flight.pop();
    assert_eq!(copy_slot(&pool, |&key| key == last), Some(CopySlot::Reuse(last)));
    assert_eq!(copy_slot(&pool, |&key| key == 0), Some(CopySlot::Replace(last)));
}

#[test]
fn pairs_in_turn_take_the_one_written_longest_ago() {
    // Shape and number of the last write.
    let pool = [(1, 5), (1, 4), (2, 1), (1, 0)].map(|pair: (u32, u64)| Arc::new(pair));
    let turn = |pairs: usize, shape| super::in_turn(&pool[..pairs], |pair| pair.0 == shape, |pair| pair.1);
    assert_eq!(turn(1, 1), None, "a second pair is made first");
    assert_eq!(turn(2, 1), Some(1));
    assert_eq!(turn(4, 1), Some(1), "one written on another queue is not taken by order");
    assert_eq!(turn(4, 2), None);
}

#[test]
fn sl_tag_drop_grace_parses_safely_with_a_conservative_default() {
    use super::parse_tag_drop_grace;
    // Off by default: a held present reaches Streamline without this
    // frame's depth and motion vector tags.
    assert_eq!(parse_tag_drop_grace(None), 0);
    assert_eq!(parse_tag_drop_grace(Some("0")), 0);
    assert_eq!(parse_tag_drop_grace(Some(" 2 ")), 2);
    assert_eq!(parse_tag_drop_grace(Some("99")), 8);
    assert_eq!(parse_tag_drop_grace(Some("x")), 0);
}

#[test]
fn missing_depth_or_vectors_switch_dlssg_off_by_default() {
    use super::{TagDrop, decide_tag_drop, parse_tag_drop_grace};
    let grace = parse_tag_drop_grace(None);
    // DLSS-G on, a Reflex frame, but no tagged depth/MV: never held on, so
    // Streamline's present never looks for tags that were not given.
    for streak in [0, 1, 7] {
        assert!(!decide_tag_drop(true, true, streak, grace).hold_on, "streak {streak}");
    }
    assert_eq!(decide_tag_drop(false, true, 0, grace), TagDrop { hold_on: false, next_streak: 1 });
}

#[test]
fn dlssg_rearms_only_after_tagged_presents_follow_an_untagged_one() {
    use super::{SL_REARM_AFTER_UNTAGGED, rearm_wait};
    // An untagged present arms the wait; each tagged one after it stays off
    // until the wait has run out, then DLSS-G is on again.
    let mut wait = SL_REARM_AFTER_UNTAGGED;
    let mut held = 0;
    while let (true, next) = rearm_wait(wait) {
        held += 1;
        wait = next;
    }
    assert_eq!(held, SL_REARM_AFTER_UNTAGGED);
    assert_eq!(rearm_wait(0), (false, 0));
    // Frames that come with and without inputs in turn never re-arm.
    let mut toggles = 0;
    let mut on = false;
    let mut wait = 0;
    for tagged in (0..60).map(|i| i % 2 == 0) {
        let now_on = if tagged {
            let (off, next) = rearm_wait(wait);
            wait = next;
            !off
        } else {
            wait = SL_REARM_AFTER_UNTAGGED;
            false
        };
        toggles += u32::from(now_on != on);
        on = now_on;
    }
    assert!(toggles <= 2, "{toggles} slDLSSGSetOptions toggles across alternating frames");
}

#[test]
fn running_pool_releases_only_idle_stale_or_surplus_copies() {
    use super::{KEEP_IDLE_COPIES, surplus_copies};
    // (idle, shape): two in use at shape 1, idle ones at shapes 1 and 0.
    let pool = [(false, 1), (true, 0), (true, 1), (true, 1), (false, 1), (true, 1), (true, 1), (true, 0)];
    // A stale shape goes even without pressure; the current one stays.
    assert_eq!(surplus_copies(&pool, false).as_slice(), &[1, 7]);
    // Under pressure only KEEP_IDLE_COPIES idle pairs of the current shape stay.
    let under = surplus_copies(&pool, true);
    assert_eq!(under.as_slice(), &[1, 6, 7]);
    let kept_idle = pool.iter().enumerate().filter(|(i, (idle, _))| *idle && !under.contains(i)).count();
    assert_eq!(kept_idle, KEEP_IDLE_COPIES);
    // Pairs in use are never named, and with none in use no shape is stale.
    assert!(surplus_copies(&[(false, 0), (false, 1)], true).is_empty());
    assert!(surplus_copies(&[(true, 0), (true, 1)], false).is_empty());
}

#[test]
fn a_present_after_a_stall_resets_dlssg_history() {
    use super::{SL_STALL_US, stalled};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    for hitches in [false, true] {
        let stalled = |previous, now| stalled(&AtomicU64::new(0), hitches, previous, now);
        assert!(!stalled(0, 5_000_000), "the first present has nothing to stall from");
        assert!(!stalled(1_000, 1_000 + 16_667));
        assert!(!stalled(1_000, 1_000 + SL_STALL_US));
        assert!(stalled(1_000, 1_000 + SL_STALL_US + 1));
        assert!(!stalled(5_000, 1_000), "a clock that went back is not a stall");
    }
    // One step after the other, in microseconds: what is a stall, and the usual step behind it.
    let run = |hitches, steps: &[(u64, bool, u64)]| {
        let (usual, mut now) = (AtomicU64::new(0), 1);
        for &(step, stall, after) in steps {
            let was = now;
            now += step;
            assert_eq!(stalled(&usual, hitches, was, now), stall, "{step}");
            assert_eq!(usual.load(Relaxed), after, "{step}");
        }
    };
    run(true, &[
        (16_000, false, 16_000),
        (48_000, false, 20_000),
        (60_001, true, 0),
        // The new rate is the usual one from here.
        (40_000, false, 40_000),
        (100_000, false, 47_500),
        (100_001, true, 0),
        (200_000, true, 0),
        // The frame that catches up is no measure for the next.
        (1_100, false, 0),
        (28_000, false, 28_000),
        (2_000, false, 28_000),
        (84_001, true, 0),
    ]);
    run(false, &[(16_000, false, 16_000), (99_000, false, 26_375), (100_001, true, 0)]);
}

#[test]
fn sl_tag_drop_grace_holds_dlssg_on_across_short_drops_only() {
    use super::{TagDrop, decide_tag_drop};
    // Grace 2: the first two untagged presents hold DLSS-G on, the third switches it off.
    assert_eq!(decide_tag_drop(true, true, 0, 2), TagDrop { hold_on: true, next_streak: 1 });
    assert_eq!(decide_tag_drop(true, true, 1, 2), TagDrop { hold_on: true, next_streak: 2 });
    assert_eq!(decide_tag_drop(true, true, 2, 2), TagDrop { hold_on: false, next_streak: 3 });
    // Grace 0 (legacy): off at the first.
    assert!(!decide_tag_drop(true, true, 0, 0).hold_on);
    // Never turned on from off, and never held without a Reflex frame.
    assert!(!decide_tag_drop(false, true, 0, 8).hold_on);
    assert_eq!(decide_tag_drop(true, false, 1, 8), TagDrop { hold_on: false, next_streak: 0 });
    // The streak saturates.
    assert_eq!(decide_tag_drop(true, true, u32::MAX, 8).next_streak, u32::MAX);
}

#[test]
fn color_buffers_hdr_follows_the_picture_format() {
    use super::color_buffers_hdr;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16G16B16A16_FLOAT, DXGI_FORMAT_R8G8B8A8_UNORM};
    assert!(color_buffers_hdr(DXGI_FORMAT_R16G16B16A16_FLOAT));
    assert!(!color_buffers_hdr(DXGI_FORMAT_R8G8B8A8_UNORM));
}
