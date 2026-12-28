use super::*;

#[test]
fn tracking_rechecks_eligibility_and_requires_an_exact_valid_layout() {
    let map = Map::parse(super::super::BUILT_IN).unwrap();
    let configured = || Some(Ok(&map));
    assert!(tracking_map(6, false, || panic!("disabled or missing depth")).is_none());
    assert_eq!(tracking_map(6, true, configured), Some(&map));
    assert!(tracking_map(6, false, configured).is_none());
    assert_eq!(tracking_map(6, true, configured), Some(&map));
    assert!(tracking_map(5, true, configured).is_none());
    assert!(tracking_map(7, true, configured).is_none());
    assert!(tracking_map(6, true, || None).is_none());
    assert!(tracking_map(6, true, || Some(Err("invalid"))).is_none());
}

#[test]
fn separate_roughness_must_match_size_but_unused_targets_need_only_match_format() {
    let map = Map::parse("pass:10/28/41/34,albedo:1,specular:1,normals:0,roughness:2").unwrap();
    let mut slots = [10, 28, 41, 34].map(|format| Slot {
        resource: format as usize, view_format: format, format, width: 1280, height: 720,
    });
    slots[3].width = 640;
    assert_eq!(fits(&slots, &map, true), Some([1280, 720]));
    slots[3].view_format = 28;
    assert_eq!(fits(&slots, &map, true), None);
    slots[3].view_format = 34;
    slots[2].width = 640;
    assert_eq!(fits(&slots, &map, true), None);
    for slot in &mut slots {
        slot.width = u64::from(u32::MAX) + 1;
    }
    assert_eq!(fits(&slots, &map, true), None);
    for slot in &mut slots {
        slot.width = 0;
    }
    assert_eq!(fits(&slots, &map, true), None);
}

#[test]
fn a_completed_probe_detaches_its_samples_and_cannot_restart() {
    let capture = Capture::default();
    let slots = [Slot { resource: 1, view_format: 28, format: 28, width: 1280, height: 720 }; 3];
    assert!(capture.record(1, &slots[..2], 1, 40, "small", 2).is_none());
    let mut small = slots;
    small[2].width = 639;
    assert!(capture.record(2, &small, 1, 40, "small", 2).is_none());
    assert!(capture.record(5, &slots, 1, 40, "main", 2).is_none());
    assert!(capture.record(5, &[], 0, 0, "depthless", 2).is_none());
    assert!(capture.record(6, &slots, 2, 40, "main", 2).is_none());
    let (first, report) = std::thread::scope(|scope| {
        let finish = || capture.record(7, &[], 0, 0, "later", 2);
        let other = scope.spawn(finish);
        finish().xor(other.join().unwrap()).expect("exactly one report")
    });
    assert_eq!((first, report.bindings), (5, 3));
    assert_eq!(report.entries.len(), 2);
    assert_eq!(report.entries["depthless"].first_order, 2);
    assert_eq!(report.entries["main"].count, 2);
    assert_eq!(report.entries["main"].example, slots);
    assert_eq!(report.entries["main"].depth_resource, 2);
    assert!(capture.finished.load(Relaxed));
    assert!(capture.record(8, &slots, 1, 40, "late", 2).is_none());
    assert!(capture.probe.lock().unwrap().is_none());
}

#[test]
fn mapped_slots_preserve_nulls_and_check_optional_motion_size() {
    let map = Map::parse("pass:10/_/28/34,albedo:2,specular:2,normals:0,roughness:0a,specmv:3").unwrap();
    let mut slots = [10, 0, 28, 34].map(|format| Slot {
        resource: format as usize, view_format: format, format, width: 1280, height: 720,
    });
    assert_eq!(fits(&slots, &map, true), Some([1280, 720]));
    assert_eq!(fits(&slots, &map, false), None);
    assert_eq!(fits(&slots[..3], &map, true), None);
    slots[1].resource = 1;
    assert_eq!(fits(&slots, &map, true), None);
    slots[1].resource = 0;
    slots[3].height = 360;
    assert_eq!(fits(&slots, &map, true), None);
}

#[test]
fn a_cut_keeps_only_new_bindings_and_a_target_reset_forgets_all_addresses() {
    let mut cache = SizeCache::default();
    let main = [1920, 1080];
    let aux = [1280, 720];
    cache.record(Bound { frame: 12, slots: smallvec::smallvec![1], size: main });
    cache.record(Bound { frame: 13, slots: smallvec::smallvec![2], size: aux });
    cache.reset(Some(13));
    assert!(cache.latest_for(main).is_none());
    assert_eq!(cache.latest_for(aux).unwrap().frame, 13);
    cache.reset(None);
    assert!(cache.latest().is_none());
}

const MAIN: [u32; 2] = [2560, 1440];

fn bind(frame: u64) -> Bound {
    Bound { frame, slots: smallvec::smallvec![1], size: MAIN }
}

fn frame_served(cache: &SizeCache) -> Option<u64> {
    cache.serving(MAIN).map(|bound| bound.frame)
}

#[test]
fn over_a_cut_the_frame_before_serves_one_dispatch() {
    let mut cache = SizeCache::default();
    cache.record(bind(10));
    // The upscaler of the cut is recorded ahead of its frame's G-buffer.
    cache.dispatching(11);
    cache.cut = 11;
    assert_eq!(frame_served(&cache), Some(10));
    cache.record(bind(11));
    cache.dispatching(12);
    assert_eq!(frame_served(&cache), Some(11), "bound again since: the next frame goes on");
    // A cut to a scene without a G-buffer, and another cut right after.
    cache.cut = 12;
    assert_eq!(frame_served(&cache), Some(11));
    cache.dispatching(13);
    cache.cut = 13;
    assert_eq!(frame_served(&cache), None);
}

#[test]
fn presents_without_the_upscaler_do_not_age_a_binding() {
    let mut cache = SizeCache::default();
    cache.record(bind(10));
    cache.dispatching(11);
    assert_eq!(frame_served(&cache), Some(10));
    // A menu of 300 presents: as old as it was at the dispatch before.
    cache.dispatching(312);
    assert_eq!(frame_served(&cache), Some(310));
    // This frame's own binding stays this frame's.
    cache.record(bind(312));
    assert_eq!(frame_served(&cache), Some(312));
    // The upscaler runs on without a G-buffer: stale as before.
    cache.dispatching(320);
    cache.dispatching(321);
    assert_eq!(frame_served(&cache), Some(312));
    // Stale before the pause, stale after it.
    cache.dispatching(421);
    assert_eq!(frame_served(&cache), Some(411));
}

#[test]
fn another_texture_at_the_address_of_a_target_is_told_from_it() {
    let mut targets = Targets(Vec::new());
    let bound = Arc::new(1);
    targets.note(0x10, &bound);
    targets.note(0x10, &bound);
    assert!(targets.still(0x10, &bound));
    assert!(!targets.still(0x20, &bound));
    // Let go in a pause, and another one made at its address.
    drop(bound);
    let other = Arc::new(1);
    assert!(!targets.still(0x10, &other));
    targets.note(0x10, &other);
    assert!(targets.still(0x10, &other));
    assert_eq!(targets.0.len(), 1);
    drop(other);
    targets.note(0x30, &Arc::new(1));
    assert_eq!(targets.0.len(), 1, "one let go does not stay in the list");
}

#[test]
fn auxiliary_pass_does_not_overwrite_main_render_size() {
    let mut cache = SizeCache::default();
    cache.record(Bound { frame: 100, slots: smallvec::smallvec![1, 2, 3], size: [2560, 1440] });
    cache.record(Bound { frame: 100, slots: smallvec::smallvec![9, 8, 7], size: [1024, 1024] });
    let main = cache.latest_for([2560, 1440]).expect("main render size must stay cached");
    assert_eq!(main.slots.as_slice(), &[1, 2, 3]);
    assert_eq!(main.frame, 100);
    assert!(!main.slots.spilled());
}

#[test]
fn latest_for_returns_none_when_only_other_size_exists() {
    let mut cache = SizeCache::default();
    cache.record(Bound { frame: 100, slots: smallvec::smallvec![9, 8, 7], size: [1024, 1024] });
    assert!(cache.latest_for([2560, 1440]).is_none());
    assert_eq!(cache.latest().map(|b| b.size), Some([1024, 1024]));
}

#[test]
fn same_size_new_frame_overwrites_old_frame_and_evicts_oldest_over_cap() {
    let mut cache = SizeCache::default();
    cache.record(Bound { frame: 10, slots: smallvec::smallvec![1], size: [2560, 1440] });
    cache.record(Bound { frame: 11, slots: smallvec::smallvec![2], size: [2560, 1440] });
    let updated = cache.latest_for([2560, 1440]).unwrap();
    assert_eq!(updated.frame, 11);
    assert_eq!(updated.slots.as_slice(), &[2]);

    for i in 1..=MAX_CACHED_SIZES {
        cache.record(Bound { frame: 20 + i as u64, slots: smallvec::smallvec![i], size: [640 + i as u32, 480] });
    }
    assert!(cache.latest_for([2560, 1440]).is_none(), "oldest size must be evicted when cap is exceeded");
}

#[test]
fn a_smaller_auxiliary_pass_never_displaces_the_scenes_gbuffer() {
    let main = [2560, 1440];
    let aux = [1024, 576];
    let mut cache = SizeCache::default();
    assert!(cache.record_guarded(Bound { frame: 100, slots: smallvec::smallvec![1], size: main }, Some(main)));
    // Same frame and the next: passed over.
    assert!(!cache.record_guarded(Bound { frame: 100, slots: smallvec::smallvec![9], size: aux }, Some(main)));
    assert!(!cache.record_guarded(Bound { frame: 101, slots: smallvec::smallvec![9], size: aux }, Some(main)));
    assert!(cache.latest_for(aux).is_none());
    assert_eq!(cache.latest().map(|b| b.size), Some(main), "the fallback message names the scene's size");
    // The render size itself is never passed over (a smaller scene after a mode change).
    assert!(cache.record_guarded(Bound { frame: 101, slots: smallvec::smallvec![5], size: aux }, Some(aux)));
    // REPLACED_AFTER frames without the larger one: any size is taken.
    let other = [1280, 720];
    assert!(cache.record_guarded(Bound { frame: 100 + REPLACED_AFTER, slots: smallvec::smallvec![6], size: other }, None));
    // A larger set is always taken.
    assert!(cache.record_guarded(Bound { frame: 103, slots: smallvec::smallvec![7], size: [3840, 2160] }, None));
}

#[test]
fn stale_bindings_leave_the_cache_after_fresh_frames() {
    let mut cache = SizeCache::default();
    cache.record(Bound { frame: 10, slots: smallvec::smallvec![1], size: [1920, 1080] });
    assert!(cache.record_guarded(Bound { frame: 10 + FRESH_FRAMES, slots: smallvec::smallvec![2], size: [3840, 2160] }, None));
    assert!(cache.latest_for([1920, 1080]).is_some(), "still within FRESH_FRAMES");
    assert!(cache.record_guarded(Bound { frame: 11 + FRESH_FRAMES, slots: smallvec::smallvec![3], size: [3840, 2160] }, None));
    assert!(cache.latest_for([1920, 1080]).is_none(), "older than FRESH_FRAMES");
    assert_eq!(FRESH_FRAMES, 8);
    assert_eq!(REPLACED_AFTER, 2);
}

#[test]
fn pass_key_is_formatted_only_for_the_first_match_log_or_a_probe() {
    assert!(should_format_pass_key(false, false), "the first match logs its key");
    assert!(should_format_pass_key(false, true));
    assert!(should_format_pass_key(true, true), "a probe records every key");
    assert!(!should_format_pass_key(true, false), "logged and no probe: no key to format");
}
