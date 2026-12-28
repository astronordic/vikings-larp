use super::*;

#[test]
fn direct_route_is_allowed_unless_turned_off() {
    for value in [None, Some(""), Some("1"), Some(" 1 "), Some("true"), Some("on")] {
        assert!(direct_override(value));
    }
    assert!(!direct_override(Some("0")));
    assert!(!direct_override(Some(" 0 ")));
    assert!(DIRECT_PAUSE.contains("LARP_NR_DIRECT_LEGACY=1"));
    assert!(DIRECT_PAUSE.chars().count() <= 74, "one F10 row");
}

fn with_marker(test: impl FnOnce(PathBuf)) {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "nr-run-{}-{}",
        std::process::id(),
        NEXT.fetch_add(1, Relaxed)
    ));
    fs::create_dir(&dir).unwrap();
    let marker = dir.join("nr-session.lock");
    test(marker.clone());
    fs::remove_file(marker.with_extension("owner")).unwrap();
    fs::remove_dir(dir).unwrap();
}

#[test]
fn interrupted_session_is_consumed_once_and_only_by_the_owner() {
    with_marker(|path| {
        let acquire = || Run::acquire(path.clone(), "build");
        let mut live = acquire().unwrap();
        assert!(live.start().unwrap());
        assert!(!path.exists());
        live.arm("route=signed").unwrap();
        assert!(acquire().is_err());
        live.exit(1).unwrap();
        assert_eq!(
            fs::read_to_string(&path).unwrap(),
            "build=build\nroute=signed\n"
        );
        drop(live);
        let mut interrupted = acquire().unwrap();
        assert!(!interrupted.start().unwrap());
        assert!(interrupted.arm("toggle").is_err());
        assert!(!path.exists());
        assert!(acquire().is_err());
        drop(interrupted);
        let mut next = acquire().unwrap();
        assert!(next.start().unwrap());
        next.arm("first").unwrap();
        next.disarm().unwrap();
        next.arm("second").unwrap();
        next.exit(0).unwrap();
        next.exit(0).unwrap();
        assert!(!path.exists());
        assert!(next.arm("late").is_err());
    });
}

#[test]
fn torn_busy_and_unwritable_markers_fail_closed() {
    with_marker(|path| {
        let acquire = || Run::acquire(path.clone(), "build").unwrap();
        let mut run = acquire();
        assert!(run.start().unwrap());
        fs::write(&path, []).unwrap();
        assert!(run.arm("cannot overwrite").is_err());
        assert!(!run.armed);
        drop(run);
        let busy = OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&path)
            .unwrap();
        let mut run = acquire();
        assert!(run.start().is_err());
        assert!(run.arm("busy").is_err());
        drop((busy, run));
        assert!(!acquire().start().unwrap());
        assert!(!path.exists());
        let mut run = acquire();
        assert!(run.start().unwrap());
        run.arm("ok").unwrap();
        let busy = OpenOptions::new()
            .read(true)
            .share_mode(0)
            .open(&path)
            .unwrap();
        assert!(run.exit(0).is_err());
        assert!(run.armed && !run.admitted);
        drop(busy);
        run.exit(0).unwrap();
        assert!(!path.exists());
    });
}

#[test]
fn failed_write_leaves_evidence_but_never_arms_a_backend() {
    with_marker(|path| {
        let mut run = Run::acquire(path.clone(), "build").unwrap();
        assert!(run.start().unwrap());
        let result = run.persist(|file| {
            file.write_all(b"partial")?;
            Err(io::Error::other("simulated write failure"))
        });
        assert!(result.is_err() && !run.armed);
        run.exit(0).unwrap();
        assert_eq!(fs::read(&path).unwrap(), b"partial");
        drop(run);
        let mut next = Run::acquire(path, "build").unwrap();
        assert!(!next.start().unwrap());
        assert!(!next.admitted);
    });
}

#[test]
fn clean_close_serializes_with_rearm() {
    with_marker(|path| {
        let run = Mutex::new(Run::acquire(path.clone(), "build").unwrap());
        assert!(held(&run).start().unwrap());
        std::thread::scope(|scope| {
            scope.spawn(|| held(&run).exit(0).unwrap());
            scope.spawn(|| {
                let _ = held(&run).arm("race");
            });
        });
        assert!(!path.exists());
        assert!(held(&run).arm("late").is_err());
    });
}

#[test]
fn made_ahead_once_for_an_activation_after_steady_presents_of_one_picture() {
    let picture = |format| picture(DXGI_FORMAT(format), false).unwrap();
    let of = |size, format| Some(Made { size, work: size, picture: picture(format) });
    let (a, b) = (of([128, 128], 24), of([256, 128], 24));
    let mut ahead = Ahead::NEW;
    for _ in 1..AHEAD_AFTER {
        assert_eq!(ahead.due(a, 2), None);
    }
    // Another picture, or one not taken, starts the count again.
    assert_eq!(ahead.due(b, 2), None);
    assert_eq!(ahead.due(None, 2), None);
    for _ in 1..AHEAD_AFTER {
        assert_eq!(ahead.due(a, 2), None);
    }
    assert_eq!(ahead.due(a, 2), a);
    // Decided for this activation, whatever comes of it.
    for _ in 0..2 * AHEAD_AFTER {
        assert_eq!(ahead.due(a, 2), None);
    }
    // Turned off and on again: not beside a thread still at work.
    ahead.busy = true;
    assert_eq!(ahead.due(a, 3), None);
    ahead.busy = false;
    assert_eq!(ahead.due(a, 3), a);
    // A picture that is not taken never starts it.
    let mut ahead = Ahead::NEW;
    assert!((0..2 * AHEAD_AFTER).all(|_| ahead.due(None, 2).is_none()));
}

#[test]
fn made_ahead_only_with_room_on_the_card() {
    let budget = 14 << 30;
    assert!(room_ahead(figures(budget, 4 << 30)));
    assert!(!room_ahead(figures(budget, budget - AHEAD_ROOM)));
    assert!(!room_ahead(figures(0, 0)));
    assert!(!room_ahead(None));
}

#[test]
fn the_marker_can_be_taken_away_and_written_again_in_one_run() {
    with_marker(|path| {
        let mut run = Run::acquire(path.clone(), "build").unwrap();
        assert!(run.start().unwrap());
        // Made ahead, then nothing of it runs until the world.
        run.arm("ahead").unwrap();
        run.disarm().unwrap();
        assert!(!path.exists());
        run.disarm().unwrap();
        run.arm("first evaluation").unwrap();
        assert!(path.exists());
        run.exit(0).unwrap();
        assert!(!path.exists());
    });
}

fn figures(budget: u64, used: u64) -> Option<crate::cardmem::Figures> {
    Some(crate::cardmem::Figures {
        system: budget + 1,
        budget,
        used,
    })
}

fn presenter() -> Presenter {
    Presenter {
        state: None,
        recovery: None,
        resumed: None,
        relapses: 0,
        card_strain: Strain::NEW,
        level_strain: Strain::NEW,
    }
}

#[test]
fn recovery_requires_distinct_good_frames_and_room_for_the_current_size() {
    let mut p = presenter();
    let size = [128, 128];
    let need = 128 * 128 * 12;
    // Room to resume on a 16 GiB card, but above its target: the full
    // RESUME_FRAMES, not the quick count.
    let big = 16 << 30;
    let fit = figures(big, big - (need + RESUME_MARGIN + 1));
    assert!(!under_target(fit));
    let last = u64::from(RESUME_FRAMES);
    assert!(!p.memory_blocked(false, 0, 2, None, size, size));
    assert!(!p.memory_blocked(false, 0, 2, figures(1, 1), size, size));
    // Not yet running: any crossing of the budget keeps NR from starting.
    assert!(p.memory_blocked(false, 0, 2, figures(1, 2), size, size));
    for frame in 1..last {
        assert!(p.memory_blocked(false, frame, 2, fit, size, size));
        assert!(p.memory_blocked(false, frame, 2, fit, size, size));
    }
    assert_eq!(u64::from(p.recovery.as_ref().unwrap().good), last - 1);
    // Streaming pressure on a card short of room starts the count again.
    let short = figures(RESUME_MARGIN, 1);
    assert!(p.memory_blocked(false, last, 3, short, size, size));
    assert_eq!(p.recovery.as_ref().unwrap().good, 0);
    // Room for the textures alone, with no margin, is not enough to resume.
    for bad in [None, figures(0, 0), figures(1, 1), figures(need, 1), figures(need + 1, 1), short] {
        assert!(p.memory_blocked(false, last + 1, 2, bad, size, size));
    }
    assert!(p.memory_blocked(false, last + 2, 2, fit, [256, 128], size));
    assert_eq!(p.recovery.as_ref().unwrap().good, 0);
    // While the paused textures are still being let go, nothing counts.
    assert!(p.memory_blocked(true, last + 3, 2, fit, size, size));
    assert_eq!(p.recovery.as_ref().unwrap().good, 0);
    // The streamed textures' pool at level 3 or 4 with the card's room to
    // spare counts as good: that pressure is not NR's.
    for frame in last + 4..2 * last + 3 {
        assert!(p.memory_blocked(false, frame, 3 + (frame % 2) as u32, fit, size, size));
    }
    assert!(!p.memory_blocked(false, 2 * last + 3, 2, fit, size, size));
    assert!(p.recovery.is_none());
}

#[test]
fn room_is_looked_for_until_the_old_targets_are_gone() {
    assert!(room_within(Duration::ZERO, || true, || false));
    // It comes while they go...
    let mut asked = 0;
    assert!(room_within(Duration::from_secs(10), || {
        asked += 1;
        asked == 3
    }, || false));
    assert_eq!(asked, 3);
    // ...and is given up on soon after the last, or in the end.
    let began = Instant::now();
    assert!(!room_within(Duration::from_secs(60), || false, || true));
    assert!((ROOM_SETTLE..Duration::from_secs(30)).contains(&began.elapsed()));
    assert!(!room_within(Duration::from_millis(3), || false, || false));
}

#[test]
fn the_new_targets_are_measured_against_the_budget() {
    let picture = [3840, 2160];
    let quality = 2.0 / 3.0;
    let need = 2560 * 1440 * TARGET_BYTES;
    // The 16 GB card that went 905 MB past its budget with NR still made,
    // the old targets (rendered at 2960x1664) held beside the new ones...
    let budget = 14_663 << 20;
    let used = 13_170 << 20;
    assert!(!targets_fit(figures(budget, used), picture, quality));
    assert!(targets_fit(figures(budget, used), [1920, 1080], quality));
    // ...and let go of first: NR stays, but for targets of the full size.
    let used = used - 2960 * 1664 * TARGET_BYTES;
    assert!(targets_fit(figures(budget, used), picture, quality));
    assert!(!targets_fit(figures(budget, used), picture, 1.0));
    assert!(targets_fit(figures(budget, budget - need), picture, quality));
    assert!(!targets_fit(figures(budget, budget - need + 1), picture, quality));
    assert!(targets_fit(None, picture, quality));
}

#[test]
fn running_nr_rides_out_short_pressure_and_pauses_on_lasting_or_severe() {
    let size = [128, 128];
    let need = 128 * 128 * 12;
    let budget = 13 << 30;
    // Leo's RTX 5070 Ti: 12.3 of a 13.1 GB budget, the in-game phone
    // raising the streaming level to 3 for well over 150 frames.
    let phone = figures(budget, budget - (800 << 20));
    let mut p = presenter();
    for frame in 0..1000 {
        assert!(!p.memory_blocked(true, frame, 3, phone, size, size));
        assert!(!p.memory_blocked(true, frame, 4, phone, size, size));
    }
    assert!(p.recovery.is_none());

    // Hovering at the budget (Toxik's RTX 50): crossings within the
    // slack, or past it for fewer than CARD_FRAMES in a row, never tear
    // NR down.
    let wobble = figures(budget, budget + OVER_SLACK);
    let over = figures(budget, budget + OVER_SLACK + 1);
    let calm = figures(budget, budget - (100 << 20));
    let card = u64::from(CARD_FRAMES);
    for round in 0..100u64 {
        let at = 1000 + round * card;
        for frame in at..at + card - 1 {
            assert!(!p.memory_blocked(true, frame, 0, over, size, size));
        }
        assert!(!p.memory_blocked(true, at + card - 1, 0, wobble, size, size));
    }
    assert!(p.recovery.is_none());
    // A repeated look in one frame counts that frame once; the
    // CARD_FRAMES-th frame in a row past the slack pauses.
    let at = 1000 + 100 * card;
    for _ in 0..2 * card {
        assert!(!p.memory_blocked(true, at, 0, over, size, size));
    }
    for frame in at + 1..at + card - 1 {
        assert!(!p.memory_blocked(true, frame, 0, over, size, size));
    }
    assert!(p.memory_blocked(true, at + card - 1, 0, over, size, size));
    assert!(p.recovery.is_some());
    let at = at + card;
    // While paused, the textures still being let go never count as good.
    assert!(p.memory_blocked(true, at, 0, calm, size, size));
    assert_eq!(p.recovery.as_ref().unwrap().good, 0);

    // Streaming pressure on a card short of room: the LEVEL_FRAMES-th
    // frame in a row pauses.
    let level = u64::from(LEVEL_FRAMES);
    let mut p = presenter();
    for frame in 0..level - 1 {
        assert!(!p.memory_blocked(true, frame, 3, calm, size, size));
    }
    assert!(!p.memory_blocked(true, level - 1, 2, calm, size, size));
    for frame in level..2 * level - 1 {
        assert!(!p.memory_blocked(true, frame, 3, calm, size, size));
    }
    assert!(p.memory_blocked(true, 2 * level - 1, 3, calm, size, size));

    // Far past the budget pauses at once.
    let mut p = presenter();
    assert!(!p.memory_blocked(true, 0, 0, figures(budget, budget + SEVERE_OVER), size, size));
    let mut p = presenter();
    assert!(p.memory_blocked(true, 0, 0, figures(budget, budget + SEVERE_OVER + 1), size, size));
    assert!(!over_by(figures(0, 1), 0));
    assert!(!over_by(None, 0));
    assert!(!roomy(None) && !roomy(figures(0, 0)));

    // Resuming wants the margin past the textures' need, so making them
    // again cannot put the card straight back at its budget.
    assert!(!fits_to_resume(figures(need + RESUME_MARGIN - 1, 0), size, size));
    assert!(fits_to_resume(figures(need + RESUME_MARGIN, 0), size, size));
    assert!(fits_budget(figures(need + 1, 0), size, size));
    assert!(!fits_to_resume(None, size, size));
}

#[test]
fn opening_the_phone_rides_out_its_transient_bump_and_lasting_pressure_still_pauses() {
    let size = [2560, 1440];
    let budget = 13_100 << 20;
    // Leo's 16 GB card at 12.3 of a 13.1 GB budget; opening the phone
    // makes its pictures and targets: up to 250 MB past the budget for
    // CARD_FRAMES - 1 frames (the card past its target holds the level
    // at 2), the pool's refusals then raising the level to 4 with the
    // card short of room for LEVEL_FRAMES - 1, then back.
    let calm = figures(budget, 12_300 << 20);
    let bump = figures(budget, budget + SEVERE_OVER - (6 << 20));
    let tight = figures(budget, budget - (100 << 20));
    let mut p = presenter();
    let mut frame = 0;
    for _ in 0..20 {
        for _ in 1..CARD_FRAMES {
            assert!(!p.memory_blocked(true, frame, 2, bump, size, size), "phone bump at {frame}");
            frame += 1;
        }
        for _ in 1..LEVEL_FRAMES {
            assert!(!p.memory_blocked(true, frame, 4, tight, size, size), "phone load at {frame}");
            frame += 1;
        }
        for _ in 0..30 {
            assert!(!p.memory_blocked(true, frame, 3, calm, size, size));
            frame += 1;
        }
    }
    assert!(p.recovery.is_none());

    // The same bump lasting CARD_FRAMES pauses; a genuine OOM pauses at once.
    for n in 1..=CARD_FRAMES {
        assert_eq!(p.memory_blocked(true, frame, 0, bump, size, size), n == CARD_FRAMES);
        frame += 1;
    }
    let mut p = presenter();
    assert!(p.memory_blocked(true, 0, 0, figures(budget, budget + SEVERE_OVER + 1), size, size));
    assert!(p.recovery.as_ref().unwrap().slow);
    // Not yet running: any pressure keeps NR from starting.
    let mut p = presenter();
    assert!(p.memory_blocked(false, 0, 0, figures(budget, budget + 1), size, size));
}

#[test]
fn a_clean_pause_resumes_quickly_and_a_severe_or_repeated_one_waits_longest() {
    let size = [2560, 1440];
    let budget = 13_100 << 20;
    let calm = figures(budget, 12_300 << 20);
    let over = figures(budget, budget + OVER_SLACK + 1);
    // Room to resume, but above the target: no quick count.
    let near = figures(budget, budget - (RESUME_MARGIN + texture_bytes(size, size) + (1 << 20)));
    assert!(under_target(calm) && !under_target(near) && fits_to_resume(near, size, size));
    assert!(!under_target(None) && !under_target(figures(0, 0)));

    let mut p = presenter();
    let mut frame = 0;
    let pause = |p: &mut Presenter, frame: &mut u64, memory: Option<crate::cardmem::Figures>| {
        while !p.memory_blocked(true, *frame, 0, memory, size, size) {
            *frame += 1;
        }
        *frame += 1;
    };
    let resume = |p: &mut Presenter, frame: &mut u64, memory: Option<crate::cardmem::Figures>| {
        let from = *frame;
        while p.memory_blocked(false, *frame, 0, memory, size, size) {
            *frame += 1;
        }
        *frame += 1;
        *frame - from
    };
    // A soft pause, the card cleanly under its target again: 75 frames.
    pause(&mut p, &mut frame, over);
    assert_eq!(WAITING.load(Relaxed), u32::from(QUICK_FRAMES));
    assert!(!p.recovery.as_ref().unwrap().slow);
    assert_eq!(resume(&mut p, &mut frame, calm), u64::from(QUICK_FRAMES));
    assert_eq!(p.resumed, Some(frame - 1));
    // Paused again within THRASH_FRAMES of that resume: 300.
    pause(&mut p, &mut frame, over);
    assert!(p.recovery.as_ref().unwrap().slow);
    assert_eq!(WAITING.load(Relaxed), u32::from(SLOW_FRAMES));
    assert_eq!(resume(&mut p, &mut frame, calm), u64::from(SLOW_FRAMES));
    // Again soon after that: twice as long.
    pause(&mut p, &mut frame, over);
    assert_eq!(WAITING.load(Relaxed), u32::from(SLOW_FRAMES * 2));
    assert_eq!(resume(&mut p, &mut frame, calm), u64::from(SLOW_FRAMES * 2));
    // Long after: quick again; a frame above the target restarts the
    // clean count, and room alone resumes after RESUME_FRAMES.
    frame += THRASH_FRAMES + 1;
    pause(&mut p, &mut frame, over);
    assert!(!p.recovery.as_ref().unwrap().slow);
    for _ in 0..QUICK_FRAMES - 1 {
        assert!(p.memory_blocked(false, frame, 0, calm, size, size));
        frame += 1;
    }
    assert!(p.memory_blocked(false, frame, 0, near, size, size));
    assert_eq!(p.recovery.as_ref().unwrap().clean, 0);
    frame += 1;
    let remaining = u64::from(RESUME_FRAMES - QUICK_FRAMES);
    assert_eq!(resume(&mut p, &mut frame, near), remaining);
    // Any frame without room starts every count again.
    frame += THRASH_FRAMES + 1;
    pause(&mut p, &mut frame, over);
    for _ in 0..QUICK_FRAMES - 1 {
        assert!(p.memory_blocked(false, frame, 0, calm, size, size));
        frame += 1;
    }
    assert!(p.memory_blocked(false, frame, 0, over, size, size));
    let r = p.recovery.as_ref().unwrap();
    assert_eq!((r.good, r.clean), (0, 0));
    frame += 1;
    assert_eq!(resume(&mut p, &mut frame, calm), u64::from(QUICK_FRAMES));
    // F10 names the wait in one row.
    assert!(format!("Paused for GPU memory. Waiting for {SLOW_FRAMES} frames with room to spare.").len() <= 74);
}

#[test]
fn a_resize_is_not_charged_for_the_textures_it_replaces() {
    let old = Made {
        size: [128, 128],
        work: [128, 128],
        picture: picture(PROXY_FORMAT, false).unwrap(),
    };
    let held = texture_bytes(old.size, old.work);
    let bigger = [256, 128];
    let need = texture_bytes(bigger, bigger);
    // Free room covers the new set only once the old one is counted out.
    let memory = figures(need + held, held + 1);
    assert!(!fits_budget(memory, bigger, bigger));
    assert!(fits_budget(replacing(memory, Some(old)), bigger, bigger));
    assert_eq!(replacing(memory, None).map(|f| f.used), Some(held + 1));
    assert_eq!(replacing(figures(1, 0), Some(old)).map(|f| f.used), Some(0));
    assert!(replacing(None, Some(old)).is_none());
}

#[test]
fn repeated_presents_cannot_evaluate_the_same_guides() {
    assert!(!fresh_dispatch(0, 1));
    assert!(!fresh_dispatch(7, 7));
    assert!(fresh_dispatch(8, 7));
}

#[test]
fn failure_snapshot_skips_busy_session_and_unlocks_before_reporting() {
    let lock = Mutex::new(17);
    let held = lock.lock().unwrap();
    assert_eq!(try_snapshot(&lock, |n| *n), None);
    drop(held);
    assert_eq!(try_snapshot(&lock, |n| *n), Some(17));
    assert!(lock.try_lock().is_ok());
}

#[test]
fn removed_device_never_retires_work_or_returns_a_reusable_fence() {
    let mut retiring = vec![(1, "feature"), (2, "textures")];
    assert_eq!(reap_completed(u64::MAX, &mut retiring), None);
    assert_eq!(retiring, [(1, "feature"), (2, "textures")]);
    assert_eq!(reap_completed(1, &mut retiring), Some(1));
    assert_eq!(retiring, [(2, "textures")]);
    assert_eq!(
        reap_completed(u64::MAX - 1, &mut retiring),
        Some(u64::MAX - 1)
    );
    assert!(retiring.is_empty());
}

#[test]
fn descriptor_reuse_waits_for_the_actual_fence() {
    let n = u64::from(VIEW_RING);
    assert!(slot_available(n, 0));
    assert!(!slot_available(n + 1, 0));
    assert!(slot_available(n + 1, 1));
    assert!(!slot_available(2 * n + 1, n));
}

#[test]
fn bad_surfaces_and_insufficient_budget_bypass_the_model() {
    let size = [1920, 1080];
    let kind = picture(PROXY_FORMAT, false).unwrap();
    let mut desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 1920,
        Height: 1080,
        MipLevels: 1,
        DepthOrArraySize: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Format: PROXY_FORMAT,
        ..Default::default()
    };
    assert!(valid_surface(&desc, size, PROXY_FORMAT, kind));
    assert!(!valid_surface(&desc, [1280, 720], PROXY_FORMAT, kind));
    assert!(!valid_surface(&desc, size, DXGI_FORMAT(24), kind));
    for height in [0, 1, 63] {
        let tiny = D3D12_RESOURCE_DESC {
            Height: height,
            ..desc
        };
        assert!(!valid_surface(&tiny, [1920, height], PROXY_FORMAT, kind));
    }
    desc.Flags = D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE;
    assert!(!valid_surface(&desc, size, PROXY_FORMAT, kind));
    assert!(!fits_budget(None, size, size));
    assert!(!fits_budget(figures(4, 8), size, size));
    assert!(fits_budget(figures(1 << 30, 0), size, size));
}

#[test]
fn pictures_are_taken_in_8_or_10_bits_and_hdr10_in_10() {
    use windows::Win32::Graphics::Dxgi::Common::{
        DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM_SRGB,
        DXGI_FORMAT_R8G8B8A8_TYPELESS, DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        DXGI_FORMAT_R10G10B10A2_TYPELESS, DXGI_FORMAT_R10G10B10A2_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
    };
    for format in [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_B8G8R8A8_UNORM,
        DXGI_FORMAT_R10G10B10A2_UNORM,
    ] {
        let kind = picture(format, false).expect("an SDR picture");
        assert_eq!(
            (kind.view, kind.store, kind.srgb_view, kind.hdr),
            (format, format, false, false)
        );
    }
    // An sRGB view decodes itself. Resolve to a plain UNORM texture.
    let kind = picture(DXGI_FORMAT_R8G8B8A8_UNORM_SRGB, false).unwrap();
    assert_eq!(
        (kind.view, kind.store, kind.srgb_view),
        (
            DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
            DXGI_FORMAT_R8G8B8A8_UNORM,
            true
        )
    );
    let kind = picture(DXGI_FORMAT_B8G8R8A8_UNORM_SRGB, false).unwrap();
    assert_eq!(kind.store, DXGI_FORMAT_B8G8R8A8_UNORM);
    assert_eq!(
        picture(DXGI_FORMAT_R8G8B8A8_TYPELESS, false).unwrap().view,
        DXGI_FORMAT_R8G8B8A8_UNORM
    );
    // HDR10 is PQ in 10 bits; an 8-bit picture in an HDR10 swap chain
    // is not one the passes know how to read.
    let kind = picture(DXGI_FORMAT_R10G10B10A2_TYPELESS, true).expect("an HDR10 picture");
    assert_eq!((kind.view, kind.hdr), (DXGI_FORMAT_R10G10B10A2_UNORM, true));
    assert_eq!(picture(DXGI_FORMAT_R8G8B8A8_UNORM, true), None);
    assert_eq!(picture(DXGI_FORMAT_R16G16B16A16_FLOAT, false), None);
    assert_eq!(
        picture(DXGI_FORMAT_R16G16B16A16_FLOAT, true),
        None,
        "scRGB is shown as it is"
    );
}

#[test]
fn the_working_size_is_even_and_never_tiny() {
    assert_eq!(work_size([3840, 2160], 1.0), [3840, 2160]);
    assert_eq!(work_size([3840, 2160], 0.75), [2880, 1620]);
    assert_eq!(work_size([3840, 2160], 0.5), [1920, 1080]);
    assert_eq!(work_size([2560, 1440], 0.75), [1920, 1080]);
    assert_eq!(work_size([1366, 768], 0.75), [1024, 576]);
    assert_eq!(
        work_size([1365, 767], 1.0),
        [1365, 767],
        "the whole size as it is"
    );
    assert_eq!(work_size([1365, 767], 0.5), [682, 384]);
    assert_eq!(
        work_size([100, 40], 0.5),
        [64, 40],
        "64 a side, or the picture's own if smaller"
    );
}

#[test]
fn quarter_scale_keeps_even_dimensions_and_the_model_minimum() {
    assert_eq!(nearest_scale(0.25), 0.25);
    assert_eq!(nearest_scale(0.375), 0.5);
    assert_eq!(work_size([1920, 1080], 0.25), [480, 270]);
    assert_eq!(work_size([1366, 768], 0.25), [342, 192]);
    assert_eq!(work_size([320, 180], 0.25), [80, 64]);
    assert_eq!(work_size([64, 64], 0.25), [64, 64]);
}

#[test]
fn scale_edits_coalesce_and_cancel() {
    let t = Instant::now();
    let mut r = Resolution::new(1.0);
    let mut set = |ms, v| r.update(v, t + Duration::from_millis(ms));
    assert_eq!(set(0, 0.75), 1.0);
    assert_eq!(set(100, 0.5), 1.0);
    assert_eq!(set(349, 0.5), 1.0);
    assert_eq!(set(350, 0.5), 0.5);
    assert_eq!(set(400, 1.0), 0.5);
    assert_eq!(set(500, 0.5), 0.5);
    assert_eq!(set(800, 1.0), 0.5);
}

#[test]
fn feature_rejection_keeps_the_code_and_guidance_in_one_f10_row() {
    let message = failure_status(&feature_creation_error(0xbad00001));
    assert_eq!(
        message,
        "NR 0xbad00001. Check driver and Runtimes tab. Restart to retry."
    );
    assert!(message.chars().count() <= 74);
    assert!(failure_status(&"x".repeat(56)).contains("local log"));
}

#[test]
fn the_status_names_the_model_resolution() {
    assert_eq!(scale_name(1.0), "100% resolution");
    assert_eq!(scale_name(0.75), "75% resolution");
    assert_eq!(scale_name(0.5), "50% resolution");
    assert_eq!(scale_name(0.25), "25% resolution");
}

#[test]
fn the_passes_compile() {
    let code = crate::host::compile(
        SHADER,
        windows::core::s!("main"),
        windows::core::s!("cs_5_1"),
    )
    .unwrap_or_else(|e| panic!("neural rendering's shader failed to compile: {e}"));
    assert!(code.len() > 64, "bytecode unexpectedly tiny");
}

#[test]
fn at_the_same_size_the_four_taps_are_the_pixel_and_their_mean_its_value() {
    // As the encode pass places them, with a span of one.
    for x in 0..16384_u32 {
        let centre = (x as f32 + 0.5) * 1.0;
        assert_eq!([-0.25, 0.25].map(|o| (centre + o).floor() as u32), [x, x]);
    }
    // As it sums them. The exponent changes nothing.
    for bits in (0x3f00_0000..0x3f80_0000_u32).step_by(7) {
        let v = f32::from_bits(bits);
        assert_eq!((0.0 + v + v + v + v) * 0.25, v);
    }
}

#[test]
fn guide_regions_stay_inside_their_textures() {
    assert_eq!(guide_region([1280, 720], [2560, 1440]), [1280, 720]);
    assert_eq!(
        guide_region([0, 0], [2560, 1440]),
        [2560, 1440],
        "a frame that did not say uses the whole"
    );
    assert_eq!(guide_region([4000, 720], [2560, 1440]), [2560, 720]);
}

#[test]
fn a_motion_vector_scale_of_none_is_one() {
    assert_eq!(scale_or_one(0.0), 1.0);
    assert_eq!(scale_or_one(-0.5), -0.5);
    assert_eq!(scale_or_one(1920.0), 1920.0);
}

#[test]
fn disabled_by_default_and_reset_does_not_request_guides() {
    assert!(!asked());
    assert_eq!(scale(), 1.0);
    assert_eq!(epoch(), 0);
    ask(Some(true));
    assert!(asked());
    assert_eq!(epoch(), 0, "no probe has passed");
    EPOCH.store(PENDING + 1, Relaxed);
    ACTIVE_SCALE.store(0.75_f32.to_bits(), Relaxed);
    suspend();
    assert!(asked(), "disabling the upscaler preserves the preference");
    assert_eq!(epoch(), 0, "stale guides cannot be reused");
    assert_eq!(ACTIVE_SCALE.load(Relaxed), 0);
    ask(None);
    assert!(!asked());
    assert_eq!(epoch(), 0);
}
