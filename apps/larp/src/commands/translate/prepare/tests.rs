use super::*;

#[test]
fn a_complete_game_folder_is_read_by_its_shader_files_only() {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("shader-files-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(dir.join("data")).unwrap();
    let file = |name: &str| {
        std::fs::write(dir.join(name), name).unwrap();
        dir.join(name)
    };
    let exe = file("game_scarlett_master.exe");
    let (b, a) = (file("b.DLL"), file("a.dll"));
    file("levels.rpf");
    file("data/deep.dll");
    // Not complete yet: read whole, as any folder.
    assert_eq!(shader_files(vec![dir.clone()]), [dir.clone()]);
    let archive = file("shaders.rpf");
    let other = dir.join("levels.rpf");
    assert_eq!(shader_files(vec![dir.clone(), other.clone()]), [exe, archive, a, b, other]);
    std::fs::remove_dir_all(dir).unwrap();
}

/// Set `LARP_TEST_GAME` to the game folder. Reads about 44 GB.
#[test]
#[ignore = "requires the game folder"]
fn the_shader_files_hold_every_container_of_the_game_folder() {
    let root = PathBuf::from(std::env::var_os("LARP_TEST_GAME").unwrap());
    let containers = |paths: &[PathBuf]| {
        let start = Instant::now();
        let mut found = std::collections::BTreeSet::new();
        let keep = |_, hash: blake3::Hash, _: &mut dyn FnMut()| {
            found.insert(*hash.as_bytes());
            Ok(())
        };
        scan(paths, keep, |_, _| {}).unwrap();
        println!("{} containers in {:?}", found.len(), start.elapsed());
        found
    };
    let files = shader_files(vec![root.clone()]);
    assert!(files.len() > 2, "not a complete game folder");
    assert_eq!(containers(&files), containers(&[root]));
}

#[test]
fn fast_requires_hardware_settings_without_creating_a_pipeline_device() {
    let unused = || -> Result<(), String> { panic!("Fast requested pipeline validation") };
    let message = "VODKA could not initialize Direct3D 12 (0x80004005).";
    let error = preparation_device(PrepareMode::Fast, || Err(message), unused).unwrap_err();
    assert_eq!(error.to_string(), message);
    assert_eq!(preparation_device(PrepareMode::Fast, || Ok(()), unused).unwrap(), None);
    for mode in [PrepareMode::Balanced, PrepareMode::Full] {
        let no_probe = || panic!("pipeline validation must select its own device");
        assert_eq!(preparation_device(mode, no_probe, || Ok(42)).unwrap(), Some(42));
        let error = preparation_device::<()>(mode, no_probe, || Err(message.into())).unwrap_err();
        assert_eq!(error.to_string(), message);
    }
}

#[test]
fn a_preparation_stalls_only_when_nothing_finishes() {
    let start = Instant::now();
    let limit = Duration::from_secs(10);
    let at = |s| start + Duration::from_secs(s);
    let mut clock = StallClock::new(start);
    assert!(!clock.stalled(1, 1, at(2), limit));
    // One long gap is the PC asleep, not a stall.
    assert!(!clock.stalled(1, 1, at(9000), limit));
    assert!(!clock.stalled(1, 1, at(9004), limit));
    assert!(!clock.stalled(2, 1, at(9008), limit));
    assert!(!clock.stalled(2, 1, at(9012), limit));
    assert!(!clock.stalled(2, 1, at(9016), limit));
    assert!(clock.stalled(2, 1, at(9020), limit));
    // No worker has a shader: the scan waits for the disk.
    for s in 0..20 {
        assert!(!clock.stalled(2, 0, at(9024 + s * 4), limit));
    }
    assert!(!clock.stalled(2, 1, at(9104), limit));
}

#[test]
fn stuck_workers_are_looked_at_during_the_scan_and_after_a_panic() {
    use std::sync::mpsc::channel;

    for panics in [false, true] {
        let queue = Queue::default();
        for n in [1, 2] {
            queue.push(vec![n], blake3::hash(&[n]), || 8, || {}).unwrap();
        }
        let stuck = queue.take(&|| (2, None)).unwrap();
        if panics {
            let failed = queue.take(&|| (2, None)).unwrap();
            let worker = std::thread::scope(|scope| {
                scope
                    .spawn(|| {
                        let _worker = Close(&queue);
                        let _working = Working(&queue, failed.0.capacity());
                        panic!("synthetic failure");
                    })
                    .join()
            });
            assert!(worker.is_err());
        }
        let (tx, rx) = channel();
        let look = std::thread::scope(|scope| {
            let q = &queue;
            scope.spawn(move || {
                q.report_status(Duration::from_millis(10), |_| {}, |look| {
                    let _ = tx.send(look);
                }, || {});
            });
            let look = rx.recv_timeout(Duration::from_secs(3));
            // Let the listener end before checking.
            drop(Close(&queue));
            lock(&queue.state).waiting.clear();
            queue.finish(stuck.0.capacity());
            look
        })
        .unwrap();
        assert_eq!((look.active, look.closed, look.aborted), (1, panics, panics));
    }
}

#[test]
fn usable_translations_do_not_hide_cache_write_failures() {
    check_cache_writes(0).unwrap();
    for failures in [1, 12, u64::MAX] {
        assert!(check_cache_writes(failures).unwrap_err().to_string().contains("write access"));
    }
}
use larp_shader::Container;

#[test]
fn completion_reports_batches_and_non_batch_final_without_ticks() {
    let mut lines = Vec::new();
    let mut stats = Stats::default();
    for _ in 0..64 {
        stats.record(None, PipelineCheck::NotRequested);
        stats.report_completion(|line| lines.push(line));
    }
    assert!(lines.is_empty());
    stats.total = Some(129);
    stats.report(|line| lines.push(line));
    for _ in 64..129 {
        stats.record(None, PipelineCheck::NotRequested);
        stats.report_completion(|line| lines.push(line));
    }
    assert_eq!(lines, ["PROGRESS 64/129", "PROGRESS 128/129", "PROGRESS 129/129"]);
}

#[test]
fn eof_between_finish_and_record_still_reports_the_final_count() {
    let queue = Queue::default();
    let mut stats = Stats::default();
    let mut lines = Vec::new();
    let mut emit = |line| lines.push(line);
    queue.push(vec![1], blake3::hash(&[1]), || 8, || {}).unwrap();
    let (job, _) = queue.take(&|| (1, None)).unwrap();
    queue.finish(job.capacity());

    // The listener can exit before the last worker acquires the stats lock.
    stats.total = Some(1);
    stats.report(&mut emit);
    drop(Close(&queue));
    queue.report_status(PROGRESS_INTERVAL, |_| unreachable!(), |_| unreachable!(), || unreachable!());
    stats.record(None, PipelineCheck::NotRequested);
    stats.report_completion(emit);
    assert_eq!(lines, ["PROGRESS 0/1", "PROGRESS 1/1"]);
}

#[test]
fn producer_error_drains_active_work_without_reporting_a_partial_total() {
    use std::sync::mpsc::channel;

    let queue = Queue::default();
    let stats = Mutex::new(Stats::default());
    let lines = Mutex::new(Vec::new());
    let emit = |line| lock(&lines).push(line);
    queue.push(vec![1], blake3::hash(&[1]), || 8, || {}).unwrap();
    let (job, _) = queue.take(&|| (1, None)).unwrap();
    let end_scan = || -> Result<()> {
        let _producer = Close(&queue);
        check_read("fixture.rpf".as_ref(), Err(std::io::ErrorKind::OutOfMemory.into()))?;
        lock(&stats).total = Some(1);
        Ok(())
    };
    assert!(end_scan().is_err());

    std::thread::scope(|scope| {
        let (tx, rx) = channel();
        let (q, s) = (&queue, &stats);
        scope.spawn(move || {
            q.report_status(Duration::from_millis(10), |_| unreachable!(), |_| {
                lock(s).report(emit);
                let _ = tx.send(());
            }, || unreachable!());
        });
        let tick = rx.recv_timeout(Duration::from_secs(3));
        queue.finish(job.capacity());
        let mut s = lock(&stats);
        s.record(None, PipelineCheck::NotRequested);
        s.report_completion(emit);
        tick.unwrap();
    });
    assert!(lock(&lines).is_empty());
}

#[test]
fn slow_tail_reports_between_batches_without_repeating_the_final_count() {
    use std::sync::mpsc::channel;

    let queue = Queue::default();
    let stats = Mutex::new(Stats::default());
    let lines = Mutex::new(Vec::new());
    let emit = |line| lock(&lines).push(line);
    let complete = |size| {
        queue.finish(size);
        let mut s = lock(&stats);
        s.record(None, PipelineCheck::Attempted(true));
        s.report_completion(emit);
    };
    for n in 0..128u8 {
        queue.push(vec![n], blake3::hash(&[n]), || 1024, || {}).unwrap();
    }
    {
        let mut s = lock(&stats);
        s.total = Some(128);
        s.report(emit);
    }
    drop(Close(&queue));
    for _ in 0..127 {
        let (job, _) = queue.take(&|| (1, None)).unwrap();
        complete(job.capacity());
    }
    let (last, _) = queue.take(&|| (1, None)).unwrap();
    assert_eq!(*lock(&lines), ["PROGRESS 0/128", "PROGRESS 64/128"]);

    let timeout = Duration::from_secs(3);
    let before_final = std::thread::scope(|scope| {
        let (tx, rx) = channel();
        let (release, resume) = channel();
        let (q, s) = (&queue, &stats);
        scope.spawn(move || {
            let mut ticks = 0;
            q.report_status(Duration::from_millis(10), |_| unreachable!(), |_| {
                ticks += 1;
                if ticks == 3 {
                    // Let the worker publish 128 before this late tick reads stats.
                    let _ = tx.send(());
                    let _ = resume.recv_timeout(timeout);
                }
                lock(s).report(emit);
            }, || unreachable!());
        });
        let observed = rx.recv_timeout(timeout);
        let snapshot = lock(&lines).clone();
        // Drain even on timeout, before asserting on the listener.
        complete(last.capacity());
        drop(Close(&queue));
        let _ = release.send(());
        observed.unwrap();
        snapshot
    });
    assert_eq!(before_final, ["PROGRESS 0/128", "PROGRESS 64/128", "PROGRESS 127/128"]);
    assert_eq!(*lock(&lines), [
        "PROGRESS 0/128", "PROGRESS 64/128", "PROGRESS 127/128", "PROGRESS 128/128",
    ]);
}

#[test]
fn worker_unwind_wakes_listener_with_an_unfinished_job() {
    use std::sync::mpsc::channel;

    let queue = Queue::default();
    queue.push(vec![1], blake3::hash(&[1]), || 8, || {}).unwrap();
    let (job, _) = queue.take(&|| (1, Some(MemoryLimit::Commit))).unwrap();
    drop(Close(&queue));
    let timeout = Duration::from_secs(3);
    std::thread::scope(|scope| {
        let (limit_tx, limit_rx) = channel();
        let (done_tx, done_rx) = channel();
        let q = &queue;
        scope.spawn(move || {
            q.report_status(Duration::from_secs(30), |line| limit_tx.send(line).unwrap(), |_| {}, || unreachable!());
            let _ = done_tx.send(());
        });
        let limit = limit_rx.recv_timeout(timeout);
        let worker = scope.spawn(|| {
            let _worker = Close(&queue);
            let _working = Working(&queue, job.capacity());
            panic!("synthetic failure before finish");
        });
        let panicked = worker.join().is_err();
        let result = done_rx.recv_timeout(timeout);
        if result.is_err() {
            // Rescue a listener that incorrectly waits for active to reach zero.
            queue.finish(job.capacity());
            drop(Close(&queue));
        }
        assert!(panicked);
        assert_eq!(limit.unwrap(), "COMPILE_LIMIT commit 1");
        result.unwrap();
    });
}

#[test]
fn ram_recovery_runs_outside_the_queue_lock_during_discovery_and_at_eof() {
    use std::sync::mpsc::channel;

    for at_eof in [false, true] {
        let queue = Queue::default();
        for n in [1, 2] {
            queue.push(vec![n], blake3::hash(&[n]), || 8, || {}).unwrap();
        }
        let first = queue.take(&|| (1, Some(MemoryLimit::Ram))).unwrap();
        if at_eof {
            drop(Close(&queue));
        }
        // At EOF recovery must not wait for the next progress tick.
        let interval = if at_eof { Duration::from_secs(60) } else { Duration::from_millis(10) };
        let (tx, rx) = channel();
        std::thread::scope(|scope| {
            scope.spawn(|| {
                queue.report_status(interval, |_| {}, |_| {}, || {
                    let _ = tx.send(queue.state.try_lock().is_ok());
                });
            });
            let unlocked = rx.recv_timeout(Duration::from_secs(3));
            queue.finish(first.0.capacity());
            let last = queue.take(&|| (2, None)).unwrap();
            queue.finish(last.0.capacity());
            drop(Close(&queue));
            assert_eq!(unlocked, Ok(true));
        });
    }
}

#[test]
fn compile_limit_reports_changes_without_any_completion() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;

    let queue = Queue::default();
    for n in [1, 2, 3] {
        queue.push(vec![n], blake3::hash(&[n]), || 3, || {}).unwrap();
    }
    // Two calls stuck in the driver, one waiting for a slot after EOF.
    let first = queue.take(&|| (3, None)).unwrap();
    let second = queue.take(&|| (3, None)).unwrap();
    drop(Close(&queue));
    let phase = AtomicUsize::new(0);
    let (tx, rx) = channel();
    std::thread::scope(|scope| {
        scope.spawn(|| queue.report_status(PROGRESS_INTERVAL, |line| tx.send(line).unwrap(), |_| {}, || {}));
        let last = scope.spawn(|| {
            let _worker = Close(&queue);
            queue.take(&|| match phase.load(Ordering::Acquire) {
                0 => (2, Some(MemoryLimit::Commit)),
                1 => (2, Some(MemoryLimit::Ram)),
                2 => (1, Some(MemoryLimit::Ram)),
                _ => (3, None),
            }).unwrap()
        });
        let mut messages = Vec::new();
        for next in 1..=4 {
            messages.push(rx.recv_timeout(Duration::from_secs(3)));
            phase.store(next, Ordering::Release);
        }
        // Always release blocked workers before checking the result.
        queue.finish(first.0.capacity());
        queue.finish(second.0.capacity());
        let job = last.join().unwrap();
        queue.finish(job.0.capacity());
        assert_eq!(job.0, [3]);
        let lines: Vec<_> = messages.into_iter().map(|message| message.unwrap()).collect();
        assert_eq!(lines, [
            "COMPILE_LIMIT commit 2", "COMPILE_LIMIT ram 2", "COMPILE_LIMIT ram 1", "COMPILE_LIMIT none 0",
        ]);
    });
    assert!(rx.try_recv().is_err());
    assert_eq!(lock(&queue.state).active, 0);
}

#[test]
fn preparation_resolves_the_game_profile_without_creating_it() -> std::io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("vodka-prep-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let cfg = larp_core::Config {
        game_dir: Some(dir.clone()),
        data_dir: dir.join("data"),
        ..Default::default()
    };
    let manifest = dir.join("MicrosoftGame.config");
    std::fs::write(&manifest, "<Game><TitleId>00ab4321</TitleId></Game>")?;
    let expected = cfg.data_dir.join("00AB4321/settings.ini");
    assert_eq!(settings_path(&cfg, std::slice::from_ref(&dir)), expected);
    assert_eq!(settings_path(&cfg, &[dir.join("archive.rpf")]), expected);
    std::fs::remove_file(manifest)?;
    assert_eq!(settings_path(&cfg, &[]), cfg.data_dir.join("00000000/settings.ini"));
    assert!(!cfg.data_dir.exists());
    std::fs::remove_dir(dir)
}

#[test]
fn pipeline_counts_separate_failures_from_skips() {
    use PipelineCheck::*;
    let mut s = Stats::default();
    for check in [NotRequested, Attempted(false), Attempted(true), UnsupportedMesh, Attempted(true)] {
        s.record(None, check);
    }
    assert_eq!((s.pipelines, s.failed_pipelines, s.skipped), (2, 1, 0));
    assert_eq!((s.done, s.unsupported_mesh), (5, 1));
}

#[test]
fn unsupported_mesh_is_prepared_but_failed_translation_is_skipped() {
    let mut s = Stats::default();
    let check = PrepareMode::Full.check_resolved(HwStage::Ms, false, Some(false), || unreachable!());
    s.record(None, check);
    s.record(Some(("bad shader", blake3::hash(b"bad"))), PipelineCheck::NotRequested);
    assert!(s.skipped_reasons.lines()[0].starts_with("skipped      1 x bad shader ("));
    assert_eq!((s.done, s.done - s.skipped, s.skipped), (2, 1, 1));
    assert_eq!((s.unsupported_mesh, s.pipelines, s.failed_pipelines), (1, 0, 0));
}

#[test]
fn supported_or_unknown_mesh_and_non_mesh_stages_still_reach_the_driver() {
    let mut s = Stats::default();
    for stage in [HwStage::Cs, HwStage::Ps, HwStage::Vs] {
        s.record(None, PrepareMode::Full.check_resolved(stage, false, Some(false), || true));
    }
    s.record(None, PrepareMode::Full.check_resolved(HwStage::Ms, false, Some(true), || true));
    s.record(None, PrepareMode::Full.check_resolved(HwStage::Ms, false, None, || false));
    assert_eq!((s.pipelines, s.failed_pipelines, s.unsupported_mesh, s.skipped), (4, 1, 0, 0));
}

#[test]
fn resolved_replacement_stage_obeys_mode_before_mesh_support() {
    use PrepareMode::*;
    let check = |mode: PrepareMode, drawn| {
        mode.check_resolved(HwStage::Ms, drawn, Some(false), || unreachable!())
    };
    assert!(matches!(check(Fast, true), PipelineCheck::NotRequested));
    assert!(matches!(check(Balanced, false), PipelineCheck::NotRequested));
    assert!(matches!(check(Balanced, true), PipelineCheck::UnsupportedMesh));
    assert!(matches!(check(Full, false), PipelineCheck::UnsupportedMesh));
}

#[test]
fn modes_select_only_the_requested_host_work() {
    use PrepareMode::*;
    assert!(!Fast.wants_pipeline(HwStage::Cs, true));
    assert!(Balanced.wants_pipeline(HwStage::Cs, false));
    assert!(Balanced.wants_pipeline(HwStage::Vs, true));
    assert!(!Balanced.wants_pipeline(HwStage::Vs, false));
    assert!(!Balanced.wants_pipeline(HwStage::Ms, false));
    assert!(Full.wants_pipeline(HwStage::Ms, false));
}

#[test]
fn legacy_flags_and_mode_selection_are_unambiguous() {
    use clap::Parser;
    let parse = |args: &[&str]| {
        crate::Cli::try_parse_from(
            ["vodka", "prepare-shaders"]
                .into_iter()
                .chain(args.iter().copied()),
        )
    };
    assert!(parse(&[]).is_ok());
    assert!(parse(&["--pipelines"]).is_ok());
    for mode in ["fast", "balanced", "full"] {
        assert!(parse(&["--prepare-mode", mode, "--jobs", "8"]).is_ok());
    }
    assert!(parse(&["--prepare-mode", "unknown"]).is_err());
    assert!(parse(&["--prepare-mode", "fast", "--pipelines"]).is_err());
}

#[test]
fn unreadable_files_are_skipped_but_allocation_failure_stops_preparation() {
    use std::io::{Error, ErrorKind};

    let path = std::path::Path::new("large.rpf");
    check_read(path, Err(Error::from(ErrorKind::PermissionDenied))).unwrap();
    let err = check_read(path, Err(Error::from(ErrorKind::OutOfMemory))).unwrap_err();
    assert!(err.to_string().contains("large.rpf"));
    assert_eq!(err.downcast_ref::<Error>().unwrap().kind(), ErrorKind::OutOfMemory);
}

#[test]
fn scan_stops_at_the_first_rejected_job_for_small_and_windowed_files() -> std::io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("vodka-stop-{}-{nonce}", std::process::id()));
    for offset in [0, (1 << 20) - 2] {
        let mut data = vec![0; offset];
        for id in 1..=2 {
            let mut shader = [0u8; 32];
            shader[..4].copy_from_slice(b"DXBC");
            shader[4] = id;
            shader[24] = 32;
            data.extend(shader);
        }
        std::fs::write(&path, data)?;
        let mut ids = Vec::new();
        let result = scan(
            std::slice::from_ref(&path),
            |bytes, _, _| {
                ids.push(bytes[4]);
                anyhow::bail!("queue closed")
            },
            |_, _| {},
        );
        std::fs::remove_file(&path)?;
        assert_eq!(result.unwrap_err().to_string(), "queue closed");
        assert_eq!(ids, [1]);
    }
    Ok(())
}

#[test]
fn scan_submits_each_distinct_container_once() -> std::io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("vodka-scan-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&root)?;
    let mut shader = [0u8; 32];
    shader[..4].copy_from_slice(b"DXBC");
    shader[24] = 32;
    let first = root.join("first");
    let other = root.join("other");
    let copy = root.join("copy");
    std::fs::write(&first, shader)?;
    std::fs::write(&other, b"invalid DXBC")?;
    std::fs::write(&copy, [shader, shader].concat())?;

    let paths = [first.clone(), other.clone(), copy.clone()];
    let mut prepared = Vec::new();
    let (n, _) = scan(
        &paths,
        |bytes, _, _| {
            prepared.push(bytes);
            Ok(())
        },
        |_, _| {},
    )
    .unwrap();
    assert_eq!(n, 1);
    assert_eq!(prepared, [shader]);
    std::fs::remove_file(first)?;
    std::fs::remove_file(other)?;
    std::fs::remove_file(copy)?;
    std::fs::remove_dir(root)
}

#[test]
fn scan_finds_packed_shaders_in_nested_files() -> std::io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let root =
        std::env::temp_dir().join(format!("vodka-packed-{}-{nonce}", std::process::id()));
    let dir = root.join("nested");
    std::fs::create_dir_all(&dir)?;
    let path = dir.join("archive");
    // A raw deflate stream containing a 32-byte DXBC header with no parts.
    let archive = b"SGD5\x00\x32\x17\0\0\0\xe7\xdc\x0d\0\x17\0\0\0\x20\0\0\0\x73\x89\x70\x72\x66\xc0\x02\x14\xa0\x34\x00";
    std::fs::write(&path, archive)?;
    let paths = [root.clone()];
    let mut prepared = Vec::new();
    assert_eq!(
        scan(
            &paths,
            |bytes, _, _| {
                prepared.push(bytes);
                Ok(())
            },
            |_, _| {}
        )
        .unwrap()
        .0,
        1
    );
    assert_eq!(prepared.len(), 1);
    assert_eq!(Container::parse(&prepared[0]).unwrap().size, 32);
    std::fs::remove_file(path)?;
    std::fs::remove_dir(dir)?;
    std::fs::remove_dir(root)
}

#[test]
fn empty_scan_ends_immediately() {
    let (count, _) = scan(&[], |_, _, _| unreachable!(), |_, _| unreachable!()).unwrap();
    assert_eq!(count, 0);
}

#[test]
fn fast_keeps_every_thread_and_pipeline_modes_follow_the_compile_budget() {
    let throttled = |max: usize| (max / 4, Some(MemoryLimit::Commit));
    assert_eq!(worker_budget(false, 24, |_| -> (usize, Option<MemoryLimit>) { unreachable!() }), (24, None));
    assert_eq!(worker_budget(true, 24, throttled), (6, Some(MemoryLimit::Commit)));
    assert_eq!(worker_budget(true, 8, |max| (max, None)), (8, None));
}

#[test]
fn media_files_are_passed_over_and_archives_without_extension_are_read() -> std::io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("vodka-skip-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&root)?;
    for (name, id) in [("movie.bik", 1), ("tex.dds", 2), ("notes.TXT", 3), ("x64a.rpf", 4), ("archive", 5), ("game.exe", 6)] {
        std::fs::write(root.join(name), dxbc_fixture(id))?;
    }
    let mut ids = Vec::new();
    let (n, _) = scan(
        std::slice::from_ref(&root),
        |bytes, _, _| {
            ids.push(bytes[4]);
            Ok(())
        },
        |_, _| {},
    )
    .unwrap();
    std::fs::remove_dir_all(root)?;
    ids.sort_unstable();
    assert_eq!((n, ids), (3, vec![4, 5, 6]));
    Ok(())
}

#[test]
fn parallel_scan_submits_what_a_single_reader_does_in_the_same_order() -> std::io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("vodka-par-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&root)?;
    let paths: Vec<PathBuf> = (0..24u8)
        .map(|i| {
            let path = root.join(format!("{i:02}.rpf"));
            let data: Vec<u8> = (0..(i % 5) + 1).flat_map(|j| dxbc_fixture((i * 7 + j * 3) % 31)).collect();
            std::fs::write(&path, data).map(|()| path)
        })
        .collect::<std::io::Result<_>>()?;
    let run = |readers| {
        let mut submitted = Vec::new();
        let (n, _) = scan_files(paths.iter().cloned(), readers, Duration::ZERO, |bytes, hash, _| {
            assert_eq!(hash, blake3::hash(&bytes));
            submitted.push(bytes[4]);
            Ok(())
        }, |_, _| {})
        .unwrap();
        assert_eq!(n, submitted.len());
        submitted
    };
    let single = run(1);
    assert_eq!(single.iter().collect::<HashSet<_>>().len(), single.len(), "each distinct container once");
    for readers in [2, 4] {
        assert_eq!(run(readers), single, "{readers} readers");
    }
    std::fs::remove_dir_all(root)
}

#[test]
fn oversized_job_runs_alone_and_eof_drains_pending_work() {
    let q = Queue::default();
    std::thread::scope(|scope| {
        let _producer = Close(&q);
        scope.spawn(|| {
            let _worker = Close(&q);
            let mut sizes = Vec::new();
            while let Some((bytes, hash)) = q.take(&|| (1, None)) {
                assert_eq!(hash, blake3::hash(&bytes));
                sizes.push(bytes.len());
                let s = lock(&q.state);
                assert!(s.bytes <= 100 || (s.bytes == bytes.len() && s.waiting.is_empty()));
                drop(s);
                q.finish(bytes.len());
            }
            assert_eq!(sizes, [40, 40, 40, 10, 200, 5]);
        });
        for size in [40, 40, 40, 10, 200, 5] {
            let bytes = vec![0; size];
            let hash = blake3::hash(&bytes);
            q.push(bytes, hash, || 100, || {}).unwrap();
        }
    });
    assert_eq!(lock(&q.state).bytes, 0);
}

#[test]
fn a_stopped_worker_releases_a_blocked_producer() {
    let q = Queue::default();
    q.push(vec![0; 32], blake3::hash(&[]), || 32, || {}).unwrap();
    std::thread::scope(|scope| {
        let blocked = scope.spawn(|| q.push(vec![0; 32], blake3::hash(&[]), || 32, || {}));
        drop(Close(&q));
        assert!(blocked.join().unwrap().is_err());
    });
}

#[test]
fn a_throttled_worker_notices_more_memory_without_another_push_or_completion() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;

    let queue = Queue::default();
    for n in [1, 2] {
        queue.push(vec![n], blake3::hash(&[n]), || 2, || {}).unwrap();
    }
    let first = queue.take(&|| (1, Some(MemoryLimit::Commit))).unwrap();
    drop(Close(&queue)); // No more pushes or EOF notifications.
    let slots = AtomicUsize::new(1);
    let (checked_tx, checked_rx) = channel();
    let (taken_tx, taken_rx) = channel();
    std::thread::scope(|scope| {
        let queue = &queue;
        let slots = &slots;
        scope.spawn(move || {
            let job = queue
                .take(&|| {
                    let n = slots.load(Ordering::Acquire);
                    if n == 1 {
                        let _ = checked_tx.send(());
                    }
                    (n, (n == 1).then_some(MemoryLimit::Commit))
                })
                .unwrap();
            queue.finish(job.0.capacity());
            let _ = taken_tx.send(job.0);
        });
        let checked = checked_rx.recv_timeout(Duration::from_secs(5));
        slots.store(2, Ordering::Release);
        let result = taken_rx.recv_timeout(Duration::from_secs(3));
        // Release even an indefinitely parked worker before asserting.
        queue.finish(first.0.capacity());
        checked.unwrap();
        assert_eq!(result.unwrap(), [2]);
    });
    let state = lock(&queue.state);
    assert_eq!((state.bytes, state.active, state.limit), (0, 0, None));
}

#[test]
fn workers_drain_queue_when_memory_limits_change() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    let q = Queue::default();
    let count = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let _producer = Close(&q);
        for _ in 0..4 {
            scope.spawn(|| {
                let _worker = Close(&q);
                while let Some((bytes, _)) = q.take(&|| (count.load(Ordering::Relaxed) % 4, None)) {
                    count.fetch_add(1, Ordering::Relaxed);
                    q.finish(bytes.len());
                }
            });
        }
        for _ in 0..1000 {
            q.push(vec![0; 8], blake3::hash(&[]), || 64, || {}).unwrap();
        }
    });
    assert_eq!(count.into_inner(), 1000);
}

fn dxbc_fixture(id: u8) -> [u8; 32] {
    let mut shader = [0u8; 32];
    shader[..4].copy_from_slice(b"DXBC");
    shader[4] = id;
    shader[24] = 32;
    shader
}

fn parse_scan_progress(line: &str) -> Option<(usize, usize, usize)> {
    let rest = line
        .strip_prefix("containers   scanning for shaders (files scanned: ")?
        .strip_suffix(')')?;
    let (files, rest) = rest.split_once(", unique shaders: ")?;
    let (unique, processed) = rest.split_once(", processed: ")?;
    Some((files.parse().ok()?, unique.parse().ok()?, processed.parse().ok()?))
}

#[test]
fn blocked_push_reevaluates_byte_budget_without_notification_and_keeps_oversized_item() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;

    assert_eq!(byte_budget(1), MAX_BYTES / 8);
    assert_eq!(byte_budget(2), MAX_BYTES / 8);
    assert_eq!(byte_budget(3), MAX_BYTES);

    let queue = Queue::default();
    queue.push(vec![1; 64], blake3::hash(&[1]), || 128, || {}).unwrap();

    let limit = AtomicUsize::new(32);
    let (waited_tx, waited_rx) = channel();
    let (pushed_tx, pushed_rx) = channel();
    std::thread::scope(|scope| {
        let queue = &queue;
        let limit = &limit;
        scope.spawn(move || {
            let mut signaled = false;
            let result = queue.push_with(
                vec![2; 16],
                blake3::hash(&[2]),
                || limit.load(Ordering::Acquire),
                Duration::from_millis(10),
                || {
                    if !signaled {
                        signaled = true;
                        let _ = waited_tx.send(());
                    }
                },
            );
            let _ = pushed_tx.send(result);
        });
        let waited = waited_rx.recv_timeout(Duration::from_secs(3));
        let still_blocked = pushed_rx.try_recv().is_err();
        // Recover byte budget without completing any job or notifying space.
        limit.store(128, Ordering::Release);
        let pushed = pushed_rx.recv_timeout(Duration::from_secs(3));
        if waited.is_err() || pushed.is_err() {
            drop(Close(queue));
        }
        waited.unwrap();
        assert!(still_blocked);
        pushed.unwrap().unwrap();
    });
    assert_eq!(lock(&queue.state).bytes, 80);

    for expected in [64, 16] {
        let job = queue.take(&|| (2, None)).unwrap();
        assert_eq!(job.0.len(), expected);
        queue.finish(job.0.capacity());
    }
    assert_eq!(lock(&queue.state).bytes, 0);

    // An empty queue admits a single oversized item immediately without polling.
    let limit_calls = AtomicUsize::new(0);
    let wait_calls = AtomicUsize::new(0);
    queue
        .push_with(
            vec![3; 200],
            blake3::hash(&[3]),
            || {
                limit_calls.fetch_add(1, Ordering::Relaxed);
                32
            },
            Duration::from_secs(60),
            || {
                wait_calls.fetch_add(1, Ordering::Relaxed);
            },
        )
        .unwrap();
    assert_eq!(limit_calls.load(Ordering::Relaxed), 0);
    assert_eq!(wait_calls.load(Ordering::Relaxed), 0);
    assert_eq!(lock(&queue.state).bytes, 200);
    let oversized = queue.take(&|| (1, None)).unwrap();
    assert_eq!(oversized.0.len(), 200);
    queue.finish(oversized.0.capacity());
    assert_eq!(lock(&queue.state).bytes, 0);
}

#[test]
fn blocked_scan_reports_worker_progress_and_stops_at_eof() -> std::io::Result<()> {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{TryRecvError, channel};

    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let path =
        std::env::temp_dir().join(format!("vodka-progress-{}-{nonce}", std::process::id()));
    let mut data = Vec::new();
    for id in 1..=4 {
        data.extend_from_slice(&dxbc_fixture(id));
    }
    std::fs::write(&path, data)?;

    let queue = Queue::default();
    let stats = Mutex::new(Stats::default());
    let saw_report_after_eof = AtomicBool::new(false);
    let (blocked_tx, blocked_rx) = channel();
    let (report_tx, report_rx) = channel();
    let mut lines = Vec::new();

    let (blocked, saw_first, saw_second, total_before_eof, disconnected, scan_result) =
        std::thread::scope(|scope| {
            let queue = &queue;
            let stats = &stats;
            let saw_report_after_eof = &saw_report_after_eof;
            let path = &path;
            let scanner = scope.spawn(move || {
                let mut submitted = 0usize;
                let mut signaled = false;
                let mut reporter = ScanReporter::new(|line| {
                    let _ = report_tx.send(line);
                });
                let result = scan_with_interval(
                    std::slice::from_ref(path),
                    Duration::from_millis(10),
                    |bytes, hash, on_wait| {
                        submitted += 1;
                        let cap = if submitted < 4 { 1024 } else { 32 };
                        queue.push_with(
                            bytes,
                            hash,
                            || {
                                if cap == 32 && !signaled {
                                    signaled = true;
                                    let _ = blocked_tx.send(());
                                }
                                cap
                            },
                            Duration::from_millis(10),
                            on_wait,
                        )
                    },
                    |files, unique| {
                        let s = lock(stats);
                        if s.total.is_some() {
                            saw_report_after_eof.store(true, Ordering::Release);
                        }
                        reporter.report(files, unique, s.done);
                    },
                );
                if let Ok((total, _)) = &result {
                    lock(stats).total = Some(*total);
                }
                drop(Close(queue));
                result
            });

            let wait_for_processed = |want: usize, lines: &mut Vec<String>| -> bool {
                let deadline = Instant::now() + Duration::from_secs(3);
                while let Some(remaining) = deadline.checked_duration_since(Instant::now()) {
                    match report_rx.recv_timeout(remaining) {
                        Ok(line) => {
                            let matched = parse_scan_progress(&line) == Some((1, 4, want));
                            lines.push(line);
                            if matched {
                                return true;
                            }
                        }
                        Err(_) => return false,
                    }
                }
                false
            };

            let blocked = blocked_rx.recv_timeout(Duration::from_secs(3));
            let mut saw_first = false;
            let mut saw_second = false;
            let mut total_before_eof = None;
            if blocked.is_ok() {
                // Finish two jobs while the fourth stays blocked on the 32-byte cap.
                let first = queue.take(&|| (4, None)).unwrap();
                queue.finish(first.0.capacity());
                lock(stats).done += 1;
                saw_first = wait_for_processed(1, &mut lines);

                let second = queue.take(&|| (4, None)).unwrap();
                queue.finish(second.0.capacity());
                lock(stats).done += 1;
                saw_second = wait_for_processed(2, &mut lines);
                total_before_eof = lock(stats).total;

                // Draining the third item lets the fourth enter and scan reach EOF.
                while let Some(job) = queue.take(&|| (4, None)) {
                    queue.finish(job.0.capacity());
                    lock(stats).done += 1;
                }
            } else {
                drop(Close(queue));
            }
            let scan_result = scanner.join().unwrap();
            while let Ok(line) = report_rx.try_recv() {
                lines.push(line);
            }
            let disconnected = matches!(report_rx.try_recv(), Err(TryRecvError::Disconnected));
            (blocked, saw_first, saw_second, total_before_eof, disconnected, scan_result)
        });

    let _ = std::fs::remove_file(&path);
    blocked.unwrap();
    assert!(saw_first, "expected processed: 1 while push blocked; got {lines:?}");
    assert!(saw_second, "expected processed: 2 while push blocked; got {lines:?}");
    assert_eq!(total_before_eof, None);
    assert!(disconnected);
    assert!(!saw_report_after_eof.load(Ordering::Acquire));
    assert_eq!(scan_result.unwrap().0, 4);
    assert_eq!(lock(&stats).done, 4);
    assert_eq!(lock(&stats).total, Some(4));
    assert_eq!(lock(&queue.state).bytes, 0);

    let parsed: Vec<_> = lines
        .iter()
        .map(|line| parse_scan_progress(line).expect("launcher-compatible scan progress line"))
        .collect();
    assert!(!parsed.is_empty());
    for pair in parsed.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        assert!(a.0 <= b.0 && a.1 <= b.1 && a.2 <= b.2, "counters regressed: {parsed:?}");
        assert_ne!(a, b, "duplicate scan progress report: {parsed:?}");
    }
    assert!(parsed.iter().all(|&(_, unique, processed)| processed <= unique));
    Ok(())
}

#[test]
fn blocked_scan_stops_reporting_on_worker_abort() -> std::io::Result<()> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::mpsc::channel;

    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let path =
        std::env::temp_dir().join(format!("vodka-abort-{}-{nonce}", std::process::id()));
    let mut data = Vec::new();
    for id in 1..=3 {
        data.extend_from_slice(&dxbc_fixture(id));
    }
    std::fs::write(&path, data)?;

    let queue = Queue::default();
    let submitted = AtomicUsize::new(0);
    let (blocked_tx, blocked_rx) = channel();
    let reports = Mutex::new(Vec::new());

    let (blocked, before_abort, scan_result) = std::thread::scope(|scope| {
        let queue = &queue;
        let submitted = &submitted;
        let reports = &reports;
        let path = &path;
        let scanner = scope.spawn(move || {
            let mut signaled = false;
            let mut reporter = ScanReporter::new(|line| lock(reports).push(line));
            scan_with_interval(
                std::slice::from_ref(path),
                Duration::ZERO,
                |bytes, hash, on_wait| {
                    let n = submitted.fetch_add(1, Ordering::AcqRel) + 1;
                    queue.push_with(
                        bytes,
                        hash,
                        || {
                            if n == 2 && !signaled {
                                signaled = true;
                                let _ = blocked_tx.send(());
                            }
                            32
                        },
                        Duration::from_secs(60),
                        on_wait,
                    )
                },
                |files, unique| reporter.report(files, unique, 0),
            )
        });

        let blocked = blocked_rx.recv_timeout(Duration::from_secs(3));
        let before_abort = lock(reports).len();
        // Simulate a failed worker closing the queue while the producer is blocked.
        drop(Close(queue));
        let scan_result = scanner.join().unwrap();
        (blocked, before_abort, scan_result)
    });

    let _ = std::fs::remove_file(&path);
    blocked.unwrap();
    assert_eq!(before_abort, 1);
    assert_eq!(
        scan_result.unwrap_err().to_string(),
        "shader worker exited during discovery"
    );
    assert_eq!(submitted.load(Ordering::Acquire), 2);
    assert_eq!(lock(&reports).len(), before_abort);
    Ok(())
}
