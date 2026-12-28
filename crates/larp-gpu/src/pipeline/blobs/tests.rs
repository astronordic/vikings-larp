use super::*;

#[test]
fn a_creation_with_no_memory_is_tried_again_and_any_other_failure_is_not() {
    use std::cell::{Cell, RefCell};
    use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
    let run = |fail: u32, code: windows::core::HRESULT| {
        let (tries, waits) = (Cell::new(0), RefCell::new(Vec::new()));
        let made = with_memory(
            || {
                tries.set(tries.get() + 1);
                if tries.get() <= fail { Err(code.into()) } else { Ok(()) }
            },
            |d| waits.borrow_mut().push(d),
        );
        (made.map_err(|e| e.code()), tries.get(), waits.into_inner())
    };
    assert_eq!(run(0, E_OUTOFMEMORY), (Ok(()), 1, vec![]));
    assert_eq!(run(2, E_OUTOFMEMORY), (Ok(()), 3, MEMORY_WAITS[..2].to_vec()));
    assert_eq!(run(9, E_OUTOFMEMORY), (Err(E_OUTOFMEMORY), 4, MEMORY_WAITS.to_vec()));
    assert_eq!(run(1, E_INVALIDARG), (Err(E_INVALIDARG), 1, vec![]));
}

#[test]
fn idle_loads_never_compile_on_miss_damage_refusal_or_demand() {
    let valid = || [header(b"blob").as_slice(), b"blob"].concat();
    let mut left = 8;
    for entry in [None, Some(vec![0; HEADER + 4]), Some(valid())] {
        cached_only(&mut left, || true, || {
            let (made, passed) = unless_on_disk(false, || {
                hydrate(CACHE_ONLY.get().unwrap(), |_| entry, |payload| {
                    assert_eq!(payload, b"blob");
                    Err::<(), _>(windows::Win32::Foundation::E_FAIL.into())
                })
            });
            assert!(passed && made.is_err());
            on_demand(|| assert!(CACHE_ONLY.get().is_none()));
        });
        assert!(CACHE_ONLY.get().is_none());
    }
    assert_eq!(left, 4);
    cached_only(&mut left, || false, || {
        let (_, passed) = unless_on_disk(false, || {
            hydrate::<()>(CACHE_ONLY.get().unwrap(), |_| panic!("busy"), |_| unreachable!())
        });
        assert!(passed);
    });
    cached_only(&mut left, || true, || {
        let loaded = hydrate(CACHE_ONLY.get().unwrap(), |limit| {
            assert_eq!(limit, 4);
            Some(valid())
        }, |payload| Ok(payload.len()));
        assert_eq!(loaded.unwrap(), 4);
    });
    assert_eq!(left, 0);
}

#[test]
fn cache_summary_reads_cumulative_counters_without_resetting() {
    let counts = Counts::new();
    counts.absent.store(2, Relaxed);
    counts.damaged.store(1, Relaxed);
    counts.written.store(3, Relaxed);
    counts.queue.store(1, Relaxed);
    counts.write_failed.store(1, Relaxed);
    counts.blob_failed.store(2, Relaxed);
    counts.no_room.store(1, Relaxed);
    let refused = Mutex::new(BTreeMap::from([(0x8007_0057_u32 as i32, 1), (0x887A_0021_u32 as i32, 2)]));

    let first = counts.cache_summary((1200, 3, 1), 3806, 4, &refused);
    let again = counts.cache_summary((1200, 3, 1), 3806, 4, &refused);
    assert_eq!(first, again);
    assert_eq!(
        first,
        CacheSummary {
            shader_hits: 1200,
            shader_misses: 3,
            shader_store_failures: 1,
            loaded_with_blob: 3806,
            made_without: 4,
            no_entry: 2,
            damaged: 1,
            refused: 3,
            written: 3,
            pending_writes: 1,
            write_failed: 1,
            no_blob_from_host: 2,
            not_kept_no_room: 1,
        }
    );
    assert_eq!(refused.lock().unwrap().len(), 2);

    counts.written.store(4, Relaxed);
    counts.queue.store(0, Relaxed);
    *refused.lock().unwrap().entry(0x887A_0020_u32 as i32).or_default() += 1;
    let after_second_batch = counts.cache_summary((1850, 5, 2), 6035, 6, &refused);
    assert_eq!(after_second_batch.loaded_with_blob, 6035);
    assert_eq!(after_second_batch.made_without, 6);
    assert_eq!(after_second_batch.shader_hits, 1850);
    assert_eq!(after_second_batch.shader_misses, 5);
    assert_eq!(after_second_batch.shader_store_failures, 2);
    assert_eq!(after_second_batch.refused, 4);
    assert_eq!(after_second_batch.written, 4);
    assert_eq!(after_second_batch.pending_writes, 0);
    assert_eq!(refused.lock().unwrap().len(), 3);
}

#[test]
fn stalled_driver_snapshot_is_bounded_and_never_waits_for_the_registry() {
    let calls = Mutex::new((0..6).map(|i| (i, "make", format!("key-{i}"), 0)).collect());
    let held = calls.lock().unwrap();
    assert_eq!(stall_snapshot(&calls), "pipeline calls unavailable");
    drop(held);
    let note = stall_snapshot(&calls);
    assert!(note.contains("key-3") && !note.contains("key-4") && note.ends_with("2 more"));
}

#[test]
fn only_graphics_and_mesh_record_warm_manifest_names() {
    let _ = take_last_name();
    for kind in ["graphics", "mesh", "compute"] {
        let (skipped, passed) = unless_on_disk(false, || pass_over_if_on_disk(kind, "name"));
        assert!(!skipped && !passed);
        assert_eq!(take_last_name().as_deref(), (kind != "compute").then_some("name"));
    }
}

#[test]
fn scan_uses_metadata_and_load_validates_payload() -> std::io::Result<()> {
    let root = std::env::temp_dir().join(format!("larp-blob-scan-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    let name = "01000000000000000000000000000000";
    let key = parse_hex(name).unwrap();
    let path = path_of(&root, name);
    let other = "02000000000000000000000000000000";
    let other_key = parse_hex(other).unwrap();
    let other_path = path_of(&root, other);
    std::fs::create_dir(path.parent().unwrap())?;
    std::fs::create_dir(other_path.parent().unwrap())?;
    std::fs::write(&path, [0u8; HEADER + 1])?;
    std::fs::write(&other_path, [0u8; HEADER])?;
    let index = DiskIndex::scan(&root);
    assert!(index.contains(&key));
    assert!(!index.contains(&other_key));
    assert!(validated_payload(&std::fs::read(&path)?).is_none());

    index.remove(&key);
    write(&root, &index, name, b"repaired", true);
    assert!(index.contains(&key));
    let mut bytes = std::fs::read(&path)?;
    assert_eq!(validated_payload(&bytes), Some(b"repaired".as_slice()));
    bytes[HEADER] ^= 1;
    assert!(validated_payload(&bytes).is_none());

    std::fs::remove_file(&path)?;
    std::fs::remove_dir(path.parent().unwrap())?;
    write(&root, &index, name, b"recreated directory", false);
    assert_eq!(
        validated_payload(&std::fs::read(&path)?),
        Some(b"recreated directory".as_slice())
    );
    std::fs::remove_file(&path)?;
    std::fs::remove_file(&other_path)?;
    std::fs::remove_dir(path.parent().unwrap())?;
    std::fs::remove_dir(other_path.parent().unwrap())?;
    std::fs::remove_dir(root)
}

#[test]
fn flush_waits_for_writes_on_every_shard() -> std::io::Result<()> {
    let root = std::env::temp_dir().join(format!("larp-blob-writers-{}", std::process::id()));
    std::fs::create_dir(&root)?;
    use_pipeline_cache(root.clone());
    let dir = entries().expect("pipeline cache has an entries directory");
    assert!(dir.starts_with(&root));

    let keys: Vec<_> = (0..32).map(|i| format!("{i:032x}")).collect();
    for name in &keys {
        queue(name, Arc::from(name.as_bytes()), false);
    }
    let last = &keys[0];
    queue(last, Arc::from(b"replacement".as_slice()), true);
    // One wait gives up after two seconds, which a busy disk can take longer than.
    let started = Instant::now();
    while COUNTS.queue.load(Acquire) > 0 && started.elapsed() < Duration::from_secs(60) {
        end();
    }

    assert_eq!(COUNTS.queue.load(Acquire), 0);
    for name in &keys {
        let path = path_of(dir, name);
        let bytes = std::fs::read(&path)?;
        let expected = if name == last {
            b"replacement".as_slice()
        } else {
            name.as_bytes()
        };
        assert_eq!(validated_payload(&bytes), Some(expected));
        assert!(on_disk(name));
        assert!(valid_payload(name));
        if name == last {
            // A stale index entry or a file with the right length is not enough.
            let mut damaged = bytes;
            damaged[HEADER] ^= 1;
            std::fs::write(&path, damaged)?;
            assert!(!valid_payload(name));
            assert!(!path.exists(), "a damaged entry is taken away");
            std::fs::write(&path, b"short")?;
            assert!(!valid_payload(name));
            assert!(!path.exists());
        } else {
            std::fs::remove_file(path)?;
        }
        assert!(!valid_payload(name));
    }
    std::fs::remove_dir(dir.join("00"))?;
    std::fs::remove_dir(dir)?;
    std::fs::remove_dir(root)
}

/// A pipeline for a test's `create` to give back, of the software device.
fn software_pipeline() -> windows::core::Result<ID3D12PipelineState> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    use windows::core::s;
    let code = crate::host::compile("[numthreads(1, 1, 1)] void main() {}", s!("main"), s!("cs_5_0"))?;
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a private software adapter, a live typed out-parameter, and a
    // description of what lives through the call.
    unsafe {
        let adapter = CreateDXGIFactory1::<IDXGIFactory4>()?.EnumWarpAdapter::<IDXGIAdapter>()?;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device)?;
        let device = device.expect("a device");
        let root = crate::host::root_signature_from_params(&device, &[])?;
        device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
            ..Default::default()
        })
    }
}

#[test]
fn a_copy_is_read_in_place_of_its_file_until_the_host_refuses_it() {
    // In a process of its own: the folder and the switch are read once.
    const CHILD: &str = "LARP_TEST_BLOB_COPIES";
    const NAME: &str = "0123456789abcdef0123456789abcdef";
    const SMALL: &str = "1123456789abcdef0123456789abcdef";
    if let Ok(root) = std::env::var(CHILD) {
        let on = std::env::var_os("LARP_PACKFILE_CACHE").is_none();
        use_pipeline_cache(root.into());
        let dir = entries().unwrap();
        for (name, blob) in [(NAME, b"compiled".as_slice()), (SMALL, b"x")] {
            write(dir, disk_index(dir), name, blob, false);
            let Found::Blob(blob) = read(name) else { panic!("in its file") };
            if let Some(copies) = copies() {
                copies.add(name, &blob);
            }
        }
        assert_eq!(copies().is_some(), on);
        assert!(read_for_hydration(copies(), dir, NAME, 7).is_none(), "over the limit");
        std::fs::remove_file(path_of(dir, NAME)).unwrap();
        assert_eq!(matches!(read(NAME), Found::Blob(blob) if *blob == *b"compiled"), on);
        if on {
            // A power cut took the file, or left it at its length with
            // nothing in it: a load of the copy writes it again.
            let pso = software_pipeline().unwrap();
            for left in [None, Some([0u8; HEADER + 8])] {
                if let Some(zeros) = left {
                    std::fs::write(path_of(dir, NAME), zeros).unwrap();
                }
                assert!(!valid_payload(NAME));
                // As the next start scans the folder.
                if !path_of(dir, NAME).exists() {
                    disk_index(dir).remove(&parse_hex(NAME).unwrap());
                }
                pipeline(NAME, "compute", |attempt| {
                    assert_eq!(attempt.cached, Some(b"compiled".as_slice()));
                    Ok(pso.clone())
                })
                .unwrap();
                end();
                assert!(on_disk(NAME) && valid_payload(NAME), "{left:?}");
            }
            std::fs::remove_file(path_of(dir, NAME)).unwrap();
        }
        startup_drained();
        end();
        assert_eq!(dir.join("blobs.data").exists(), on);
        let hydrated = read_for_hydration(copies(), dir, NAME, 8);
        assert_eq!(hydrated.as_deref().and_then(validated_payload), on.then_some(b"compiled".as_slice()));
        // Refused: neither the copy nor the index gives it again.
        let attempts = std::cell::RefCell::new(Vec::new());
        let made = pipeline(NAME, "compute", |attempt| {
            attempts.borrow_mut().push(attempt.cached.map(<[u8]>::to_vec));
            Err(windows::Win32::Foundation::E_INVALIDARG.into())
        });
        assert!(made.is_err());
        assert_eq!(attempts.into_inner(), if on { vec![Some(b"compiled".to_vec()), None] } else { vec![None] });
        assert!(matches!(read(NAME), Found::Absent) && !on_disk(NAME));
        assert!(matches!(read(SMALL), Found::Blob(blob) if *blob == *b"x"));
        return;
    }
    let test = "pipeline::blobs::tests::a_copy_is_read_in_place_of_its_file_until_the_host_refuses_it";
    for off in [false, true] {
        let root = std::env::temp_dir().join(format!("larp-blob-copies-{}-{off}", std::process::id()));
        std::fs::create_dir(&root).unwrap();
        let mut child = std::process::Command::new(std::env::current_exe().unwrap());
        child.args(["--exact", test]).env(CHILD, &root).env_remove("LARP_PACKFILE_CACHE");
        if off {
            child.env("LARP_PACKFILE_CACHE", "0");
        }
        let output = child.output().unwrap();
        std::fs::remove_dir_all(root).unwrap();
        let said = [output.stdout, output.stderr].concat();
        let said = String::from_utf8_lossy(&said);
        assert!(output.status.success() && said.contains("1 passed"), "off={off}: {said}");
    }
}

#[test]
fn a_driver_names_its_own_folder_and_reads_it_back() {
    let driver = Driver { vendor: 0x10de, device: 0x2684, umd: 0x0020_0010_000f_1234 };
    let folder = driver.folder().unwrap();
    assert_eq!(folder, "blobs-10de-2684-00200010000f1234");
    assert_eq!(Driver::of_folder(&folder), Some(driver));
    assert_eq!(Driver { umd: 0, ..driver }.folder().as_deref(), Some("blobs-10de-2684-0000000000000000"));
    assert_eq!(Driver::default().folder(), None, "an unknown adapter keeps the flat folder");
    for other in [
        "blobs", "blobs-pix", "blobs-0123456789abcdef", "blobs-10de-2684", "blobs-10DE-2684-00200010000f1234",
        "blobs-10de-2684-00200010000f12345", "blobs-10de-2684-00200010000f1234-x", "blobs-10de-268-00200010000f1234",
    ] {
        assert_eq!(Driver::of_folder(other), None, "{other}");
    }
    assert_eq!(driver.identity()[..4], 0x10de_u32.to_le_bytes());
    assert_ne!(driver.identity(), Driver { umd: driver.umd + 1, ..driver }.identity());
}

#[test]
fn only_another_version_of_the_same_adapters_driver_is_superseded() {
    let driver = Driver { vendor: 0x1002, device: 0x7550, umd: 0x001f_0000_0001_0002 };
    assert!(driver.superseded(Driver { umd: 0x001f_0000_0001_0001, ..driver }));
    assert!(driver.superseded(Driver { umd: 0x0020_0000_0000_0000, ..driver }));
    assert!(!driver.superseded(driver));
    assert!(!driver.superseded(Driver { device: 0x744c, umd: 1, ..driver }), "another card's pipelines are kept");
    assert!(!driver.superseded(Driver { vendor: 0x10de, umd: 1, ..driver }));
    assert!(!driver.superseded(Driver { umd: 0, ..driver }), "an unknown version is never removed");
    assert!(!Driver { umd: 0, ..driver }.superseded(Driver { umd: 1, ..driver }));
}

#[test]
fn a_driver_update_takes_over_the_flat_folder_and_prunes_its_predecessor() -> std::io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let root = std::env::temp_dir().join(format!("larp-blob-driver-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&root)?;
    let old = Driver { vendor: 0x10de, device: 0x2684, umd: 0x0020_0010_000f_1000 };
    let new = Driver { umd: 0x0020_0010_000f_2000, ..old };
    let other_card = Driver { device: 0x2704, ..old };
    // An earlier build's flat folder, with an entry.
    let entry = path_of(&root.join("blobs"), "01000000000000000000000000000000");
    std::fs::create_dir_all(entry.parent().unwrap())?;
    std::fs::write(&entry, b"kept")?;
    let first = driver_entries(&root, old, &old.folder().unwrap());
    assert_eq!(first, root.join("blobs-10de-2684-00200010000f1000"));
    assert!(!root.join("blobs").exists(), "taken over in place");
    assert_eq!(std::fs::read(path_of(&first, "01000000000000000000000000000000"))?, b"kept");
    std::fs::create_dir(root.join(other_card.folder().unwrap()))?;
    std::fs::create_dir(root.join("blobs-pix"))?;
    std::fs::write(root.join("blobs-10de-2684-00200010000f0fff"), b"a file, not a folder")?;
    // The driver is updated: its predecessor's folder goes, nothing else.
    let second = driver_entries(&root, new, &new.folder().unwrap());
    assert_eq!(second, root.join("blobs-10de-2684-00200010000f2000"));
    let began = Instant::now();
    while first.exists() && began.elapsed() < Duration::from_secs(10) {
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(!first.exists(), "the earlier driver's folder is removed");
    assert!(root.join(other_card.folder().unwrap()).is_dir());
    assert!(root.join("blobs-pix").is_dir());
    assert!(root.join("blobs-10de-2684-00200010000f0fff").is_file());
    assert!(superseded_folders(&root, new).is_empty());
    std::fs::remove_dir_all(root)
}

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Whether `f`, run on a thread of its own, returns within `within`.
fn returns_within<T: Send + 'static>(
    f: impl FnOnce() -> T + Send + 'static,
    within: Duration,
) -> (std::sync::mpsc::Receiver<T>, bool) {
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let _ = tx.send(f());
    });
    match rx.recv_timeout(within) {
        Ok(v) => {
            let (tx, rx) = std::sync::mpsc::channel();
            let _ = tx.send(v);
            (rx, true)
        }
        Err(_) => (rx, false),
    }
}

#[test]
fn producers_wait_for_room_and_go_on_when_writers_drain() {
    let gate = Arc::new(ByteGate::new());
    assert!(gate.acquire(60, 100, Duration::from_secs(5)));
    let waiting = Arc::clone(&gate);
    let (rx, returned) =
        returns_within(move || waiting.acquire(60, 100, Duration::from_secs(10)), Duration::from_millis(200));
    assert!(!returned, "a producer over the cap must wait for room");
    assert_eq!(gate.queued(), 60);
    gate.release(60);
    assert_eq!(rx.recv_timeout(Duration::from_secs(5)), Ok(true), "room made, the producer goes on");
    assert_eq!(gate.queued(), 60);
    gate.release(60);
    assert_eq!(gate.queued(), 0);
}

#[test]
fn a_blob_over_the_cap_goes_alone_and_a_wait_is_bounded() {
    let gate = ByteGate::new();
    // Larger than the cap, into an empty queue: never a deadlock.
    assert!(gate.acquire(500, 100, Duration::from_millis(50)));
    // Nothing else fits beside it; the wait ends and the blob is not kept.
    let began = Instant::now();
    assert!(!gate.acquire(1, 100, Duration::from_millis(50)));
    assert!(began.elapsed() < Duration::from_secs(5));
    assert_eq!(gate.queued(), 500, "a blob refused room is not counted");
    gate.release(500);
    assert!(gate.acquire(1, 100, Duration::from_millis(50)));
}

#[test]
fn requested_worker_publishes_before_waiting_for_blob_space() {
    let gate = ByteGate::new();
    let blob: Arc<[u8]> = Arc::from([3u8; 8]);
    let published = std::cell::Cell::new(false);
    let saved = std::cell::Cell::new(false);
    assert!(gate.acquire(10, 12, Duration::ZERO));
    publish(
        &super::super::make::asked_for_test(),
        || {
            // The writer cannot drain until publication in this fixture.
            assert_eq!(admit(&gate, 12, ROOM_PATIENCE, "a", &blob, true), None);
            assert_eq!(gate.queued(), 10);
            published.set(true);
        },
        |name, held, replace| {
            assert!(published.get());
            assert_eq!(name, "a");
            assert!(replace && Arc::ptr_eq(&held, &blob));
            gate.release(10);
            assert_eq!(admit(&gate, 12, ROOM_PATIENCE, &name, &held, replace), Some(true));
            assert_eq!(gate.queued(), 8);
            gate.release(8);
            saved.set(true);
        },
    );
    assert!(saved.get());
    assert_eq!(gate.queued(), 0);
}

#[test]
fn an_admitted_blob_and_a_title_thread_never_defer() {
    let gate = ByteGate::new();
    let blob: Arc<[u8]> = Arc::from([0u8; 8]);
    publish(
        &super::super::make::asked_for_test(),
        || {
            assert_eq!(admit(&gate, 4, ROOM_PATIENCE, "a", &blob, false), Some(true));
            assert_eq!(admit(&gate, 4, Duration::ZERO, "b", &blob, false), Some(false));
        },
        |_, _, _| panic!("unexpected deferred write"),
    );
    assert_eq!(gate.queued(), 8);
    gate.release(8);
}

#[test]
fn an_interrupted_request_cannot_leak_to_the_next_job() {
    let gate = ByteGate::new();
    let blob: Arc<[u8]> = Arc::from([0u8; 8]);
    assert!(gate.acquire(8, 8, Duration::ZERO));
    let deferred = std::sync::atomic::AtomicBool::new(false);
    let result = std::panic::catch_unwind(|| {
        publish(
            &super::super::make::asked_for_test(),
            || {
                let admission = admit(&gate, 8, Duration::from_millis(1), "a", &blob, false);
                deferred.store(admission.is_none(), Relaxed);
                panic!("interrupted creation");
            },
            |_, _, _| unreachable!(),
        );
    });
    assert_eq!(result.unwrap_err().downcast_ref::<&str>(), Some(&"interrupted creation"));
    assert!(deferred.load(Relaxed));
    assert_eq!(Arc::strong_count(&blob), 1);
    assert_eq!(admit(&gate, 8, Duration::from_millis(1), "b", &blob, false), Some(false));
    gate.release(8);
}

#[test]
fn only_pipeline_workers_wait_for_room() {
    // A title thread (any thread not marked) never waits.
    assert_eq!(room_patience(), Duration::ZERO);
    let gate = ByteGate::new();
    assert!(gate.acquire(90, 100, room_patience()));
    let began = Instant::now();
    assert!(!gate.acquire(20, 100, room_patience()));
    assert!(began.elapsed() < Duration::from_secs(1));
    // A pipeline worker does, up to its patience.
    let worker = std::thread::spawn(|| {
        waits_for_room();
        room_patience()
    });
    assert_eq!(worker.join().unwrap(), ROOM_PATIENCE);
    assert_eq!(room_patience(), Duration::ZERO, "marked on the worker's thread only");
}

#[test]
fn queue_cap_tightens_as_commit_headroom_drops() {
    assert_eq!(queue_cap(None), QUEUE_CAP);
    assert_eq!(queue_cap(Some(64 * GIB)), QUEUE_CAP);
    assert_eq!(queue_cap(Some(GIB)), GIB / 8);
    assert_eq!(queue_cap(Some(0)), QUEUE_FLOOR);
    let mut last = 0;
    for headroom in (0..=8 * GIB).step_by(64 * MIB as usize) {
        let cap = queue_cap(Some(headroom));
        assert!(cap >= last && (QUEUE_FLOOR..=QUEUE_CAP).contains(&cap));
        last = cap;
    }
}

#[test]
fn the_list_is_saved_ahead_of_a_backlog_of_entries_and_once() {
    let (tx, rx) = std::sync::mpsc::channel();
    for i in 0..1000 {
        tx.send(Job::Entry { name: format!("{i:032x}"), blob: Arc::from(b"x".as_slice()), replace: false })
            .unwrap();
    }
    let created = std::sync::atomic::AtomicBool::new(false);
    // `save_soon` after the backlog: the flag, and a token to wake an idle writer.
    created.store(true, Relaxed);
    tx.send(Job::Created).unwrap();
    drop(tx);
    let order = std::cell::RefCell::new(Vec::new());
    run_writer(rx, &created, |name, _, _| order.borrow_mut().push(name), || order.borrow_mut().push("save".into()));
    let order = order.into_inner();
    let saves: Vec<_> = order.iter().enumerate().filter(|(_, n)| *n == "save").map(|(i, _)| i).collect();
    assert_eq!(saves, [0], "saved once, before the entries queued ahead of it");
    assert_eq!(order.len(), 1001);
}

#[test]
fn writers_drain_producers_under_the_cap_and_stop_at_shutdown() {
    let gate = Arc::new(ByteGate::new());
    let (tx, rx) = std::sync::mpsc::channel::<Job>();
    let peak = Arc::new(AtomicU64::new(0));
    let writer = {
        let (gate, peak) = (Arc::clone(&gate), Arc::clone(&peak));
        std::thread::spawn(move || {
            let created = std::sync::atomic::AtomicBool::new(false);
            run_writer(
                rx,
                &created,
                |_, blob, _| {
                    peak.fetch_max(gate.queued(), Relaxed);
                    std::thread::sleep(Duration::from_micros(200));
                    gate.release(blob.len() as u64);
                },
                || {},
            );
        })
    };
    let producers: Vec<_> = (0..8)
        .map(|p| {
            let (gate, tx) = (Arc::clone(&gate), tx.clone());
            std::thread::spawn(move || {
                for i in 0..50 {
                    let blob: Arc<[u8]> = Arc::from(vec![0u8; 1024]);
                    assert!(gate.acquire(1024, 8 * 1024, Duration::from_secs(30)));
                    tx.send(Job::Entry { name: format!("{p}-{i}"), blob, replace: false }).unwrap();
                }
            })
        })
        .collect();
    for p in producers {
        p.join().unwrap();
    }
    drop(tx);
    let (_, stopped) = returns_within(move || writer.join().is_ok(), Duration::from_secs(30));
    assert!(stopped, "the writer stops once its senders are gone");
    assert_eq!(gate.queued(), 0);
    assert!(peak.load(Relaxed) <= 8 * 1024, "never more queued than the cap");
}
