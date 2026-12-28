use super::*;

#[test]
fn skipped_groups_offsets_and_sorts_by_count_then_reason() {
    let mut skipped = Skipped::default();
    assert!(skipped.lines().is_empty());
    skipped.add("unknown stage", blake3::hash(b"a"));
    skipped.add("opcode 12 at 40\nextra detail", blake3::hash(b"b"));
    skipped.add("opcode 15 at 96", blake3::hash(b"c"));
    skipped.add("missing entry", blake3::hash(b"d"));
    let lines = skipped.lines();
    assert_eq!(lines.len(), 3);
    assert!(lines[0].starts_with("skipped      2 x opcode ## at ## ("));
    assert!(lines[1].starts_with("skipped      1 x missing entry ("));
    assert!(lines[2].starts_with("skipped      1 x unknown stage ("));
}

#[test]
fn skipped_caps_reasons_and_selects_the_same_sorted_hashes_in_any_order() {
    let mut skipped = Skipped::default();
    let mut hashes: Vec<_> = (0u8..12).map(|n| blake3::hash(&[n])).collect();
    hashes.sort_by_key(|h| *h.as_bytes());
    for &hash in hashes.iter().rev() {
        skipped.add("common", hash);
    }
    for ch in 'A'..='Z' {
        for prefix in ["left", "right"] {
            skipped.add(&format!("{prefix} {ch}"), blake3::hash(&[ch as u8]));
        }
    }
    let lines = skipped.lines();
    let names: Vec<_> = hashes[..8].iter().map(|h| h.to_hex()[..16].to_owned()).collect();
    assert_eq!(lines[0], format!("skipped      12 x common ({}, ...)", names.join(", ")));
    assert_eq!(lines.len(), 41);
    assert_eq!(lines[40], "skipped      and 13 more reasons");
}

/// Stands in for the host device: counts how many are made.
struct Device(u32);

#[test]
fn one_host_is_made_and_every_worker_shares_it() {
    let made = AtomicUsize::new(0);
    let host = open_host(true, || {
        made.fetch_add(1, Ordering::Relaxed);
        Ok(Device(7))
    })
    .unwrap();
    let seen = Mutex::new(Vec::new());
    // Two batches of eight workers, as two files or batches are.
    for _ in 0..2 {
        pool(8, host.as_ref(), |h| {
            lock(&seen).push(h.map(|d| (std::ptr::from_ref(d) as usize, d.0)));
            Ok(())
        }).unwrap();
    }
    assert_eq!(made.load(Ordering::Relaxed), 1, "one device for the whole run");
    let seen = seen.into_inner().unwrap();
    assert_eq!(seen.len(), 16);
    let first = seen[0].expect("workers are given the host");
    assert!(seen.iter().all(|s| *s == Some(first)), "every worker shares the one host");

    let none = open_host(false, || -> Result<Device, String> { panic!("no device without --pipelines") });
    assert!(none.unwrap().is_none());
    assert!(open_host(true, || -> Result<Device, String> { Err("no device".into()) }).is_err());
}

#[test]
fn translate_only_pool_runs_every_worker_without_a_device() {
    let calls = AtomicUsize::new(0);
    pool::<Device>(3, None, |host| {
        assert!(host.is_none());
        calls.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }).unwrap();
    assert_eq!(calls.load(Ordering::Relaxed), 3);
}

#[test]
fn one_worker_failing_validator_initialization_fails_the_batch() {
    let calls = AtomicUsize::new(0);
    let result = pool::<Device>(3, None, |_| {
        if calls.fetch_add(1, Ordering::Relaxed) == 1 {
            anyhow::bail!("validator initialization failed");
        }
        Ok(())
    });
    assert_eq!(result.unwrap_err().to_string(), "validator initialization failed");
    assert_eq!(calls.load(Ordering::Relaxed), 3);
}

#[test]
fn offline_workers_use_the_requested_stack_without_a_device() {
    // Use a child so other tests never see a changed environment.
    const CHILD: &str = "VODKA_TEST_OFFLINE_STACK";
    if std::env::var_os(CHILD).is_none() {
        let test = std::thread::current();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test.name().unwrap()])
            .env(CHILD, "1")
            .env("LARP_WORKER_STACK_MB", "12")
            .env("RUST_MIN_STACK", "2097152")
            .output()
            .unwrap();
        let report = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && report.contains("1 passed"), "{report}");
        return;
    }
    let reserved = std::sync::OnceLock::new();
    pool::<Device>(1, None, |_| {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
        }
        let (mut low, mut high) = (0, 0);
        // SAFETY: both output pointers refer to live, distinct pointer-sized integers.
        unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
        reserved.set(high - low).unwrap();
        Ok(())
    }).unwrap();
    assert_eq!(reserved.into_inner(), Some(12 << 20), "unexpected worker stack reservation");
}

#[test]
fn the_host_device_and_its_stub_are_shared_across_threads() {
    fn shared<T: Send + Sync>() {}
    shared::<Host>();
    shared::<emit::HostShader>();
}

#[test]
fn vertex_stubs_reuse_matching_inputs_and_evict_old_entries() {
    let mut stubs = VertexStubs::default();
    let mut ps = host::stub_ps();
    let first = stubs.vertex(&ps).unwrap().dxil.as_ptr();
    ps.dxil[4] ^= 1; // A different digest with the same input signature.
    assert_eq!(first, stubs.vertex(&ps).unwrap().dxil.as_ptr());

    // One ISG1 part with a float4 TEXCOORD. Vary only the semantic index.
    ps.dxil = vec![0; 32];
    ps.dxil[..4].copy_from_slice(b"DXBC");
    ps.dxil[28] = 1;
    ps.dxil.extend(36u32.to_le_bytes());
    ps.dxil.extend(b"ISG1");
    for word in [52u32, 1, 8, 0, 40, 0, 0, 3, 0, 15, 0] {
        ps.dxil.extend(word.to_le_bytes());
    }
    ps.dxil.extend(b"TEXCOORD\0\0\0\0");
    ps.dxil[24] = ps.dxil.len() as u8;
    for index in 0..VertexStubs::LIMIT {
        ps.dxil[60] = index as u8;
        assert_eq!(*stubs.vertex(&ps).unwrap(), host::stub_vs(&ps).unwrap());
    }
    assert_eq!(stubs.0.len(), VertexStubs::LIMIT);
    assert!(stubs.0.iter().all(|(key, _)| key.len() == 52));
}

#[test]
fn invalid_absent_and_oversized_signatures_do_not_populate_the_stub_cache() {
    let mut ps = host::stub_ps();
    let input = Container::parse(&ps.dxil).unwrap().part(FourCC::ISG1).unwrap().offset;
    let mut stubs = VertexStubs::default();
    ps.dxil[input + 4..input + 8].fill(0);
    assert_eq!(stubs.vertex(&ps).unwrap_err(), host::stub_vs(&ps).unwrap_err());

    ps.dxil[input..input + 4].copy_from_slice(b"NONE");
    assert_eq!(*stubs.vertex(&ps).unwrap(), host::stub_vs(&ps).unwrap());

    // The empty signature still decodes with trailing padding.
    ps.dxil[input..input + 4].copy_from_slice(b"ISG1");
    ps.dxil.resize(input + 8 + 16384, 0);
    let len = ps.dxil.len() as u32;
    ps.dxil[24..28].copy_from_slice(&len.to_le_bytes());
    ps.dxil[input + 4..input + 8].copy_from_slice(&16384u32.to_le_bytes());
    assert_eq!(*stubs.vertex(&ps).unwrap(), host::stub_vs(&ps).unwrap());
    assert!(stubs.0.is_empty());
}

#[test]
fn workers_making_pipelines_are_bounded_by_commit_headroom() {
    // Translation alone: every logical processor, or as asked.
    assert_eq!(worker_threads(None, 32, false, |_| 1), 32);
    assert_eq!(worker_threads(Some(5), 32, false, |_| 1), 5);
    // With pipelines: the runtime's worker count at most, then the
    // commit headroom's slots.
    assert_eq!(worker_threads(None, 32, true, |n| n), 24);
    assert_eq!(worker_threads(None, 8, true, |n| n), 6);
    assert_eq!(worker_threads(None, 32, true, |n| n.min(3)), 3);
    assert_eq!(worker_threads(Some(64), 32, true, |n| n.min(4)), 4);
    // An explicit --jobs is held to the runtime's 24 workers at most too.
    assert_eq!(worker_threads(Some(64), 32, true, |n| n), 24);
    assert_eq!(worker_threads(Some(3), 32, true, |n| n), 3);
    assert_eq!(worker_threads(Some(0), 32, true, |_| 0), 1);
    assert_eq!(worker_threads(None, 1, false, |n| n), 1);
}
