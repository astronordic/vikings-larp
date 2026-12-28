use super::*;

#[test]
fn pressure_gate_is_default_on_with_a_kill_switch() {
    assert!(parse_pressure_gate(None));
    assert!(parse_pressure_gate(Some("1")));
    assert!(parse_pressure_gate(Some("on")));
    for off in ["0", " 0 ", "off", "OFF", "false", "no"] {
        assert!(!parse_pressure_gate(Some(off)), "{off:?}");
    }
}

#[test]
fn automatic_trims_are_skipped_only_with_ample_ram_and_commit() {
    const GIB: u64 = 1 << 30;
    let auto = Schedule::Automatic;
    // The logged run: 31.8 GiB free RAM, 58 GiB free commit.
    let roomy = Some((58 * GIB, 31_848 << 20));
    assert!(skips_trim(auto, true, false, false, roomy));
    // Either headroom at or under 8 GiB trims, as does an unknown sample.
    for tight in [(8 * GIB, 31 * GIB), (58 * GIB, 8 * GIB), (4 * GIB, 4 * GIB)] {
        assert!(!skips_trim(auto, true, false, false, Some(tight)), "{tight:?}");
    }
    assert!(!skips_trim(auto, true, false, false, None));
    assert!(skips_trim(auto, true, false, false, Some((8 * GIB + 1, 8 * GIB + 1))));
    // Kill switch: unconditional trims.
    assert!(!skips_trim(auto, false, false, false, roomy));
    // A pass advanced by sustained startup pressure always trims.
    assert!(!skips_trim(auto, true, true, false, roomy));
    // Explicit schedules keep their behaviour.
    for explicit in [Schedule::Pressure, Schedule::Report, Schedule::Seconds(30)] {
        assert!(!skips_trim(explicit, true, false, false, roomy), "{explicit:?}");
    }
}

#[test]
fn the_pass_after_startup_warming_trims_even_with_ample_memory() {
    const GIB: u64 = 1 << 30;
    // A 64 GB machine: far more than 8 GiB of both free.
    let roomy = Some((90 * GIB, 48 * GIB));
    assert!(skips_trim(Schedule::Automatic, true, false, false, roomy), "steady passes leave it in");
    assert!(!skips_trim(Schedule::Automatic, true, false, true, roomy), "the pass after startup trims");
    // With the pressure gate off every pass trims, after startup or not.
    assert!(!skips_trim(Schedule::Automatic, false, false, true, roomy));
    assert!(!skips_trim(Schedule::Automatic, false, false, false, roomy));
}

#[test]
fn after_startup_trim_is_default_on_with_a_kill_switch() {
    assert!(parse_after_startup(None));
    assert!(parse_after_startup(Some("1")));
    assert!(parse_after_startup(Some("on")));
    for off in ["0", " 0 ", "off", "OFF", "false", "no"] {
        assert!(!parse_after_startup(Some(off)), "{off:?}");
    }
}

#[test]
fn an_after_startup_request_wakes_one_pass_and_is_consumed_by_it() {
    let after = AtomicBool::new(false);
    let pending = AtomicBool::new(false);
    assert!(!take_after_startup(&after));
    request_after_startup(&after, &pending);
    assert!(pending.load(Ordering::Acquire), "the idle worker's burst timer sees a pass to run");
    assert!(take_after_startup(&after));
    assert!(!take_after_startup(&after), "one request, one forced pass");
    // The render phases' end asks again after the startup queue's.
    request_after_startup(&after, &pending);
    request_after_startup(&after, &pending);
    assert!(take_after_startup(&after));
    assert!(!take_after_startup(&after));
}


#[test]
fn ample_memory_needs_both_headrooms() {
    const GIB: u64 = 1 << 30;
    assert!(ample_memory(Some((9 * GIB, 9 * GIB))));
    assert!(!ample_memory(Some((9 * GIB, GIB))));
    assert!(!ample_memory(Some((GIB, 9 * GIB))));
    assert!(!ample_memory(None));
}

fn cache_view(len: usize) -> CacheView {
    CacheView { base: PAGE, len, path: String::new() }
}

#[test]
fn startup_warm_modes_default_to_auto() {
    for value in ["0", " off ", "FALSE"] {
        assert_eq!(WarmMode::parse(Some(value)), WarmMode::Off);
    }
    for value in ["1", "ON", " true "] {
        assert_eq!(WarmMode::parse(Some(value)), WarmMode::On);
    }
    for value in [None, Some("auto"), Some(""), Some("2"), Some("invalid")] {
        assert_eq!(WarmMode::parse(value), WarmMode::Auto);
    }
}

#[test]
fn auto_trims_mapped_cache_and_allows_inline_without_checking_ram() {
    let mut state = TrimState { done: Vec::new(), allow_inline: false };
    let views = [cache_view(1 << 30)];
    let no_check = || panic!("unexpected RAM check");
    assert_eq!(state.begin_warm(WarmMode::Auto, &views, no_check), WarmAction::Trim);
    assert!(state.allow_inline);
    assert_eq!(state.begin_warm(WarmMode::Off, &views, no_check), WarmAction::Trim);
    assert!(!state.allow_inline);
    assert_eq!(state.begin_warm(WarmMode::Off, &[], no_check), WarmAction::Skip);
    assert_eq!(state.begin_warm(WarmMode::On, &views, no_check), WarmAction::Probe);
    assert_eq!(state.begin_warm(WarmMode::Auto, &[], || false), WarmAction::Skip);
    assert!(!state.allow_inline);
    assert_eq!(state.begin_warm(WarmMode::Auto, &[], || true), WarmAction::Probe);
}

#[test]
fn auto_requires_known_physical_headroom_including_the_margin() {
    let cache = 12u64 << 30;
    let needed = cache + RAM_MARGIN;
    assert!(!fits_in_ram(Some(4 << 30), Some(cache)));
    assert!(!fits_in_ram(Some(needed - 1), Some(cache)));
    assert!(fits_in_ram(Some(needed), Some(cache)));
    assert!(fits_in_ram(Some(16 << 30), Some(cache)));
    assert!(!fits_in_ram(None, Some(0)));
    assert!(!fits_in_ram(Some(u64::MAX), None));
    assert!(!fits_in_ram(Some(u64::MAX), Some(u64::MAX)));
}

#[test]
fn probe_guard_clears_on_error_and_unwind() {
    let flag = AtomicBool::new(false);
    let failure = || -> Result<(), ()> {
        let _guard = ProbeGuard::begin(&flag);
        assert!(flag.load(Ordering::Acquire));
        Err(())
    };
    assert_eq!(failure(), Err(()));
    assert!(!flag.load(Ordering::Acquire));
    assert!(std::panic::catch_unwind(|| {
        let _guard = ProbeGuard::begin(&flag);
        panic!("synthetic probe failure");
    }).is_err());
    assert!(!flag.load(Ordering::Acquire));
}

#[test]
fn live_probe_blocks_trimming_and_skipped_probe_keeps_workers() {
    let mut state = STATE.lock().unwrap();
    let guard = ProbeGuard::begin(&PROBING);
    state.done.push(cache_view(1 << 30));
    state.allow_inline = true;
    assert!(!state.publish_warm());
    assert!(!warm_mapped());
    drop(state);
    assert!(lock_for_trim().is_none(), "no take_out during CRC walk");
    drop(guard);
    let mut state = lock_for_trim().unwrap();
    assert!(state.publish_warm());
    assert!(warm_mapped());
    state.allow_inline = false;
    assert!(!state.publish_warm(), "a later trim cannot override a skipped probe");
    assert!(!warm_mapped());
    state.done.clear();
}

#[test]
fn progress_timeouts_keep_waiting_for_the_probe() {
    use std::sync::mpsc::{RecvTimeoutError, channel};
    let (send, recv) = channel();
    let mut ticks = 0;
    let result = wait_for_probe(&recv, Duration::ZERO, Duration::from_secs(60), |_| {
        ticks += 1;
        if ticks == 3 {
            send.send(true).unwrap();
        }
    });
    assert_eq!(result, Ok(true));
    assert_eq!(ticks, 3);
    assert_eq!(wait_for_probe(&recv, Duration::ZERO, Duration::ZERO, |_| panic!()), Err(RecvTimeoutError::Timeout));
    drop(send);
    assert_eq!(wait_for_probe(&recv, Duration::ZERO, Duration::ZERO, |_| panic!()), Err(RecvTimeoutError::Disconnected));
}

#[test]
fn looks_at_the_start_only_when_a_large_view_is_mapped() {
    let large = [cache_view(16 << 20), cache_view(16 << 30)];
    assert!(trims_at_start(true, &large));
    assert!(!trims_at_start(true, &large[..1]));
    assert!(!trims_at_start(true, &[]));
    // Explicit intervals and reports.
    assert!(!trims_at_start(false, &large));
}

#[test]
fn pass_priority_follows_the_bulk_build() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadPriority, THREAD_PRIORITY_IDLE, THREAD_PRIORITY_NORMAL,
    };
    std::thread::spawn(|| {
        for (bulk, priority) in [
            (false, THREAD_PRIORITY_IDLE),
            (true, THREAD_PRIORITY_NORMAL),
            (false, THREAD_PRIORITY_IDLE),
        ] {
            set_pass_priority(bulk);
            // SAFETY: a plain query on our own thread.
            assert_eq!(unsafe { GetThreadPriority(GetCurrentThread()) }, priority);
        }
    })
    .join()
    .unwrap();
}

#[test]
fn critical_requests_and_early_looks_share_cooldown() {
    let flag = AtomicBool::new(false);
    assert!(!take_critical(&flag, None, || panic!("nothing asked")));
    flag.store(true, Ordering::Relaxed);
    assert!(!take_critical(&flag, Some(1), || panic!("a scheduled look leaves it pending")));
    assert!(take_critical(&flag, None, || true));
    assert!(!take_critical(&flag, None, || true), "one pass for each request");
    flag.store(true, Ordering::Relaxed);
    assert!(!take_critical(&flag, None, || false));
    assert!(!flag.load(Ordering::Relaxed));

    let start = Instant::now();
    let later = start + Duration::from_secs(1);
    let (critical, pending) = (AtomicBool::new(false), AtomicBool::new(false));
    let mut timer = BurstTimer::default();
    timer.completed(start);
    timer.looked(later, false, false, &critical, &pending);
    assert!(!critical.load(Ordering::Relaxed) && !pending.load(Ordering::Acquire), "no pressure, no request");
    timer.looked(later, false, true, &critical, &pending);
    assert_eq!(timer.delay(later, pending.load(Ordering::Acquire)), Some(BurstTimer::COOLDOWN - Duration::from_secs(1)));
    timer.looked(later, true, true, &critical, &pending);
    assert_eq!(timer.delay(later, pending.load(Ordering::Acquire)), Some(BurstTimer::COOLDOWN));
    assert!(!take_critical(&critical, Some(2), || panic!("a look never takes it")));
    assert!(take_critical(&critical, None, || true));
}

#[test]
fn needs_probe() {
    let small = cache_view(16 << 20);
    assert!(super::needs_probe(&[]));
    assert!(super::needs_probe(std::slice::from_ref(&small)));
    assert!(super::needs_probe(&[small.clone(), cache_view((1 << 30) - PAGE)]));
    assert!(!super::needs_probe(&[small, cache_view(1 << 30)]));
    assert!(!super::needs_probe(&[cache_view((1 << 30) + PAGE)]));
}

#[test]
fn burst_timer_retrims_on_long_wait() {
    let mut timer = BurstTimer::default();
    let start = Instant::now();
    let mut done = vec![cache_view(1 << 30)];
    let fresh = cache_view(16 << 20);
    let mut seen = Vec::new();
    assert!(!request_retrim(true));
    assert!(!PENDING.load(Ordering::Acquire));
    assert!(!RETRIM.load(Ordering::Relaxed));
    assert!(request_retrim(false));
    assert_eq!(timer.delay(start, PENDING.load(Ordering::Acquire)), Some(BurstTimer::DEBOUNCE));
    assert!(!take_retrim(Some(1)), "a scheduled look must leave the request pending");
    let first = start + BurstTimer::DEBOUNCE;
    assert_eq!(timer.delay(first, PENDING.swap(false, Ordering::Acquire)), Some(Duration::ZERO));
    trim_views(&mut done, &[&fresh], take_retrim(None), |v| {
        seen.push(v.len);
        0
    });
    assert_eq!(seen, [16 << 20, 1 << 30]);
    assert_eq!(done.len(), 2);
    timer.completed(first);
    assert!(request_check(&PENDING, false));
    assert_eq!(timer.delay(first, PENDING.load(Ordering::Acquire)), Some(BurstTimer::COOLDOWN));
    let next = first + BurstTimer::COOLDOWN;
    assert_eq!(timer.delay(next, PENDING.swap(false, Ordering::Acquire)), Some(Duration::ZERO));
    trim_views(&mut done, &[], take_retrim(None), |_| panic!("ordinary pass"));
}

#[test]
fn uncached_completions_wake_once_per_gameplay_burst() {
    let pending = AtomicBool::new(false);
    assert!(!request_check(&pending, true));
    assert!(!pending.load(Ordering::Acquire));
    assert!(request_check(&pending, false));
    for _ in 0..100 {
        assert!(!request_check(&pending, false));
    }
    // The worker clears the request before it scans, so a completion
    // during a slow scan can still request another pass.
    pending.store(false, Ordering::Release);
    assert!(request_check(&pending, false));
}

#[test]
fn uncached_bursts_have_a_fixed_deadline_and_a_trailing_check() {
    let mut timer = BurstTimer::default();
    let start = Instant::now();
    let first = start + BurstTimer::DEBOUNCE;
    assert_eq!(timer.delay(start, false), None);
    assert_eq!(timer.delay(start, true), Some(BurstTimer::DEBOUNCE));
    // A pressure sample or scheduled look may interrupt the debounce.
    let midway = start + BurstTimer::DEBOUNCE / 2;
    assert_eq!(timer.delay(midway, true), Some(first - midway));
    assert_eq!(timer.delay(first, true), Some(Duration::ZERO));
    let finish = first + Duration::from_secs(1);
    timer.completed(finish);
    assert_eq!(timer.delay(finish, true), Some(BurstTimer::COOLDOWN));
    let next = finish + BurstTimer::COOLDOWN;
    assert_eq!(timer.delay(next, true), Some(Duration::ZERO));
    timer.completed(next);
    assert_eq!(timer.delay(next, false), None);
    assert_eq!(timer.delay(next + Duration::from_secs(600), true), Some(BurstTimer::DEBOUNCE));
}

#[test]
fn early_check_preserves_explicit_schedules() {
    assert_eq!(Schedule::parse(None), Some(Schedule::Automatic));
    assert_eq!(Schedule::parse(Some(" 1 ")), Some(Schedule::Automatic));
    for schedule in [Schedule::Automatic, Schedule::Pressure] {
        assert!(schedule.adaptive());
    }
    assert!(!Schedule::Automatic.keep_waiting(1, false));
    for (value, secs) in [("report", 60), ("60", 60), ("8", 8), ("2", 2)] {
        let schedule = Schedule::parse(Some(value)).unwrap();
        assert!(!schedule.adaptive());
        assert_eq!(schedule.interval(), Duration::from_secs(secs));
        assert_eq!(schedule == Schedule::Report, value == "report");
    }
    for value in ["0", "off", "", "invalid"] {
        assert_eq!(Schedule::parse(Some(value)), None);
    }
}

#[test]
fn pressure_trial_can_accelerate_the_third_look_once_after_a_late_mapping() {
    let schedule = Schedule::parse(Some("pressure")).unwrap();
    assert_eq!(schedule, Schedule::Pressure);
    assert!(schedule.keep_waiting(1, false)); // No views yet.
    assert!(schedule.keep_waiting(2, false)); // First sight of the mapping.
    let floor = Some(2048);
    let mut elapsed = Duration::ZERO;
    let mut samples = [(30945, 10069), (33002, 1646), (32897, 1554)].into_iter();
    assert!(wait_for_pressure(
        schedule.interval(),
        Duration::from_millis(500),
        |dt| elapsed += dt,
        || physical_pressure(samples.next(), floor),
    ));
    assert_eq!(elapsed, Duration::from_millis(1500));
    assert!(!schedule.keep_waiting(3, true));
    assert!(!schedule.keep_waiting(LOOKS, false));
    assert!(!physical_pressure(None, floor));
    assert!(!physical_pressure(Some((4096, 1024)), None));
    assert!(!physical_pressure(Some((1024, 4096)), floor));
    assert!(!physical_pressure(Some((1800, 1500)), floor));
    assert!(!physical_pressure(Some((2048, 2048)), floor));
    assert!(physical_pressure(Some((2048, 2047)), floor));
}

#[test]
fn first_check_advances_only_on_consecutive_physical_pressure() {
    use crate::pipeline::MemoryLimit::{Commit, Ram};
    let run = |samples: &[Option<crate::pipeline::MemoryLimit>]| {
        let mut samples = samples.iter().copied();
        let mut elapsed = Duration::ZERO;
        let early = wait_for_pressure(
            Schedule::Automatic.interval(),
            Duration::from_secs(1),
            |dt| elapsed += dt,
            || samples.next().flatten() == Some(Ram),
        );
        (early, elapsed.as_secs())
    };
    assert_eq!(run(&[]), (false, 60));
    assert_eq!(run(&[Some(Ram), None, Some(Ram)]), (false, 60));
    assert_eq!(run(&[Some(Commit), Some(Commit), Some(Ram)]), (false, 60));
    assert_eq!(run(&[None, Some(Ram), Some(Ram)]), (true, 3));
    assert_eq!(run(&[Some(Ram), Some(Commit), Some(Ram), Some(Ram)]), (true, 4));
}

#[test]
fn skips_a_partly_committed_reservation_without_crossing_its_end() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    let size = 32 * PAGE;
    // SAFETY: reserve private pages and commit only the first one.
    let ptr = unsafe { VirtualAlloc(std::ptr::null_mut(), size, MEM_RESERVE, PAGE_READWRITE) };
    assert!(!ptr.is_null());
    let base = ptr as usize;
    // SAFETY: the first page lies in our reservation.
    let committed = unsafe { VirtualAlloc(ptr, PAGE, MEM_COMMIT, PAGE_READWRITE) };
    let from = base + PAGE;
    let direct = allocation_end(base, from);
    let walked = walk_allocation(base, from);
    let skipped = skip_allocation(base, from);
    let scanned = scan_region(base);
    let interior = allocation_end(from, from + PAGE);
    let too_short = allocation_end(base, base + size + PAGE);
    let private = CacheView {
        base,
        len: size,
        path: String::new(),
    };
    let mistaken_for_file = still_view(&private, from, base + size - 1);
    // SAFETY: release the whole reservation by its original base.
    unsafe { VirtualFree(ptr, 0, MEM_RELEASE) };
    assert_eq!(committed, ptr);
    assert_eq!(walked, base + size);
    assert_eq!(skipped, walked);
    assert_eq!(scanned, Some((walked, false)));
    assert!(direct.is_none_or(|end| end == walked));
    assert_eq!(interior, None);
    assert_eq!(too_short, None);
    assert!(!mistaken_for_file);
}

#[test]
fn interior_query_recognizes_a_real_read_only_data_view() {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::Memory::{
        CreateFileMappingW, FILE_MAP_READ, MapViewOfFile, PAGE_READONLY, UnmapViewOfFile,
    };

    // A separate data view of the first four pages of this test binary.
    // Do not trim it or inspect any caller-owned cache.
    let file = std::fs::File::open(std::env::current_exe().unwrap()).unwrap();
    let len = PAGE * 4;
    // SAFETY: the file stays open through creation, and the mapped view
    // holds a reference to the mapping after the handle is closed.
    let mapped = unsafe {
        let handle = CreateFileMappingW(
            file.as_raw_handle(), std::ptr::null(), PAGE_READONLY, 0, 0, std::ptr::null(),
        );
        assert!(!handle.is_null());
        let mapped = MapViewOfFile(handle, FILE_MAP_READ, 0, 0, len);
        CloseHandle(handle);
        mapped
    };
    let base = mapped.Value as usize;
    assert_ne!(base, 0);
    let view = CacheView { base, len, path: String::new() };
    let at = base + PAGE;
    let last = base + len - 1;
    let info = allocation_info(at);
    let span = scan_region(base);
    let valid = still_view(&view, at, last);
    // SAFETY: the test owns this view and no longer queries it.
    unsafe { UnmapViewOfFile(mapped) };
    assert!(valid);
    assert_eq!(span, Some((base + len, true)));
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleA, GetProcAddress};
    // SAFETY: look up a symbol in an already loaded system module.
    let supported = unsafe {
        let module = GetModuleHandleA(c"api-ms-win-core-memory-l1-1-4.dll".as_ptr().cast());
        !module.is_null()
            && GetProcAddress(module, c"QueryVirtualMemoryInformation".as_ptr().cast()).is_some()
    };
    if supported {
        assert!(info.is_some(), "native query rejected the test file mapping");
    }
    if let Some(info) = info {
        assert!(covers_piece(&view, at, last, &info));
    }
}

#[cfg(target_pointer_width = "64")]
#[test]
fn checks_both_endpoints_and_identity_of_large_file_views() {
    // Synthetic metadata only. No large mapping or working-set changes.
    let base = 1usize << 36;
    let len = 16usize << 30;
    let end = base + len;
    let view = CacheView {
        base,
        len,
        path: String::new(),
    };
    let mut info = WIN32_MEMORY_REGION_INFORMATION {
        AllocationBase: base as *mut _,
        RegionSize: len,
        ..Default::default()
    };
    info.Anonymous.Flags = 0b10; // MappedDataFile
    assert!(covers_piece(&view, base, end - 1, &info));
    info.Anonymous.Flags = 0b10000010; // Also carries an unrelated attribute.
    assert_eq!(allocation_span(base, &info), Some((end, true)));
    assert_eq!(allocation_span(base + PAGE, &info), None);
    let mut fake = info;
    fake.RegionSize = 0;
    assert_eq!(allocation_span(base, &fake), None);
    fake.RegionSize = usize::MAX;
    assert_eq!(allocation_span(base, &fake), None);
    fake.RegionSize = len;
    fake.Anonymous.Flags = 1;
    assert_eq!(allocation_span(base, &fake), Some((end, false)));
    assert_eq!(len / PIECE, 256);
    for at in (base..end).step_by(PIECE) {
        assert!(covers_piece(&view, at, at + PIECE - 1, &info));
    }
    assert!(covers_piece(&view, end - PAGE, end - 1, &info));
    assert!(!covers_piece(&view, base - PAGE, base, &info));
    assert!(!covers_piece(&view, end - PAGE, end, &info));
    assert!(!covers_piece(&view, end, end - 1, &info));

    // Even if the current piece still fits, a replacement is not this view.
    let at = base + PIECE;
    let last = at + PIECE - 1;
    info.AllocationBase = (base + PAGE) as *mut _;
    assert!(!covers_piece(&view, at, last, &info));
    info.AllocationBase = base as *mut _;
    for size in [len - PAGE, len + PAGE] {
        info.RegionSize = size;
        assert!(!covers_piece(&view, at, last, &info));
    }
    info.RegionSize = len;
    // Unknown, private, image, pagefile and physical mappings.
    for flags in [0, 1, 4, 8, 16] {
        info.Anonymous.Flags = flags;
        assert!(!covers_piece(&view, at, last, &info));
    }
}

#[test]
fn skips_all_pieces_if_the_view_end_overflows() {
    let view = CacheView {
        base: usize::MAX - PAGE + 1,
        len: PIECE + PAGE,
        path: String::new(),
    };
    assert_eq!(take_out(&view, || {}), 2);
}

#[test]
fn names_the_driver_cache() {
    assert!(is_driver_cache(
        r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\408da91c99a368bd.nvph"
    ));
    assert!(is_driver_cache(
        r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DxCache\0002a91c.nvph"
    ));
    assert!(!is_driver_cache(
        r"\Device\HarddiskVolume3\Users\x\AppData\Local\D3DSCache\31ef\a.dxcache-shm"
    ));
}

#[test]
fn names_a_relocated_driver_cache() {
    let dir = cache_prefix(r"\Device\HarddiskVolume7\Shaders\DXCache").unwrap();
    assert_eq!(dir, r"\device\harddiskvolume7\shaders\dxcache\");
    let dir = Some(dir.as_str());
    assert!(in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\408da91c.nvph", dir));
    assert!(in_driver_cache(
        r"\Device\HarddiskVolume3\Users\x\AppData\Local\NVIDIA\DXCache\a.nvph",
        dir
    ));
    assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache2\a.nvph", dir));
    assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\other.bin", dir));
    assert!(!in_driver_cache(r"\Device\HarddiskVolume7\Shaders\DXCache\a.nvph", None));
}

#[test]
fn refuses_a_volume_root_as_the_cache_folder() {
    assert_eq!(cache_prefix(r"\Device\HarddiskVolume7\"), None);
    assert_eq!(cache_prefix(r"\Device\HarddiskVolume7"), None);
    assert_eq!(cache_prefix(r"C:\Shaders\DXCache"), None);
    assert_eq!(
        cache_prefix(r"\Device\HarddiskVolume7\DXCache\").as_deref(),
        Some(r"\device\harddiskvolume7\dxcache\")
    );
}

#[test]
fn resolves_a_real_folder_through_a_junction() {
    // Removes the junction itself first (never the target's contents through
    // it), then the temp tree, even when an assert below fails.
    struct Cleanup {
        base: std::path::PathBuf,
        link: std::path::PathBuf,
    }
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir(&self.link);
            let _ = std::fs::remove_dir_all(&self.base);
        }
    }
    let base = std::env::temp_dir().join(format!("larp-dxcache-{}", std::process::id()));
    std::fs::create_dir(&base).unwrap();
    let target = base.join("Target").join("DXCache");
    let link = base.join("Link");
    let _cleanup = Cleanup { base: base.clone(), link: link.clone() };
    std::fs::create_dir_all(&target).unwrap();
    let made = std::process::Command::new("cmd")
        .args(["/D", "/C", "mklink", "/J"])
        .arg(&link)
        .arg(&target)
        .output()
        .expect("cmd /C mklink /J could not be started");
    // A junction needs no admin rights; failing here means the test checked nothing.
    assert!(
        made.status.success(),
        "mklink /J failed ({}): {}{}",
        made.status,
        String::from_utf8_lossy(&made.stdout),
        String::from_utf8_lossy(&made.stderr)
    );
    std::fs::write(target.join("first.nvph"), [0u8; 17]).unwrap();
    std::fs::write(target.join("second.bin"), [0u8; 31]).unwrap();
    std::fs::create_dir(target.join("nested")).unwrap();
    std::fs::write(target.join("nested/ignored"), [0u8; 10]).unwrap();
    assert_eq!(cache_bytes(&link), Some(48));
    assert_eq!(cache_bytes(&base.join("missing")), Some(0));
    let via_link = final_nt_path(&link).unwrap();
    assert_eq!(via_link, final_nt_path(&target).unwrap());
    assert!(via_link.ends_with("\\target\\dxcache\\"), "{via_link}");
    assert_eq!(final_nt_path(&base.join("missing")), None);
}
