use super::{AudioCores, CONSOLE_PROCESSORS, Mode, fastest_mask, largest_cache_mask, select_cores};

pub(crate) fn frame_counts(physical: usize, smt: bool, efficiency: usize) -> (usize, usize) {
    let width = if smt { 2 } else { 1 };
    let mut cores = (0..physical)
        .map(|i| (1, ((1u64 << width) - 1) << (width * i)))
        .collect::<Vec<_>>();
    cores.extend((0..efficiency).map(|i| (0, 1 << (width * physical + i))));
    let allowed = (1 << (width * physical + efficiency)) - 1;
    let fast = fastest_mask(&cores).unwrap();
    let selected = select_cores(&cores, allowed, fast, fast, Mode::Fast);
    (selected.frame_threads.unwrap_or(allowed.count_ones() as usize), selected.physical)
}

#[test]
fn fast_mode_hard_binds_only_console_sized_pools() {
    use super::Placement;
    // (P cores, SMT, E cores) -> (bound, frame pool).
    let run = |physical: usize, smt: bool, efficiency: usize, mode: Mode| -> (Placement, u64) {
        let width = if smt { 2 } else { 1 };
        let mut cores = (0..physical)
            .map(|i| (1u8, ((1u64 << width) - 1) << (width * i)))
            .collect::<Vec<_>>();
        cores.extend((0..efficiency).map(|i| (0u8, 1u64 << (width * physical + i))));
        let allowed = (1u64 << (width * physical + efficiency)) - 1;
        let fast = fastest_mask(&cores).unwrap();
        (select_cores(&cores, allowed, fast, fast, mode), fast)
    };
    // i5-14600K 6P+8E: 12 P processors, not hard-pinned; pool still 12.
    let (p, _) = run(6, true, 8, Mode::Fast);
    assert_eq!(p.bound, None);
    assert_eq!(p.frame_threads, Some(12));
    // Arrow Lake 8P+16E: 8 P processors, not hard-pinned.
    let (p, _) = run(8, false, 16, Mode::Fast);
    assert_eq!(p.bound, None);
    assert_eq!(p.frame_threads, Some(8));
    // i9-14900K 8P+16E: 16 P processors, bound to the P-cores.
    let (p, fast) = run(8, true, 16, Mode::Fast);
    assert_eq!(p.bound, Some(fast as usize));
    assert_eq!(p.frame_threads, Some(16));
    // Exactly the console's 14 binds.
    let (p, fast) = run(7, true, 4, Mode::Fast);
    assert_eq!(p.bound, Some(fast as usize));
    assert_eq!(fast.count_ones() as usize, CONSOLE_PROCESSORS);
    // free and title never bind and leave the pool to the host.
    for mode in [Mode::Free, Mode::Title] {
        let (p, _) = run(8, true, 16, mode);
        assert_eq!((p.bound, p.frame_threads), (None, None));
    }
    // Homogeneous: nothing to prefer.
    let (p, _) = run(8, true, 0, Mode::Fast);
    assert_eq!((p.bound, p.frame_threads), (None, None));
}

#[test]
fn free_core_mode_leaves_background_workers_unbound_unless_forced() {
    assert!(!super::background_ecores_allowed(true, None));
    assert!(!super::background_ecores_allowed(true, Some("0")));
    assert!(super::background_ecores_allowed(true, Some("1")));
    assert!(super::background_ecores_allowed(false, None));
    for value in ["Off", " false ", "NO", "0"] {
        assert!(!super::background_ecores_allowed(false, Some(value)));
    }
}

#[test]
fn recycled_thread_ids_do_not_inherit_priority_adjustments() {
    use super::{TITLE_JOB_WORKER_ENTRY, TITLE_SUBRENDER_ENTRY, record_thread_entry, thread_entry_rva};
    // A dedicated live thread owns this ID throughout the test.
    std::thread::spawn(|| {
        // SAFETY: reads only the calling thread's ID.
        let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        for (role, replacement) in [(TITLE_SUBRENDER_ENTRY, None), (TITLE_JOB_WORKER_ENTRY, Some(1))] {
            record_thread_entry(id, Some(role));
            assert_eq!(thread_entry_rva(super::current_thread()), Some(role));
            record_thread_entry(id, replacement);
            assert_eq!(thread_entry_rva(super::current_thread()), None);
        }
    }).join().unwrap();
}

#[test]
fn alder_lake_audio_and_recorders_share_fast_cores_without_background_overlap() {
    let mut cores = smt_cores(8);
    cores.extend((16..24).map(|lp| (0, 1 << lp)));
    let fast = fastest_mask(&cores).unwrap();
    for allowed in [0xff_ffff, 0x7f_fffd] {
        let selected = select_cores(&cores, allowed, fast, fast, Mode::Fast);
        let bg = super::spare_cores(allowed, fast);
        let audio = AudioCores::Fast.mask(selected).unwrap();
        assert_eq!(selected.bound, Some(audio));
        assert_eq!(audio as u64, fast & allowed);
        assert_eq!(selected.frame_threads, Some(audio.count_ones() as usize));
        assert_eq!(selected.physical, 8);
        assert_eq!(bg, allowed & !fast);
        assert_eq!(bg & audio as u64, 0);
        assert_eq!(super::recording_pool(selected, allowed, fast, bg), None);
    }
}

#[test]
fn intel_20t_recorders_and_background_workers_use_disjoint_pools() {
    use super::{recording_pool, spare_cores};
    use larp_core::thread_policy::{SmtPlan, build_cores_from_masks};
    // Physical P, LPs per P, E, expected P mask, expected E mask.
    // Also compare 24T Arrow Lake and 32T 13900K/14900K.
    for (physical, width, e, p_mask, e_mask) in [
        (6, 2, 8, 0xfff, 0xf_f000),
        (8, 1, 12, 0xff, 0xf_ff00),
        (8, 1, 16, 0xff, 0xff_ff00),
        (8, 2, 16, 0xffff, 0xffff_0000),
    ] {
        let mut cores: Vec<_> = (0..physical)
            .map(|i| (1, ((1u64 << width) - 1) << (i * width)))
            .collect();
        cores.extend((0..e).map(|i| (0, 1u64 << (physical * width + i))));
        let allowed = p_mask | e_mask;
        let fast = fastest_mask(&cores).unwrap();
        let selected = select_cores(&cores, allowed, fast, fast, Mode::Fast);
        assert_eq!(fast, p_mask);
        assert_eq!(selected.physical, physical);
        assert_eq!(selected.frame_threads, Some(physical * width));
        assert_eq!(selected.layer, None);
        let caches = [(32 << 20, allowed)];
        let shared = super::shared_l3_mask(&cores, &caches, fast);
        let background = spare_cores(allowed & shared, fast);
        assert_eq!(background, e_mask);
        // The GPU callback registered before placement uses the soft
        // SMT plan. DirectStorage uses our hard mask. They must agree.
        let hardware = build_cores_from_masks(&cores, &caches).unwrap();
        let plan = SmtPlan::from_cores(&hardware, allowed).unwrap();
        let soft = plan.background_lps.iter().fold(0u64, |m, lp| m | (1u64 << lp));
        assert_eq!(soft, background);
        let recording = recording_pool(selected, allowed, fast, background);
        if physical * width >= CONSOLE_PROCESSORS {
            assert_eq!((selected.bound, recording), (Some(p_mask as usize), None));
        } else {
            assert_eq!((selected.bound, recording), (None, Some(p_mask)));
        }
        assert_eq!(background & p_mask, 0);
    }
}

#[test]
fn background_excludes_unknown_and_non_shared_processors_before_counting_spares() {
    let cores: Vec<_> = (0..20).map(|i| (u8::from(i < 8), 1u64 << i)).collect();
    let fast = fastest_mask(&cores).unwrap();
    let caches = [(32, 0x10_0fff), (8, 0xf_f000)];
    let shared = super::shared_l3_mask(&cores, &caches, fast);
    assert_eq!(shared, 0xfff);
    assert_eq!(super::spare_cores(shared, fast), 0xf00);
    assert_eq!(super::spare_cores(shared & !0x100, fast), 0);
    assert_eq!(super::shared_l3_mask(&cores, &[], fast), 0);
}

#[test]
fn recording_preference_respects_role_and_restricted_or_small_pools() {
    use super::{TITLE_JOB_WORKER_ENTRY, TITLE_RENDER_ENTRIES, TITLE_SUBRENDER_ENTRY, recording_entry, recording_pool};
    for entry in TITLE_RENDER_ENTRIES.into_iter().chain([TITLE_SUBRENDER_ENTRY]) {
        assert!(recording_entry(Some(entry)));
    }
    for entry in [None, Some(0), Some(TITLE_JOB_WORKER_ENTRY)] {
        assert!(!recording_entry(entry));
    }
    // E cores first, P cores last. Masking off P cores cannot promote E cores.
    let cores: Vec<_> = (0..20).map(|i| (u8::from(i >= 12), 1u64 << i)).collect();
    let fast = fastest_mask(&cores).unwrap();
    let choose = |allowed| {
        let selected = select_cores(&cores, allowed, fast, fast, Mode::Fast);
        recording_pool(selected, allowed, fast, super::spare_cores(allowed, fast))
    };
    assert_eq!(choose(0xf_ffff), Some(0xff000));
    assert_eq!(choose(0x7_ffff), None);
    assert_eq!(choose(0xf_f00f), None);
    assert_eq!(choose(0xfff), None);
}

#[test]
fn split_is_automatic_and_respects_explicit_worker_policies() {
    use super::{auto_translators, parse_mode};
    for raw in [None, Some(""), Some("auto"), Some(" CCD ")] {
        assert_eq!(parse_mode(raw), Some(Mode::Ccd));
    }
    assert_eq!(parse_mode(Some(" Split ")), Some(Mode::Split));
    assert_eq!(parse_mode(Some("fast")), Some(Mode::Fast));
    assert_eq!(parse_mode(Some("PRIMARY")), Some(Mode::Primary));
    assert_eq!(parse_mode(Some("title")), Some(Mode::Title));
    assert_eq!(parse_mode(Some("free")), Some(Mode::Free));
    assert_eq!(parse_mode(Some("unknown")), None);
    assert!(auto_translators(None));
    assert!(auto_translators(Some(" AUTO ")));
    for raw in ["all", "off", "0", "false", "free", "fast"] {
        assert!(!auto_translators(Some(raw)));
    }
}

#[test]
fn split_partitions_equal_and_asymmetric_ccds_within_process_affinity() {
    let cores: Vec<_> = (0..16).map(|i| (1, 3u64 << (i * 2))).collect();
    let fast = fastest_mask(&cores).unwrap();
    let (first, second) = (0xffff, 0xffff_0000);
    let equal = largest_cache_mask(&[(32, first), (32, second)], fast);
    let split = |allowed| select_cores(&cores, allowed, equal, fast, Mode::Split);
    let both = split(fast);
    assert_eq!((both.bound, both.layer), (Some(0xffff), Some(0xffff_0000)));
    assert_eq!((both.physical, both.frame_threads), (8, Some(16)));
    assert_eq!(AudioCores::Fast.mask(both), both.layer);
    assert_eq!(AudioCores::Primary.mask(both), Some(0x5555_0000));
    assert_eq!(both.title_primary, Some(0x5555));
    assert_eq!(AudioCores::All.mask(both), None);
    let x3d = largest_cache_mask(&[(32, first), (96, second)], fast);
    let reversed = select_cores(&cores, fast, x3d, fast, Mode::Split);
    assert_eq!((reversed.bound, reversed.layer), (both.layer, both.bound));

    // Exactly eight spare threads suffice. Seven fall back to fast.
    let partial = split(0xff_ffff);
    assert_eq!(partial.layer, Some(0xff_0000));
    assert_eq!((partial.physical, partial.frame_threads), (4, Some(8)));
    assert_eq!(split(0x7f_ffff).layer, None);
    let restricted = split(second | 1);
    assert_eq!((restricted.bound, restricted.layer), (None, None));
    assert_eq!(split(second).bound, None);
    assert_eq!(split(second).layer, None);
    for mode in [Mode::Fast, Mode::Primary, Mode::Free, Mode::Title] {
        assert_eq!(select_cores(&cores, fast, equal, fast, mode).layer, None);
    }

    // 7900X3D: six cores per CCD, only one with the larger cache.
    let fast = 0xff_ffff;
    let preferred = largest_cache_mask(&[(96, 0xfff), (32, 0xff_f000)], fast);
    let six = select_cores(&cores[..12], fast, preferred, fast, Mode::Split);
    assert_eq!((six.bound, six.layer), (Some(0xfff), Some(0xff_f000)));
    assert_eq!((six.physical, six.frame_threads), (6, Some(12)));
    // 7900X: two small equal domains still keep their existing union.
    let equal = largest_cache_mask(&[(32, 0xfff), (32, 0xff_f000)], fast);
    let all = select_cores(&cores[..12], fast, equal, fast, Mode::Split);
    assert_eq!((all.bound, all.layer), (None, None));
}

#[test]
fn split_leaves_single_ccd_and_hybrid_frame_pools_unchanged() {
    let mut cores: Vec<_> = (0..8).map(|i| (1, 3u64 << (i * 2))).collect();
    let single = select_cores(&cores, 0xffff, 0xffff, 0xffff, Mode::Split);
    assert_eq!((single.bound, single.layer, single.frame_threads), (None, None, None));
    cores.extend((16..24).map(|i| (0, 1 << i)));
    let fast = fastest_mask(&cores).unwrap();
    let hybrid = select_cores(&cores, 0xff_ffff, fast, fast, Mode::Split);
    assert_eq!((hybrid.bound, hybrid.layer, hybrid.frame_threads), (Some(0xffff), None, Some(16)));
    assert_eq!(super::spare_cores(0xff_ffff, fast), 0xff_0000);
    let small = select_cores(&cores, 0xff_0fff, fast, fast, Mode::Split);
    assert_eq!((small.bound, small.layer, small.frame_threads), (None, None, Some(12)));
}

#[test]
fn background_ecores_are_decoupled_from_binding() {
    // A 6P+8E host is not hard-bound but still has spare E-cores.
    assert_eq!(super::spare_cores(0xf_ffff, 0x0fff), 0xf_f000);
    // Arrow Lake 8P (no SMT) + 16E.
    assert_eq!(super::spare_cores(0xff_ffff, 0xff), 0xff_ff00);
}

#[test]
fn title_entry_priorities_fix_the_console_inversion() {
    use super::{TITLE_JOB_WORKER_ENTRY, TITLE_RENDER_ENTRIES, TITLE_SUBRENDER_ENTRY, title_priority_for_entry};
    assert_eq!(title_priority_for_entry(Some(TITLE_SUBRENDER_ENTRY), 0), 2);
    assert_eq!(title_priority_for_entry(Some(TITLE_SUBRENDER_ENTRY), 2), 2);
    for render in TITLE_RENDER_ENTRIES {
        assert_eq!(title_priority_for_entry(Some(render), 1), 2);
    }
    // SysDependency jobs drop below recording; other job requests pass.
    assert_eq!(title_priority_for_entry(Some(TITLE_JOB_WORKER_ENTRY), 2), 0);
    assert_eq!(title_priority_for_entry(Some(TITLE_JOB_WORKER_ENTRY), 1), 1);
    assert_eq!(title_priority_for_entry(Some(TITLE_JOB_WORKER_ENTRY), 15), 15);
    // Unknown threads and lowerings below the request are untouched.
    assert_eq!(title_priority_for_entry(None, 2), 2);
    assert_eq!(title_priority_for_entry(Some(0x1234), 2), 2);
    assert_eq!(title_priority_for_entry(Some(TITLE_SUBRENDER_ENTRY), 15), 15);
    assert_eq!(super::title_entry_rva(std::ptr::null(), std::ptr::null_mut()), None);
}

#[test]
fn job_workers_use_the_spare_cores_only_when_asked() {
    use super::{Placement, TITLE_JOB_WORKER_ENTRY, TITLE_SUBRENDER_ENTRY, job_mask, job_worker};
    let hybrid = Placement { bound: Some(0xffff), ..Default::default() };
    let spare = 0xff_0000;
    assert_eq!(job_mask(None, hybrid, spare), None);
    assert_eq!(job_mask(Some("0"), hybrid, spare), None);
    assert_eq!(job_mask(Some(" All "), hybrid, spare), Some(0xff_ffff));
    // No spare cores, nothing bound, or the spare ones are another CCD's.
    assert_eq!(job_mask(Some("all"), hybrid, 0), None);
    assert_eq!(job_mask(Some("all"), Placement::default(), spare), None);
    for ccd in [Placement { layer: Some(spare), ..hybrid }, Placement { offload: Some(spare as u64), ..hybrid }] {
        assert_eq!(job_mask(Some("all"), ccd, spare), None);
    }
    // The mixer shares the entry, but asks for time critical.
    assert!(job_worker(Some(TITLE_JOB_WORKER_ENTRY), 2));
    assert!(!job_worker(Some(TITLE_JOB_WORKER_ENTRY), 15));
    assert!(!job_worker(Some(TITLE_SUBRENDER_ENTRY), 2));
    assert!(!job_worker(None, 2));
}

#[test]
fn audio_cores_mode_parsing_defaults_to_fast() {
    for value in [None, Some("fast"), Some("invalid")] {
        assert_eq!(AudioCores::parse(value), AudioCores::Fast);
    }
    assert_eq!(AudioCores::parse(Some(" primary ")), AudioCores::Primary);
    assert_eq!(AudioCores::parse(Some("all")), AudioCores::All);
}

#[test]
fn unknown_topology_estimates_smt_without_overriding_known_core_counts() {
    assert_eq!(super::physical_or_estimate(0, 16), 8);
    assert_eq!(super::physical_or_estimate(0, 1), 1);
    assert_eq!(super::physical_or_estimate(0, 0), 1);
    assert_eq!(super::physical_or_estimate(16, 16), 16);
}

#[test]
fn primary_audio_preserves_translated_title_masks() {
    assert!(!AudioCores::Primary.overrides_title(Mode::Title));
    assert!(AudioCores::Primary.overrides_title(Mode::Fast));
    assert!(!AudioCores::All.overrides_title(Mode::Fast));
}

#[test]
fn primary_mask_extracts_one_logical_cpu_per_physical_fast_core() {
    let uniform: Vec<_> = (0..8).map(|i| (1, 3u64 << (2 * i))).collect();
    let mut hybrid = uniform[..6].to_vec();
    hybrid.extend((12..20).map(|i| (0, 1 << i)));
    let plain: Vec<_> = (0..8).map(|i| (0, 1 << i)).collect();
    for (cores, allowed, fast, primary, physical) in [
        (&uniform, 0xffff, None, Some(0x5555), 8),
        (&hybrid, 0xfffff, None, Some(0x0555), 6),
        (&plain, 0xff, None, None, 8),
        (&uniform, 0x0002, None, None, 1),
        (&uniform, 0x000e, None, Some(0x0006), 2),
        (&hybrid, 0xff002, None, Some(2), 1),
    ] {
        let mask = fastest_mask(cores).unwrap();
        let selected = select_cores(cores, allowed, mask, mask, Mode::Fast);
        assert_eq!(selected.physical, physical);
        assert_eq!(AudioCores::Fast.mask(selected), fast);
        assert_eq!(AudioCores::Primary.mask(selected), primary);
        assert_eq!(AudioCores::All.mask(selected), None);
        let global = select_cores(cores, allowed, mask, mask, Mode::Primary);
        assert_eq!(global.bound, primary);
        assert_eq!(AudioCores::Fast.mask(global), primary);
        assert_eq!(AudioCores::All.mask(global), None);
    }
    assert_eq!(AudioCores::Primary.mask(Default::default()), None);
}

#[test]
fn title_audio_registers_once_and_reverts_only_successful_registrations() {
    use super::{ProAudio, TITLE_AUDIO, ensure_title_audio};
    use std::ffi::c_void;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    static REVERTS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" fn revert(_: *mut c_void) -> i32 {
        REVERTS.fetch_add(1, Relaxed);
        1
    }
    for success in [false, true] {
        std::thread::spawn(move || {
            for priority in [2, i32::MAX] {
                ensure_title_audio(priority, || panic!("unexpected registration"));
            }
            let mut attempts = 0;
            for _ in 0..3 {
                ensure_title_audio(15, || {
                    attempts += 1;
                    success.then(|| ProAudio { handle: std::ptr::dangling_mut(), revert })
                });
            }
            assert_eq!(attempts, 1);
            assert_eq!(REVERTS.load(Relaxed), 0);
            drop(TITLE_AUDIO.take());
        }).join().unwrap();
        assert_eq!(REVERTS.load(Relaxed), usize::from(success));
    }
}

#[test]
fn title_audio_mmcss_reverts_on_self_demotion_and_can_register_again() {
    use super::{ProAudio, THREAD_PRIORITY_TIME_CRITICAL, TITLE_ATTEMPTED, current_thread, set_thread_priority};
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

    static REVERTS: AtomicUsize = AtomicUsize::new(0);
    unsafe extern "system" fn revert(_: *mut std::ffi::c_void) -> i32 {
        REVERTS.fetch_add(1, Relaxed);
        1
    }

    // Use real Windows priority changes on a disposable thread. Only the
    // AVRT calls are simulated so the test also runs without the service.
    std::thread::spawn(|| {
        let thread = current_thread();
        let set = |priority, enabled| {
            set_thread_priority(thread, priority, enabled, || {
                assert!(enabled);
                assert_eq!(priority, THREAD_PRIORITY_TIME_CRITICAL);
                Some(ProAudio { handle: std::ptr::dangling_mut(), revert })
            })
        };
        for (enabled, before) in [(false, 0), (true, 0), (true, 1)] {
            assert_ne!(set(THREAD_PRIORITY_TIME_CRITICAL, enabled), 0);
            assert_eq!(TITLE_ATTEMPTED.get(), enabled);
            assert_eq!(REVERTS.load(Relaxed), before);
            assert_ne!(set(0, enabled), 0);
            assert!(!TITLE_ATTEMPTED.get());
            assert_eq!(REVERTS.load(Relaxed), before + usize::from(enabled));
        }
    }).join().unwrap();
    assert_eq!(REVERTS.load(Relaxed), 2);
}

#[test]
fn suspended_title_audio_registers_on_the_target_before_its_first_instruction() {
    use std::ptr::{null, null_mut};
    use windows_sys::Win32::Foundation::{CloseHandle, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{GetExitCodeThread, ResumeThread, WaitForSingleObject};

    extern "system" fn entry(_: *mut std::ffi::c_void) -> u32 {
        u32::from(super::TITLE_ATTEMPTED.get())
    }

    // Each process reads the opt-in once. Exercise all settings without
    // changing the environment under other tests.
    let Ok(expected) = std::env::var("VODKA_TEST_AUDIO_MMCSS") else {
        for value in [None, Some("0"), Some("1")] {
            let mut child = std::process::Command::new(std::env::current_exe().unwrap());
            child.args(["--exact", std::thread::current().name().unwrap()])
                .env("VODKA_TEST_AUDIO_MMCSS", value.unwrap_or("0"))
                .env_remove("LARP_AUDIO_MMCSS");
            if let Some(value) = value {
                child.env("LARP_AUDIO_MMCSS", value);
            }
            let output = child.output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(
                output.status.success() && stdout.contains("1 passed;"),
                "{stdout}{}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        return;
    };
    for priority in [0, super::THREAD_PRIORITY_TIME_CRITICAL] {
        let thread = super::CreateThread(
            null(), 0, entry as *const _, null_mut(), super::CREATE_SUSPENDED, null_mut(),
        );
        assert!(!thread.is_null());
        let set = super::SetThreadPriority(thread, priority);
        let mut attempted = 0;
        // SAFETY: this test owns the handle. The entry uses no borrowed data
        // and returns whether it attempted MMCSS, independent of OS support.
        let (resumed, wait, read) = unsafe {
            let resumed = ResumeThread(thread);
            let wait = WaitForSingleObject(thread, 5000);
            let read = GetExitCodeThread(thread, &mut attempted);
            CloseHandle(thread);
            (resumed, wait, read)
        };
        assert_ne!(set, 0);
        assert_eq!(resumed, 1);
        assert_eq!(wait, WAIT_OBJECT_0);
        assert_ne!(read, 0);
        assert_eq!(attempted, u32::from(expected == "1" && priority == super::THREAD_PRIORITY_TIME_CRITICAL));
        assert!(!super::TITLE_ATTEMPTED.get());
    }
}

#[test]
fn recording_priority_and_audio_mmcss_require_explicit_opt_in() {
    for value in [None, Some("0"), Some("off"), Some("false"), Some("other")] {
        assert!(!super::priority_opt_in(value));
    }
    for value in [" 1 ", "ON", "true"] {
        assert!(super::priority_opt_in(Some(value)));
    }
}

#[test]
fn recording_priority_respects_title_cap_and_restores_after_nested_phases() {
    use std::cell::Cell;
    for (cap, expected) in [(None, 2), (Some(15), 2), (Some(1), 1), (Some(0), 0), (Some(-2), -2)] {
        let priority = Cell::new(-2);
        let writes = Cell::new(0);
        let get = || priority.get();
        let set = |p| {
            priority.set(p);
            writes.set(writes.get() + 1);
            true
        };
        let result = super::record_at_priority(cap, get, set, || {
            assert_eq!(get(), expected);
            let nested = super::record_at_priority(cap, get, set, get);
            assert_eq!(get(), expected);
            nested
        });
        assert_eq!(result, expected);
        assert_eq!(get(), -2);
        assert_eq!(writes.get(), if expected == -2 { 0 } else { 2 });
    }
}

#[test]
fn recording_priority_leaves_higher_priorities_and_failed_calls_alone() {
    for existing in [2, 15, i32::MAX] {
        let result = super::record_at_priority(None, || existing, |_| panic!("unexpected write"), || 42);
        assert_eq!(result, 42);
    }
    let result = super::record_at_priority(
        None,
        || 0,
        |p| {
            assert_eq!(p, 2);
            false
        },
        || 42,
    );
    assert_eq!(result, 42);
}

#[test]
fn recording_priority_preserves_a_change_during_the_phase() {
    use std::cell::Cell;
    for changed in [-1, 1, 15, i32::MAX] {
        let priority = Cell::new(0);
        super::record_at_priority(
            None,
            || priority.get(),
            |p| {
                priority.set(p);
                true
            },
            || {
                assert_eq!(priority.get(), 2);
                priority.set(changed);
            },
        );
        assert_eq!(priority.get(), changed);
    }
}

#[test]
fn ecoqos_opt_out_is_default_on_with_an_off_switch() {
    for value in [None, Some(""), Some("1"), Some("on"), Some("TRUE")] {
        assert!(super::ecoqos_opt_out(value));
    }
    for value in ["0", "off", "OFF", "false", "no", " allow "] {
        assert!(!super::ecoqos_opt_out(Some(value)));
    }
}

#[test]
fn full_speed_opt_out_succeeds_on_this_thread() {
    use windows_sys::Win32::System::Threading::{
        GetCurrentThread, GetThreadInformation, THREAD_POWER_THROTTLING_CURRENT_VERSION,
        THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_STATE, ThreadPowerThrottling,
    };
    // SAFETY: the calling thread's pseudo-handle, used synchronously.
    let thread = unsafe { GetCurrentThread() };
    super::full_speed(thread);
    let mut state = THREAD_POWER_THROTTLING_STATE {
        Version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
        ControlMask: 0,
        StateMask: 0,
    };
    // SAFETY: `state` outlives the call.
    let ok = unsafe {
        GetThreadInformation(thread, ThreadPowerThrottling, (&raw mut state).cast(), size_of_val(&state) as u32)
    };
    if ok != 0 {
        assert_eq!(state.ControlMask & THREAD_POWER_THROTTLING_EXECUTION_SPEED, THREAD_POWER_THROTTLING_EXECUTION_SPEED);
        assert_eq!(state.StateMask & THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0);
    }
}

#[test]
fn background_affinity_respects_classes_and_process_restrictions() {
    assert_eq!(super::spare_cores(0xffff, 0x0fff), 0xf000);
    assert_eq!(super::spare_cores(0x7fff, 0x0fff), 0);
    assert_eq!(super::spare_cores(0xffff, 0xffff), 0);
    assert_eq!(super::spare_cores(0xf001, 0x0fff), 0);
}

#[test]
fn symmetric_l3_domains_choose_one_console_sized_domain() {
    let first = 0xffff;
    let second = 0xffff_0000;
    assert_eq!(
        largest_cache_mask(&[(32, second), (32, first)], first | second),
        first
    );
}

#[test]
fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
    let first = 0x0fff;
    let second = 0x0fff_0000;
    assert_eq!(
        largest_cache_mask(&[(32, first), (32, second)], first | second),
        first | second
    );
}

#[test]
fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
    let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
    let second_fourteen = fourteen << 16;
    assert_eq!(
        largest_cache_mask(
            &[(32, second_fourteen), (32, fourteen)],
            fourteen | second_fourteen
        ),
        fourteen
    );

    let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
    let second_thirteen = thirteen << 16;
    assert_eq!(
        largest_cache_mask(
            &[(32, second_thirteen), (32, thirteen)],
            thirteen | second_thirteen
        ),
        thirteen | second_thirteen
    );
}

#[test]
fn unequal_l3_sizes_keep_the_largest_domain() {
    let first = 0xffff;
    let second = 0xffff_0000;
    assert_eq!(
        largest_cache_mask(&[(32, first), (96, second)], first | second),
        second
    );
}

#[test]
fn a_single_largest_l3_domain_keeps_existing_selection() {
    let larger_cache = 0x0fff;
    let smaller_cache = 0xffff_0000;
    assert_eq!(
        largest_cache_mask(
            &[(96, larger_cache), (32, smaller_cache)],
            larger_cache | smaller_cache
        ),
        larger_cache
    );
}

#[test]
fn selected_l3_mask_is_limited_to_the_fastest_class() {
    let first = 0xffff;
    let fastest = 0x00ff;
    assert_eq!(largest_cache_mask(&[(96, first)], fastest), fastest);
}

#[test]
fn no_l3_cache_data_returns_an_empty_mask() {
    assert_eq!(largest_cache_mask(&[], u64::MAX), 0);
}

// After larp-more-better v0.7.0, GPL-3.0-or-later.
#[test]
fn no_lpe_is_opt_in_and_excludes_only_soc_lpe_cores() {
    use super::{no_lpe_mask, parse_mode};
    for raw in ["no-lpe", " NoLpe ", "no_lpe"] {
        assert_eq!(parse_mode(Some(raw)), Some(Mode::NoLpe));
    }
    // The default stays ccd (AMD) / fast (others): no-lpe is never automatic.
    assert_eq!(parse_mode(None), Some(Mode::Ccd));

    // Core Ultra 9 185H: 6P/12T + 8 ring E (shared L3) + 2 LP-E (no L3).
    let allowed = (1u64 << 22) - 1;
    let p_l3 = (1u64 << 20) - 1;
    let lpe = allowed & !p_l3;
    assert_eq!(no_lpe_mask(true, p_l3, lpe, true, allowed), Some(p_l3));
    // Core Ultra 9 285H: 6P/6T + 8 ring E + 2 LP-E keeps exactly 14.
    let allowed = (1u64 << 16) - 1;
    let p_l3 = (1u64 << 14) - 1;
    assert_eq!(no_lpe_mask(true, p_l3, allowed & !p_l3, true, allowed), Some(p_l3));
    // 2-tier i9-12900K (8P/16T + 8E, no LP-E): nothing to exclude.
    let allowed = (1u64 << 24) - 1;
    assert_eq!(no_lpe_mask(true, allowed, 0, true, allowed), None);
    // Lunar Lake 4P + 4 LP-E: too few others for the console's processors.
    let allowed = 0xff;
    assert_eq!(no_lpe_mask(true, 0x0f, 0xf0, false, allowed), None);
    // Uniform Ryzen: never hybrid.
    let allowed = u64::from(u32::MAX);
    assert_eq!(no_lpe_mask(false, allowed, 0, false, allowed), None);
    // A process mask without the LP-E cores leaves nothing to do.
    let allowed = (1u64 << 20) - 1;
    assert_eq!(no_lpe_mask(true, allowed, 0x30_0000, true, allowed), None);
}

#[test]
fn no_lpe_places_like_fast() {
    use super::{fastest_mask, select_cores};
    // 185H: 12 P-core LPs (< 14) are not hard-bound in either mode.
    let mut cores: Vec<(u8, u64)> = (0..6).map(|i| (1u8, 3u64 << (i * 2))).collect();
    cores.extend((12..22).map(|lp| (0u8, 1u64 << lp)));
    let fast = fastest_mask(&cores).unwrap();
    let allowed = (1u64 << 22) - 1;
    let a = select_cores(&cores, allowed, fast, fast, Mode::Fast);
    let b = select_cores(&cores, allowed, fast, fast, Mode::NoLpe);
    assert_eq!((a.bound, a.layer, a.frame_threads), (b.bound, b.layer, b.frame_threads));
    assert_eq!(b.bound, None);
    assert_eq!(b.no_lpe, None);
}

/// `cores` of `n` SMT cores (two siblings each) from processor 0, fast class.
fn smt_cores(n: usize) -> Vec<(u8, u64)> {
    (0..n).map(|i| (1u8, 3u64 << (i * 2))).collect()
}

const MIB: u64 = 1024 * 1024;

#[test]
fn ccd_keeps_9950x3d_frame_threads_on_the_vcache_ccd_and_offloads_background() {
    use larp_core::thread_policy::{CcdLayout, classify_ccd_layout};
    // Ryzen 9 9950X3D / 7950X3D: CCD0 (0..16) has 96 MiB, CCD1 (16..32) 32 MiB.
    let cores = smt_cores(16);
    let fast = fastest_mask(&cores).unwrap();
    let (ccd0, ccd1) = (0xffffu64, 0xffff_0000u64);
    let caches = [(96 * MIB, ccd0), (32 * MIB, ccd1)];
    let preferred = largest_cache_mask(&caches, fast);
    assert_eq!(preferred, ccd0);
    assert!(matches!(
        classify_ccd_layout(&caches, fast),
        Some(CcdLayout::Asymmetric { vcache, other, .. }) if vcache == ccd0 && other == ccd1
    ));

    let p = select_cores(&cores, fast, preferred, fast, Mode::Ccd);
    // Title and every layer frame thread share the V-Cache CCD (no split).
    assert_eq!((p.bound, p.layer), (Some(ccd0 as usize), None));
    assert_eq!((p.physical, p.frame_threads), (8, Some(16)));
    assert_eq!(p.title_primary, Some(0x5555));
    // Only background work moves to the frequency CCD.
    assert_eq!(p.offload, Some(ccd1));
    assert_eq!(p.offload.unwrap() & preferred, 0);
    // Audio follows the frame threads onto the V-Cache CCD.
    assert_eq!(AudioCores::Fast.mask(p), Some(ccd0 as usize));
    assert_eq!(AudioCores::Primary.mask(p), Some(0x5555));

    // V-Cache die reported second: everything mirrors onto CCD1.
    let caches = [(32 * MIB, ccd0), (96 * MIB, ccd1)];
    let preferred = largest_cache_mask(&caches, fast);
    let mirrored = select_cores(&cores, fast, preferred, fast, Mode::Ccd);
    assert_eq!((mirrored.bound, mirrored.layer, mirrored.offload), (Some(ccd1 as usize), None, Some(ccd0)));

    // Explicit `split` keeps the hard frame split onto the other CCD.
    let split = select_cores(&cores, fast, ccd0, fast, Mode::Split);
    assert_eq!((split.bound, split.layer, split.offload), (Some(ccd0 as usize), Some(ccd1 as usize), None));
    // `fast` matches 0.3.0: frame threads on the V-Cache CCD, background free.
    let fast_mode = select_cores(&cores, fast, ccd0, fast, Mode::Fast);
    assert_eq!((fast_mode.bound, fast_mode.layer, fast_mode.offload), (p.bound, None, None));
    assert_eq!(fast_mode.frame_threads, p.frame_threads);
}

#[test]
fn ccd_keeps_symmetric_16_core_frame_threads_on_one_ccd() {
    use larp_core::thread_policy::{CcdLayout, classify_ccd_layout};
    // Ryzen 9 9950X / 7950X: two equal 32 MiB CCDs.
    let cores = smt_cores(16);
    let fast = fastest_mask(&cores).unwrap();
    let caches = [(32 * MIB, 0xffff), (32 * MIB, 0xffff_0000)];
    assert!(matches!(classify_ccd_layout(&caches, fast), Some(CcdLayout::Symmetric { domains: 2, .. })));
    let preferred = largest_cache_mask(&caches, fast);
    let p = select_cores(&cores, fast, preferred, fast, Mode::Ccd);
    assert_eq!((p.bound, p.layer, p.offload), (Some(0xffff), None, Some(0xffff_0000)));
    assert_eq!(p.frame_threads, Some(16));
}

#[test]
fn ryzen_5950x_uses_second_equal_ccd_when_first_is_clipped() {
    let cores = smt_cores(16);
    let fast = fastest_mask(&cores).unwrap();
    let caches = [(32 * MIB, 0xffff), (32 * MIB, 0xffff_0000)];
    let allowed = fast & !7;
    let preferred = super::cache_mask_for_process(&caches, fast, allowed);
    let p = select_cores(&cores, allowed, preferred, fast, Mode::Ccd);
    assert_eq!(p.bound, Some(0xffff_0000));
    assert_eq!(p.offload, Some(0xfff8));
    assert_eq!(AudioCores::Fast.mask(p), p.bound);
    assert_eq!(super::cache_mask_for_process(&caches, fast, fast & !3), 0xffff);
    let x3d = [(96 * MIB, 0xffff), caches[1]];
    assert_eq!(super::cache_mask_for_process(&x3d, fast, allowed), 0xffff);
}

#[test]
fn alder_lake_12900k_keeps_frame_and_audio_on_p_cores() {
    let mut cores = smt_cores(8);
    cores.extend((16..24).map(|lp| (0, 1u64 << lp)));
    let fast = fastest_mask(&cores).unwrap();
    let all = 0xff_ffff;
    let preferred = super::cache_mask_for_process(&[(30 * MIB, all)], fast, all);
    let p = select_cores(&cores, all, preferred, fast, Mode::Ccd);
    assert_eq!((p.bound, p.layer, p.offload), (Some(0xffff), None, None));
    assert_eq!(AudioCores::Fast.mask(p), p.bound);
    assert_eq!(AudioCores::Primary.mask(p), Some(0x5555));
    assert_eq!(super::spare_cores(all, fast), 0xff_0000);
}

#[test]
fn ccd_respects_process_affinity_and_small_ccds() {
    let cores = smt_cores(16);
    let fast = fastest_mask(&cores).unwrap();
    let (ccd0, ccd1) = (0xffffu64, 0xffff_0000u64);
    // One CCD0 sibling masked off still leaves 15 >= 14 frame processors.
    let p = select_cores(&cores, fast & !2, ccd0, fast, Mode::Ccd);
    assert_eq!((p.bound, p.layer, p.offload), (Some((ccd0 & !2) as usize), None, Some(ccd1)));
    // Fewer than eight other processors: no offload pool, placed as fast.
    let p = select_cores(&cores, 0x7f_ffff, ccd0, fast, Mode::Ccd);
    assert_eq!((p.bound, p.layer, p.offload), (Some(ccd0 as usize), None, None));
    // Process limited to the frequency CCD: nothing to partition.
    let p = select_cores(&cores, ccd1, ccd0, fast, Mode::Ccd);
    assert_eq!((p.bound, p.layer, p.offload), (None, None, None));
    // A remnant of the preferred CCD keeps neither colocation nor split.
    let p = select_cores(&cores, ccd1 | 1, ccd0, fast, Mode::Ccd);
    assert_eq!((p.bound, p.layer, p.offload), (None, None, None));

    // 7900X3D (6+6): the V-Cache CCD gives only twelve processors, so the
    // existing split stays (title on 96 MiB, frame threads on the other).
    let six = smt_cores(12);
    let fast = 0xff_ffff;
    let preferred = largest_cache_mask(&[(96 * MIB, 0xfff), (32 * MIB, 0xff_f000)], fast);
    let p = select_cores(&six, fast, preferred, fast, Mode::Ccd);
    assert_eq!((p.bound, p.layer, p.offload), (Some(0xfff), Some(0xff_f000), None));
    assert_eq!(p, select_cores(&six, fast, preferred, fast, Mode::Split));
    // 7900X: two equal 12-processor CCDs keep their union, unbound.
    let equal = largest_cache_mask(&[(32 * MIB, 0xfff), (32 * MIB, 0xff_f000)], fast);
    let p = select_cores(&six, fast, equal, fast, Mode::Ccd);
    assert_eq!((p.bound, p.layer, p.offload), (None, None, None));
}

#[test]
fn ccd_leaves_single_ccd_x3d_and_intel_hybrid_placement_unchanged() {
    use larp_core::thread_policy::{CcdLayout, classify_ccd_layout};
    // 9800X3D / 7800X3D: one 96 MiB CCD of 8C/16T. Same as fast and split.
    let cores = smt_cores(8);
    let fast = fastest_mask(&cores).unwrap();
    assert_eq!(classify_ccd_layout(&[(96 * MIB, 0xffff)], fast), Some(CcdLayout::Single));
    let preferred = largest_cache_mask(&[(96 * MIB, 0xffff)], fast);
    for mode in [Mode::Ccd, Mode::Split, Mode::Fast] {
        let p = select_cores(&cores, 0xffff, preferred, fast, mode);
        assert_eq!((p.bound, p.layer, p.offload, p.frame_threads), (None, None, None, None), "{mode:?}");
    }

    // i9-13900K class 8P/16T + 16E, one ring L3: E-cores are never a CCD.
    let mut cores = smt_cores(8);
    cores.extend((16..32).map(|lp| (0u8, 1u64 << lp)));
    let fast = fastest_mask(&cores).unwrap();
    assert_eq!(fast, 0xffff);
    let all = 0xffff_ffffu64;
    assert_eq!(classify_ccd_layout(&[(36 * MIB, all)], fast), Some(CcdLayout::Single));
    let ccd = select_cores(&cores, all, fast, fast, Mode::Ccd);
    let fast_mode = select_cores(&cores, all, fast, fast, Mode::Fast);
    assert_eq!(ccd, fast_mode);
    assert_eq!((ccd.bound, ccd.layer, ccd.offload, ccd.frame_threads), (Some(0xffff), None, None, Some(16)));
    // Spare ring E-cores still take background work as before.
    assert_eq!(super::spare_cores(all & super::shared_l3_mask(&cores, &[(36 * MIB, all)], fast), fast), 0xffff_0000);
}
