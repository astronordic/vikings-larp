use super::*;

const GB: u64 = 1 << 30;

#[test]
fn config_stamp_waits_for_five_seconds_of_world_rendering() {
    assert!(!ready_to_stamp(None));
    assert!(!ready_to_stamp(Some(Duration::from_millis(4999))));
    assert!(ready_to_stamp(Some(Duration::from_secs(5))));
}

#[test]
fn config_fit_accounts_for_streaming_headroom_and_output() {
    let mut cfg = Config {
        console: Console::SeriesS,
        output: (1920, 1080),
        preset: Some("K".into()),
        ..Default::default()
    };
    assert_eq!(cfg.estimate_gb(), 5.4);
    for budget in [68 * GB / 10, 7 * GB, 72 * GB / 10] {
        assert_eq!(cfg.fit(budget, "ampere"), "fits");
    }
    cfg.rr = true;
    assert_eq!(cfg.fit(7 * GB, "ampere"), "fits");
    assert_eq!(cfg.fit(68 * GB / 10, "ampere"), "tight");
    cfg.fg = 2;
    assert_eq!(cfg.fit(7 * GB, "ampere"), "tight");
    assert_eq!(cfg.fit(145 * GB / 10, "ada"), "fits");
    cfg.warp = true;
    assert_eq!(cfg.estimate_gb(), 7.0);
    assert_eq!(cfg.fit(7 * GB, "ampere"), "over");
    assert_eq!(cfg.fit(7 * GB + 1, "ampere"), "tight");
    assert_eq!(cfg.fit(101 * GB / 10, "ampere"), "fits");
    assert_eq!(cfg.fit(145 * GB / 10, "ada"), "fits");

    let mut x = Config { console: Console::SeriesX, output: (2560, 1440), ..Default::default() };
    assert_eq!(x.estimate_gb(), 6.2);
    assert_eq!(x.fit(7 * GB, "ampere"), "fits");
    x.output = (3840, 2160);
    assert_eq!(x.estimate_gb(), 6.8);
    assert_eq!(x.fit(7 * GB, "ampere"), "tight");
    x.neural = true;
    for (fg, estimate) in [(1, 7.6), (2, 8.05), (3, 8.2), (4, 8.35)] {
        x.fg = fg;
        assert_eq!(x.estimate_gb(), estimate);
    }
}

#[test]
fn adapter_families_and_heavy_presets_are_separate_from_memory_cost() {
    for (name, arch) in [
        ("NVIDIA GeForce RTX 2080 Ti", "turing"),
        ("NVIDIA TITAN RTX", "turing"),
        ("GeForce GTX 1660 SUPER", "turing"),
        ("NVIDIA GeForce RTX 3070 Laptop GPU", "ampere"),
        ("GeForce RTX 4070", "ada"),
        ("geforce rtx5090", "blackwell"),
        ("NVIDIA RTX A4000", "ampere"),
        ("NVIDIA RTX 5000 Ada Generation", "ada"),
        ("NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "blackwell"),
        ("Microsoft Basic Display Adapter", "unknown"),
    ] {
        assert_eq!(architecture(name), arch, "{name}");
        let mut cfg = Config::default();
        let base = cfg.estimate_gb();
        for preset in ["K", "L", "M"] {
            cfg.preset = Some(preset.into());
            let heavy = preset != "K" && matches!(arch, "turing" | "ampere");
            assert_eq!(cfg.heavy_preset(arch), heavy);
            assert_eq!(cfg.fit(101 * GB / 10, arch), if heavy { "tight" } else { "fits" });
            assert_eq!(cfg.fit(5 * GB, arch), "over");
            assert_eq!(cfg.estimate_gb(), base);
            cfg.rr = true;
            assert!(!cfg.heavy_preset(arch));
            assert_eq!(cfg.fit(101 * GB / 10, arch), "fits");
            cfg.rr = false;
        }
    }
}

fn usage(used: u64, budget: u64) -> Option<Usage> {
    Some(Usage { used, budget })
}

/// A healthy GPU-bound frame on a 16 GB card with plenty of RAM.
fn healthy() -> AdvisorSample {
    AdvisorSample {
        fps: Some(55.0),
        gpu_busy: Some(97.0),
        vram: usage(9 * GB, 15 * GB),
        shared: usage(GB / 2, 16 * GB),
        pressure_level: 0,
        commit_left: Some(20 * GB),
        compiling: 0,
        startup: false,
        cap: None,
        neural_rendering: false,
        ray_reconstruction: false,
        frame_generation: true,
    }
}

/// Steady at a 60 FPS cap, the GPU half busy.
fn capped() -> AdvisorSample {
    AdvisorSample { cap: Some(60), fps: Some(60.0), gpu_busy: Some(50.0), ..healthy() }
}

/// The card past its budget.
fn spilling() -> AdvisorSample {
    AdvisorSample { vram: usage(16 * GB, 15 * GB), ..healthy() }
}

/// Which alerts' problems `s` has.
fn on(s: &AdvisorSample) -> [bool; KINDS.len()] {
    conditions(s).map(|c| c.is_some())
}

/// Causes for the problems `on` names, as a sample would give.
fn causes(on: [bool; KINDS.len()]) -> [Option<Cause>; KINDS.len()] {
    let [vram, memory, shared, shaders] = on;
    [
        vram.then_some(Cause::Vram { usage: Usage { used: 16 * GB, budget: 15 * GB }, fix: VramFix::TextureDetail }),
        memory.then_some(Cause::LowCommit { left: GB }),
        shared.then_some(Cause::SharedFull { usage: Usage { used: 17 * GB, budget: 16 * GB } }),
        shaders.then_some(Cause::Shaders { left: 50 }),
    ]
}

#[test]
fn diagnose_names_every_limiter_in_priority_order() {
    let s = healthy();
    assert_eq!(diagnose(&s), Diagnosis::GpuBound { busy: 97.0, fix: GpuFix::Resolution });
    let nr = AdvisorSample { neural_rendering: true, ..s };
    assert_eq!(diagnose(&nr), Diagnosis::GpuBound { busy: 97.0, fix: GpuFix::NeuralRendering });
    let no_fg = AdvisorSample { frame_generation: false, ..s };
    assert_eq!(diagnose(&no_fg), Diagnosis::GpuBound { busy: 97.0, fix: GpuFix::FrameGeneration });
    let cpu = AdvisorSample { gpu_busy: Some(54.0), fps: Some(31.0), frame_generation: false, ..s };
    assert_eq!(diagnose(&cpu), Diagnosis::CpuBound { busy: 54.0, frame_generation: false });
    assert!(diagnose(&cpu).summary().contains("enable Frame Gen"));
    let cpu_fg = AdvisorSample { frame_generation: true, ..cpu };
    assert!(diagnose(&cpu_fg).summary().contains("close background apps"));
    // A card that waits a little, or frames that come fast: no problem.
    assert_eq!(diagnose(&AdvisorSample { gpu_busy: Some(78.0), ..cpu }), Diagnosis::Fine { busy: 78.0 });
    assert_eq!(diagnose(&AdvisorSample { fps: Some(92.0), ..cpu }), Diagnosis::Fine { busy: 54.0 });
    let capped = AdvisorSample { cap: Some(60), fps: Some(59.4), gpu_busy: Some(40.0), ..s };
    assert_eq!(diagnose(&capped), Diagnosis::FrameCap { cap: 60 });
    let under_cap = AdvisorSample { cap: Some(60), fps: Some(50.0), ..s };
    assert!(matches!(diagnose(&under_cap), Diagnosis::GpuBound { .. }));
    // Ten pipelines are the limiter even at the cap; four only below it.
    let compiling = AdvisorSample { compiling: 10, ..capped };
    assert_eq!(diagnose(&compiling), Diagnosis::CompilingShaders { left: 10 });
    assert_eq!(diagnose(&AdvisorSample { compiling: 4, ..capped }), Diagnosis::FrameCap { cap: 60 });
    let dipping = AdvisorSample { compiling: 4, fps: Some(40.0), ..capped };
    assert_eq!(diagnose(&dipping), Diagnosis::CompilingShaders { left: 4 });
    let shared = AdvisorSample { shared: usage(17 * GB, 16 * GB), ..compiling };
    assert_eq!(diagnose(&shared), Diagnosis::LowMemory { left: 0, shared: true });
    let commit = AdvisorSample { commit_left: Some(GB + GB / 2), ..shared };
    assert_eq!(diagnose(&commit), Diagnosis::LowMemory { left: GB + GB / 2, shared: false });
    // Past its budget the card spills whatever the frame rate.
    let vram = AdvisorSample { vram: usage(15 * GB + 1, 15 * GB), ..commit };
    assert_eq!(
        diagnose(&vram),
        Diagnosis::VramFull { usage: Usage { used: 15 * GB + 1, budget: 15 * GB }, fix: VramFix::TextureDetail }
    );
    // Textures thinned on a card with 6 of 15 GB free are not its doing.
    for pressure_level in 1..=4 {
        let pressure = AdvisorSample { pressure_level, ..s };
        assert!(matches!(diagnose(&pressure), Diagnosis::GpuBound { .. }), "{pressure_level}");
    }
    let unknown = AdvisorSample { gpu_busy: None, ..s };
    assert_eq!(diagnose(&unknown), Diagnosis::Measuring);
    let nan = AdvisorSample { gpu_busy: Some(f32::NAN), ..s };
    assert_eq!(diagnose(&nan), Diagnosis::Measuring);
}

#[test]
fn thresholds_sit_where_the_design_puts_them() {
    let s = healthy();
    let full = |s: &AdvisorSample| vram_full(s).is_some();
    for fps in [Some(20.0), Some(60.0), None] {
        // Past the budget the card is full, at it not yet: the layer
        // keeps a card in use to just under it on purpose.
        assert!(full(&AdvisorSample { vram: usage(100 * GB + 1, 100 * GB), fps, ..s }));
        assert!(!full(&AdvisorSample { vram: usage(100 * GB, 100 * GB), fps, ..s }));
        // From 97% with near textures thinned as well.
        let at = AdvisorSample { pressure_level: 2, vram: usage(97 * GB, 100 * GB), fps, ..s };
        assert!(full(&at));
        assert!(!full(&AdvisorSample { pressure_level: 1, ..at }));
        assert!(!full(&AdvisorSample { pressure_level: 4, vram: usage(97 * GB - 1, 100 * GB), ..at }));
    }
    // Capped, the frames suffer under 90% of the cap.
    assert!(impaired(&AdvisorSample { cap: Some(60), fps: Some(53.9), ..s }));
    assert!(!impaired(&AdvisorSample { cap: Some(60), fps: Some(54.0), ..s }));
    assert!(!impaired(&AdvisorSample { cap: Some(30), fps: Some(30.0), ..s }));
    // Under 2 GB of commit headroom is low.
    assert!(low_commit(&AdvisorSample { commit_left: Some(2 * GB - 1), ..s }).is_some());
    assert!(low_commit(&AdvisorSample { commit_left: Some(2 * GB), ..s }).is_none());
    assert!(low_commit(&AdvisorSample { commit_left: None, ..s }).is_none());
    // Past the shared budget is full; unknown is never full.
    assert!(shared_full(&AdvisorSample { shared: usage(10 * GB + 1, 10 * GB), ..s }).is_some());
    assert!(shared_full(&AdvisorSample { shared: usage(10 * GB, 10 * GB), ..s }).is_none());
    assert!(shared_full(&AdvisorSample { shared: None, ..s }).is_none());
    // Heavy compilation: twenty pipelines, or ten while the frames
    // suffer, out of the startup hold.
    assert_eq!(on(&AdvisorSample { compiling: 20, ..s }), [false, false, false, true]);
    assert_eq!(on(&AdvisorSample { compiling: 19, ..s }), [false; KINDS.len()]);
    assert_eq!(on(&AdvisorSample { compiling: 10, fps: Some(30.0), ..s }), [false, false, false, true]);
    assert_eq!(on(&AdvisorSample { compiling: 9, fps: Some(30.0), ..s }), [false; KINDS.len()]);
    assert_eq!(on(&AdvisorSample { compiling: 500, startup: true, ..s }), [false; KINDS.len()]);
    // GPU-bound from 85% busy; CPU-bound under 60%, while frames suffer.
    let at = |busy, fps| diagnose(&AdvisorSample { gpu_busy: Some(busy), fps: Some(fps), ..s });
    assert!(matches!(at(85.0, 30.0), Diagnosis::GpuBound { .. }));
    assert!(matches!(at(84.9, 30.0), Diagnosis::Fine { .. }));
    assert!(matches!(at(60.0, 30.0), Diagnosis::Fine { .. }));
    assert!(matches!(at(59.9, 44.9), Diagnosis::CpuBound { .. }));
    assert!(matches!(at(59.9, 45.0), Diagnosis::Fine { .. }));
}

#[test]
fn a_limiter_has_to_last_before_it_is_named() {
    let t0 = Instant::now();
    let at = |n: u32| t0 + TICK * n;
    let gpu = diagnose(&healthy());
    let fine = Diagnosis::Fine { busy: 80.0 };
    let vram = diagnose(&spilling());
    let low = Diagnosis::LowMemory { left: GB, shared: false };
    let mut steady = Steady::NEW;
    // The first is named at once, with its latest figures from then on.
    assert_eq!(steady.step(at(0), gpu), gpu);
    let busier = Diagnosis::GpuBound { busy: 99.0, fix: GpuFix::Resolution };
    assert_eq!(steady.step(at(1), busier), busier);
    // One sample past the budget, or a busy share that swings around a
    // threshold for as long as it likes, changes nothing.
    for n in 2..60 {
        let seen = if n % 4 == 0 { vram } else if n % 2 == 0 { fine } else { gpu };
        assert_eq!(steady.step(at(n), seen).kind(), gpu.kind(), "tick {n}");
    }
    assert_eq!(steady.step(at(60), gpu), gpu);
    // Full for five seconds, it is named; two of another limiter are enough.
    assert!((61..71).all(|n| steady.step(at(n), vram) == gpu));
    assert_eq!(steady.step(at(71), vram), vram);
    // Another memory problem has to last just as long.
    assert!((72..82).all(|n| steady.step(at(n), low) == vram));
    assert_eq!(steady.step(at(82), low), low);
    // Solved, it goes after three seconds.
    assert!((83..89).all(|n| steady.step(at(n), gpu) == low));
    assert_eq!(steady.step(at(89), gpu), gpu);
    assert!((90..94).all(|n| steady.step(at(n), fine) == gpu));
    assert_eq!(steady.step(at(94), fine), fine);
    // The time without frames is not the problem's.
    for n in 95..104 {
        steady.step(at(n), vram);
    }
    steady.pause();
    assert_eq!(steady.step(at(200), vram), fine);
    assert_eq!(steady.step(at(210), vram), vram);
    // Nor is a memory problem named at the first sample.
    let mut steady = Steady::NEW;
    assert_eq!(steady.step(at(0), vram), Diagnosis::Measuring);
    assert_eq!(steady.step(at(10), vram), vram);
}

#[test]
fn only_problems_are_for_the_performance_panel() {
    let s = healthy();
    let quiet = [
        s,
        capped(),
        AdvisorSample { gpu_busy: None, ..s },
        AdvisorSample { gpu_busy: Some(76.0), fps: Some(29.0), ..s },
        AdvisorSample { gpu_busy: Some(40.0), fps: Some(29.0), ..s },
        AdvisorSample { pressure_level: 4, ..s },
    ];
    for sample in quiet {
        let d = diagnose(&sample);
        assert!(!d.is_problem() && !d.is_memory(), "{d:?}");
    }
    for sample in [
        spilling(),
        AdvisorSample { commit_left: Some(GB), ..s },
        AdvisorSample { shared: usage(17 * GB, 16 * GB), ..s },
    ] {
        let d = diagnose(&sample);
        assert!(d.is_problem() && d.is_memory(), "{d:?}");
    }
    let d = diagnose(&AdvisorSample { compiling: 50, ..s });
    assert!(d.is_problem() && !d.is_memory());
}

#[test]
fn healthy_cpu_gpu_and_capped_frames_never_raise_an_alert() {
    let s = healthy();
    for sample in [
        s,
        AdvisorSample { gpu_busy: Some(30.0), ..s },
        AdvisorSample { cap: Some(30), fps: Some(30.0), ..s },
        AdvisorSample { compiling: 5, ..s },
        AdvisorSample { compiling: 15, ..s },
        AdvisorSample { pressure_level: 4, fps: Some(28.0), ..s },
    ] {
        assert_eq!(on(&sample), [false; KINDS.len()], "{sample:?}");
        let mut alerts = Alerts::default();
        let t0 = Instant::now();
        for n in 0..60 {
            for mode in [Mode::Auto, Mode::Always] {
                assert_eq!(alerts.step(t0 + TICK * n, conditions(&sample), mode), None);
            }
        }
    }
}

#[test]
fn a_dip_below_the_cap_does_not_make_an_8_gb_card_full() {
    let budget = 71 * GB / 10;
    let dip = AdvisorSample { cap: Some(30), fps: Some(26.5), vram: usage(69 * GB / 10, budget), ..healthy() };
    assert!(impaired(&dip));
    for sample in [
        dip,
        AdvisorSample { pressure_level: 1, ..dip },
        AdvisorSample { vram: usage(7 * GB, budget), ..dip },
    ] {
        assert!(!matches!(diagnose(&sample), Diagnosis::VramFull { .. }), "{sample:?}");
        assert_eq!(on(&sample), [false; KINDS.len()], "{sample:?}");
    }
    for fps in [Some(30.0), Some(26.5), None] {
        assert!(vram_full(&AdvisorSample { fps, pressure_level: 2, ..dip }).is_some());
        assert!(vram_full(&AdvisorSample { fps, vram: usage(budget + 1, budget), ..dip }).is_some());
    }
}

#[test]
fn steady_capped_frames_with_a_full_card_or_a_few_pipelines_stay_fps_cap() {
    let s = capped();
    let mut cases = Vec::new();
    for pressure_level in [0, 1] {
        // 96% of the budget, and right at it.
        for used in [(14.4 * GB as f64) as u64, 15 * GB] {
            cases.push(AdvisorSample { vram: usage(used, 15 * GB), pressure_level, ..s });
        }
    }
    for compiling in [1, 2, 3] {
        cases.push(AdvisorSample { compiling, ..s });
        cases.push(AdvisorSample { compiling, vram: usage((14.4 * GB as f64) as u64, 15 * GB), ..s });
    }
    for sample in cases {
        assert_eq!(diagnose(&sample), Diagnosis::FrameCap { cap: 60 }, "{sample:?}");
        assert_eq!(on(&sample), [false; KINDS.len()], "{sample:?}");
        let mut alerts = Alerts::default();
        let t0 = Instant::now();
        for n in 0..60 {
            assert_eq!(alerts.step(t0 + TICK * n, conditions(&sample), Mode::Auto), None, "{sample:?}");
        }
    }
    // At 98%, near textures thinned as well, it is a problem.
    let squeezed = AdvisorSample { vram: usage(147 * GB / 10, 15 * GB), pressure_level: 2, ..s };
    assert!(matches!(diagnose(&squeezed), Diagnosis::VramFull { .. }));
    assert_eq!(on(&squeezed), [true, false, false, false]);
}

/// Steps `alerts` every tick from `from` for `ticks`, `on` throughout.
fn run(alerts: &mut Alerts, from: Instant, ticks: u32, on: [bool; KINDS.len()], mode: Mode) -> Vec<Option<AlertKind>> {
    (0..ticks).map(|n| alerts.step(from + TICK * n, causes(on), mode)).collect()
}

#[test]
fn an_alert_shows_after_five_sustained_seconds_and_clears_after_three() {
    let t0 = Instant::now();
    let mut alerts = Alerts::default();
    let vram = [true, false, false, false];
    let shown = run(&mut alerts, t0, 11, vram, Mode::Auto);
    // Ten ticks (4.5 s) shown nothing; the eleventh, at 5 s, the alert.
    assert!(shown[..10].iter().all(Option::is_none));
    assert_eq!(shown[10], Some(AlertKind::Vram));
    // Recovery: still shown for less than three seconds without it.
    let t1 = t0 + TICK * 11;
    let shown = run(&mut alerts, t1, 7, [false; KINDS.len()], Mode::Auto);
    assert!(shown[..6].iter().all(|s| *s == Some(AlertKind::Vram)), "{shown:?}");
    assert_eq!(shown[6], None);
    assert!(alerts.tracks.iter().all(|t| t.cause.is_none()));
}

#[test]
fn recovered_alert_waits_out_cooldown_then_sustains_again_even_after_pause() {
    let full = spilling();
    let t0 = Instant::now();
    let recovering = t0 + SUSTAIN + TICK;
    let cleared = recovering + RECOVER;
    let until = cleared + Duration::from_secs(180);
    for mode in [Mode::Auto, Mode::Always] {
        let mut alerts = Alerts::default();
        assert_eq!(alerts.step(t0, conditions(&full), mode), None);
        assert_eq!(alerts.step(t0 + SUSTAIN, conditions(&full), mode), Some(AlertKind::Vram));
        assert_eq!(alerts.step(recovering, conditions(&healthy()), mode), Some(AlertKind::Vram));
        assert_eq!(alerts.step(cleared, conditions(&healthy()), mode), None);
        alerts.pause();
        for now in [cleared + TICK, cleared + TICK + SUSTAIN, until - TICK] {
            assert_eq!(alerts.step(now, conditions(&full), mode), None);
            assert_eq!(alerts.tracks[AlertKind::Vram as usize].on_since, None);
        }
        let diagnosis = diagnose(&full);
        assert!(matches!(diagnosis, Diagnosis::VramFull { .. }));
        if mode == Mode::Always {
            let bar = alerts.banner(mode, &diagnosis).unwrap();
            assert_eq!(bar.rows[0].spans[1].text, diagnosis.summary());
        } else {
            assert_eq!(alerts.banner(mode, &diagnosis), None);
        }
        assert_eq!(alerts.step(until, conditions(&full), mode), None);
        assert_eq!(alerts.step(until + SUSTAIN - TICK, conditions(&full), mode), None);
        assert_eq!(alerts.step(until + SUSTAIN, conditions(&full), mode), Some(AlertKind::Vram));
    }
}

#[test]
fn another_kind_can_alert_during_vram_cooldown() {
    let mut alerts = Alerts::default();
    let t0 = Instant::now();
    run(&mut alerts, t0, 11, [true, false, false, false], Mode::Auto);
    run(&mut alerts, t0 + TICK * 11, 7, [false; KINDS.len()], Mode::Auto);
    let shown = run(&mut alerts, t0 + TICK * 18, 11, [true, true, false, false], Mode::Auto);
    assert_eq!(shown[10], Some(AlertKind::Memory));
}

#[test]
fn a_recovering_alert_keeps_saying_what_raised_it() {
    let t0 = Instant::now();
    let mut alerts = Alerts::default();
    // RAM and pagefile run low; the shared GPU memory is fine.
    let low = AdvisorSample { commit_left: Some((1.4 * GB as f64) as u64), ..healthy() };
    for n in 0..11 {
        alerts.step(t0 + TICK * n, conditions(&low), Mode::Auto);
    }
    assert_eq!(alerts.shown, Some(AlertKind::Memory));
    let said = alerts.banner(Mode::Auto, &diagnose(&low)).unwrap().rows[0].spans[0].text.clone();
    assert!(said.starts_with("LOW VIRTUAL MEMORY (1.4 GB RAM + page file left)"), "{said}");
    // Solved: while the alert clears it says the same, never something
    // made of the healthy sample's figures.
    let fine = healthy();
    for n in 11..17 {
        assert_eq!(alerts.step(t0 + TICK * n, conditions(&fine), Mode::Auto), Some(AlertKind::Memory));
        let banner = alerts.banner(Mode::Auto, &diagnose(&fine)).unwrap();
        assert_eq!(banner.rows[0].spans[0].text, said);
    }
    assert_eq!(alerts.step(t0 + TICK * 17, conditions(&fine), Mode::Auto), None);
    // A cause that holds again replaces the figures it says.
    let lower = AdvisorSample { commit_left: Some(GB / 2), ..healthy() };
    let mut alerts = Alerts::default();
    for n in 0..11 {
        alerts.step(t0 + TICK * n, conditions(&low), Mode::Auto);
    }
    alerts.step(t0 + TICK * 11, conditions(&lower), Mode::Auto);
    let banner = alerts.banner(Mode::Auto, &diagnose(&lower)).unwrap();
    assert!(banner.rows[0].spans[0].text.starts_with("LOW VIRTUAL MEMORY (0.5 GB"));
}

#[test]
fn a_new_memory_cause_must_sustain_while_the_previous_one_recovers() {
    let mut alerts = Alerts::default();
    let t0 = Instant::now();
    let low = AdvisorSample { commit_left: Some(GB), ..healthy() };
    let shared = AdvisorSample { shared: usage(17 * GB, 16 * GB), commit_left: None, ..healthy() };
    for n in 0..11 {
        alerts.step(t0 + TICK * n, conditions(&low), Mode::Auto);
    }
    for n in 11..=21 {
        let expected = match n {
            11..=16 => Some(AlertKind::Memory),
            17..=20 => None,
            _ => Some(AlertKind::SharedMemory),
        };
        assert_eq!(alerts.step(t0 + TICK * n, conditions(&shared), Mode::Auto), expected);
    }
    let banner = alerts.banner(Mode::Auto, &diagnose(&shared));
    alerts.step(t0 + TICK * 22, conditions(&healthy()), Mode::Auto);
    assert_eq!(alerts.banner(Mode::Auto, &diagnose(&healthy())), banner);
}

#[test]
fn an_alert_outlives_a_failed_vram_reading_with_its_figures_and_the_current_advice() {
    let mut alerts = Alerts::default();
    let t0 = Instant::now();
    let full = AdvisorSample { neural_rendering: true, ..spilling() };
    for n in 0..11 {
        alerts.step_sample(t0 + TICK * n, &full, Mode::Auto);
    }
    let cause = |alerts: &Alerts| alerts.tracks[AlertKind::Vram as usize].cause;
    let usage = full.vram.unwrap();
    assert_eq!(cause(&alerts), Some(Cause::Vram { usage, fix: VramFix::NeuralRendering }));
    // Turned off meanwhile, it is no longer what to turn off.
    for n in 11..17 {
        let sample = AdvisorSample { vram: None, ..healthy() };
        alerts.step_sample(t0 + TICK * n, &sample, Mode::Auto);
        assert_eq!(alerts.shown, Some(AlertKind::Vram));
        assert_eq!(cause(&alerts), Some(Cause::Vram { usage, fix: VramFix::TextureDetail }));
    }
}

#[test]
fn without_figures_from_dxgi_nothing_is_called_full() {
    for pressure_level in [0, 2, 4] {
        let s = AdvisorSample { vram: None, shared: None, pressure_level, fps: Some(10.0), ..healthy() };
        assert!(matches!(diagnose(&s), Diagnosis::GpuBound { .. }));
        assert_eq!(on(&s), [false; KINDS.len()]);
    }
}

#[test]
fn heavy_shader_compilation_shows_after_three_seconds() {
    let t0 = Instant::now();
    let mut alerts = Alerts::default();
    let shown = run(&mut alerts, t0, 7, [false, false, false, true], Mode::Auto);
    assert!(shown[..6].iter().all(Option::is_none));
    assert_eq!(shown[6], Some(AlertKind::Shaders));
}

#[test]
fn a_pause_in_presenting_never_counts_towards_an_alert() {
    let t0 = Instant::now();
    let mut alerts = Alerts::default();
    run(&mut alerts, t0, 9, [true, false, false, false], Mode::Auto);
    alerts.pause();
    // Seconds later the problem has to last its five seconds again.
    let shown = run(&mut alerts, t0 + TICK * 30, 11, [true, false, false, false], Mode::Auto);
    assert!(shown[..10].iter().all(Option::is_none), "{shown:?}");
    assert_eq!(shown[10], Some(AlertKind::Vram));
    // A shown alert stays through a pause.
    alerts.pause();
    assert_eq!(alerts.step(t0 + TICK * 60, causes([true, false, false, false]), Mode::Auto), Some(AlertKind::Vram));
}

#[test]
fn one_sample_spikes_never_flicker() {
    let t0 = Instant::now();
    let mut alerts = Alerts::default();
    // A spike every other tick never lasts: nothing shows.
    for n in 0..100 {
        let on = [n % 2 == 0, n % 3 == 0, false, n % 2 == 1];
        assert_eq!(alerts.step(t0 + TICK * n, causes(on), Mode::Auto), None, "tick {n}");
    }
    // Shown, a single calm sample in the problem does not clear it.
    let t1 = t0 + TICK * 100;
    let mut alerts = Alerts::default();
    run(&mut alerts, t1, 11, [true, false, false, false], Mode::Auto);
    for n in 11..60 {
        let on = [n % 4 != 0, false, false, false];
        assert_eq!(alerts.step(t1 + TICK * n, causes(on), Mode::Auto), Some(AlertKind::Vram), "tick {n}");
    }
}

#[test]
fn the_highest_priority_active_alert_shows() {
    let t0 = Instant::now();
    let mut alerts = Alerts::default();
    // Shaders first, then the card's memory joins and outlasts it.
    run(&mut alerts, t0, 7, [false, false, false, true], Mode::Auto);
    let shown = run(&mut alerts, t0 + TICK * 7, 11, [true, false, false, true], Mode::Auto);
    assert_eq!(shown[0], Some(AlertKind::Shaders));
    assert_eq!(shown[10], Some(AlertKind::Vram));
}

#[test]
fn dismissing_hides_alerts_for_the_session_in_auto() {
    let t0 = Instant::now();
    let mut alerts = Alerts::default();
    // Nothing shown: the key is the title's.
    assert!(!alerts.hotkey(Mode::Auto, None));
    run(&mut alerts, t0, 11, [true, false, false, false], Mode::Auto);
    assert_eq!(alerts.shown, Some(AlertKind::Vram));
    assert!(alerts.hotkey(Mode::Auto, None));
    assert_eq!(alerts.shown, None);
    // Not again this session, whatever comes.
    let shown = run(&mut alerts, t0 + TICK * 11, 40, [true, true, true, true], Mode::Auto);
    assert!(shown.iter().all(Option::is_none));
    assert!(!alerts.hotkey(Mode::Auto, None));
    assert!(!alerts.hotkey(Mode::Off, None));
}

#[test]
fn the_key_dismisses_what_f9_says_too() {
    let t0 = Instant::now();
    let vram = Some(AlertKind::Vram);
    // The banner and F9 say the same: one press is enough for both, and
    // F9 still tells of another problem.
    let mut alerts = Alerts::default();
    run(&mut alerts, t0, 11, [true, false, false, false], Mode::Auto);
    assert!(!alerts.quiet(Mode::Auto, AlertKind::Vram));
    assert!(alerts.hotkey(Mode::Auto, vram));
    assert!(alerts.quiet(Mode::Auto, AlertKind::Vram) && !alerts.quiet(Mode::Auto, AlertKind::Memory));
    assert!(!alerts.hotkey(Mode::Auto, vram), "nothing is left to dismiss");
    // F9 without a banner (its cooldown, or `off`): the press counts, and
    // no banner comes for that problem later. Another one's still does.
    for mode in [Mode::Auto, Mode::Off] {
        let mut alerts = Alerts::default();
        assert!(alerts.hotkey(mode, vram), "{mode:?}");
        assert!(alerts.quiet(mode, AlertKind::Vram));
        let shown = run(&mut alerts, t0, 20, [true, false, false, false], Mode::Auto);
        assert!(shown.iter().all(Option::is_none), "{shown:?}");
        let shown = run(&mut alerts, t0 + TICK * 20, 11, [true, true, false, false], Mode::Auto);
        assert_eq!(shown[10], Some(AlertKind::Memory));
    }
    // `always`: F9 follows the bar.
    let mut alerts = Alerts::default();
    assert!(alerts.hotkey(Mode::Always, vram) && alerts.quiet(Mode::Always, AlertKind::Vram));
    assert!(alerts.hotkey(Mode::Always, None) && !alerts.quiet(Mode::Always, AlertKind::Vram));
}

#[test]
fn a_diagnosis_is_a_problem_when_there_is_an_alert_for_it() {
    let over = Usage { used: 16 * GB, budget: 15 * GB };
    for (d, kind) in [
        (Diagnosis::VramFull { usage: over, fix: VramFix::TextureDetail }, Some(AlertKind::Vram)),
        (Diagnosis::LowMemory { left: GB, shared: false }, Some(AlertKind::Memory)),
        (Diagnosis::LowMemory { left: 0, shared: true }, Some(AlertKind::SharedMemory)),
        (Diagnosis::CompilingShaders { left: 42 }, Some(AlertKind::Shaders)),
        (Diagnosis::Measuring, None),
        (Diagnosis::FrameCap { cap: 60 }, None),
        (Diagnosis::GpuBound { busy: 99.0, fix: GpuFix::Resolution }, None),
        (Diagnosis::CpuBound { busy: 40.0, frame_generation: false }, None),
        (Diagnosis::Fine { busy: 78.0 }, None),
    ] {
        assert_eq!(d.alert(), kind, "{d:?}");
        assert_eq!(d.is_problem(), kind.is_some(), "{d:?}");
    }
}

#[test]
fn always_shows_the_bar_and_the_key_toggles_it() {
    let s = healthy();
    let d = diagnose(&s);
    let mut alerts = Alerts::default();
    let t0 = Instant::now();
    alerts.step(t0, conditions(&s), Mode::Always);
    let bar = alerts.banner(Mode::Always, &d).expect("the bar");
    assert_eq!(bar.rows.len(), 1);
    assert_eq!(bar.rows[0].spans[0].text, "Limiter:");
    assert_eq!(bar.rows[0].spans[1].text, d.summary());
    assert_eq!(alerts.banner(Mode::Auto, &d), None);
    assert_eq!(alerts.banner(Mode::Off, &d), None);
    assert!(alerts.hotkey(Mode::Always, None));
    assert_eq!(alerts.banner(Mode::Always, &d), None);
    // Hidden, alerts stay hidden too.
    let full = spilling();
    let shown: Vec<_> = (0..20).map(|n| alerts.step(t0 + TICK * n, conditions(&full), Mode::Always)).collect();
    assert!(shown.iter().all(Option::is_none));
    assert!(alerts.hotkey(Mode::Always, None));
    // Shown again, the alert takes the bar's place.
    assert_eq!(alerts.step(t0 + TICK * 20, conditions(&full), Mode::Always), Some(AlertKind::Vram));
    let banner = alerts.banner(Mode::Always, &diagnose(&full)).unwrap();
    assert_eq!(banner.rows.len(), 3);
    assert!(banner.rows[0].spans[0].text.starts_with("VRAM NEARLY FULL (16.0 / 15.0 GB)"));
}

#[test]
fn off_never_shows_but_keeps_tracking() {
    let t0 = Instant::now();
    let mut alerts = Alerts::default();
    let shown = run(&mut alerts, t0, 20, [true, true, true, true], Mode::Off);
    assert!(shown.iter().all(Option::is_none));
    assert_eq!(alerts.banner(Mode::Off, &diagnose(&spilling())), None);
    // Switched to auto mid-problem, it shows at the next sample.
    assert_eq!(alerts.step(t0 + TICK * 20, causes([true, false, false, false]), Mode::Auto), Some(AlertKind::Vram));
}

#[test]
fn mode_follows_the_setting_values() {
    assert_eq!(Mode::from_setting(None), Mode::Auto);
    assert_eq!(Mode::from_setting(Some(1.0)), Mode::Auto);
    assert_eq!(Mode::from_setting(Some(2.0)), Mode::Always);
    assert_eq!(Mode::from_setting(Some(0.0)), Mode::Off);
    for mode in [Mode::Auto, Mode::Always, Mode::Off] {
        assert_eq!(Mode::from_u8(mode as u8), mode);
    }
}

#[test]
fn vram_advice_names_only_enabled_features_and_always_offers_texture_detail() {
    let max = 99_999 * GB / 10;
    for (neural_rendering, ray_reconstruction, fix) in [
        (false, false, VramFix::TextureDetail),
        (false, true, VramFix::RayReconstruction),
        (true, false, VramFix::NeuralRendering),
        (true, true, VramFix::NeuralRendering),
    ] {
        let vram = usage(max, max);
        let s = AdvisorSample { vram, pressure_level: 2, neural_rendering, ray_reconstruction, ..healthy() };
        let d = diagnose(&s);
        assert_eq!(d, Diagnosis::VramFull { usage: vram.unwrap(), fix });
        let cause = conditions(&s)[AlertKind::Vram as usize].unwrap();
        assert_eq!(cause, Cause::Vram { usage: vram.unwrap(), fix });
        let lines = alert_lines(cause);
        for line in &lines {
            assert!(line.is_ascii() && line.len() <= usize::from(ALERT_COLUMNS), "{line}");
        }
        let summary = d.summary();
        let tip = d.tip().unwrap();
        assert!(summary.chars().count() <= SUMMARY_MOST, "{summary}");
        assert!(tip.chars().count() <= 30, "{tip}");
        for text in [lines[1].as_str(), &summary, tip] {
            assert!(text.contains("Texture detail"), "{text}");
            assert_eq!(text.contains("Neural Rendering") || text.contains("NR"), neural_rendering, "{text}");
            assert_eq!(
                text.contains("Ray Reconstruction") || text.contains("RR"),
                ray_reconstruction && !neural_rendering,
                "{text}"
            );
        }
    }
}

#[test]
fn shrunk_windows_budget_explains_card_size_and_background_apps() {
    let cause = |used, budget, fix| Cause::Vram { usage: Usage { used, budget }, fix };
    let budget = 78 * GB / 10;
    let vram = cause(79 * GB / 10, budget, VramFix::TextureDetail);
    let lines = alert_lines_for_card(vram, 12 * GB);
    assert!(lines[0].contains("7.9 / 7.8 GB Windows budget on 12 GB card"));
    assert!(lines[1].contains("close browser/Discord/OBS/Wallpaper Engine"));
    let threshold = budget + 3 * GB / 2;
    assert!(alert_lines_for_card(vram, threshold)[0].contains("Windows budget"));
    for physical in [0, budget - 1, threshold - 1] {
        assert_eq!(alert_lines_for_card(vram, physical), alert_lines_for_card(vram, 0));
    }
    for fix in [VramFix::TextureDetail, VramFix::RayReconstruction, VramFix::NeuralRendering] {
        let big = cause(9999 * GB, 9997 * GB, fix);
        for line in alert_lines_for_card(big, 9999 * GB) {
            assert!(line.is_ascii() && line.len() <= usize::from(ALERT_COLUMNS), "{line}");
        }
    }
}

#[test]
fn alert_copy_matches_the_design_and_fits() {
    let usage = Usage { used: 146 * GB / 10, budget: 148 * GB / 10 };
    let vram = Cause::Vram { usage, fix: VramFix::TextureDetail };
    assert_eq!(
        alert_lines(vram),
        [
            "VRAM NEARLY FULL (14.6 / 14.8 GB) - FPS drops, stutters & slow/blurry textures".to_owned(),
            "Fix: Press F10 -> lower Texture detail, lower DLSS mode, or lower resolution".to_owned(),
            format!("{DISMISS_KEY} to dismiss  |  F10 -> HDR & FX -> Perf Alerts to disable"),
        ]
    );
    let low = Cause::LowCommit { left: (1.4 * GB as f64) as u64 };
    assert_eq!(alert_lines(low)[0], "LOW VIRTUAL MEMORY (1.4 GB RAM + page file left) - risk of heavy stutters or crash");
    let shared = Cause::SharedFull { usage: Usage { used: 15 * GB, budget: 16 * GB } };
    assert!(alert_lines(shared)[0].starts_with("GPU SHARED MEMORY NEARLY FULL (15.0 / 16.0 GB)"));
    let shaders = Cause::Shaders { left: 42 };
    assert_eq!(alert_lines(shaders)[0], "COMPILING SHADERS (42 left) - brief stutters or pop-in until done");
    // The largest figures still fit the banner.
    let big = Usage { used: 99_999 * GB / 10, budget: 99_999 * GB / 10 };
    for cause in [
        vram,
        low,
        shared,
        shaders,
        Cause::SharedFull { usage: big },
        Cause::LowCommit { left: GB },
        Cause::Shaders { left: u64::MAX },
    ] {
        for line in alert_lines(cause) {
            assert!(line.chars().count() <= usize::from(ALERT_COLUMNS), "{line}");
            assert!(line.is_ascii(), "{line}");
        }
    }
}

#[test]
fn limiter_texts_fit_the_f9_and_f10_rows() {
    let s = healthy();
    let fix = VramFix::TextureDetail;
    let usage = |used, budget| Usage { used, budget };
    let mut cases = vec![Diagnosis::Measuring];
    for busy in [0.0, 9.0, 54.0, 84.9, 85.0, 99.9, 100.0] {
        for fix in [GpuFix::NeuralRendering, GpuFix::FrameGeneration, GpuFix::Resolution] {
            cases.push(Diagnosis::GpuBound { busy, fix });
        }
        cases.push(Diagnosis::CpuBound { busy, frame_generation: false });
        cases.push(Diagnosis::CpuBound { busy, frame_generation: true });
        cases.push(Diagnosis::Fine { busy });
    }
    // Figures up to four digits of GB.
    for bytes in [0, GB / 3, 15 * GB, 99 * GB + GB * 9 / 10, 128 * GB, 99_999 * GB / 10] {
        cases.push(Diagnosis::VramFull { usage: usage(bytes, bytes), fix });
        cases.push(Diagnosis::LowMemory { left: bytes, shared: false });
        cases.push(Diagnosis::LowMemory { left: bytes, shared: true });
    }
    cases.extend([1, 42, 99_999, u64::MAX].map(|left| Diagnosis::CompilingShaders { left }));
    cases.extend([20, 30, 40, 60, 240].map(|cap| Diagnosis::FrameCap { cap }));
    cases.push(diagnose(&s));
    for d in cases {
        let summary = d.summary();
        // F10 and the bar: "Limiter:" then the summary.
        assert!(summary.chars().count() <= SUMMARY_MOST, "{summary}");
        // F9: "limiter" and the figure in 30 columns, the tip alone.
        assert!(d.short().chars().count() <= 21, "{}", d.short());
        assert!(d.tip().is_none_or(|t| t.chars().count() <= 30), "{:?}", d.tip());
        for text in [summary, d.short()] {
            assert!(text.is_ascii(), "{text}");
        }
    }
    // A 128 GB card fits with room to spare.
    let big = Diagnosis::VramFull { usage: usage(1279 * GB / 10, 128 * GB), fix }.summary();
    assert_eq!(big, "VRAM FULL (127.9/128.0 GB) - lower Texture detail or DLSS");
    assert!(big.chars().count() + 4 <= SUMMARY_MOST);
    assert_eq!(
        Diagnosis::VramFull { usage: usage(146 * GB / 10, 148 * GB / 10), fix }.summary(),
        "VRAM FULL (14.6/14.8 GB) - lower Texture detail or DLSS"
    );
    assert_eq!(Diagnosis::CompilingShaders { left: 42 }.summary(), "Compiling shaders (42 left)");
    // Under the highest cap F10 offers, raising it helps; at it, not.
    assert_eq!(Diagnosis::FrameCap { cap: 30 }.summary(), "FPS cap (30 FPS) - raise cap in F10");
    assert_eq!(Diagnosis::FrameCap { cap: 30 }.tip(), Some("raise the cap in F10"));
    for cap in [HIGHEST_CAP, 240] {
        let d = Diagnosis::FrameCap { cap };
        assert!(!d.summary().contains("raise") && !d.tip().unwrap().contains("raise"), "{}", d.summary());
    }
    assert_eq!(Diagnosis::FrameCap { cap: 60 }.summary(), "Capped at 60 FPS (F10 -> Frame-rate cap)");
    assert_eq!(
        Diagnosis::CpuBound { busy: 54.0, frame_generation: false }.summary(),
        "CPU (GPU 54% busy) - enable Frame Gen (lower graphics won't help)"
    );
    assert_eq!(Diagnosis::Fine { busy: 78.0 }.summary(), "No problem found (GPU 78% busy)");
}

/// Held by the tests that change the advisor's globals.
static GLOBALS: Mutex<()> = Mutex::new(());

#[test]
fn the_published_summary_moves_the_generation_only_when_it_changes() {
    let _globals = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    let d = Diagnosis::GpuBound { busy: 97.0, fix: GpuFix::Resolution };
    publish(Some(d));
    let g = generation();
    publish(Some(d));
    assert_eq!(generation(), g);
    publish(Some(Diagnosis::GpuBound { busy: 96.0, fix: GpuFix::Resolution }));
    // Live busy % drift updates latest() without forcing a synchronous F10 redraw.
    assert_eq!(generation(), g);
    assert_eq!(limiter().0, "GPU (96% busy) - lower DLSS mode or resolution");
    // Changing diagnosis category or suggested fix still bumps generation().
    publish(Some(Diagnosis::CpuBound { busy: 54.0, frame_generation: false }));
    assert_ne!(generation(), g);
    publish(Some(Diagnosis::Fine { busy: 78.0 }));
    let g = generation();
    publish(Some(Diagnosis::Fine { busy: 71.0 }));
    assert_eq!(generation(), g);
    publish(None);
    assert_eq!(limiter(), ("measuring...".to_owned(), Tone::Dim));
}

#[test]
fn reset_forgets_the_session_but_not_the_settings() {
    let _globals = GLOBALS.lock().unwrap_or_else(|e| e.into_inner());
    set_mode(Mode::Auto);
    {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        run(&mut state.alerts, Instant::now(), 11, [true, false, false, false], Mode::Auto);
        assert!(state.alerts.hotkey(Mode::Auto, None));
    }
    assert!(status().contains("dismissed"));
    // F9 says no more of the problem dismissed, and still of others.
    let full = Diagnosis::VramFull { usage: Usage { used: 16 * GB, budget: 15 * GB }, fix: VramFix::TextureDetail };
    let low = Diagnosis::LowMemory { left: GB, shared: false };
    for (d, said) in [(full, None), (low, Some(low)), (Diagnosis::Fine { busy: 78.0 }, Some(Diagnosis::Fine { busy: 78.0 }))] {
        publish(Some(d));
        assert_eq!(panel_diagnosis(), said);
        assert_eq!(latest(), Some(d), "F10 still tells");
    }
    reset();
    assert_eq!(status(), "");
    publish(Some(full));
    assert_eq!(panel_diagnosis(), Some(full));
    publish(None);
    assert_eq!(mode(), Mode::Auto);
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    assert!(!state.alerts.dismissed && state.alerts.shown.is_none() && state.drawn.is_none());
    assert_eq!(state.alerts.muted, [false; KINDS.len()]);
    assert!(state.alerts.tracks.iter().all(|t| !t.active && t.cause.is_none()));
}
