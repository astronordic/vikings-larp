use super::*;
use crate::overlay::advisor::{GpuFix, Usage, VramFix};
use crate::overlay::theme::OverlayPalette;

#[test]
fn vram_usage_keeps_one_decimal_for_used_and_budget() {
    let tenths = |n: u64| (n << 30) / 10;
    assert_eq!(&*fmt_vram_usage(tenths(61), tenths(64)), "6.1 / 6.4 GB");
    assert_eq!(&*fmt_vram_usage(tenths(62), tenths(66)), "6.2 / 6.6 GB");
    assert_eq!(&*fmt_vram_usage(tenths(124), tenths(153)), "12.4 / 15.3 GB");
}

#[test]
fn inline_draw_labels_preserve_separators_and_long_utf8() {
    let mut label = fmt_count(u64::MAX);
    assert_eq!(&*label, "18,446,744,073,709,551,615");
    assert!(!label.0.spilled());
    let long = "\u{2192}".repeat(32);
    label.append_part(format_args!("{long}"));
    assert_eq!(&*label, format!("18,446,744,073,709,551,615 \u{b7} {long}"));
}

#[test]
fn graph_uses_recent_valid_samples_and_upper_median() {
    let mut samples = [f32::NAN; GRAPH_SLOTS + 1];
    samples[..6].copy_from_slice(&[200.0, 49.0, 2.0, -1.0, 8.0, 5.0]);
    assert_eq!(graph_scale_and_median(&samples), (75.0, 8.0));
}

#[test]
fn shared_usage_does_not_imply_spill_or_change_local_accounting() {
    let gib = 1u64 << 30;
    let mut vram = VramInfo::from_live(
        12 * gib, None, 13 * gib, 2 * gib, 16 * gib,
        vec![(Pool::Textures, 8 * gib)], gib, 9 * gib,
    );
    assert_eq!(vram.no_pool_bytes, 3 * gib);
    // What an ordinary session has: the pipelines' code is in it.
    assert!(!vram.no_pool_elevated());
    assert!(vram_has_shared(&vram));
    assert!(!shared_over_budget(&vram));
    vram.shared_budget_bytes = 0;
    assert!(!shared_over_budget(&vram));
    vram.shared_budget_bytes = gib;
    assert!(shared_over_budget(&vram));
}

#[test]
fn alert_titles_drop_the_shouting_but_keep_acronyms() {
    assert_eq!(sentence_case("VRAM NEARLY FULL (6.2 / 6.7 GB)"), "VRAM nearly full (6.2 / 6.7 GB)");
    assert_eq!(
        sentence_case("LOW VIRTUAL MEMORY (1.4 GB RAM + page file left)"),
        "Low virtual memory (1.4 GB RAM + page file left)"
    );
    assert_eq!(sentence_case("GPU SHARED MEMORY NEARLY FULL"), "GPU shared memory nearly full");
    assert_eq!(&*tag_title("VRAM FULL"), "VRAM full");
    assert_eq!(&*tag_title("LOW MEMORY"), "Low memory");
}

#[test]
fn a_game_that_runs_well_gets_no_advisor_block() {
    let usage = Usage { used: 16 << 30, budget: 15 << 30 };
    for (d, tag) in [
        (Diagnosis::Measuring, None),
        (Diagnosis::FrameCap { cap: 60 }, None),
        (Diagnosis::GpuBound { busy: 99.0, fix: GpuFix::FrameGeneration }, None),
        (Diagnosis::CpuBound { busy: 54.0, frame_generation: true }, None),
        (Diagnosis::Fine { busy: 78.0 }, None),
        (Diagnosis::VramFull { usage, fix: VramFix::TextureDetail }, Some("VRAM FULL")),
        (Diagnosis::LowMemory { left: 1 << 30, shared: false }, Some("LOW MEMORY")),
        (Diagnosis::LowMemory { left: 0, shared: true }, Some("SHARED FULL")),
        (Diagnosis::CompilingShaders { left: 42 }, Some("SHADERS")),
    ] {
        let info = LimiterInfo::from_diagnosis(&d);
        assert_eq!(info.as_ref().map(|i| i.tag), tag, "{d:?}");
        assert_eq!(info.is_some(), d.is_problem(), "{d:?}");
        if let Some(info) = info {
            assert_eq!(info.severity == LimiterSeverity::Danger, d.is_memory(), "{d:?}");
        }
    }
}

fn synthetic_frametimes(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let base = 16.4 + ((i as f32 * 0.27).sin() * 1.1) + ((i as f32 * 0.71).cos() * 0.6);
            match i {
                28 => 38.5,
                29 => 24.0,
                67 => 54.2,
                68 => 27.5,
                96 => 35.8,
                _ => base,
            }
        })
        .collect()
}

fn sample_snapshot(mode: HudMode) -> PerfSnapshot {
    let pools = vec![
        (Pool::Streamed, 4_617 << 20),
        (Pool::Textures, 2_458 << 20),
        (Pool::AliasPool, 1_536 << 20),
        (Pool::RayTracing, 1_229 << 20),
        (Pool::Copies, 922 << 20),
        (Pool::Geometry, 614 << 20),
        (Pool::FedHeap, 180 << 20),
        (Pool::FrameGen, 410 << 20),
        (Pool::Bind, 42 << 20),
    ];
    let named_total: u64 = pools.iter().map(|&(_, b)| b).sum::<u64>() + (320 << 20);
    let used = named_total + (840 << 20);
    let vram = VramInfo::from_live(
        used,
        Some(13_824 << 20),
        16_384 << 20,
        0,
        16_384 << 20,
        pools,
        320 << 20,
        named_total,
    );
    let times = synthetic_frametimes(120);
    PerfSnapshot {
        mode,
        fps: Some(58.6),
        frame_ms: Some(17.1),
        jitter_ms: compute_jitter_ms(&times),
        fg_shown_fps: Some(117.2),
        fg_backend: Some("DLSS".to_owned()),
        fg_multiplier: Some(2.0),
        frame_times_ms: times,
        low_1pct_ms: Some(21.4),
        low_01pct_ms: Some(27.8),
        longest_ms: Some(54.2),
        render_size: Some((2560, 1440)),
        output_size: Some((3840, 2160)),
        upscaler: Some("DLSS".to_owned()),
        upscaler_preset: Some("K".to_owned()),
        ray_reconstruction: true,
        neural_rendering: false,
        rt_active: true,
        hdr_active: true,
        reflex_label: Some("Reflex".to_owned()),
        console_profile: "XSX",
        build_version: "0.5.0",
        limiter: None,
        gpu_busy_pct: Some(96.0),
        gpu_copied_mb: Some(14.0),
        gpu_clock_mhz: None,
        gpu_power_w: None,
        gpu_temp_c: None,
        cpu_game_pct: Some(34.0),
        cpu_pc_pct: Some(46.0),
        cpu_busiest_pct: Some(84.0),
        ram_used_gb: Some(9.4),
        ram_free_gb: Some(18.2),
        vram: Some(vram),
        pipelines_total: 4_821,
        pipelines_making: 0,
        pipelines_queued: 0,
        framewarp: Some(FrameWarpInfo::from_stats(FrameWarpStats {
            state: WarpState::Active,
            gpu_us: 120,
            age_ms: 18.4,
            warp_deg: 1.4,
        })),
    }
}

#[test]
fn simple_and_full_layouts_fit_all_resolutions_and_scales_without_overlap() {
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    let low = LimiterInfo::from_diagnosis(&Diagnosis::LowMemory { left: 1 << 30, shared: false });
    for (mode, limiter) in [
        (HudMode::Simple, None),
        (HudMode::Simple, low.clone()),
        (HudMode::Full, None),
        (HudMode::Full, low),
    ] {
        let snap = PerfSnapshot { limiter, ..sample_snapshot(mode) };
        for (w, h, dpi) in [
            (1280u32, 720u32, 96u32),
            (1920, 1080, 96),
            (2560, 1440, 120),
            (3440, 1440, 120),
            (3840, 2160, 144),
            (3840, 2160, 96),
        ] {
            for percent in [75u32, 100, 125, 150, 200] {
                let (canvas, layout) =
                    render_perf_hud_with_layout(&snap, w, h, dpi, h, percent, &theme)
                        .unwrap_or_else(|| {
                            panic!("HUD {mode:?} must fit {w}x{h} @ {dpi}dpi {percent}%")
                        });
                assert!(
                    canvas.width + layout.inset <= w && canvas.height + layout.inset <= h,
                    "{mode:?} {w}x{h} {percent}% overflows: {}x{} + inset {}",
                    canvas.width,
                    canvas.height,
                    layout.inset
                );
                // Transparent shadow corner, translucent but readable glass.
                assert_eq!(canvas.pixels[0][3], 0, "outer corner must stay transparent");
                let mid = canvas.pixels[((canvas.height / 2) * canvas.width + canvas.width / 2) as usize];
                assert!(mid[3] > 140, "glass body must stay readable: {}", mid[3]);
                // Sections flow top to bottom inside the shell without overlap.
                for pair in layout.sections.windows(2) {
                    assert!(pair[0].1.bottom() <= pair[1].1.y + 0.01, "{:?} overlaps {:?}", pair[0], pair[1]);
                }
                let last = layout.sections.last().unwrap().1;
                assert!(last.bottom() <= layout.shell.bottom() + 1.0, "{mode:?} content spills");
                assert!(layout.section(Section::Header).unwrap().y > layout.shell.y);
                if mode == HudMode::Full {
                    assert!(layout.section(Section::Vram).is_some());
                    assert_eq!(layout.limiter_card.h > 0.0, snap.limiter.is_some());
                } else {
                    assert_eq!(layout.section(Section::Alert).is_some(), snap.limiter.is_some());
                }
            }
        }
    }
    // Impossibly tiny outputs refuse cleanly without panicking.
    assert!(
        render_perf_hud_with_layout(&sample_snapshot(HudMode::Full), 320, 200, 96, 200, 100, &theme)
            .is_none()
    );
}

#[test]
fn renders_cleanly_across_all_theme_presets_and_elevated_no_pool_warning() {
    let mut snap = sample_snapshot(HudMode::Full);
    snap.limiter = LimiterInfo::from_diagnosis(&Diagnosis::VramFull {
        usage: Usage { used: 16_800 << 20, budget: 16_000 << 20 },
        fix: VramFix::TextureDetail,
    });
    snap.pipelines_making = 2;
    snap.pipelines_queued = 14;
    let pools = vec![
        (Pool::Streamed, 5_000 << 20),
        (Pool::Textures, 3_000 << 20),
        (Pool::RayTracing, 2_000 << 20),
    ];
    let named = 10_000 << 20;
    let used = 16_800 << 20;
    let vram = VramInfo::from_live(
        used,
        Some(14_000 << 20),
        16_000 << 20,
        1_400 << 20,
        16_000 << 20,
        pools,
        0,
        named,
    );
    assert!(vram.no_pool_elevated(), "6.8 GB NoPool must trigger elevated warning");
    assert!(vram.budget_mark_frac.is_some(), "over-budget must draw DXGI budget tick");
    snap.vram = Some(vram);

    for preset in ["sunset", "ember", "obsidian", "paper", "zinc", "chalk", "ink"] {
        let theme = GlassTheme::from_palette(OverlayPalette::parse(preset));
        let (canvas, _) =
            render_perf_hud_with_layout(&snap, 1920, 1080, 96, 1080, 100, &theme)
                .unwrap_or_else(|| panic!("preset {preset} failed"));
        assert!(canvas.width > 0 && canvas.height > 0);
    }
}

#[test]
fn backdrop_cache_reuses_and_clears_cleanly() {
    clear_backdrop_cache();
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    let snap = sample_snapshot(HudMode::Full);
    let (c1, _) = render_perf_hud_with_layout(&snap, 1920, 1080, 96, 1080, 100, &theme).unwrap();
    let (c2, _) = render_perf_hud_with_layout(&snap, 1920, 1080, 96, 1080, 100, &theme).unwrap();
    assert_eq!(c1.width, c2.width);
    assert_eq!(c1.height, c2.height);
    assert_eq!(c1.pixels, c2.pixels);
    {
        let cache = PERF_BACKDROP_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        assert!(!cache.is_empty());
    }
    clear_backdrop_cache();
    {
        let cache = PERF_BACKDROP_CACHE.lock().unwrap_or_else(|e| e.into_inner());
        assert!(cache.is_empty());
    }
}

#[test]
fn buffer_footprint_stays_compact_even_at_4k() {
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    let (simple_4k, _) = render_perf_hud_with_layout(
        &sample_snapshot(HudMode::Simple),
        3840,
        2160,
        144,
        2160,
        100,
        &theme,
    )
    .unwrap();
    let (full_4k, _) = render_perf_hud_with_layout(
        &sample_snapshot(HudMode::Full),
        3840,
        2160,
        144,
        2160,
        100,
        &theme,
    )
    .unwrap();
    let simple_mb = (simple_4k.pixels.len() * 4) as f64 / (1024.0 * 1024.0);
    let full_mb = (full_4k.pixels.len() * 4) as f64 / (1024.0 * 1024.0);
    assert!(simple_mb < 0.8, "Simple 4K buffer too large: {simple_mb:.2} MB");
    assert!(full_mb < 2.4, "Full 4K buffer too large: {full_mb:.2} MB");
}

#[test]
fn tequila_f9_leaves_clean_room_for_advisor_alerts_and_zero_work_when_off() {
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    for (w, h, dpi) in [(1280u32, 720u32, 96u32), (1920, 1080, 96), (2560, 1440, 120), (3840, 2160, 144)] {
        for mode in [HudMode::Simple, HudMode::Full] {
            let snap = sample_snapshot(mode);
            let (canvas, layout) =
                render_perf_hud_with_layout(&snap, w, h, dpi, h, 100, &theme).unwrap();
            let corner_right = layout.inset + canvas.width;
            let corner_bottom = layout.inset + canvas.height;
            assert!(
                corner_right < (w * 30) / 100,
                "{mode:?} {w}x{h}: corner_right={corner_right} too wide for alerts"
            );
            assert!(
                corner_bottom < h,
                "{mode:?} {w}x{h}: corner_bottom={corner_bottom} exceeds screen height {h}"
            );
        }
    }
    // Closing F9 (`Size::Off`) leaves zero work on `perf::panel_open()`.
    assert_eq!(crate::overlay::perf::Size::of(0), crate::overlay::perf::Size::Off);
}

fn alert_panel_for(cause: crate::overlay::advisor::Cause) -> crate::overlay::Panel {
    crate::overlay::advisor::alert_panel(cause)
}

#[test]
fn advisor_alert_card_is_small_and_fits() {
    use crate::overlay::advisor::Cause;
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    let gib = 1u64 << 30;
    for cause in [
        Cause::Vram { usage: Usage { used: 68 * gib / 10, budget: 67 * gib / 10 }, fix: VramFix::RayReconstruction },
        Cause::LowCommit { left: 14 * gib / 10 },
        Cause::Shaders { left: 42 },
    ] {
        let panel = alert_panel_for(cause);
        for (w, h, dpi) in [(1280u32, 720u32, 96u32), (1920, 1080, 96), (3840, 2160, 144)] {
            let (c, inset) = render_alert_for_output(&panel, w, h, dpi, h, &theme).unwrap();
            assert!(c.width + inset <= w && c.height < h / 8, "{w}x{h}: {}x{}", c.width, c.height);
        }
    }
}

fn encode_png_rgb(width: u32, height: u32, rgb: &[[u8; 3]]) -> Vec<u8> {
    let mut raw = Vec::with_capacity((width as usize * 3 + 1) * height as usize);
    for y in 0..height as usize {
        raw.push(0);
        for &[r, g, b] in &rgb[y * width as usize..(y + 1) * width as usize] {
            raw.extend_from_slice(&[r, g, b]);
        }
    }
    let mut compressed = vec![0u8; raw.len() + raw.len() / 100 + 64];
    let (zdata, rc) = zlib_rs::compress_slice(
        &mut compressed,
        &raw,
        zlib_rs::DeflateConfig::default(),
    );
    assert_eq!(rc, zlib_rs::ReturnCode::Ok, "zlib compress failed");
    let zlen = zdata.len();
    compressed.truncate(zlen);

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &b in bytes {
            crc ^= u32::from(b);
            for _ in 0..8 {
                crc = if (crc & 1) != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }
    fn push_chunk(out: &mut Vec<u8>, tag: &[u8; 4], data: &[u8]) {
        out.extend_from_slice(&(data.len() as u32).to_be_bytes());
        let start = out.len();
        out.extend_from_slice(tag);
        out.extend_from_slice(data);
        let crc = crc32(&out[start..]);
        out.extend_from_slice(&crc.to_be_bytes());
    }

    let mut png = Vec::with_capacity(compressed.len() + 64);
    png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&width.to_be_bytes());
    ihdr.extend_from_slice(&height.to_be_bytes());
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    push_chunk(&mut png, b"IHDR", &ihdr);
    push_chunk(&mut png, b"IDAT", &compressed);
    push_chunk(&mut png, b"IEND", &[]);
    png
}

/// Generates a crisp side-by-side preview PNG (Simple Mode + Full Mode +
/// VRAM-warning/compiling Full Mode over a Vice-City twilight scene) when
/// `TEQUILA_F9_PREVIEW_OUT` is set.

/// A busy sunset street, so the panels' translucency shows.
fn preview_scene(w: u32, h: u32) -> Canvas {
    let mut scene = Canvas::new(w, h);
    let full_rect = Rect::new(0.0, 0.0, w as f32, h as f32);
    scene.fill_rounded_rect_grad_v(full_rect, 0.0, [64, 92, 148, 255], [214, 132, 96, 255]);
    scene.fill_radial_glow(w as f32 * 0.25, h as f32 * 0.55, 620.0, 260.0, [255, 150, 120, 150], full_rect, 0.0);
    scene.fill_radial_glow(w as f32 * 0.75, h as f32 * 0.30, 520.0, 240.0, [120, 180, 255, 120], full_rect, 0.0);
    let horizon = h as f32 * 0.68;
    scene.fill_rounded_rect(Rect::new(0.0, horizon, w as f32, h as f32 - horizon), 0.0, [40, 38, 52, 255]);
    let mut x = 0.0;
    let mut i = 0u32;
    while x < w as f32 {
        let bw = 60.0 + ((i * 37) % 50) as f32;
        let bh = 120.0 + ((i * 71) % 220) as f32;
        let shade = 30 + ((i * 13) % 40) as u8;
        scene.fill_rounded_rect(Rect::new(x, horizon - bh, bw - 6.0, bh), 2.0, [shade, shade, shade + 12, 255]);
        for wy in 0..(bh as u32 / 18) {
            for wx in 0..((bw as u32 - 14) / 12) {
                if (wx * 7 + wy * 3 + i) % 4 == 0 {
                    scene.fill_rounded_rect(
                        Rect::new(x + 5.0 + wx as f32 * 12.0, horizon - bh + 8.0 + wy as f32 * 18.0, 6.0, 9.0),
                        1.0,
                        [255, 214, 150, 200],
                    );
                }
            }
        }
        x += bw;
        i += 1;
    }
    scene.fill_rounded_rect(Rect::new(0.0, h as f32 - 60.0, w as f32, 60.0), 0.0, [235, 235, 240, 255]);
    scene
}

fn stress_snapshot() -> PerfSnapshot {
    let mut s = sample_snapshot(HudMode::Full);
    let stress_times: Vec<f32> = (0..120)
        .map(|i| {
            let base = 28.4 + ((i as f32 * 0.31).sin() * 2.4) + ((i as f32 * 0.77).cos() * 1.4);
            match i {
                22 => 49.5,
                58 => 68.4,
                59 => 41.0,
                91 => 56.2,
                _ => base,
            }
        })
        .collect();
    s.fps = Some(34.8);
    s.frame_ms = Some(28.7);
    s.jitter_ms = compute_jitter_ms(&stress_times);
    s.frame_times_ms = stress_times;
    s.low_1pct_ms = Some(43.8);
    s.low_01pct_ms = Some(58.6);
    s.longest_ms = Some(68.4);
    s.fg_shown_fps = None;
    s.fg_backend = None;
    s.fg_multiplier = None;
    s.render_size = Some((3840, 2160));
    s.output_size = Some((3840, 2160));
    s.upscaler_preset = Some("M".to_owned());
    s.ray_reconstruction = false;
    s.neural_rendering = true;
    s.framewarp = None;
    s.cpu_game_pct = Some(48.0);
    s.cpu_busiest_pct = Some(95.0);
    s.gpu_busy_pct = Some(99.0);
    s.pipelines_making = 2;
    s.pipelines_queued = 14;
    s.limiter = LimiterInfo::from_diagnosis(&Diagnosis::VramFull {
        usage: Usage { used: 16_700 << 20, budget: 16_000 << 20 },
        fix: VramFix::TextureDetail,
    });
    let pools = vec![
        (Pool::Streamed, 5_100 << 20),
        (Pool::Textures, 2_800 << 20),
        (Pool::AliasPool, 1_750 << 20),
        (Pool::RayTracing, 1_450 << 20),
        (Pool::Copies, 980 << 20),
        (Pool::Geometry, 720 << 20),
    ];
    s.vram = Some(VramInfo::from_live(
        16_700 << 20,
        Some(14_200 << 20),
        16_000 << 20,
        1_430 << 20,
        16_000 << 20,
        pools,
        300 << 20,
        13_100 << 20,
    ));
    s
}

fn progress_panel(made: u64, total: u64, pressure: Option<&str>) -> crate::overlay::Panel {
    use crate::overlay::{Band, Panel, Row, Span, Tone};
    let filled = if total == 0 { u16::MAX } else { (made * u64::from(u16::MAX) / total) as u16 };
    let mut rows = vec![
        Row {
            band: Band::Plain,
            spans: vec![
                Span { column: 0, text: "Compiling pipelines".into(), tone: Tone::Text },
                Span { column: 28, text: format!("{made} / {total}"), tone: Tone::Value },
            ],
        },
        Row {
            band: Band::Meter { parts: vec![(filled, [255, 116, 190])], mark: None, thick: 4 },
            spans: Vec::new(),
        },
    ];
    if let Some(msg) = pressure {
        rows.push(Row { band: Band::Plain, spans: vec![Span { column: 0, text: msg.into(), tone: Tone::Value }] });
    }
    Panel { columns: 40, rows }
}

#[test]
fn render_side_by_side_f9_preview_png_when_requested() {
    let Some(out_path) = std::env::var_os("TEQUILA_F9_PREVIEW_OUT") else {
        return;
    };
    let (w, h) = (1500u32, 860u32);
    let mut scene = preview_scene(w, h);
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);

    let simple = sample_snapshot(HudMode::Simple);
    let (c_simple, _) = render_perf_hud_with_layout(&simple, 1920, 1080, 96, 1080, 100, &theme).unwrap();
    let mut simple_mem = sample_snapshot(HudMode::Simple);
    simple_mem.fg_shown_fps = None;
    simple_mem.fg_multiplier = None;
    simple_mem.limiter = LimiterInfo::from_diagnosis(&Diagnosis::LowMemory { left: 1 << 30, shared: false });
    let (c_simple2, _) = render_perf_hud_with_layout(&simple_mem, 1920, 1080, 96, 1080, 100, &theme).unwrap();
    let (c_full, _) =
        render_perf_hud_with_layout(&sample_snapshot(HudMode::Full), 1920, 1080, 96, 1080, 100, &theme).unwrap();
    let (c_stress, _) = render_perf_hud_with_layout(&stress_snapshot(), 1920, 1080, 96, 1080, 100, &theme).unwrap();

    let (c_pipe, _) =
        render_pipeline_progress_for_output(&progress_panel(5_607, 18_204, None), 1920, 1080, 96, 1080, &theme)
            .unwrap();
    let (c_pipe2, _) = render_pipeline_progress_for_output(
        &progress_panel(412, 1_890, Some("Low free RAM - up to 2 workers")),
        1920,
        1080,
        96,
        1080,
        &theme,
    )
    .unwrap();
    let gib = 1u64 << 30;
    let vram_alert = crate::overlay::advisor::alert_panel(crate::overlay::advisor::Cause::Vram {
        usage: Usage { used: 68 * gib / 10, budget: 67 * gib / 10 },
        fix: VramFix::RayReconstruction,
    });
    let (c_alert, _) = render_alert_for_output(&vram_alert, 1920, 1080, 96, 1080, &theme).unwrap();
    let mem_alert =
        crate::overlay::advisor::alert_panel(crate::overlay::advisor::Cause::LowCommit { left: gib });
    let (c_alert2, _) = render_alert_for_output(&mem_alert, 1920, 1080, 96, 1080, &theme).unwrap();

    c_simple.composite_onto(&mut scene, 10, 10);
    c_simple2.composite_onto(&mut scene, 10, 10 + c_simple.height as i32 + 10);
    c_full.composite_onto(&mut scene, 300, 10);
    c_stress.composite_onto(&mut scene, 640, 10);
    c_pipe.composite_onto(&mut scene, 980, 10);
    c_pipe2.composite_onto(&mut scene, 980, 10 + c_pipe.height as i32 + 4);
    c_alert.composite_onto(&mut scene, 960, 260);
    c_alert2.composite_onto(&mut scene, 960, 260 + c_alert.height as i32 + 4);

    let rgb = scene.composite_over_rgb([0, 0, 0]);
    let png = encode_png_rgb(w, h, &rgb);
    let path = std::path::PathBuf::from(out_path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create preview dir");
    }
    std::fs::write(&path, png).expect("write preview PNG");
}

#[test]
fn pipeline_progress_card_renders_cleanly_with_and_without_pressure() {
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    let plain = progress_panel(1420, 1890, None);
    assert!(is_pipeline_progress_panel(&plain));
    let (c_plain, inset_plain) =
        render_pipeline_progress_for_output(&plain, 1920, 1080, 96, 1080, &theme).unwrap();
    assert!(c_plain.width >= 280 && c_plain.height >= 60 && inset_plain > 0);

    let pressured = progress_panel(412, 1890, Some("Low free RAM - up to 2 workers"));
    let (c_warn, _) =
        render_pipeline_progress_for_output(&pressured, 3840, 2160, 144, 2160, &theme).unwrap();
    assert!(c_warn.height > c_plain.height);
    clear_pipeline_backdrop_cache();
}
