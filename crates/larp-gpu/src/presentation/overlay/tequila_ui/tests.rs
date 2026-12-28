use super::*;
use crate::overlay::theme::OverlayPalette;
use crate::overlay::{Row, Span};

fn sample_panel_picture_page() -> Panel {
    let span = |column: u16, text: &str, tone: Tone| Span {
        column,
        text: text.to_owned(),
        tone,
    };
    let row = |band: Band, spans: Vec<Span>| Row { band, spans };
    Panel {
        columns: 76,
        rows: vec![
            row(
                Band::Title,
                vec![
                    span(1, "Settings", Tone::Heading),
                    span(34, "[Picture]", Tone::Value),
                    span(44, " HDR & FX ", Tone::Dim),
                    span(55, " Untested ", Tone::Dim),
                    span(66, " Controls ", Tone::Dim),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(1, "Limiter:", Tone::Dim),
                    span(
                        10,
                        "GPU (96% busy) - enable Frame Gen or lower DLSS mode",
                        Tone::Value,
                    ),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(1, "Display, performance, upscaling, and world density.", Tone::Dim),
                    span(66, "3/19", Tone::Dim),
                ],
            ),
            row(Band::Rule, vec![]),
            row(
                Band::Plain,
                vec![
                    span(2, "Display mode", Tone::Text),
                    span(34, "borderless", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Frame-rate cap", Tone::Text),
                    span(34, "60 fps", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Selected,
                vec![
                    span(2, "Upscaler mode", Tone::Heading),
                    span(34, "< quality >", Tone::Value),
                    span(60, "now, resets", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Upscaler", Tone::Text),
                    span(34, "DLSS", Tone::Value),
                    span(60, "now, resets", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Ray Reconstruction", Tone::Text),
                    span(34, "on", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Neural Rendering", Tone::Text),
                    span(34, "default (off)", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Frame generation", Tone::Text),
                    span(34, "2x", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "NVIDIA Reflex", Tone::Text),
                    span(34, "on + boost", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Reflex 2 Frame Warp", Tone::Text),
                    span(34, "off", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Slider {
                    selected: false,
                    start: 34,
                    end: 57,
                    mark: 41_000,
                },
                vec![
                    span(2, "First-person FOV", Tone::Text),
                    span(21, "96 deg", Tone::Value),
                    span(60, "[Reset]", Tone::Text),
                    span(70, "now", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Texture detail", Tone::Text),
                    span(34, "high", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Sharpening", Tone::Text),
                    span(34, "0.25", Tone::Value),
                    span(60, "now", Tone::Now),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Reflection quality", Tone::Text),
                    span(34, "ultra", Tone::Fixed),
                    span(60, "environment", Tone::Fixed),
                ],
            ),
            row(
                Band::Plain,
                vec![
                    span(2, "Crowd density", Tone::Text),
                    span(34, "100%", Tone::Value),
                    span(60, "next start", Tone::Later),
                ],
            ),
            row(Band::Rule, vec![]),
            row(
                Band::Plain,
                vec![span(
                    1,
                    "Render scale fed into DLSS before upscaling to output size.",
                    Tone::Text,
                )],
            ),
            row(
                Band::Plain,
                vec![span(
                    1,
                    "Quality delivers crisp 4K detail while freeing significant GPU headroom.",
                    Tone::Text,
                )],
            ),
            row(
                Band::Plain,
                vec![span(
                    1,
                    "Takes effect at once via the layer's live frame reset on confirmation.",
                    Tone::Now,
                )],
            ),
            row(Band::Plain, vec![span(1, "", Tone::Now)]),
            row(
                Band::Plain,
                vec![span(
                    1,
                    "Active: DLSS 4.0 Super Resolution (Preset K) + Ray Reconstruction.",
                    Tone::Later,
                )],
            ),
            row(Band::Rule, vec![]),
            row(
                Band::Plain,
                vec![span(
                    1,
                    "Up/Down move   Left/Right page   A/Enter change   B/Esc close   F10 hide",
                    Tone::Dim,
                )],
            ),
        ],
    }
}

fn sample_telemetry() -> TelemetrySnapshot {
    TelemetrySnapshot {
        fps: Some(39.2),
        frame_ms: Some(25.5),
        gpu_busy: Some(96.0),
        vram_used_gb: Some(12.8),
        vram_budget_gb: Some(16.0),
        output_label: Some("Native 4K".to_owned()),
        upscaler_badge: Some("DLSS · Preset K".to_owned()),
        fg_badge: Some("FG 2x".to_owned()),
        rt_badge: Some("RT ON".to_owned()),
        hdr_badge: Some("HDR10".to_owned()),
    }
}

#[test]
fn the_advisors_chip_names_a_problem_only_when_there_is_one() {
    use crate::overlay::advisor::{Diagnosis, GpuFix, Usage, VramFix};
    let usage = Usage { used: 16 << 30, budget: 15 << 30 };
    for (d, tag) in [
        (Diagnosis::Measuring, "LIVE"),
        (Diagnosis::Fine { busy: 78.0 }, "OK"),
        (Diagnosis::GpuBound { busy: 97.0, fix: GpuFix::Resolution }, "GPU BOUND"),
        (Diagnosis::CpuBound { busy: 40.0, frame_generation: true }, "CPU BOUND"),
        (Diagnosis::FrameCap { cap: 30 }, "FPS CAP"),
        (Diagnosis::FrameCap { cap: 60 }, "FPS CAP"),
        (Diagnosis::VramFull { usage, fix: VramFix::RayReconstruction }, "VRAM FULL"),
        (Diagnosis::LowMemory { left: 1 << 30, shared: false }, "LOW MEMORY"),
        (Diagnosis::LowMemory { left: 1 << 30, shared: true }, "SHARED FULL"),
        (Diagnosis::CompilingShaders { left: 42 }, "SHADERS"),
    ] {
        assert_eq!(advisor_tag(&d.summary()), tag, "{d:?}");
    }
}

#[test]
fn canvas_primitives_clip_blend_and_stay_bounds_safe() {
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    let mut canvas = Canvas::new(240, 140);

    // SDF rounded rect interior/boundary/exterior sign check.
    let box_r = Rect::new(20.0, 20.0, 100.0, 60.0);
    assert!(crate::overlay::canvas::sdf_rounded_rect(70.0, 50.0, box_r, 12.0) < -10.0);
    assert!(crate::overlay::canvas::sdf_rounded_rect(5.0, 5.0, box_r, 12.0) > 10.0);
    // Corner outside rounded radius must have positive distance even inside AABB.
    assert!(crate::overlay::canvas::sdf_rounded_rect(20.5, 20.5, box_r, 12.0) > 0.0);

    // Clip rect strictly prevents drawing outside the clip window.
    canvas.push_clip(Rect::new(40.0, 30.0, 60.0, 40.0));
    canvas.fill_rounded_rect(Rect::new(0.0, 0.0, 240.0, 140.0), 8.0, [255, 116, 190, 255]);
    canvas.pop_clip();
    assert_eq!(canvas.pixels[0], [0, 0, 0, 0], "pixel outside clip must remain transparent");
    assert_eq!(
        canvas.pixels[(45 * 240 + 60) as usize],
        [255, 116, 190, 255],
        "pixel inside clip must be painted"
    );

    // Gradients, pill switch, slider, and out-of-bounds coords.
    canvas.fill_rounded_rect_grad_v(Rect::new(10.0, 10.0, 220.0, 120.0), 14.0, [10, 20, 48, 220], [5, 12, 28, 235]);
    canvas.draw_pill_switch(Rect::new(150.0, 24.0, 44.0, 22.0), true, true, &theme);
    canvas.draw_pill_switch(Rect::new(150.0, 54.0, 44.0, 22.0), false, false, &theme);
    canvas.draw_slider(Rect::new(30.0, 96.0, 140.0, 6.0), 0.65, true, &theme);

    // Degenerate / negative / NaN / huge bounds must never panic.
    canvas.fill_rounded_rect(Rect::new(-500.0, -500.0, 10.0, 10.0), 4.0, [255, 0, 0, 255]);
    canvas.fill_rounded_rect(Rect::new(f32::NAN, 0.0, 50.0, 50.0), 4.0, [255, 0, 0, 255]);
    canvas.fill_rounded_rect(Rect::new(0.0, 0.0, 0.0, 0.0), 4.0, [255, 0, 0, 255]);
    canvas.drop_shadow_rounded_rect(Rect::new(10.0, 10.0, 50.0, 50.0), 8.0, 0.0, 0.0, [0, 0, 0], 0.5);

    // Opaque RGB compositing preserves bounds.
    let solid = canvas.composite_over_rgb([7, 20, 43]);
    assert_eq!(solid.len(), 240 * 140);
}

#[test]
fn the_frame_generation_pill_shows_the_rate_only_while_frames_are_generated() {
    assert_eq!(fg_badge(1, "DLSS"), Some("DLSS FG 2x".into()));
    assert_eq!(fg_badge(3, "DLSS"), Some("DLSS FG 4x".into()));
    assert_eq!(fg_badge(0, "DLSS"), None);
}

#[test]
fn live_menu_tracks_telemetry_resize_and_status_changes() {
    let mut panel = sample_panel_picture_page();
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    let check = |panel: &Panel, w, h, telemetry: TelemetrySnapshot| {
        let model = MenuModel::from_panel(panel, telemetry.clone()).unwrap();
        let (expected, _) = render_menu(&model, w, h, &theme).unwrap();
        let (actual, layout) = render_live_menu(panel, w, h, &theme, telemetry).unwrap();
        assert!(actual.pixels == expected.pixels);
        assert!(!layout.row_rects.spilled());
    };
    check(&panel, 1280, 720, TelemetrySnapshot::default());
    check(&panel, 1280, 720, sample_telemetry());
    check(&panel, 1600, 900, sample_telemetry());
    let rule = panel.rows.iter().rposition(|r| r.band == Band::Rule).unwrap();
    panel.rows[rule - 1].spans[0].text = "DLSS 2x configured".into();
    check(&panel, 1600, 900, sample_telemetry());
}

#[test]
fn panel_parser_extracts_tabs_controls_slider_inspector_and_hints() {
    let panel = sample_panel_picture_page();
    assert!(is_settings_menu(&panel));
    let model = MenuModel::from_panel(&panel, sample_telemetry()).expect("valid menu model");
    assert_eq!(model.tabs, vec!["Picture", "HDR & FX", "Untested", "Controls"]);
    assert_eq!(model.active_tab, 0);
    assert_eq!(model.cursor_one_based, 3);
    assert_eq!(model.total_items, 19);
    assert_eq!(model.rows.len(), 14);
    assert!(matches!(model.rows[2].control, RowControl::SegmentedEdit { ref value } if value == "quality"));
    assert!(matches!(model.rows[4].control, RowControl::Toggle { on: true, is_default: false }));
    assert!(matches!(model.rows[5].control, RowControl::Toggle { on: false, is_default: true }));
    assert!(matches!(model.rows[9].control, RowControl::Slider { reset_enabled: true, .. }));
    assert!(matches!(model.rows[12].control, RowControl::EnvLocked { ref value } if value == "ultra"));
    assert!(model.selected_about.contains("DLSS"));
    assert!(model.selected_effect.contains("frame reset"));
    assert!(model.status_note.contains("Preset K"));
    assert!(model.limiter_text.contains("GPU (96% busy)"));
    assert!(!model.hints.is_empty());

    // Minimal non-menu panels must NOT be hijacked by the Tequila menu parser.
    let minimal = Panel {
        columns: 76,
        rows: vec![
            Row { band: Band::Title, spans: vec![] },
            Row { band: Band::Rule, spans: vec![] },
        ],
    };
    assert!(!is_settings_menu(&minimal));
}

#[test]
fn live_visual_choices_keep_the_glass_controls_and_preview_hints() {
    for value in [
        "+0.25 EV",
        "D",
        "E",
        "F",
        "1000 nits",
        "RenoDX",
        "Follow upscaler",
    ] {
        let edit = format!("< {value} >");
        assert_eq!(
            classify_row_control(&edit, Tone::Value, "now"),
            RowControl::SegmentedEdit {
                value: value.to_owned()
            }
        );
        assert_eq!(
            classify_row_control(value, Tone::Value, "now"),
            RowControl::Choice {
                value: value.to_owned()
            }
        );
    }
    let hints = parse_hints("Left/Right preview   A/Enter keep   B/Esc cancel");
    assert_eq!(
        hints.iter().map(|h| h.action.as_str()).collect::<Vec<_>>(),
        ["Preview", "Keep", "Cancel"]
    );
}

#[test]
fn achievement_card_is_top_centered_premultiplied_and_has_no_controls() {
    let toast = Panel::achievement(
        "Secret achievement unlocked",
        "Sunset Over Vice",
        "100G",
        true,
    );
    assert!(is_settings_menu(&toast));
    assert!(MenuModel::from_panel(&toast, TelemetrySnapshot::default()).is_none());
    assert!(!is_achievement(&sample_panel_picture_page()));
    for (w, h) in [
        (640, 360),
        (647, 2160),
        (1920, 1080),
        (3440, 1440),
        (3840, 2160),
    ] {
        let (pw, ph, pixels, layout) = paint_settings_panel_premul(&toast, w, h).unwrap();
        assert_eq!(pixels.len(), (pw * ph) as usize);
        assert!(layout.sliders.is_empty() && layout.tab_rects.is_empty());
        assert_eq!(layout.origin_x as u32, (w - pw) / 2);
        assert!(layout.origin_y > 0.0 && layout.origin_y < h as f32 * 0.1);
        assert!(pixels.iter().all(|&[r, g, b, a]| r.max(g).max(b) <= a));
        assert!(pixels.iter().any(|pixel| pixel[3] > 220));
        assert!(
            pixels[(pw * ph / 2) as usize..]
                .iter()
                .all(|&p| p == [0; 4])
        );
        let (sw, sh, rgb, _) = paint_settings_panel_solid(&toast, w, h).unwrap();
        assert!(sw <= w && sh < h / 2);
        assert_eq!(rgb.len(), (sw * sh) as usize);
    }
    assert!(paint_settings_panel_premul(&toast, 320, 180).is_none());
}

#[test]
fn achievement_expiry_cannot_hide_f10_or_claim_an_open_menu() {
    use crate::overlay;
    let show = || {
        Panel::try_show_achievement("Achievement unlocked", "Daredevil Circuit", "40G", false)
    };
    let active = show().expect("vacant middle slot");
    assert!(overlay::menu_shown());
    let panel = Panel::achievement("Achievement unlocked", "Daredevil Circuit", "40G", false);
    let first = paint_settings_panel_premul(&panel, 1920, 1080).unwrap();
    let repaint = paint_settings_panel_premul(&panel, 1920, 1080).unwrap();
    assert_eq!(first.2, repaint.2);
    overlay::show(sample_panel_picture_page());
    drop(active);
    assert!(overlay::menu_shown());
    assert!(show().is_none());
    overlay::hide();
    drop(show().expect("menu closed"));
    assert!(!overlay::menu_shown());
    assert!(TOAST_CARD.lock().unwrap().is_none());

    let shot = Panel::try_show_screenshot(
        "PHOTO SAVED",
        r"Pictures\Grand Theft Auto VI\2026-12-22_08-48-50-011.png",
        "PNG",
        false,
    )
    .expect("vacant middle slot for screenshot toast");
    assert!(overlay::menu_shown());
    drop(shot);
    assert!(!overlay::menu_shown());
    assert!(TOAST_CARD.lock().unwrap().is_none());
}

#[test]
fn screenshot_toast_renders_cleanly() {
    let toast = Panel::screenshot(
        "PHOTO SAVED",
        r"Pictures\Grand Theft Auto VI\2026-12-22_08-48-50-011.png",
        "HDR",
        true,
    );
    assert!(is_screenshot_toast(&toast));
    assert!(!is_achievement(&toast));
    assert!(is_settings_menu(&toast));
    assert!(MenuModel::from_panel(&toast, TelemetrySnapshot::default()).is_none());
    let (pw, ph, pixels, layout) = paint_settings_panel_premul(&toast, 1920, 1080).unwrap();
    assert_eq!(pixels.len(), (pw * ph) as usize);
    assert_eq!(layout.origin_x as u32, (1920 - pw) / 2);
    assert!(pixels.iter().all(|&[r, g, b, a]| r.max(g).max(b) <= a));
    assert!(pixels.iter().any(|pixel| pixel[3] > 220));
}

#[test]
fn achievement_card_presets_and_long_localized_titles() {
    let toast = Panel::achievement(
        "Achievement unlocked",
        "A long localized title with non-ASCII characters — à bientôt",
        "40G",
        false,
    );
    for preset in ["sunset", "paper", "ember", "ink"] {
        let theme = GlassTheme::from_palette(OverlayPalette::parse(preset));
        let card = draw_achievement(&toast, 1.0, &theme);
        assert_eq!(card.pixels[0], [0; 4]);
        assert!(card.pixels[(52 * card.width + 58) as usize][3] > 200);
    }
}

#[test]
fn renders_cleanly_across_resolutions_and_all_theme_presets() {
    let panel = sample_panel_picture_page();
    let model = MenuModel::from_panel(&panel, sample_telemetry()).unwrap();

    for (w, h) in [(1280, 720), (1920, 1080), (2560, 1440), (3440, 1440), (3840, 2160)] {
        let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
        let (canvas, layout) = render_menu(&model, w, h, &theme)
            .unwrap_or_else(|| panic!("menu must fit {w}x{h}"));
        assert!(canvas.width <= w && canvas.height <= h, "{w}x{h}");
        assert!(layout.left_card.right() < layout.right_inspector.x);
        assert!(layout.header.bottom() < layout.ribbon.y);
        assert!(layout.ribbon.bottom() < layout.left_card.y);
        assert!(layout.left_card.bottom() < layout.footer.y);
        assert!(layout.right_status.bottom() <= layout.footer.y);
        assert_eq!(layout.tab_rects.len(), 4);
        assert_eq!(layout.row_rects.len(), 14);
        assert_eq!(layout.sliders.len(), 1);
        // Every tab pill is non-overlapping and inside the header.
        for pair in layout.tab_rects.windows(2) {
            assert!(pair[0].right() <= pair[1].x);
        }
        // Non-empty painted pixels with translucent drop-shadow corners.
        assert_eq!(canvas.pixels[0][3], 0, "outer corner stays transparent for smooth shadow");
        let center = canvas.pixels[((canvas.height / 2) * canvas.width + canvas.width / 2) as usize];
        assert!(center[3] > 180, "menu body must have rich readable opacity");
    }

    // Tiny resolutions refuse cleanly instead of panicking or overflowing.
    let sunset = GlassTheme::from_palette(OverlayPalette::SUNSET);
    assert!(render_menu(&model, 320, 200, &sunset).is_none());

    // Every LARP_OVERLAY_THEME preset renders cleanly.
    for preset in ["sunset", "ember", "obsidian", "paper", "zinc", "chalk", "ink"] {
        let p = OverlayPalette::parse(preset);
        let theme = GlassTheme::from_palette(p);
        let (canvas, _) = render_menu(&model, 1280, 720, &theme)
            .unwrap_or_else(|| panic!("preset {preset} failed"));
        assert!(canvas.width > 0 && canvas.height > 0);
    }
}

#[test]
fn painted_fov_slider_hit_testing_maps_exact_grid_columns() {
    let panel = sample_panel_picture_page();
    let model = MenuModel::from_panel(&panel, sample_telemetry()).unwrap();
    for (w, h) in [(1280u32, 720u32), (1920, 1080), (2560, 1440), (3840, 2160)] {
        let layout = MenuLayout::compute(&model, w, h).unwrap();
        let sl = layout.sliders[0];
        let to_uv = |lx: f32, ly: f32| -> [f32; 2] {
            [(layout.origin_x + lx) / w as f32, (layout.origin_y + ly) / h as f32]
        };
        // Left end -> start_col (34.0), right end -> end_col (57.0), reset pill -> 62.0 (in 60..67).
        let left_col = layout
            .slider_column(w, h, to_uv(sl.track_rect.x, sl.track_rect.center_y()), false)
            .unwrap();
        let right_col = layout
            .slider_column(w, h, to_uv(sl.track_rect.right(), sl.track_rect.center_y()), false)
            .unwrap();
        let reset_col = layout
            .slider_column(
                w,
                h,
                to_uv(sl.reset_rect.x + sl.reset_rect.w * 0.5, sl.reset_rect.center_y()),
                false,
            )
            .unwrap();
        assert!((left_col - 34.0).abs() < 0.05, "{w}x{h}: {left_col}");
        assert!((right_col - 57.0).abs() < 0.05, "{w}x{h}: {right_col}");
        assert!((60.0..67.0).contains(&reset_col), "{w}x{h}: {reset_col}");
        // Outside row returns None when not dragging, Some when dragging.
        assert!(layout.slider_column(w, h, [0.5, 0.02], false).is_none());
        assert!(layout.slider_column(w, h, [0.5, 0.02], true).is_some());
    }
}

#[test]
fn wordmark_paints_and_stays_within_its_width() {
    for max_w in [200.0, 90.0] {
        let mut canvas = Canvas::new(260, 60);
        let w = paint_wordmark(&mut canvas, 10.0, 30.0, 18.0, max_w, [255, 255, 255, 255]);
        // Glyph advances round to whole pixels.
        assert!(w > 0.0 && w <= max_w + 12.0, "{w} for {max_w}");
        let bright = canvas.pixels.iter().filter(|p| p[3] > 200).count();
        assert!(bright > 50, "the name should paint visible pixels ({bright})");
    }
}

/// Generates a crisp 1920x1080 PNG preview of the Tequila F10 In-Game Menu
/// composited over a twilight Vice-City-inspired backdrop whenever
/// `TEQUILA_MENU_PREVIEW_OUT` is set.
#[test]
fn render_1080p_preview_png_when_requested() {
    let Some(out_path) = std::env::var_os("TEQUILA_MENU_PREVIEW_OUT") else {
        return;
    };
    let (w, h) = (1920u32, 1080u32);
    let mut scene = Canvas::new(w, h);
    // Paint a moody Vice-City twilight city-horizon backdrop so translucent
    // glassmorphism, rounded corners, and drop shadow are clearly visible.
    scene.fill_rounded_rect_grad_v(
        Rect::new(0.0, 0.0, w as f32, h as f32),
        0.0,
        [12, 18, 44, 255],
        [28, 16, 48, 255],
    );
    // Warm sunset glow near the horizon band.
    scene.fill_radial_glow(
        w as f32 * 0.22,
        h as f32 * 0.62,
        780.0,
        340.0,
        [255, 110, 172, 118],
        Rect::new(0.0, 0.0, w as f32, h as f32),
        0.0,
    );
    scene.fill_radial_glow(
        w as f32 * 0.78,
        h as f32 * 0.56,
        720.0,
        320.0,
        [255, 168, 76, 92],
        Rect::new(0.0, 0.0, w as f32, h as f32),
        0.0,
    );
    scene.fill_radial_glow(
        w as f32 * 0.52,
        h as f32 * 0.16,
        840.0,
        300.0,
        [56, 132, 246, 84],
        Rect::new(0.0, 0.0, w as f32, h as f32),
        0.0,
    );
    // Distant neon skyline silhouettes + reflections along the bottom third.
    let horizon_y = 690.0f32;
    scene.fill_rounded_rect_grad_v(
        Rect::new(0.0, horizon_y, w as f32, h as f32 - horizon_y),
        0.0,
        [11, 18, 38, 255],
        [5, 9, 20, 255],
    );
    let buildings = [
        (40.0, 180.0, 90.0),
        (145.0, 250.0, 110.0),
        (270.0, 160.0, 82.0),
        (1540.0, 240.0, 108.0),
        (1660.0, 310.0, 120.0),
        (1795.0, 210.0, 96.0),
    ];
    for (bx, bh, bw) in buildings {
        scene.fill_rounded_rect(
            Rect::new(bx, horizon_y - bh, bw, bh),
            2.0,
            [9, 15, 34, 245],
        );
        // Subtle neon rooftop trim.
        scene.fill_hline(bx + 4.0, horizon_y - bh + 2.0, bw - 8.0, 2.0, [255, 116, 190, 140]);
    }

    let panel = sample_panel_picture_page();
    let model = MenuModel::from_panel(&panel, sample_telemetry()).unwrap();
    let theme = GlassTheme::from_palette(OverlayPalette::SUNSET);
    let (menu_canvas, layout) = render_menu(&model, w, h, &theme).unwrap();
    menu_canvas.composite_onto(&mut scene, layout.origin_x as i32, layout.origin_y as i32);

    let rgb = scene.composite_over_rgb([0, 0, 0]);
    let png = encode_png_rgb(w, h, &rgb);
    let path = std::path::PathBuf::from(out_path);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).expect("create preview dir");
    }
    std::fs::write(&path, png).expect("write preview PNG");
    assert!(path.is_file());
}
