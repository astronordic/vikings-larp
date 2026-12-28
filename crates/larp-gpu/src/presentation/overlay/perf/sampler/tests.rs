use super::*;
use crate::framewarp::{OverlayStats, WarpState};

/// The advisor's block for a card past its budget.
fn vram_full() -> LimiterInfo {
    use crate::overlay::advisor::{Diagnosis, Usage, VramFix};
    let usage = Usage { used: 12 << 30, budget: 11 << 30 };
    LimiterInfo::from_diagnosis(&Diagnosis::VramFull { usage, fix: VramFix::RayReconstruction }).unwrap()
}

#[test]
fn full_memory_notes_start_at_512_mib_and_preserve_advice() {
    use crate::hostmem::NoPoolKind;

    let account = hostmem::now();
    let threshold = account.total(Place::Card) + NO_POOL_DETAIL;
    assert!(pool_hint(&account, threshold - 1, 12 << 30, 42).is_none());
    let mut hint = pool_hint(&account, threshold, 12 << 30, 42).unwrap();
    hint.breakdown = Default::default();
    hint.unattributed_bytes = hint.no_pool_bytes;
    assert_eq!(top_contributor(&hint), "unattributed 512MB");
    hint.breakdown.bytes[NoPoolKind::SwapChain as usize] = 96 << 20;
    hint.breakdown.bytes[NoPoolKind::DescriptorHeaps as usize] = 128 << 20;
    let said = vram_full();
    let mut info = said.clone();
    memory_notes(&mut info, None, [0; 5]);
    assert_eq!(info, said);
    memory_notes(&mut info, Some(&hint), [0; 5]);
    assert_eq!(info.headline, "VRAM 12.0/11.0 GB  ·  42 PSOs");
    assert_eq!(info.tip.unwrap(), format!("{}  ·  NoPool: descriptor heaps 128MB", said.tip.unwrap()));

    let mut rows = Vec::new();
    for kind in hostmem::NO_POOL_KINDS {
        hint.breakdown.bytes[kind as usize] = 12 << 30;
        rows.push(line("NoPool", top_contributor(&hint), Tone::Value));
        hint.breakdown.bytes[kind as usize] = 0;
    }
    reclaim_rows(&mut rows, [u64::MAX; 5]);
    for row in rows {
        assert!(row.spans[0].text.len() < row.spans[1].column as usize, "{row:?}");
    }
}

#[test]
fn priority_refresh_reports_work_without_claiming_bytes_freed() {
    let mut info = vram_full();
    memory_notes(&mut info, None, [1, 2, 128 << 20, 0, 0]);
    assert_eq!(info.headline, "VRAM 12.0/11.0 GB  ·  WDDM 1x 128 MB processed");
}

#[test]
fn recovery_is_visible_without_a_current_spill_or_pool_hint() {
    let counts = [3, 47, 768 << 20, 2, 1];
    let mut rows = Vec::new();
    reclaim_rows(&mut rows, [0; 5]);
    assert!(rows.is_empty());
    reclaim_rows(&mut rows, counts);
    assert_eq!(rows[0].spans[1].text, "768 MB");
    assert_eq!(rows[1].spans[1].text, "3 / 47");
    assert_eq!(rows[2].spans[1].text, "2 / 1");
    let said = vram_full();
    let mut info = said.clone();
    memory_notes(&mut info, None, counts);
    assert_eq!(info.headline, "VRAM 12.0/11.0 GB  ·  WDDM 3x 768 MB, 1 failed");
    assert_eq!(info.tip, said.tip);
}

#[test]
fn full_memory_notes_fit_the_advisor_banner() {
    use crate::overlay::{
        canvas::{Canvas, FontStyle},
        tequila_perf::HudLayout,
        theme::glass_theme,
    };
    let account = hostmem::now();
    let mut hint = hostmem::nopool_hint(&account, 12 << 30, 11 << 30, 41234);
    hint.breakdown = Default::default();
    hint.breakdown.bytes[hostmem::NoPoolKind::DescriptorHeaps as usize] = 512 << 20;
    let mut info = vram_full();
    memory_notes(&mut info, Some(&hint), [123, 4567, 16 << 30, 12, 0]);
    let snap = PerfSnapshot { mode: HudMode::Full, limiter: Some(info.clone()), ..Default::default() };
    for (w, h) in [(1280, 720), (1920, 1080), (3840, 2160)] {
        let layout = HudLayout::compute(&snap, w, h, 96, h, 100, glass_theme()).unwrap();
        let s = layout.scale;
        // The advisor block: dot, title ("VRAM full"), headline; tip under them.
        // A headline this long takes its own line under the title.
        let head = Canvas::measure_text(FontStyle::Ui, 10.0 * s, &info.headline).0;
        // Each "  ·  " note of the tip takes a line of its own.
        let tip = info
            .tip
            .as_ref()
            .unwrap()
            .split("  \u{00B7}  ")
            .map(|t| Canvas::measure_text(FontStyle::Ui, 10.0 * s, t).0)
            .fold(0.0f32, f32::max);
        assert!(layout.limiter_two_line);
        assert!(head + 33.0 * s <= layout.limiter_card.w, "headline {head} at {w}");
        assert!(tip + 33.0 * s <= layout.limiter_card.w, "tip {tip} at {w}");
    }
}

#[test]
fn vram_rows_distinguish_target_from_dxgi_budget() {
    let rows = vram_rows(104 << 30, Some(195 << 29), 199 << 29);
    assert_eq!(rows[0], line("VRAM", "used 104  target 97.5 GB", Tone::Fixed));
    assert_eq!(rows[1], line("DXGI budget", "99.5 GB", Tone::Value));
    let rows = vram_rows(10 << 30, Some(8 << 30), 9 << 30);
    assert_eq!(rows[0], line("VRAM", "used 10.0  target 8.0 GB", Tone::Fixed));
    assert_eq!(rows[1], line("DXGI budget", "9.0 GB", Tone::Value));
    let rows = vram_rows(9 << 30, Some(8 << 30), 9 << 30);
    assert_eq!(rows[0].spans[1].tone, Tone::Value);
    let rows = vram_rows(8 << 30, None, 9 << 30);
    assert_eq!(rows[0], line("VRAM", "used 8.0 GB", Tone::Value));
}

#[test]
fn vram_rows_fit_columns() {
    let near_100 = (100 << 30) - 1;
    let rows = vram_rows(near_100, Some(near_100), near_100);
    assert_eq!(rows[0].spans[1].text, "used 100.0  tgt 100.0 GB");
    assert!(rows[0].spans[1].column > 4);
    for capacity in [96u64, 128, 192] {
        for row in vram_rows(capacity << 30, Some((capacity - 6) << 30), (capacity - 1) << 30) {
            let value = &row.spans[1];
            assert!(row.spans[0].text.len() < value.column as usize);
            assert_eq!(value.column as usize + value.text.len(), COLUMNS as usize);
        }
    }
}

#[test]
fn headline_uses_a_second_even_when_the_graph_holds_less() {
    let mut s = Sampler::new(Size::Simple as u32, Instant::now());
    // A 100 ms outlier immediately before the window must stay out.
    s.minute.push_back(100.0);
    s.minute.extend([10.0; 40]);
    s.minute.extend([5.0; 120]);
    s.times.extend([5.0; GRAPH]);
    let panel = s.panel();
    let head = &panel.rows[0].spans;
    assert_eq!(head[0].text, "160");
    assert_eq!(head.last().unwrap().text, "6.2 ms");

    // At startup only the available intervals contribute.
    s.minute = VecDeque::from([20.0, 30.0]);
    s.times.clone_from(&s.minute);
    let panel = s.panel();
    assert_eq!(panel.rows[0].spans[0].text, "40");
}

#[test]
fn lows_leave_out_loading_stalls_and_their_warm_up() {
    let t0 = Instant::now();
    let mut s = Sampler::new(Size::Simple as u32, t0);
    let mut at = t0;
    let feed = |s: &mut Sampler, at: &mut Instant, ms: f32, draws: u64, n: usize| {
        for _ in 0..n {
            *at += Duration::from_secs_f32(ms / 1000.0);
            s.note_low(*at, ms, Some(draws));
        }
    };
    feed(&mut s, &mut at, 10.0, 2000, 300);
    // A loading screen: few draws, then a 3 s stall, then warm-up hitches.
    feed(&mut s, &mut at, 16.0, 3, 200);
    feed(&mut s, &mut at, 3000.0, 0, 1);
    feed(&mut s, &mut at, 40.0, 2000, 40);
    // Gameplay again after the warm-up.
    feed(&mut s, &mut at, 10.0, 2000, 300);
    // Both gameplay stretches, less the 2 s warm-up after the stall
    // (the 40 ms hitches and the first few gameplay frames).
    assert!((555..=565).contains(&s.lows.len()), "{}", s.lows.len());
    assert!(s.lows.iter().all(|&ms| ms == 10.0));
    let [one, tenth, longest] = super::super::frame_lows(s.lows.iter().copied()).unwrap();
    assert_eq!([one, tenth, longest], [10.0; 3]);
}

#[test]
fn frame_gen_row_shows_measured_multiplier_and_fits() {
    assert_eq!(frame_gen_value("DLSS", 240.0, 60.0).as_deref(), Some("DLSS 4.0x  240 fps"));
    assert_eq!(frame_gen_value("DLSS", 119.0, 60.0).as_deref(), Some("DLSS 2.0x  119 fps"));
    assert_eq!(frame_gen_value("DLSS", 120.0, 0.0), None);
    let widest = frame_gen_value("DLSS", 9999.0, 1.0).unwrap();
    assert!("frame gen".len() + 1 + widest.len() <= COLUMNS as usize, "{widest}");
}

#[test]
fn limiter_rows_fit_columns_and_the_simple_panel_shows_only_memory() {
    use super::super::super::advisor::{Diagnosis, GpuFix, Usage, VramFix};
    let cases = [
        Diagnosis::Measuring,
        Diagnosis::VramFull {
            usage: Usage { used: 9999 << 30, budget: 9999 << 30 },
            fix: VramFix::NeuralRendering,
        },
        Diagnosis::VramFull {
            usage: Usage { used: 9999 << 30, budget: 9999 << 30 },
            fix: VramFix::RayReconstruction,
        },
        Diagnosis::LowMemory { left: 1 << 30, shared: true },
        Diagnosis::CompilingShaders { left: u64::MAX },
        Diagnosis::FrameCap { cap: 240 },
        Diagnosis::GpuBound { busy: 100.0, fix: GpuFix::NeuralRendering },
        Diagnosis::CpuBound { busy: 54.0, frame_generation: false },
        Diagnosis::Fine { busy: 78.0 },
    ];
    for d in cases {
        let mut rows = Vec::new();
        limiter_rows(&mut rows, &d);
        assert_eq!(rows.len(), 1 + usize::from(d.tip().is_some()));
        let figure = &rows[0].spans[1];
        assert!(rows[0].spans[0].text.len() < figure.column as usize, "{d:?}");
        for row in &rows {
            for span in &row.spans {
                assert!(span.column as usize + span.text.chars().count() <= COLUMNS as usize, "{d:?}");
            }
        }
    }
}

#[test]
fn framewarp_overlay_rows_fit_columns() {
    let base = OverlayStats {
        state: WarpState::Ready,
        gpu_us: 0,
        age_ms: 0.0,
        warp_deg: 0.0,
    };
    let mut cases = vec![
        OverlayStats { state: WarpState::Active, gpu_us: 120, age_ms: 21.6, warp_deg: 1.4 },
        OverlayStats { state: WarpState::Active, gpu_us: 99_999, age_ms: 100.0, warp_deg: 15.0 },
        OverlayStats { state: WarpState::Ready, gpu_us: 120, age_ms: 21.6, warp_deg: 1.4 },
    ];
    cases.extend((0..8).map(|v| OverlayStats { state: WarpState::from_u8(v), ..base }));
    for stats in cases {
        let rows = framewarp_rows(stats);
        assert!(!rows.is_empty());
        for (label, value, _) in &rows {
            assert!(
                label.len() + 1 + value.len() <= COLUMNS as usize,
                "row too wide: '{label}' + '{value}' > {COLUMNS}"
            );
        }
        // Only an uncalibrated mouse may claim calibration.
        let calibrating = rows.iter().any(|(_, value, _)| value.contains("calibrating"));
        assert_eq!(calibrating, stats.state == WarpState::CalibratingMouse, "{:?}", stats.state);
        // Warp metrics only while actively warping; Ready always shows Ready.
        assert_eq!(rows.len() > 1, stats.state == WarpState::Active, "{:?}", stats.state);
        if stats.state == WarpState::Ready {
            assert_eq!(rows[0].1, "Reflex 2 ready");
        }
    }
}

#[test]
fn tequila_snapshot_captures_headline_rate_lows_jitter_and_mode() {
    let t0 = Instant::now();
    let mut s = Sampler::new(Size::Full as u32, t0);
    let mut at = t0;
    for i in 0..150u32 {
        let ms = if i == 50 { 35.0 } else { 16.0 };
        at += Duration::from_secs_f32(ms / 1000.0);
        s.times.push_back(ms);
        s.minute.push_back(ms);
        s.minute_ms += ms;
        s.note_low(at, ms, Some(2000));
    }
    let snap = s.snapshot();
    assert_eq!(snap.mode, HudMode::Full);
    assert!(snap.fps.unwrap() > 55.0 && snap.fps.unwrap() < 65.0);
    assert!(snap.frame_ms.unwrap() > 15.0 && snap.frame_ms.unwrap() < 18.0);
    assert!(snap.jitter_ms.is_some());
    assert_eq!(snap.longest_ms, Some(35.0));
    assert!(snap.low_1pct_ms.unwrap() >= 20.0);
    assert_eq!(snap.frame_times_ms.len(), 150);

    s.switch_session(Size::Simple as u32);
    let simple = s.snapshot();
    assert_eq!(simple.mode, HudMode::Simple);
    assert!(simple.framewarp.is_none());
    assert!(simple.ram_used_gb.is_none());
}
