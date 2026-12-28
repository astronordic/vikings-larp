use super::super::{Band, Row, Span, Tone, ask_panel_scale, panel_scale};
use super::*;

#[test]
fn panel_scale_preserves_default_rounding_and_accounts_for_desktop_scale() {
    for (percent, expected) in [(75, 0.5625), (100, 0.75), (125, 0.9375), (150, 1.125), (200, 1.5)] {
        assert_eq!(scale_for(96, 1080, 1080, percent), expected);
    }
    assert_eq!(scale_for(120, 1080, 1080, 100), 1.0);
    assert_eq!(scale_for(144, 2160, 2160, 200), 2.25);
    assert_eq!(scale_for(144, 2160, 1080, 200), 1.125);
    assert_eq!(scale_for(96, 2160, 720, 75), 0.5);
    assert_eq!(scale_for(96, 0, 720, 100), 0.75);
}

#[test]
fn only_f9_uploads_are_invalidated_by_a_panel_scale_change() {
    let output = |place| Output::new(place, 1920, 1080, DXGI_FORMAT_R8G8B8A8_UNORM, None);
    let original = PLACES.map(output);
    assert_eq!(panel_scale(), 100);
    for (asked, kept) in [(50, 75), (75, 75), (125, 125), (200, 200), (900, 200), (100, 100)] {
        ask_panel_scale(asked);
        let [menu, corner, banner, alert] = PLACES.map(output);
        assert_eq!(corner.panel_percent, Some(kept));
        assert_eq!(corner == original[1], kept == 100);
        assert_eq!(menu, original[0]);
        assert_eq!(banner, original[2]);
        assert_eq!(alert, original[3]);
    }
}

#[test]
fn sdr_ten_bit_overlay_uses_display_values_without_a_pq_snapshot() {
    let picture = Picture { width: 1, height: 1, pixels: vec![[255, 128, 0]] };
    let mut word = 0u32;
    // SAFETY: one writable R10G10B10A2 texel.
    unsafe { encode_with_white(&picture, Texel::Rgb10a2, std::ptr::from_mut(&mut word).cast(), 4, None) };
    assert_eq!(word, 1023 | (513 << 10) | (3 << 30));
}

#[test]
fn paper_white_rekeys_all_hdr10_panels_only() {
    for place in PLACES {
        let output = |format, white| Output::new(place, 1920, 1080, format, white);
        let hdr = |white| output(DXGI_FORMAT_R10G10B10A2_UNORM, white);
        let old = hdr(Some(150.0));
        let new = hdr(Some(203.0));
        assert_ne!(old, new);
        assert_eq!(old.pq_white, Some(150.0f32.to_bits()));
        assert_eq!(new.pq_white, Some(203.0f32.to_bits()));
        assert_eq!(hdr(None).pq_white, None);
        for format in [DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_FORMAT_B8G8R8A8_UNORM, DXGI_FORMAT_R16G16B16A16_FLOAT] {
            assert_eq!(output(format, Some(203.0)).pq_white, None);
        }
    }
}

#[test]
fn delayed_corner_upload_uses_the_captured_white() {
    let picture = Picture { width: 1, height: 1, pixels: vec![[255; 3]] };
    let snapshot = |white| Output::new(Place::Corner, 1920, 1080, DXGI_FORMAT_R10G10B10A2_UNORM, white);
    let old = snapshot(Some(150.0));
    // The panel-scale test can change the global scale concurrently.
    let new = Output { panel_percent: old.panel_percent, ..snapshot(Some(203.0)) };
    assert!(old.only_white_changed(new));
    assert!(!old.only_white_changed(snapshot(None)));
    assert!(!old.only_white_changed(Output { width: 1280, ..new }));
    assert!(!old.only_white_changed(Output { panel_percent: None, ..new }));
    let pixel = |output: Output| {
        let mut word = 0u32;
        // SAFETY: the single pixel occupies the entire four-byte destination.
        unsafe { encode_with_white(&picture, Texel::Rgb10a2, std::ptr::from_mut(&mut word).cast(), 4, output.pq_white) };
        word
    };
    assert_eq!(pixel(new), crate::hdr::pq_word([255; 3], 203.0));
    assert_eq!(pixel(old), crate::hdr::pq_word([255; 3], 150.0));
    assert_eq!(pixel(snapshot(None)), u32::MAX);
}

#[test]
fn large_panels_fit_both_axes_down_to_the_glyph_floor() {
    let row = Row { spans: vec![Span { column: 0, text: "x".repeat(30), tone: Tone::Text }], band: Band::Plain };
    let panel = Panel { columns: 30, rows: vec![row; 40] };
    let fit = |width, height, dpi, panel_percent| {
        let output = Output { width, height, format: DXGI_FORMAT_R8G8B8A8_UNORM, panel_percent, pq_white: None };
        fit_corner(&panel, output, dpi, height)
    };
    for scale in [0.5, 0.5625, 0.75, 0.9375, 1.125, 1.5] {
        let look = Look::corner(scale);
        let (w, h) = size(&panel, &look);
        let width = look.px(w + 2 * CORNER_INSET);
        let height = look.px(h + 2 * CORNER_INSET);
        assert_eq!(fit(width, 2160, 96, Some(200)), Some(look));
        assert_eq!(fit(3840, height, 96, Some(200)), Some(look));
    }
    // Even 75% at 200% desktop DPI would exceed a 720p output.
    for percent in [75, 100, 200] {
        let look = fit(1280, 720, 192, Some(percent)).unwrap();
        let picture = raster(&panel, look);
        assert_eq!(look.scale, 0.75);
        assert!(picture.width + 2 * look.px(CORNER_INSET) <= 1280);
        assert!(picture.height + 2 * look.px(CORNER_INSET) <= 720);
    }
    assert!(fit(1280, 720, 192, None).is_none());
    assert!(fit(640, 360, 96, Some(200)).is_none());
}

/// Where the advisor's panel goes beside the F9 panel (at `f9`'s
/// size, `None` hidden) and the top's (`top`): its look and its
/// place, and the rectangles of F9 and of the top.
struct Laid {
    look: Look,
    spot: Spot,
    rect: [u32; 4],
    f9: Option<[u32; 4]>,
    top: Option<[u32; 4]>,
}

fn lay_out_alert(
    alert: &Panel,
    (width, height, dpi): (u32, u32, u32),
    f9: Option<(&Panel, u32)>,
    top: Option<&Panel>,
) -> Laid {
    let format = DXGI_FORMAT_R8G8B8A8_UNORM;
    let mut room = Room::default();
    let f9 = f9.map(|(panel, percent)| {
        let output = Output { width, height, format, panel_percent: Some(percent), pq_white: None };
        let look = fit_corner(panel, output, dpi, height).expect("F9 fits");
        let (w, h) = size(panel, &look);
        let inset = look.px(CORNER_INSET);
        let y = corner_y(width, height, look.px(w), look.px(h), inset, true);
        let rect = [inset, y, look.px(w), look.px(h)];
        (room.corner_right, room.corner_bottom) = (rect[0] + rect[2], rect[1] + rect[3]);
        rect
    });
    let top = top.map(|panel| {
        let output = Output { width, height, format, panel_percent: None, pq_white: None };
        let look = fit_corner(panel, output, dpi, height).expect("the top fits");
        let (w, h) = size(panel, &look);
        let rect = [(width - look.px(w)) / 2, look.px(CORNER_INSET), look.px(w), look.px(h)];
        room.top_bottom = rect[1] + rect[3];
        rect
    });
    let output = Output { width, height, format, panel_percent: None, pq_white: None };
    let look = fit_alert(alert, output, room, dpi, height)
        .unwrap_or_else(|| panic!("the alert fits {width}x{height} {dpi} DPI {room:?}"));
    let (w, h) = size(alert, &look);
    let (w, h, pad) = (look.px(w), look.px(h), look.px(CORNER_INSET));
    let (spot, x, y) = alert_at(width, height, room, w, h, pad).expect("the fitted look has a place");
    Laid { look, spot, rect: [x, y, w, h], f9, top }
}

#[test]
fn the_advisor_panel_shrinks_to_fit_and_never_covers_f9_or_the_top() {
    use super::super::advisor::{Cause, alert_panel};
    let alert = alert_panel(Cause::Shaders { left: 999_999 });
    let row = Row { spans: vec![Span { column: 0, text: "x".repeat(30), tone: Tone::Text }], band: Band::Plain };
    let simple = Panel { columns: 30, rows: vec![row.clone(); 4] };
    let medium = Panel { columns: 30, rows: vec![row.clone(); 12] };
    let full = Panel { columns: 30, rows: vec![row; 40] };
    let progress = Panel { columns: 40, rows: vec![Row { band: Band::Plain, spans: Vec::new() }; 3] };
    let apart = |a: [u32; 4], b: [u32; 4]| {
        a[0] + a[2] <= b[0] || b[0] + b[2] <= a[0] || a[1] + a[3] <= b[1] || b[1] + b[3] <= a[1]
    };
    for (width, height) in [(1280, 720), (1920, 1080), (2560, 1440), (3840, 2160)] {
        for dpi in [96, 168, 192] {
            for f9 in [None, Some(&simple), Some(&medium), Some(&full)] {
                for percent in 100..=200 {
                    for top in [None, Some(&progress)] {
                        let at = (width, height, dpi);
                        let laid = lay_out_alert(&alert, at, f9.map(|p| (p, percent)), top);
                        let Laid { look, spot, rect, .. } = laid;
                        let case = format!("{width}x{height} {dpi} DPI F9 {percent}% {spot:?} {look:?} {rect:?}");
                        assert!(look.scale >= 0.5, "{case}");
                        assert!(rect[0] + rect[2] <= width && rect[1] + rect[3] <= height, "{case}");
                        // The startup progress bar is never covered.
                        assert!(laid.top.is_none_or(|t| apart(rect, t)), "{case} covers the top");
                        assert!(laid.f9.is_none_or(|f| apart(rect, f)), "{case} covers F9");
                    }
                }
            }
        }
    }
    // 1080p at 96 DPI alone: the top's own size, in the middle.
    let laid = lay_out_alert(&alert, (1920, 1080, 96), None, None);
    assert_eq!((laid.look.scale, laid.spot), (0.75, Spot::Beside));
    assert_eq!(laid.rect[0], (1920 - laid.rect[2]) / 2);
    // At 720p the middle would cover F9: the same size, moved right.
    let laid = lay_out_alert(&alert, (1280, 720, 96), Some((&full, 100)), None);
    let f9 = laid.f9.unwrap();
    assert_eq!((laid.look.scale, laid.spot), (0.75, Spot::Beside));
    assert!(laid.rect[0] > (1280 - laid.rect[2]) / 2 && laid.rect[0] >= f9[0] + f9[2]);
    // At 200% desktop DPI and a 200% F9 it gets smaller beside it.
    let laid = lay_out_alert(&alert, (1920, 1080, 192), Some((&full, 200)), None);
    assert!(laid.look.scale < scale_for(192, 1080, 1080, 100), "{:?}", laid.look);
    assert_eq!(laid.spot, Spot::Beside);
}

#[test]
fn failed_geometry_keeps_the_generation_until_it_can_fit() {
    use super::super::advisor::{Cause, alert_panel};
    let tiny = Output { width: 320, height: 200, format: DXGI_FORMAT_R8G8B8A8_UNORM, panel_percent: None, pq_white: None };
    let normal = Output { width: 1280, height: 720, ..tiny };
    let mut drawn: Option<Drawn> = None;
    let mut snapshots = 0;
    let mut fit = |generation, output, room| {
        let d = fit_panel(&mut drawn, Place::Alert, output, room, None, |seen| {
            (seen != generation).then(|| {
                snapshots += 1;
                (generation, alert_panel(Cause::Shaders { left: 20 }))
            })
        });
        d.unwrap().look
    };
    for _ in 0..100 {
        assert_eq!(fit(1, tiny, Room::default()), None);
    }
    assert!(fit(1, normal, Room::default()).is_some());
    let blocked = Room { corner_right: 1200, corner_bottom: 720, ..Room::default() };
    assert_eq!(fit(1, normal, blocked), None);
    assert!(fit(1, normal, Room::default()).is_some());
    assert!(fit(2, normal, Room::default()).is_some());
    assert_eq!(snapshots, 2);
}

#[test]
fn the_advisor_panel_goes_under_f9_only_when_it_fits_nowhere_beside() {
    let alert = Panel { columns: 84, rows: vec![Row { band: Band::Plain, spans: Vec::new() }; 3] };
    let room = Room { corner_right: 900, corner_bottom: 300, ..Room::default() };
    let output = Output { width: 1280, height: 720, format: DXGI_FORMAT_R8G8B8A8_UNORM, panel_percent: None, pq_white: None };
    let look = fit_alert(&alert, output, room, 96, 720).unwrap();
    // Under F9 it keeps the top's own size.
    assert_eq!(look.scale, 0.75);
    let (w, h) = size(&alert, &look);
    let (w, h, pad) = (look.px(w), look.px(h), look.px(CORNER_INSET));
    assert_eq!(place_alert(1280, 720, room, Spot::Beside, w, h, pad), None);
    let (spot, _, y) = alert_at(1280, 720, room, w, h, pad).unwrap();
    assert_eq!(spot, Spot::Under);
    assert!(y >= room.corner_bottom);
    // When neither direction fits, never paint over another panel.
    let room = Room { corner_bottom: 700, ..room };
    assert_eq!(fit_alert(&alert, output, room, 96, 720), None);
    // The same F9 upload leaves enough space by moving up 17 px.
    assert_eq!(corner_y(1280, 720, 864, 648, 36, false), 36);
    assert_eq!(corner_y(1280, 720, 864, 648, 36, true), 19);
    // Too small an output fits it nowhere.
    let tiny = Output { width: 320, height: 200, ..output };
    assert_eq!(fit_alert(&alert, tiny, Room::default(), 96, 200), None);
}
