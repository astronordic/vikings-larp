use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};

use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

use super::{
    LAST_MENU_LAYOUT, Look, PLACES, Panel, Picture, Place, SLOTS, Texel, advisor, blend,
    changed_panel, encode_with_white, legacy_menu_forced, perf, raster, scale, size,
    tequila_perf, tequila_ui,
};
use crate::host::transition;

/// A place's drawn panel: an upload buffer laid out as a texture of the
/// back buffer's format, for one output, and the number of the panel in
/// it. A changed panel is drawn into a new buffer; the one before lives
/// on with the lists that copy from it.
struct Drawn<P = Prepared> {
    output: Output,
    panel: Option<P>,
    number: u64,
    /// The settings menu painted off the present
    /// ([`super::menu_paint_off_present`]): [`super::HIDES`] as it
    /// opened. `None` for every other panel.
    menu: Option<u64>,
    /// The number `menu` opened with.
    since: u64,
    /// The number of the panel last painted for `menu` (0: none yet):
    /// behind `number` while the changed one is painted.
    painted: u64,
    /// The panel of `number`, kept to fit it again when the room
    /// around it changes (the advisor's, [`Place::Alert`]).
    source: Panel,
    /// The room `look` was fitted to; [`Room::default`] but for the
    /// advisor's.
    room: Room,
    /// The look `panel` is drawn at; `None` when `source` fits nowhere.
    /// Kept, so a panel that fits nowhere costs nothing at each present
    /// until it, the output or its room changes.
    look: Option<Look>,
    /// Last telemetry epoch painted onto the Tequila F10 menu header.
    telemetry_epoch: u64,
}

/// What the advisor's panel keeps clear of, in the output's pixels,
/// from the panels recorded before it in the same present: the F9
/// panel's right and bottom edges, and the bottom of the top's panel
/// (0 for a panel not drawn).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Room {
    reserve_alert: bool,
    corner_right: u32,
    corner_bottom: u32,
    top_bottom: u32,
}

/// Both drawing paths key their uploads by the same snapshot. A size or
/// HDR paper white change also prevents publishing a stale F9 upload.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Output {
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    panel_percent: Option<u32>,
    pq_white: Option<u32>,
}

impl Output {
    /// An existing HDR upload can stay visible while F9 redraws at a new
    /// brightness. A resize, scale change or SDR transition must discard it.
    pub(super) fn only_white_changed(self, next: Self) -> bool {
        self.pq_white.is_some() && next.pq_white.is_some()
            && self != next && Self { pq_white: next.pq_white, ..self } == next
    }

    fn new(place: Place, width: u32, height: u32, format: DXGI_FORMAT, hdr_white: Option<f32>) -> Self {
        let panel_percent = (place == Place::Corner).then(super::panel_scale);
        let pq_white = if format == DXGI_FORMAT_R10G10B10A2_UNORM { hdr_white.map(f32::to_bits) } else { None };
        Self { width, height, format, panel_percent, pq_white }
    }
}

impl<P> Drawn<P> {
    /// Whether a picture is to be painted off the present now: the live
    /// figures in the one shown are old, or `menu` has changed.
    fn due(&self, tick: u64) -> bool {
        if self.menu.is_some() {
            self.look.is_some() && (self.painted != self.number || self.telemetry_epoch != tick)
        } else {
            self.panel.is_some() && self.telemetry_epoch != tick
        }
    }

    /// Takes a picture painted off the present if it is of what shows
    /// now, and returns its layout. For `menu` one of an earlier panel
    /// since it opened does too, so that it keeps up while changes come
    /// faster than they are painted. A paint that failed is tried again
    /// at the next refresh.
    fn take(&mut self, ready: PendingTequila<P>, output: Output) -> Option<tequila_ui::MenuLayout> {
        let oldest = if self.menu.is_some() { self.since } else { self.number };
        // (The blend pass applies the paper white as it draws.)
        let fits = ready.output == output || ready.output.only_white_changed(output);
        if !fits || ready.number < oldest {
            return None;
        }
        self.painted = ready.number;
        self.telemetry_epoch = ready.telemetry_tick;
        let (panel, layout) = ready.picture?;
        self.panel = Some(panel);
        Some(layout)
    }
}

/// A picture of the Tequila F10 menu painted off the present: neither its
/// periodic FPS/VRAM refreshes nor its changes block the present thread.
struct PendingTequila<P = Prepared> {
    number: u64,
    output: Output,
    telemetry_tick: u64,
    /// `None` if it could not be painted or uploaded.
    picture: Option<(P, tequila_ui::MenuLayout)>,
}

/// The one paint under way: [`TEQUILA_PAINTING`] is let go of however it
/// ends.
struct Painting;

impl Drop for Painting {
    fn drop(&mut self) {
        TEQUILA_PAINTING.store(false, Ordering::Release);
    }
}

static PENDING_TEQUILA: Mutex<Option<PendingTequila>> = Mutex::new(None);
static TEQUILA_PAINTING: AtomicBool = AtomicBool::new(false);

/// What the settings menu's painter is asked for.
struct Asked {
    source: Panel,
    number: u64,
    output: Output,
    telemetry_tick: u64,
    painting: Painting,
}

/// The settings menu's painter, started when first asked for; `None`
/// without a thread. The same one for every picture: fonts and drawn
/// texts are kept per thread, and a new thread would draw them all again
/// at each key press.
fn painter() -> Option<&'static Sender<Asked>> {
    static PAINTER: OnceLock<Option<Sender<Asked>>> = OnceLock::new();
    PAINTER
        .get_or_init(|| {
            let (painter, asked) = channel();
            match std::thread::Builder::new()
                .name("tequila-menu-paint".to_owned())
                .spawn(move || asked.into_iter().for_each(paint_menu))
            {
                Ok(_) => Some(painter),
                Err(error) => {
                    tracing::warn!(%error, "settings menu: falling back to drawing on present");
                    None
                }
            }
        })
        .as_ref()
}

fn paint_menu(asked: Asked) {
    let Asked { source, number, output, telemetry_tick, painting: _painting } = asked;
    let _zone = larp_tracy::zone!("settings menu: paint");
    let picture = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let (pw, ph, rgba, layout) =
            tequila_ui::paint_settings_panel_premul(&source, output.width, output.height)?;
        Some((prepare_blended_rgba(crate::host::host()?, pw, ph, &rgba, 0)?, layout))
    }))
    .unwrap_or_else(|_| {
        tracing::warn!("settings menu: drawing panicked");
        None
    });
    *PENDING_TEQUILA.lock().unwrap_or_else(|e| e.into_inner()) =
        Some(PendingTequila { number, output, telemetry_tick, picture });
}

/// A panel as the last present drew it: the pixels it was blended from
/// with their row pitch (none: a solid one), and where it went: x, y,
/// width and height.
#[derive(Clone)]
struct Laid {
    pixels: Option<(ID3D12Resource, u32)>,
    at: [u32; 4],
}

/// The panels of the last present that drew any.
static LAID: Mutex<Vec<Laid>> = Mutex::new(Vec::new());

/// Records into `list` how much the panels hide of each pixel under
/// them, over what `cover` holds: a texture of one channel and of the
/// picture's size, in the copy-destination state. They are taken as the
/// last present drew them, since frame generation is told of the
/// interface before this one draws them. Returns the buffers read, which
/// the caller keeps until the list has run.
pub(crate) fn record_cover(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    cover: &ID3D12Resource,
    [width, height]: [u32; 2],
) -> Vec<ID3D12Resource> {
    let mut read = Vec::new();
    if !super::shown() {
        return read;
    }
    let laid = LAID.lock().unwrap_or_else(|e| e.into_inner()).clone();
    for Laid { pixels, at: [x, y, w, h] } in laid {
        if let Some((pixels, pitch)) = pixels {
            if blend::draw(host, list, cover, DXGI_FORMAT_R8_UNORM, (width, height), &pixels, pitch, (x, y), (w, h)) {
                read.push(pixels);
            }
        } else if let Some(whole) = rect_within([x, y, w, h], [width, height]) {
            let view = host.rtv(0, Some(cover), None);
            // SAFETY: the caller's open list and texture, and a view of that one.
            unsafe {
                list.ResourceBarrier(&[transition(
                    cover,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                )]);
                list.ClearRenderTargetView(view, &[1.0; 4], Some(&[whole]));
                list.ResourceBarrier(&[transition(
                    cover,
                    D3D12_RESOURCE_STATE_RENDER_TARGET,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                )]);
            }
        }
    }
    read
}

/// The part of a picture of `size` that x, y, width and height lie in.
fn rect_within([x, y, w, h]: [u32; 4], size: [u32; 2]) -> Option<RECT> {
    let (right, bottom) = (x.saturating_add(w).min(size[0]), y.saturating_add(h).min(size[1]));
    (x < right && y < bottom)
        .then_some(RECT { left: x as i32, top: y as i32, right: right as i32, bottom: bottom as i32 })
}

#[derive(Clone)]
pub(super) struct Prepared {
    buffer: ID3D12Resource,
    /// GPU-local VRAM copy for hardware alpha-blended panels so per-frame
    /// draws read GDDR6X VRAM instead of PCIe system RAM (`UPLOAD` heap).
    vram: Option<(ID3D12Resource, u64, Arc<AtomicBool>)>,
    footprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT,
    inset: u32,
    blend: bool,
}

/// Between the corner's panel and the output's edges, before scaling.
const CORNER_INSET: u32 = 16;

/// Account for monitor DPI and stretching the back buffer into the
/// window. Keep the original eighths at 100%. Sixteenths give exact
/// 75% and 125% steps at 96 DPI.
fn scale_for(dpi: u32, client_height: u32, back_height: u32, percent: u32) -> f32 {
    const AT_96_DPI: f32 = 0.75;
    let stretch = if client_height > 0 { back_height as f32 / client_height as f32 } else { 1.0 };
    let asked = percent as f32 / 100.0;
    let steps = if percent == 100 { 8.0 } else { 16.0 };
    ((dpi as f32 / 96.0 * AT_96_DPI * stretch * asked * steps).round() / steps).clamp(0.5, 4.0)
}

static DRAWN: [Mutex<Option<Drawn>>; 4] = [const { Mutex::new(None) }; 4];

fn texel(format: DXGI_FORMAT) -> Option<Texel> {
    Some(match format {
        DXGI_FORMAT_R8G8B8A8_UNORM => Texel::Rgba8,
        DXGI_FORMAT_B8G8R8A8_UNORM => Texel::Bgra8,
        DXGI_FORMAT_R10G10B10A2_UNORM => Texel::Rgb10a2,
        DXGI_FORMAT_R16G16B16A16_FLOAT => Texel::Rgba16f,
        _ => return None,
    })
}

fn corner_look(panel: &Panel, output: Output) -> Option<Look> {
    let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, output.height));
    fit_corner(panel, output, dpi, client_height)
}

fn fit_corner(panel: &Panel, output: Output, dpi: u32, client_height: u32) -> Option<Look> {
    let Output { width, height, panel_percent, .. } = output;
    let at = |percent| scale_for(dpi, client_height, height, percent);
    let mut look = Look::corner(at(panel_percent.unwrap_or(100)));
    let (w, h) = size(panel, &look);
    let fits = |look: Look| {
        look.px(w + 2 * CORNER_INSET) <= width && look.px(h + 2 * CORNER_INSET) <= height
    };
    if fits(look) {
        return Some(look);
    }

    // Only F9 can shrink. Try smaller presets first, then take smaller
    // steps for tall panels on small outputs at high desktop DPI.
    let requested = panel_percent?;
    for percent in [150, 125, 100, 75] {
        if percent < requested {
            look = Look::corner(at(percent));
            if fits(look) {
                return Some(look);
            }
        }
    }
    while look.scale > 0.5 {
        look.scale -= 1.0 / 16.0;
        if fits(look) {
            return Some(look);
        }
    }
    None
}

/// Where the advisor's panel goes, in the order tried.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spot {
    /// In the middle under the top's panel, moved right of the F9 panel
    /// it would cover.
    Beside,
    /// Below the F9 panel.
    Under,
}

const SPOTS: [Spot; 2] = [Spot::Beside, Spot::Under];

/// If even the smallest three-line alert cannot fit beside F9, borrow
/// just enough of F9's top inset to fit it underneath. Keep F9's text
/// size and upload unchanged, including on the off-present worker path.
fn corner_y(width: u32, height: u32, w: u32, h: u32, inset: u32, reserve_alert: bool) -> u32 {
    if !reserve_alert {
        return inset;
    }
    let small = Look::corner(0.5);
    let pad = small.px(CORNER_INSET);
    let alert_w = small.px(2 * small.margin + u32::from(super::advisor::ALERT_COLUMNS) * super::CELL_W);
    if inset + w + alert_w + 2 * pad <= width {
        return inset;
    }
    let alert_h = small.px(2 * small.margin + 3 * small.row);
    inset.min(height.saturating_sub(h + alert_h + pad))
}

/// The advisor's look: the top's own size (100% of the desktop's text
/// scale), else smaller down to the glyph floor, at the first of
/// [`SPOTS`] it fits at some size. `None` if it fits nowhere.
fn fit_alert(panel: &Panel, output: Output, room: Room, dpi: u32, client_height: u32) -> Option<Look> {
    let start = Look::corner(scale_for(dpi, client_height, output.height, 100));
    let (w, h) = size(panel, &start);
    for spot in SPOTS {
        let mut look = start;
        loop {
            let (pw, ph, pad) = (look.px(w), look.px(h), look.px(CORNER_INSET));
            if place_alert(output.width, output.height, room, spot, pw, ph, pad).is_some() {
                return Some(look);
            }
            if look.scale <= 0.5 {
                break;
            }
            look.scale = (look.scale - 1.0 / 16.0).max(0.5);
        }
    }
    None
}

/// Where the advisor's panel of `w` x `h` pixels goes in a `width` x
/// `height` output at `spot`, `pad` from its edges; `None` if it does
/// not fit there.
fn place_alert(width: u32, height: u32, room: Room, spot: Spot, w: u32, h: u32, pad: u32) -> Option<(u32, u32)> {
    let mut y = if room.top_bottom > 0 { room.top_bottom + pad / 2 } else { pad };
    let mut left = pad;
    let right = width.checked_sub(pad)?;
    if room.corner_bottom > y {
        match spot {
            Spot::Beside => left = room.corner_right + pad,
            Spot::Under => y = room.corner_bottom + pad / 2,
        }
    }
    if left + w > right || y + h + pad / 2 > height {
        return None;
    }
    Some((((width - w) / 2).clamp(left, right - w), y))
}

/// The first of [`SPOTS`] where the advisor's panel fits, and its place.
fn alert_at(width: u32, height: u32, room: Room, w: u32, h: u32, pad: u32) -> Option<(Spot, u32, u32)> {
    SPOTS.into_iter().find_map(|spot| place_alert(width, height, room, spot, w, h, pad).map(|(x, y)| (spot, x, y)))
}

fn prepare(
    host: &crate::host::Host,
    picture: &Picture,
    output: Output,
    texel: Texel,
    inset: u32,
) -> Option<Prepared> {
    let pitch = (u64::from(picture.width) * texel.bytes() as u64)
        .next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT));
    let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, pitch * u64::from(picture.height))?;
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: output.format,
            Width: picture.width,
            Height: picture.height,
            Depth: 1,
            RowPitch: pitch as u32,
        },
    };
    // SAFETY: the new mapped buffer holds pitch bytes for each row.
    unsafe { encode_with_white(picture, texel, data, pitch as usize, output.pq_white) };
    Some(Prepared { buffer, vram: None, footprint, inset, blend: false })
}

fn alloc_vram_buffer(device: &ID3D12Device, size: u64) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Alignment: 0,
        Width: size,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_UNKNOWN,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let mut res: Option<ID3D12Resource> = None;
    // SAFETY: standard committed DEFAULT-heap buffer in COMMON state.
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut res,
            )
            .ok()?;
    }
    res.inspect(|buffer| crate::hostmem::committed(crate::hostmem::Pool::Diagnostics, &heap, buffer))
}

fn prepare_blended_rgba(
    host: &crate::host::Host,
    width: u32,
    height: u32,
    rgba: &[[u8; 4]],
    inset: u32,
) -> Option<Prepared> {
    let pitch = u64::from(width) * 4;
    let bytes = pitch * u64::from(height);
    let (buffer, data) = host.upload_buffer(crate::hostmem::Pool::Upload, bytes)?;
    // SAFETY: the new mapped buffer holds `rgba.len() * 4` bytes; nothing reads it yet.
    unsafe {
        std::ptr::copy_nonoverlapping(rgba.as_ptr().cast::<u8>(), data, rgba.len() * 4);
    }
    let vram = alloc_vram_buffer(&host.device, bytes).map(|r| (r, bytes, Arc::new(AtomicBool::new(false))));
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            Width: width,
            Height: height,
            Depth: 1,
            RowPitch: pitch as u32,
        },
    };
    Some(Prepared {
        buffer,
        vram,
        footprint,
        inset,
        blend: true,
    })
}

pub(super) fn prepare_corner(panel: &Panel, output: Output) -> Option<Prepared> {
    let host = crate::host::host()?;
    let format = output.format;
    let look = corner_look(panel, output)?;
    let picture = raster(panel, look);
    prepare(host, &picture, output, texel(format)?, look.px(CORNER_INSET))
}

pub(super) fn prepare_corner_tequila(
    snapshot: &super::tequila_perf::PerfSnapshot,
    output: Output,
) -> Option<Prepared> {
    let host = crate::host::host()?;
    let format = output.format;
    let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, output.height));
    let percent = output.panel_percent.unwrap_or(100);
    let theme = super::theme::glass_theme();
    let (canvas, inset) = super::tequila_perf::render_perf_hud_for_output(
        snapshot,
        output.width,
        output.height,
        dpi,
        client_height,
        percent,
        theme,
    )?;
    if blend::ready(host, format) {
        prepare_blended_rgba(host, canvas.width, canvas.height, &canvas.pixels, inset)
    } else {
        let picture = Picture {
            width: canvas.width,
            height: canvas.height,
            pixels: canvas.composite_over_rgb(theme.palette.bg),
        };
        prepare(host, &picture, output, texel(format)?, inset)
    }
}

/// Records into `list` the copies of the panels shown into `back` (in
/// the copy-destination state, `width` x `height` of `format`), drawing
/// a panel first if it changed. Returns the buffers copied from, which
/// the caller keeps until the list has run; `None` if nothing was
/// recorded.
pub(crate) fn record(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
) -> Option<Vec<ID3D12Resource>> {
    let texel = texel(format)?;
    let shown = |place: Place| SLOTS[place as usize].shown.load(std::sync::atomic::Ordering::Acquire);
    // The settings menu has the advisor's `Limiter:` row itself: no
    // alert or bar over the game while it shows.
    let menu = shown(Place::Middle);
    let mut room = Room { reserve_alert: !menu && shown(Place::Alert), ..Room::default() };
    let mut buffers = Vec::new();
    LAID.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // All visible panels share one snapshot, even during a live adjustment.
    let hdr_white = crate::hdr::hdr_active().then(crate::hdr::paper_white);
    // In `PLACES`' order: the advisor's panel after those it avoids.
    for place in PLACES {
        let visible = match place {
            Place::Middle => menu,
            Place::Alert => room.reserve_alert,
            _ => shown(place),
        };
        if !visible {
            continue;
        }
        let output = Output::new(place, width, height, format, hdr_white);
        let Some((kept, [x, y, w, h])) = record_one(host, list, back, output, texel, place, room) else {
            continue;
        };
        match place {
            Place::Corner => (room.corner_right, room.corner_bottom) = (x + w, y + h),
            Place::Top => room.top_bottom = y + h,
            Place::Middle | Place::Alert => {}
        }
        buffers.extend(kept);
    }
    (!buffers.is_empty()).then_some(buffers)
}

/// [`record`] for the panel at `place`.
fn record_one(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    output: Output,
    texel: Texel,
    place: Place,
    room: Room,
) -> Option<(Vec<ID3D12Resource>, [u32; 4])> {
    let Output { width, height, .. } = output;
    if place == Place::Corner && perf::off_present() {
        let ready = perf::drawn(output)?;
        return record_prepared(host, list, back, output.format, width, height, place, room, &ready);
    }
    let mut drawn = DRAWN[place as usize].lock().unwrap_or_else(|e| e.into_inner());
    let menu = (place == Place::Middle
        && super::menu_paint_off_present()
        && !legacy_menu_forced()
        && blend::ready(host, output.format)
        && painter().is_some())
    .then(|| super::HIDES.load(Ordering::Acquire));
    let d = fit_panel(&mut drawn, place, output, room, menu, |number| changed_panel(place, number))?;
    let use_tequila = place == Place::Middle && !legacy_menu_forced() && tequila_ui::is_settings_menu(&d.source);
    let use_tequila_top =
        place == Place::Top && !legacy_menu_forced() && tequila_perf::is_pipeline_progress_panel(&d.source);
    let use_tequila_alert = place == Place::Alert && !legacy_menu_forced();
    if use_tequila {
        // Apply any finished off-present background repaint without blocking present.
        if let Some(ready) = PENDING_TEQUILA.lock().unwrap_or_else(|e| e.into_inner()).take()
            && blend::ready(host, output.format)
            && let Some(layout) = d.take(ready, output)
        {
            *LAST_MENU_LAYOUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(((width, height), layout));
        }
        // Refresh live telemetry pills at 1 Hz, and paint a changed menu,
        // on a background thread so present never stalls.
        let tick = advisor::telemetry_epoch() / 2;
        if d.due(tick)
            && blend::ready(host, output.format)
            && let Some(painter) = painter()
            && TEQUILA_PAINTING
                .compare_exchange(false, true, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        {
            let asked = Asked {
                source: d.source.clone(),
                number: d.number,
                output,
                telemetry_tick: tick,
                painting: Painting,
            };
            painter.send(asked).ok();
        }
    }
    if d.panel.is_none() {
        // A panel that fits nowhere returns here until it, the output
        // or its room changes. A failed upload is tried again at the
        // next present.
        let look = d.look?;
        if d.menu.is_some() {
            // The menu's first picture is still being painted.
            return None;
        }
        if use_tequila {
            d.panel = Some(if blend::ready(host, output.format) {
                let (pw, ph, rgba, layout) = tequila_ui::paint_settings_panel_premul(&d.source, width, height)?;
                *LAST_MENU_LAYOUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(((width, height), layout));
                prepare_blended_rgba(host, pw, ph, &rgba, 0)?
            } else {
                let (pw, ph, rgb, layout) = tequila_ui::paint_settings_panel_solid(&d.source, width, height)?;
                *LAST_MENU_LAYOUT.lock().unwrap_or_else(|e| e.into_inner()) = Some(((width, height), layout));
                let picture = Picture { width: pw, height: ph, pixels: rgb };
                prepare(host, &picture, output, texel, 0)?
            });
            d.telemetry_epoch = advisor::telemetry_epoch() / 2;
        } else if use_tequila_top {
            let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, height));
            let theme = super::theme::glass_theme();
            let (canvas, inset) = tequila_perf::render_pipeline_progress_for_output(
                &d.source,
                width,
                height,
                dpi,
                client_height,
                theme,
            )?;
            d.panel = Some(if blend::ready(host, output.format) {
                prepare_blended_rgba(host, canvas.width, canvas.height, &canvas.pixels, inset)?
            } else {
                let picture = Picture {
                    width: canvas.width,
                    height: canvas.height,
                    pixels: canvas.composite_over_rgb(theme.palette.bg),
                };
                prepare(host, &picture, output, texel, inset)?
            });
        } else if use_tequila_alert
            && let Some(prep) = {
                let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, height));
                let theme = super::theme::glass_theme();
                tequila_perf::render_alert_for_output(&d.source, width, height, dpi, client_height, theme).and_then(
                    |(canvas, inset)| {
                        if blend::ready(host, output.format) {
                            prepare_blended_rgba(host, canvas.width, canvas.height, &canvas.pixels, inset)
                        } else {
                            let picture = Picture {
                                width: canvas.width,
                                height: canvas.height,
                                pixels: canvas.composite_over_rgb(theme.palette.bg),
                            };
                            prepare(host, &picture, output, texel, inset)
                        }
                    },
                )
            }
        {
            d.panel = Some(prep);
        } else {
            let picture = raster(&d.source, look);
            let inset = if place == Place::Middle { 0 } else { look.px(CORNER_INSET) };
            d.panel = Some(prepare(host, &picture, output, texel, inset)?);
        }
    }
    record_prepared(host, list, back, output.format, width, height, place, room, d.panel.as_ref()?)
}

/// Cache the generation even when it cannot fit. Changing output or
/// available space refits the retained source without cloning it again.
/// `menu`: [`super::HIDES`], where a settings menu is painted off the
/// present. An open one shows its last picture until the next is ready.
fn fit_panel<P>(
    drawn: &mut Option<Drawn<P>>,
    place: Place,
    output: Output,
    room: Room,
    menu: Option<u64>,
    changed: impl FnOnce(u64) -> Option<(u64, Panel)>,
) -> Option<&mut Drawn<P>> {
    let room = if place == Place::Alert { room } else { Room::default() };
    let number = drawn.as_ref().map_or(0, |d| d.number);
    if let Some((number, source)) = changed(number) {
        let menu = menu.filter(|_| tequila_ui::is_f10(&source));
        *drawn = Some(match drawn.take() {
            Some(open) if menu.is_some() && open.menu == menu => Drawn { number, source, ..open },
            // Even an unrenderable replacement invalidates the old upload.
            _ => Drawn {
                output,
                panel: None,
                number,
                menu,
                since: number,
                painted: 0,
                source,
                room,
                look: None,
                telemetry_epoch: advisor::telemetry_epoch() / 2,
            },
        });
    } else if drawn.as_ref().is_some_and(|d| d.output == output && d.room == room) {
        return drawn.as_mut();
    }
    let d = drawn.as_mut()?;
    let look = match place {
        Place::Middle => {
            if !legacy_menu_forced() && tequila_ui::is_settings_menu(&d.source) {
                (output.width >= 640 && output.height >= 360).then(|| Look::menu(1))
            } else {
                let s = scale(&d.source, output.width, output.height);
                (s > 0).then(|| Look::menu(s))
            }
        }
        Place::Corner => corner_look(&d.source, output),
        Place::Top => {
            if !legacy_menu_forced() && tequila_perf::is_pipeline_progress_panel(&d.source) {
                (output.width >= 480 && output.height >= 240).then(|| Look::menu(1))
            } else {
                corner_look(&d.source, output)
            }
        }
        Place::Alert => {
            let (dpi, client_height) = crate::host::shown_dpi().unwrap_or((96, output.height));
            fit_alert(&d.source, output, room, dpi, client_height)
        }
    };
    if menu.is_none() {
        d.menu = None;
    }
    // Moving an unchanged picture does not require another upload, nor
    // does another paper white for the menu's: the blend pass applies it.
    let same = d.output == output || d.menu.is_some() && d.output.only_white_changed(output);
    if !same || d.look != look {
        d.panel = None;
        d.painted = 0;
    }
    d.output = output;
    d.room = room;
    d.look = look;
    Some(d)
}

/// Records the copy (or alpha-blend) of `panel` at `place`; the buffer
/// read from, and where it went: x, y, width and height.
#[allow(clippy::too_many_arguments)]
fn record_prepared(
    host: &crate::host::Host,
    list: &ID3D12GraphicsCommandList,
    back: &ID3D12Resource,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    place: Place,
    room: Room,
    panel: &Prepared,
) -> Option<(Vec<ID3D12Resource>, [u32; 4])> {
    let Prepared { buffer, vram, footprint, inset, blend: is_blend } = panel;
    let inset = *inset;
    let f = footprint.Footprint;
    if f.Width + inset > width || f.Height + inset > height {
        return None;
    }
    let (x, y) = match place {
        Place::Middle => ((width - f.Width) / 2, (height - f.Height) / 2),
        Place::Corner => (inset, corner_y(width, height, f.Width, f.Height, inset, room.reserve_alert)),
        Place::Top => ((width - f.Width) / 2, inset),
        Place::Alert => alert_at(width, height, room, f.Width, f.Height, inset).map(|(_, x, y)| (x, y))?,
    };
    if *is_blend {
        let mut kept = Vec::with_capacity(2);
        let src = if let Some((vram_res, bytes, uploaded)) = vram {
            if !uploaded.swap(true, Ordering::AcqRel) {
                // One-time GPU DMA copy from staging upload buffer into fast GDDR6X VRAM.
                // COMMON auto-promotes to COPY_DEST on first copy; transition to PSR afterward.
                unsafe {
                    list.CopyBufferRegion(vram_res, 0, buffer, 0, *bytes);
                    list.ResourceBarrier(&[transition(
                        vram_res,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE,
                    )]);
                }
                kept.push(buffer.clone());
            }
            kept.push(vram_res.clone());
            vram_res
        } else {
            kept.push(buffer.clone());
            buffer
        };
        let at = [x, y, f.Width, f.Height];
        let drawn = blend::draw(host, list, back, format, (width, height), src, f.RowPitch, (x, y), (f.Width, f.Height));
        if drawn {
            let pixels = Some((src.clone(), f.RowPitch));
            LAID.lock().unwrap_or_else(|e| e.into_inner()).push(Laid { pixels, at });
        }
        return drawn.then_some((kept, at));
    }
    let from = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(buffer) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *footprint },
    };
    let to = D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(back) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
    };
    // SAFETY: an open list; the back buffer is a copy destination and
    // holds the footprint at (x, y); the caller keeps the buffer until
    // the list has run.
    unsafe { list.CopyTextureRegion(&to, x, y, 0, &from, None) };
    let at = [x, y, f.Width, f.Height];
    LAID.lock().unwrap_or_else(|e| e.into_inner()).push(Laid { pixels: None, at });
    Some((vec![buffer.clone()], at))
}

#[test]
fn overlay_buffers_and_visible_heaps_use_distinct_memory_accounts() {
    use crate::hostmem::{accounting_tags, descriptor_heap, query_heap};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};

    // SAFETY: standalone software device, no game or physical adapter.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let Ok(adapter) = factory.EnumWarpAdapter::<IDXGIAdapter>() else { return };
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap();
        let device = device.unwrap();
        let buffer = alloc_vram_buffer(&device, 65537).unwrap();
        assert_eq!(accounting_tags(&buffer), [true, false]);
        for visible in [false, true] {
            let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                NumDescriptors: 16,
                Flags: if visible { D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE } else { D3D12_DESCRIPTOR_HEAP_FLAG_NONE },
                NodeMask: 0,
            }).unwrap();
            descriptor_heap(&device, &heap);
            assert_eq!(accounting_tags(&heap), [false, visible]);
        }
        let mut query = None;
        device.CreateQueryHeap(
            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 },
            &mut query,
        ).unwrap();
        let query = query.unwrap();
        query_heap(&query, 2);
        assert_eq!(accounting_tags(&query), [false, true]);
    }
}

#[test]
fn a_solid_panel_covers_no_more_than_the_picture() {
    let rect = |at, size| rect_within(at, size).map(|r| [r.left, r.top, r.right, r.bottom]);
    assert_eq!(rect([20, 20, 300, 200], [1920, 1080]), Some([20, 20, 320, 220]));
    assert_eq!(rect([1800, 1000, 300, 200], [1920, 1080]), Some([1800, 1000, 1920, 1080]), "made smaller since");
    assert_eq!(rect([1920, 0, 10, 10], [1920, 1080]), None, "outside");
    assert_eq!(rect([5, 5, 0, 10], [1920, 1080]), None, "empty");
    assert_eq!(rect([u32::MAX, 0, 2, 2], [u32::MAX, 1]), None, "no overflow");
}

#[cfg(test)]
mod panel_scale_tests;

/// The settings menu painted off the present, with a name for a picture.
#[cfg(test)]
mod menu_paint_tests {
    use super::super::{Band, Row, Span, Tone};
    use super::*;

    const TV: Output = Output {
        width: 3840,
        height: 2160,
        format: DXGI_FORMAT_R10G10B10A2_UNORM,
        panel_percent: None,
        pq_white: Some(200),
    };

    fn panel(title: &str) -> Panel {
        let span = |text: &str| Span { column: 0, text: text.into(), tone: Tone::Heading };
        let rule = || Row { band: Band::Rule, spans: Vec::new() };
        let title = Row { band: Band::Title, spans: vec![span(title), span("Picture")] };
        Panel { columns: 76, rows: vec![title, rule(), rule()] }
    }

    type Shown = Option<Drawn<&'static str>>;

    /// The present that finds panel `number` in the middle.
    fn present<'a>(
        shown: &'a mut Shown,
        number: u64,
        title: &str,
        output: Output,
        menu: Option<u64>,
    ) -> &'a mut Drawn<&'static str> {
        let changed = |seen| (seen != number).then(|| (number, panel(title)));
        fit_panel(shown, Place::Middle, output, Room::default(), menu, changed).unwrap()
    }

    fn paint(number: u64, telemetry_tick: u64, picture: Option<&'static str>) -> PendingTequila<&'static str> {
        let picture = picture.map(|p| (p, tequila_ui::MenuLayout::default()));
        PendingTequila { number, output: TV, telemetry_tick, picture }
    }

    #[test]
    fn a_changed_menu_shows_its_last_picture_until_the_next_is_painted() {
        let mut shown = None;
        let d = present(&mut shown, 1, "Settings", TV, Some(0));
        assert!(d.panel.is_none() && d.due(7));
        assert!(d.take(paint(1, 7, Some("one")), TV).is_some());
        assert_eq!((d.panel, d.due(7), d.due(8)), (Some("one"), false, true));
        let d = present(&mut shown, 2, "Settings", TV, Some(0));
        assert_eq!((d.panel, d.due(7)), (Some("one"), true));
        // The next key press before that one is painted: it still shows,
        // and the last is painted after it.
        let d = present(&mut shown, 3, "Settings", TV, Some(0));
        assert!(d.take(paint(2, 7, Some("two")), TV).is_some());
        assert_eq!((d.panel, d.due(7)), (Some("two"), true));
        // One that fails leaves the picture, and waits for the next refresh.
        assert!(d.take(paint(3, 7, None), TV).is_none());
        assert_eq!((d.panel, d.due(7), d.due(8)), (Some("two"), false, true));
    }

    #[test]
    fn a_menu_opened_anew_shows_no_picture_of_the_last() {
        let mut shown = None;
        present(&mut shown, 1, "Settings", TV, Some(0)).take(paint(1, 7, Some("one")), TV);
        present(&mut shown, 2, "Settings", TV, Some(0));
        // Closed and opened while panel 2 is painted.
        let d = present(&mut shown, 3, "Settings", TV, Some(1));
        assert!(d.panel.is_none());
        assert!(d.take(paint(2, 7, Some("two")), TV).is_none());
        assert!(d.panel.is_none() && d.due(7));
        // Another panel in the middle is never kept, nor keeps one.
        assert!(present(&mut shown, 4, "Unlocked", TV, Some(1)).menu.is_none());
        let d = present(&mut shown, 5, "Settings", TV, Some(1));
        assert!(d.take(paint(4, 7, Some("toast")), TV).is_none());
        assert!(d.panel.is_none());
    }

    #[test]
    fn another_size_needs_another_picture_but_another_paper_white_does_not() {
        let mut shown = None;
        present(&mut shown, 1, "Settings", TV, Some(0)).take(paint(1, 7, Some("one")), TV);
        let brighter = Output { pq_white: Some(300), ..TV };
        let d = present(&mut shown, 1, "Settings", brighter, Some(0));
        assert_eq!((d.panel, d.due(7)), (Some("one"), false));
        let small = Output { width: 1920, height: 1080, ..brighter };
        let d = present(&mut shown, 1, "Settings", small, Some(0));
        assert!(d.panel.is_none() && d.due(7));
        assert!(d.take(paint(1, 7, Some("one")), small).is_none());
        // Too small for the menu: nothing to paint.
        let tiny = Output { width: 320, height: 200, ..small };
        assert!(!present(&mut shown, 1, "Settings", tiny, Some(0)).due(7));
    }

    #[test]
    fn one_painter_paints_every_picture() {
        // (Too small for the menu: nothing is uploaded, so no card is needed.)
        let tiny = Output { width: 320, height: 200, ..TV };
        for number in [1, 2] {
            TEQUILA_PAINTING.store(true, Ordering::Release);
            let source = panel("Settings");
            let asked = Asked { source, number, output: tiny, telemetry_tick: 7, painting: Painting };
            painter().unwrap().send(asked).unwrap();
            while TEQUILA_PAINTING.load(Ordering::Acquire) {
                std::thread::yield_now();
            }
            let ready = PENDING_TEQUILA.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap();
            assert_eq!((ready.number, ready.telemetry_tick), (number, 7));
            assert!(ready.output == tiny && ready.picture.is_none());
        }
    }

    #[test]
    fn painted_on_the_present_a_change_drops_the_picture() {
        let mut shown = None;
        let d = present(&mut shown, 1, "Settings", TV, None);
        assert!(!d.due(7));
        d.panel = Some("one");
        d.telemetry_epoch = 7;
        assert_eq!((d.due(7), d.due(8)), (false, true));
        let d = present(&mut shown, 2, "Settings", TV, None);
        assert!(d.panel.is_none());
        assert!(d.take(paint(1, 8, Some("one, refreshed")), TV).is_none());
        assert!(d.take(paint(2, 8, Some("two, refreshed")), TV).is_some());
    }
}
