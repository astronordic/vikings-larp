use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::rc::Rc;

use super::{FontStyle, RasterizedText};

#[repr(C)]
struct BitmapInfoHeader {
    size: u32,
    width: i32,
    height: i32,
    planes: u16,
    bit_count: u16,
    compression: u32,
    size_image: u32,
    x_pels_per_meter: i32,
    y_pels_per_meter: i32,
    clr_used: u32,
    clr_important: u32,
}

#[repr(C)]
struct BitmapInfo {
    header: BitmapInfoHeader,
    colors: [u32; 1],
}

#[repr(C)]
#[derive(Default)]
struct GdiSize {
    cx: i32,
    cy: i32,
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(hdc: *mut c_void) -> *mut c_void;
    fn DeleteDC(hdc: *mut c_void) -> i32;
    fn CreateDIBSection(
        hdc: *mut c_void,
        info: *const BitmapInfo,
        usage: u32,
        bits: *mut *mut c_void,
        section: *mut c_void,
        offset: u32,
    ) -> *mut c_void;
    fn SelectObject(hdc: *mut c_void, object: *mut c_void) -> *mut c_void;
    fn DeleteObject(object: *mut c_void) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn CreateFontW(
        height: i32,
        width: i32,
        escapement: i32,
        orientation: i32,
        weight: i32,
        italic: u32,
        underline: u32,
        strikeout: u32,
        charset: u32,
        out_precision: u32,
        clip_precision: u32,
        quality: u32,
        pitch_and_family: u32,
        face: *const u16,
    ) -> *mut c_void;
    fn SetBkMode(hdc: *mut c_void, mode: i32) -> i32;
    fn SetTextColor(hdc: *mut c_void, color: u32) -> u32;
    fn TextOutW(hdc: *mut c_void, x: i32, y: i32, text: *const u16, count: i32) -> i32;
    fn GetTextExtentPoint32W(
        hdc: *mut c_void,
        text: *const u16,
        count: i32,
        size: *mut GdiSize,
    ) -> i32;
    fn GetTextFaceW(hdc: *mut c_void, count: i32, face: *mut u16) -> i32;
    fn GdiFlush() -> i32;
    fn AddFontMemResourceEx(
        data: *const c_void,
        len: u32,
        reserved: *mut c_void,
        fonts: *mut u32,
    ) -> *mut c_void;
}

/// Tequila's own display face, private to this process: Unbounded
/// for headings, tags and the big numbers (SIL OFL 1.1, see
/// `overlay/fonts`). Body text stays in Segoe UI.
const SIGN_HEAVY: &str = "Unbounded ExtraBold";
const SIGN: &str = "Unbounded SemiBold";

static EMBEDDED_FONTS: [&[u8]; 2] = [
    include_bytes!("../../fonts/Unbounded-ExtraBold.ttf"),
    include_bytes!("../../fonts/Unbounded-SemiBold.ttf"),
];

fn register_embedded_fonts() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        for data in EMBEDDED_FONTS {
            let mut count = 0u32;
            // SAFETY: GDI copies the bytes; the static outlives the call.
            let handle = unsafe {
                AddFontMemResourceEx(
                    data.as_ptr().cast(),
                    data.len() as u32,
                    std::ptr::null_mut(),
                    &mut count,
                )
            };
            if handle.is_null() {
                tracing::warn!("overlay: an embedded font was refused by GDI; using Segoe UI");
            }
        }
    });
}

const TRANSPARENT: i32 = 1;
const DEFAULT_CHARSET: u32 = 1;
const OUT_TT_PRECIS: u32 = 4;
const CLIP_DEFAULT_PRECIS: u32 = 0;
const ANTIALIASED_QUALITY: u32 = 4;
const VARIABLE_SWISS: u32 = 2 | (2 << 4);
const FIXED_MODERN: u32 = 1 | (3 << 4);

thread_local! {
    static ENGINE: RefCell<Option<GdiEngine>> = const { RefCell::new(None) };
}

struct FontSpec {
    face_name: &'static str,
    weight: i32,
    fixed: bool,
    tabular_digits: bool,
    y_bias_ratio: f32,
}

struct GdiEngine {
    dc: *mut c_void,
    bitmap: *mut c_void,
    bits: *mut u8,
    bw: u32,
    bh: u32,
    resolved: HashMap<FontStyle, FontSpec>,
    fonts: HashMap<(FontStyle, u32), *mut c_void>,
    masks: HashMap<(FontStyle, u32, String), Rc<RasterizedText>>,
    measures: HashMap<(FontStyle, u32, String), (u32, u32)>,
}

impl Drop for GdiEngine {
    fn drop(&mut self) {
        unsafe {
            if !self.dc.is_null() {
                DeleteDC(self.dc);
            }
            if !self.bitmap.is_null() {
                DeleteObject(self.bitmap);
            }
            for &font in self.fonts.values() {
                if !font.is_null() {
                    DeleteObject(font);
                }
            }
        }
    }
}

impl GdiEngine {
    fn new() -> Option<Self> {
        register_embedded_fonts();
        let (bw, bh) = (4096u32, 512u32);
        let info = BitmapInfo {
            header: BitmapInfoHeader {
                size: size_of::<BitmapInfoHeader>() as u32,
                width: bw as i32,
                height: -(bh as i32),
                planes: 1,
                bit_count: 32,
                compression: 0,
                size_image: 0,
                x_pels_per_meter: 0,
                y_pels_per_meter: 0,
                clr_used: 0,
                clr_important: 0,
            },
            colors: [0],
        };
        unsafe {
            let dc = CreateCompatibleDC(std::ptr::null_mut());
            if dc.is_null() {
                return None;
            }
            let mut bits: *mut c_void = std::ptr::null_mut();
            let bitmap = CreateDIBSection(
                dc,
                &info,
                0,
                &mut bits,
                std::ptr::null_mut(),
                0,
            );
            if bitmap.is_null() || bits.is_null() {
                if !bitmap.is_null() {
                    DeleteObject(bitmap);
                }
                DeleteDC(dc);
                return None;
            }
            SelectObject(dc, bitmap);
            SetBkMode(dc, TRANSPARENT);
            SetTextColor(dc, 0x00FF_FFFF);
            Some(Self {
                dc,
                bitmap,
                bits: bits.cast(),
                bw,
                bh,
                resolved: HashMap::new(),
                fonts: HashMap::new(),
                masks: HashMap::new(),
                measures: HashMap::new(),
            })
        }
    }

    fn probe_face(&self, name: &str, weight: i32) -> bool {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        unsafe {
            let font = CreateFontW(
                -24,
                0,
                0,
                0,
                weight,
                0,
                0,
                0,
                DEFAULT_CHARSET,
                OUT_TT_PRECIS,
                CLIP_DEFAULT_PRECIS,
                ANTIALIASED_QUALITY,
                VARIABLE_SWISS,
                wide.as_ptr(),
            );
            if font.is_null() {
                return false;
            }
            let prev = SelectObject(self.dc, font);
            let mut buf = [0u16; 64];
            let n = GetTextFaceW(self.dc, buf.len() as i32, buf.as_mut_ptr());
            SelectObject(self.dc, prev);
            DeleteObject(font);
            let len = (n.max(0) as usize).min(buf.len());
            let got = String::from_utf16_lossy(&buf[..len]);
            got.trim_end_matches('\0').eq_ignore_ascii_case(name)
        }
    }

    fn spec(&mut self, style: FontStyle) -> &FontSpec {
        if !self.resolved.contains_key(&style) {
            let spec = match style {
                FontStyle::Display => {
                    if self.probe_face(SIGN_HEAVY, 800) {
                        FontSpec {
                            face_name: SIGN_HEAVY,
                            weight: 800,
                            fixed: false,
                            tabular_digits: false,
                            y_bias_ratio: -0.02,
                        }
                    } else if self.probe_face("Bahnschrift SemiBold", 600) {
                        FontSpec {
                            face_name: "Bahnschrift SemiBold",
                            weight: 600,
                            fixed: false,
                            tabular_digits: false,
                            y_bias_ratio: -0.02,
                        }
                    } else {
                        FontSpec {
                            face_name: "Segoe UI",
                            weight: 700,
                            fixed: false,
                            tabular_digits: false,
                            y_bias_ratio: 0.0,
                        }
                    }
                }
                FontStyle::Ui => FontSpec {
                    face_name: "Segoe UI",
                    weight: 400,
                    fixed: false,
                    tabular_digits: false,
                    y_bias_ratio: 0.0,
                },
                FontStyle::UiSemi => {
                    if self.probe_face("Segoe UI Semibold", 600) {
                        FontSpec {
                            face_name: "Segoe UI Semibold",
                            weight: 600,
                            fixed: false,
                            tabular_digits: false,
                            y_bias_ratio: 0.0,
                        }
                    } else {
                        FontSpec {
                            face_name: "Segoe UI",
                            weight: 600,
                            fixed: false,
                            tabular_digits: false,
                            y_bias_ratio: 0.0,
                        }
                    }
                }
                FontStyle::UiBold => {
                    let sign = self.probe_face(SIGN_HEAVY, 800);
                    FontSpec {
                        face_name: if sign { SIGN_HEAVY } else { "Segoe UI" },
                        weight: if sign { 800 } else { 700 },
                        fixed: false,
                        tabular_digits: false,
                        y_bias_ratio: 0.0,
                    }
                }
                FontStyle::Numeric => {
                    if self.probe_face(SIGN, 600) {
                        FontSpec {
                            face_name: SIGN,
                            weight: 600,
                            fixed: false,
                            tabular_digits: true,
                            y_bias_ratio: -0.02,
                        }
                    } else if self.probe_face("Bahnschrift SemiBold", 600) {
                        FontSpec {
                            face_name: "Bahnschrift SemiBold",
                            weight: 600,
                            fixed: false,
                            tabular_digits: true,
                            y_bias_ratio: -0.02,
                        }
                    } else {
                        FontSpec {
                            face_name: "Segoe UI",
                            weight: 600,
                            fixed: false,
                            tabular_digits: true,
                            y_bias_ratio: 0.0,
                        }
                    }
                }
                FontStyle::NumericBody => {
                    let bahn = self.probe_face("Bahnschrift SemiBold", 600);
                    FontSpec {
                        face_name: if bahn { "Bahnschrift SemiBold" } else { "Segoe UI" },
                        weight: 600,
                        fixed: false,
                        tabular_digits: true,
                        y_bias_ratio: if bahn { -0.02 } else { 0.0 },
                    }
                }
                FontStyle::Mono => {
                    if self.probe_face("Consolas", 600) {
                        FontSpec {
                            face_name: "Consolas",
                            weight: 600,
                            fixed: true,
                            tabular_digits: false,
                            y_bias_ratio: -0.01,
                        }
                    } else {
                        FontSpec {
                            face_name: "Segoe UI",
                            weight: 600,
                            fixed: false,
                            tabular_digits: false,
                            y_bias_ratio: 0.0,
                        }
                    }
                }
            };
            self.resolved.insert(style, spec);
        }
        &self.resolved[&style]
    }

    fn select_font(&mut self, style: FontStyle, pixel_height: u32) -> (bool, f32) {
        let (face_name, weight, fixed, tabular_digits, y_bias_ratio) = {
            let s = self.spec(style);
            (s.face_name, s.weight, s.fixed, s.tabular_digits, s.y_bias_ratio)
        };
        let key = (style, pixel_height.max(1));
        let font = *self.fonts.entry(key).or_insert_with(|| {
            let wide: Vec<u16> = face_name.encode_utf16().chain([0]).collect();
            unsafe {
                CreateFontW(
                    -(key.1 as i32),
                    0,
                    0,
                    0,
                    weight,
                    0,
                    0,
                    0,
                    DEFAULT_CHARSET,
                    OUT_TT_PRECIS,
                    CLIP_DEFAULT_PRECIS,
                    ANTIALIASED_QUALITY,
                    if fixed { FIXED_MODERN } else { VARIABLE_SWISS },
                    wide.as_ptr(),
                )
            }
        });
        unsafe {
            SelectObject(self.dc, font);
        }
        (tabular_digits, y_bias_ratio)
    }

    fn supersample(&self, size_px: f32) -> u32 {
        (self.bh / (size_px.ceil().max(1.0) as u32 * 2)).clamp(1, 4)
    }

    fn tabular_places(&self, wide: &[u16]) -> (Vec<i32>, u32) {
        let char_w = |unit: u16| -> i32 {
            let mut sz = GdiSize::default();
            unsafe { GetTextExtentPoint32W(self.dc, &unit, 1, &mut sz) };
            sz.cx.max(0)
        };
        let digit_cell = (u16::from(b'0')..=u16::from(b'9'))
            .map(char_w)
            .max()
            .unwrap_or(0);
        let mut x = 0i32;
        let places = wide
            .iter()
            .map(|&u| {
                let own = char_w(u);
                let is_digit = (u16::from(b'0')..=u16::from(b'9')).contains(&u);
                let room = if is_digit { digit_cell } else { own };
                let at = x + (room - own) / 2;
                x += room;
                at
            })
            .collect();
        (places, x.max(0) as u32)
    }

    fn measure_cached(&mut self, style: FontStyle, size_px: f32, text: &str) -> (u32, u32) {
        let q = (size_px * 4.0).round() as u32;
        let key = (style, q, text.to_owned());
        if let Some(&hit) = self.measures.get(&key) {
            return hit;
        }
        if self.measures.len() > 4096 {
            self.measures.clear();
        }
        let times = self.supersample(size_px);
        let scaled_h = (size_px * times as f32).round().max(1.0) as u32;
        let (tabular, _) = self.select_font(style, scaled_h);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut sz = GdiSize::default();
        unsafe {
            GetTextExtentPoint32W(self.dc, wide.as_ptr(), wide.len() as i32, &mut sz);
        }
        let use_tabular = tabular
            && wide.iter().any(|u| (u16::from(b'0')..=u16::from(b'9')).contains(u))
            && !wide.iter().any(|u| (0xD800..0xE000).contains(u));
        if use_tabular {
            let (_, total) = self.tabular_places(&wide);
            sz.cx = total as i32;
        }
        let out = (
            (sz.cx.max(0) as u32).div_ceil(times),
            (sz.cy.max(1) as u32).div_ceil(times),
        );
        self.measures.insert(key, out);
        out
    }

    fn rasterize_cached(
        &mut self,
        style: FontStyle,
        size_px: f32,
        text: &str,
    ) -> Option<Rc<RasterizedText>> {
        let q = (size_px * 4.0).round() as u32;
        let key = (style, q, text.to_owned());
        if let Some(hit) = self.masks.get(&key) {
            return Some(Rc::clone(hit));
        }
        if self.masks.len() > 2500 {
            self.masks.clear();
        }
        let times = self.supersample(size_px);
        let scaled_h = (size_px * times as f32).round().max(1.0) as u32;
        let (tabular, y_bias_ratio) = self.select_font(style, scaled_h);
        let wide: Vec<u16> = text.encode_utf16().collect();
        let mut sz = GdiSize::default();
        unsafe {
            GetTextExtentPoint32W(self.dc, wide.as_ptr(), wide.len() as i32, &mut sz);
        }
        let use_tabular = tabular
            && wide.iter().any(|u| (u16::from(b'0')..=u16::from(b'9')).contains(u))
            && !wide.iter().any(|u| (0xD800..0xE000).contains(u));
        let places = use_tabular.then(|| self.tabular_places(&wide));
        if let Some((_, total)) = &places {
            sz.cx = *total as i32;
        }
        let advance = (sz.cx.max(1) as u32).div_ceil(times);
        let w = (advance + 3).min(self.bw / times).max(1);
        let h = ((sz.cy.max(1) as u32).div_ceil(times) + 2)
            .min(self.bh / times)
            .max(1);
        let (lw, lh) = (w * times, h * times);
        unsafe {
            for row in 0..lh {
                std::ptr::write_bytes(
                    self.bits.add((row * self.bw * 4) as usize),
                    0,
                    (lw * 4) as usize,
                );
            }
            if let Some((places, _)) = &places {
                for (unit, &at) in wide.iter().zip(places) {
                    TextOutW(self.dc, at, 0, unit, 1);
                }
            } else {
                TextOutW(self.dc, 0, 0, wide.as_ptr(), wide.len() as i32);
            }
            GdiFlush();
        }
        let mut sum = vec![0u32; (w * h) as usize];
        unsafe {
            for row in 0..lh {
                let dst_row = ((row / times) * w) as usize;
                let src_row = (row * self.bw * 4) as usize;
                for col in 0..lw {
                    let p = self.bits.add(src_row + (col * 4) as usize);
                    let cover = (*p).max(*p.add(1)).max(*p.add(2));
                    sum[dst_row + (col / times) as usize] += u32::from(cover);
                }
            }
        }
        let whole = (times * times * 255) as f32;
        let mask = sum
            .into_iter()
            .map(|v| {
                if v == 0 {
                    0
                } else {
                    ((v as f32 / whole).powf(0.84) * 255.0).round().min(255.0) as u8
                }
            })
            .collect();
        let made = Rc::new(RasterizedText {
            w,
            h,
            advance,
            y_bias: size_px * y_bias_ratio,
            mask,
        });
        self.measures
            .insert(key.clone(), (advance, (sz.cy.max(1) as u32).div_ceil(times)));
        self.masks.insert(key, Rc::clone(&made));
        Some(made)
    }
}

pub(super) fn measure(style: FontStyle, size_px: f32, text: &str) -> Option<(u32, u32)> {
    ENGINE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = GdiEngine::new();
        }
        guard.as_mut().map(|e| e.measure_cached(style, size_px, text))
    })
}

pub(super) fn rasterize(
    style: FontStyle,
    size_px: f32,
    text: &str,
) -> Option<Rc<RasterizedText>> {
    ENGINE.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            *guard = GdiEngine::new();
        }
        guard.as_mut().and_then(|e| e.rasterize_cached(style, size_px, text))
    })
}
