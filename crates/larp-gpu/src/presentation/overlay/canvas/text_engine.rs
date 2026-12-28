use std::rc::Rc;

use super::FontStyle;

pub(super) struct RasterizedText {
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) advance: u32,
    pub(super) y_bias: f32,
    pub(super) mask: Vec<u8>,
}

pub(super) fn measure(style: FontStyle, size_px: f32, text: &str) -> Option<(u32, u32)> {
    win::measure(style, size_px, text)
}

pub(super) fn rasterize(
    style: FontStyle,
    size_px: f32,
    text: &str,
) -> Option<Rc<RasterizedText>> {
    win::rasterize(style, size_px, text)
}

mod win;
