// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
// Adapted from larp-more-better v0.6.3, GPL-3.0-or-later (`crates/larp-gpu/src/tonemap.rs`).
// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596): live vignette, brightness and peak.

//! Native HDR tone mapping and grading before the interface (GPL-3.0-or-later;
//! RenoDX's RenoDRT by clshortfuse, MIT). Runtime shader joins and custom
//! overrides read 32 dwords at `b13 space50` ([`LAYER_CONSTANTS_REGISTER`])
//! through a root CBV added by `crate::pipeline::host` and filled per draw
//! by `crate::draw`.
//!
//! The default `LARP_HDR_TONEMAP` is `vanilla` (the game's curve with grading).
//! Other choices include `renodrt`, `aces`, `dice`, `reinhard` and `off`.
//! `LARP_HDR_PEAK_NITS` (0 or unset) follows the display's
//! peak as Windows reports it, or `LARP_HDR_MAX_NITS` where set. Grading uses
//! (`LARP_HDR_EXPOSURE`, `_HIGHLIGHTS`, `_SHADOWS`, `_CONTRAST`,
//! `_SATURATION`, `_HIGHLIGHT_SATURATION`, `_BLOWOUT`, `_FLARE`,
//! `_HUE_CORRECTION`, `_GRADE_STRENGTH`, `_VIGNETTE`; for `renodx`, RenoDX's own RenoDRT: `_WHITE_CLIP`,
//! `_GAMMA_CORRECTION` (none, 2.2, 2.4), `_HUE_PROCESSOR` (oklab, ictcp, dtucs), `_PER_CHANNEL`), and the scene's paper
//! white `LARP_HDR_GAME_NITS` (203; the HUD's is `LARP_HDR_PAPER_WHITE`). Only where the game draws in HDR do they do anything: the shaders
//! test its HDR flag. `LARP_VIGNETTE=0` starts the screen vignette at zero
//! in both output modes. `LARP_HDR_BRIGHTNESS`
//! multiplies HDR exposure at upload without changing the grade or peak.

use std::sync::{LazyLock, OnceLock};
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};

/// The register and space of the layer's constants in a replacement.
pub(crate) const LAYER_CONSTANTS_REGISTER: u32 = 13;
pub(crate) const LAYER_CONSTANTS_SPACE: u32 = 50;
/// Their size in dwords.
pub(crate) const LAYER_CONSTANTS_DWORDS: u32 = 32;

/// The dwords, as the shaders' `RenoDXConfig` lays them out.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Field {
    /// 0 game, 1 RenoDRT, 2 ACES, 3 DICE, 4 Reinhard, 5 RenoDX, 6 PsychoV-22.
    ToneMapper = 0,
    PeakNits = 1,
    GameNits = 2,
    /// The view heap's slot for a list word with bit 31 set (the layer's
    /// heap view, as the translation names it).
    HeapViewSlot = 3,
    Exposure = 4,
    Highlights = 5,
    Shadows = 6,
    Contrast = 7,
    Saturation = 8,
    HighlightSaturation = 9,
    Blowout = 10,
    Flare = 11,
    HueCorrection = 12,
    GradeStrength = 13,
    Vignette = 14,
    /// Above 0.5: on.
    Flags = 15,
    /// RenoDX's own (tone mapper 5): RenoDRT's white clip (100).
    WhiteClip = 16,
    /// 0 none, 1 sRGB to 2.2, 2 sRGB to 2.4.
    GammaCorrection = 17,
    /// 0 OKLab, 1 ICtCp, 2 darktable UCS.
    HueProcessor = 18,
    /// Above 0.5: per channel.
    PerChannel = 19,
    /// RenoDX's upgrade (tone mappers 5 and 6): its per-channel corrections of the game's graded
    /// colour toward the scene (`renodx::draw::ApplyPerChannelCorrection`), 0 to 1.
    BlowoutRestoration = 20,
    SaturationCorrection = 21,
    GradeHueCorrection = 22,
    /// Above 0.5: RenoDX's upgrade (`UpgradeToneMap` against a neutral RenoDRT to the LUT's own peak);
    /// else composite LUT2 decompression, for an A/B.
    RenoDxUpgrade = 23,
    /// The HDR10 output's dither where the game's own is off, in 10-bit steps (`LARP_HDR_DITHER`, 1; 0 none).
    Dither = 24,
    VignetteOverride = 25,
}

static VALUES: [AtomicU32; LAYER_CONSTANTS_DWORDS as usize] = [const { AtomicU32::new(0) }; LAYER_CONSTANTS_DWORDS as usize];
static BRIGHTNESS: LazyLock<f32> = LazyLock::new(|| {
    env_f32("LARP_HDR_BRIGHTNESS").unwrap_or(1.0).clamp(0.25, 4.0)
});
static STARTED: std::sync::Once = std::sync::Once::new();

fn env_f32(name: &str) -> Option<f32> {
    std::env::var(name).ok().and_then(|v| v.trim().parse::<f32>().ok()).filter(|v| v.is_finite())
}

/// Returns the shader's curve number, or None for off and unknown names.
pub fn tone_mapper_of(name: &str) -> Option<f32> {
    match name.trim().to_ascii_lowercase().as_str() {
        // By default preserve the game's own curve and grade, so HDR starts with the game's look.
        "vanilla" | "native" | "game" | "default" | "" => Some(0.0),
        "renodrt" | "reference" => Some(1.0),
        "aces" => Some(2.0),
        "dice" | "neutral" => Some(3.0),
        "reinhard" => Some(4.0),
        // clshortfuse/renodx's own RenoDRT and grading (its shader library, `shaders/hdr/renodx`).
        "renodx" | "renodx-renodrt" => Some(5.0),
        // RenoDX's PsychoV-22 (the perceptual preset), with RenoDX's upgrade.
        "psychov" | "psychov-22" | "renodx-psychov" => Some(6.0),
        _ => None,
    }
}

fn put(field: Field, value: f32) {
    VALUES[field as usize].store(value.to_bits(), Relaxed);
}

fn get(field: Field) -> f32 {
    f32::from_bits(VALUES[field as usize].load(Relaxed))
}

/// Read the initial settings from the environment.
fn start() {
    STARTED.call_once(|| {
        let mapper = std::env::var("LARP_HDR_TONEMAP").unwrap_or_default();
        put(Field::ToneMapper, tone_mapper_of(&mapper).unwrap_or(0.0));
        let peak = crate::hdr::peak_override();
        let brightness = *BRIGHTNESS;
        put(Field::GameNits, env_f32("LARP_HDR_GAME_NITS").unwrap_or(203.0).clamp(40.0, 1000.0));
        for (field, name, default, lo, hi) in [
            (Field::Exposure, "LARP_HDR_EXPOSURE", 1.0, 0.05, 8.0),
            (Field::Highlights, "LARP_HDR_HIGHLIGHTS", 1.0, 0.0, 4.0),
            (Field::Shadows, "LARP_HDR_SHADOWS", 1.0, 0.0, 4.0),
            (Field::Contrast, "LARP_HDR_CONTRAST", 1.0, 0.0, 4.0),
            (Field::Saturation, "LARP_HDR_SATURATION", 1.0, 0.0, 4.0),
            (Field::HighlightSaturation, "LARP_HDR_HIGHLIGHT_SATURATION", 1.0, 0.0, 4.0),
            (Field::Blowout, "LARP_HDR_BLOWOUT", 0.0, 0.0, 1.0),
            (Field::Flare, "LARP_HDR_FLARE", 0.0, 0.0, 1.0),
            (Field::HueCorrection, "LARP_HDR_HUE_CORRECTION", 1.0, 0.0, 1.0),
            (Field::GradeStrength, "LARP_HDR_GRADE_STRENGTH", 1.0, 0.0, 2.0),
        ] {
            put(field, env_f32(name).unwrap_or(default).clamp(lo, hi));
        }
        let vignette_off = vignette_off();
        put(Field::Vignette, initial_vignette(vignette_off, env_f32("LARP_HDR_VIGNETTE")));
        put(Field::WhiteClip, env_f32("LARP_HDR_WHITE_CLIP").unwrap_or(100.0).clamp(1.0, 500.0));
        let gamma = std::env::var("LARP_HDR_GAMMA_CORRECTION").unwrap_or_default();
        put(Field::GammaCorrection, match gamma.trim() { "2.2" | "1" => 1.0, "2.4" | "2" => 2.0, _ => 0.0 });
        let hue = std::env::var("LARP_HDR_HUE_PROCESSOR").unwrap_or_default();
        put(Field::HueProcessor, match hue.trim().to_ascii_lowercase().as_str() { "ictcp" | "1" => 1.0, "dtucs" | "darktable" | "2" => 2.0, _ => 0.0 });
        put(Field::PerChannel, if std::env::var("LARP_HDR_PER_CHANNEL").is_ok_and(|v| v.trim() == "1") { 1.0 } else { 0.0 });
        // RenoDX's upgrade, neutral by default (11 Dec: nothing moved from the game's grade): no blowout
        // restoration, the graded saturation kept, and no hue pull.
        for (field, name, default) in [
            (Field::BlowoutRestoration, "LARP_HDR_BLOWOUT_RESTORATION", 0.0),
            (Field::SaturationCorrection, "LARP_HDR_SATURATION_CORRECTION", 1.0),
            (Field::GradeHueCorrection, "LARP_HDR_GRADE_HUE_CORRECTION", 0.0),
        ] {
            put(field, env_f32(name).unwrap_or(default).clamp(0.0, 1.0));
        }
        put(Field::Dither, env_f32("LARP_HDR_DITHER").unwrap_or(1.0).clamp(0.0, 4.0));
        put(Field::RenoDxUpgrade, if std::env::var("LARP_HDR_RENODX_UPGRADE").is_ok_and(|v| matches!(v.trim(), "0" | "off")) { 0.0 } else { 1.0 });
        put(Field::Flags, if wanted() { 1.0 } else { 0.0 });
        tracing::info!(
            on = wanted(),
            tone_mapper = get(Field::ToneMapper),
            peak_nits = ?peak,
            brightness,
            "HDR tone mapping before the interface (RenoDX): settings"
        );
    });
}

/// The HDR tone mapping's switches as the start gives them (LMB's `hdr::settings_from`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Settings {
    tonemap: bool,
    vignette_off: bool,
}

fn bool_flag(value: &str) -> Option<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "1" | "on" | "true" | "yes" => Some(true),
        "0" | "off" | "false" | "no" => Some(false),
        _ => None,
    }
}

fn settings_from(
    hdr_output: bool,
    tonemap: Option<&str>,
    vignette: Option<&str>,
    no_vignette: Option<&str>,
    hdr_vignette: Option<&str>,
) -> Settings {
    let tonemap = hdr_output && !tonemap.is_some_and(|v| v.trim().eq_ignore_ascii_case("off"));
    let vignette_off = match vignette.and_then(bool_flag) {
        Some(on) => !on,
        None => no_vignette.and_then(bool_flag) == Some(true)
            || hdr_vignette.and_then(|v| v.trim().parse::<f32>().ok()) == Some(0.0),
    };
    Settings { tonemap, vignette_off }
}

fn settings() -> Settings {
    static SETTINGS: OnceLock<Settings> = OnceLock::new();
    *SETTINGS.get_or_init(|| {
        let get = |name| std::env::var(name).ok();
        settings_from(
            crate::hdr::hdr_enabled(),
            get("LARP_HDR_TONEMAP").as_deref(),
            get("LARP_VIGNETTE").as_deref(),
            get("LARP_NO_VIGNETTE").as_deref(),
            get("LARP_HDR_VIGNETTE").as_deref(),
        )
    })
}

/// Whether the tone mapping is asked for: HDR output on and `LARP_HDR_TONEMAP` not `off`.
pub(crate) fn wanted() -> bool {
    settings().tonemap
}

fn initial_vignette(off: bool, hdr_strength: Option<f32>) -> f32 {
    if off { 0.0 } else { hdr_strength.unwrap_or(1.0).clamp(0.0, 2.0) }
}

/// Whether screen vignette starts disabled.
pub fn vignette_off() -> bool {
    settings().vignette_off
}

/// The constants for a draw of a shader that binds them.
pub(crate) fn constants() -> [u32; LAYER_CONSTANTS_DWORDS as usize] {
    start();
    let mut values = VALUES.each_ref().map(|v| v.load(Relaxed));
    values[Field::HeapViewSlot as usize] = larp_shader::emit::heap_view_slot();
    values[Field::PeakNits as usize] = peak_in_use().to_bits();
    let exposure = &mut values[Field::Exposure as usize];
    *exposure = (f32::from_bits(*exposure) * *BRIGHTNESS)
        .clamp(0.05, 8.0).to_bits();
    // Derive the override from the very same snapshot as the strength.
    // Both masks pass through unchanged at 1.0, including in SDR and bypass.
    let strength = f32::from_bits(values[Field::Vignette as usize]);
    values[Field::VignetteOverride as usize] = f32::from(strength != 1.0).to_bits();
    if !crate::hdr::hdr_enabled() {
        values[Field::Flags as usize] = 0;
    }
    values
}

/// The peak the tone mapper takes highlights to now, in nits (the display's where none is set).
pub fn peak_in_use() -> f32 {
    crate::hdr::peak_override().unwrap_or_else(|| {
        crate::hdr::display_baseline().map_or(1000.0, |[_, max, _]| max.clamp(100.0, 10000.0))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dwords_in_the_shaders_order() {
        assert_eq!(Field::Flags as usize, 15);
        assert!(Field::PerChannel as usize + 1 <= LAYER_CONSTANTS_DWORDS as usize);
        assert_eq!(tone_mapper_of("renodx"), Some(5.0));
        assert_eq!(Field::HeapViewSlot as usize, 3);
        assert_eq!(tone_mapper_of("RenoDRT"), Some(1.0));
        assert_eq!(tone_mapper_of("off"), None);
    }
}

#[cfg(test)]
mod settings_tests {
    use super::{Settings, settings_from};

    #[test]
    fn tone_mapping_needs_hdr_output_and_not_off() {
        let s = |hdr, tonemap| settings_from(hdr, tonemap, None, None, None);
        assert_eq!(s(false, None), Settings { tonemap: false, vignette_off: false });
        assert_eq!(s(true, None), Settings { tonemap: true, vignette_off: false });
        assert_eq!(s(true, Some(" OFF ")), Settings { tonemap: false, vignette_off: false });
        assert_eq!(s(true, Some("renodx")), Settings { tonemap: true, vignette_off: false });
    }

    #[test]
    fn vignette_override_follows_the_three_switches() {
        let v = |vignette, no, hdr| settings_from(false, None, vignette, no, hdr).vignette_off;
        assert!(v(Some("0"), None, None));
        assert!(!v(Some("1"), Some("1"), Some("0")));
        assert!(v(None, Some("on"), None));
        assert!(v(None, None, Some("0.0")));
        assert!(!v(None, None, Some("0.5")));
    }

    #[test]
    fn the_constants_are_32_dwords_at_b13_space50() {
        assert_eq!(super::LAYER_CONSTANTS_REGISTER, 13);
        assert_eq!(super::LAYER_CONSTANTS_SPACE, 50);
        assert_eq!(super::LAYER_CONSTANTS_DWORDS * 4, 128);
        assert_eq!(super::Field::Vignette as usize, 14);
        assert_eq!(super::Field::VignetteOverride as usize, 25);
    }
}

#[cfg(test)]
mod vignette_tests {
    use super::*;

    #[test]
    fn constants_follow_the_environment() {
        // Isolate environment, and shader selection from other GPU tests.
        const CHILD: &str = "LARP_TEST_LIVE_TONEMAP";
        if std::env::var_os(CHILD).is_none() {
            for hdr in ["0", "1"] {
                let out = std::process::Command::new(std::env::current_exe().unwrap())
                    .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
                    .env(CHILD, "1")
                    .env("LARP_HDR", hdr)
                    .env("LARP_HDR_TONEMAP", "renodx")
                    .env("LARP_HDR_VIGNETTE", "0.75")
                    .env("LARP_VIGNETTE", "1")
                    .env("LARP_HDR_EXPOSURE", "1.5")
                    .env("LARP_HDR_PEAK_NITS", "975")
                    .env("LARP_HDR_BRIGHTNESS", "1.25")
                    .output().unwrap();
                let log = String::from_utf8_lossy(&out.stdout);
                assert!(out.status.success() && log.contains("1 passed;"), "{log}{}", String::from_utf8_lossy(&out.stderr));
            }
            return;
        }
        let hdr = crate::hdr::hdr_enabled();
        let read = |field: Field| f32::from_bits(constants()[field as usize]);
        assert_eq!(read(Field::Flags), f32::from(hdr));
        assert_eq!(read(Field::Exposure), 1.875);
        assert_eq!(constants()[Field::HeapViewSlot as usize], larp_shader::emit::heap_view_slot());
        assert_eq!(read(Field::Vignette), 0.75);
        assert_eq!(read(Field::VignetteOverride), 1.0);
        assert_eq!(read(Field::PeakNits), 975.0);
    }

    #[test]
    fn screen_vignette_sets_startup_strength() {
        assert_eq!(initial_vignette(false, None), 1.0);
        assert_eq!(initial_vignette(false, Some(0.25)), 0.25);
        assert_eq!(initial_vignette(true, None), 0.0);
        assert_eq!(initial_vignette(true, Some(0.25)), 0.0);
    }
}
