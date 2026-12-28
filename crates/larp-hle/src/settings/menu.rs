// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
//! The settings menu over the game: toggled with F10, driven by a pad's
//! d-pad or left stick, A and B and the shoulders, or by the keyboard's
//! arrows, Enter, Escape, Tab and the page keys (`crate::modules::gameinput`
//! gives the buttons held at each of its polls). The menu takes the input
//! while open and through release of the closing press. Other held inputs
//! can delay handoff only briefly. Drawn by `larp_gpu::overlay`.

mod click;
mod fov;

use std::time::{Duration, Instant};

use larp_game::settings::{
    Choice, LIVE_PICTURE, LiveControl, LivePicture, PRESENTATION_SETTINGS, Page,
    PresentationTarget, Setting, Target, When,
};
use larp_gpu::dlss;
use larp_gpu::overlay::{self, Band, Panel, Row, Span, Tone, advisor};

use crate::modules::gameinput::{PadControl, mnk};
use crate::vehicle::AutoCenterMode;

use super::{Pick, QUEUED, State, file, save_choice, state};

/// The menu's actions, as bits of what is held.
pub const UP: u32 = 1;
pub const DOWN: u32 = 2;
pub const LEFT: u32 = 4;
pub const RIGHT: u32 = 8;
pub const CONFIRM: u32 = 0x10;
pub const BACK: u32 = 0x20;
pub const PREV_PAGE: u32 = 0x40;
pub const NEXT_PAGE: u32 = 0x80;
pub const TOGGLE: u32 = 0x100;
/// F7 switches the `first_person` option even when the menu is closed.
pub const FIRST_PERSON: u32 = 0x200;
/// Keep each host slot and the selected HID input distinct from Escape
/// until we compute navigation edges. Only the closing sources get a hold.
pub(crate) const PAD_BACK: u32 = 0x400;
pub(crate) const BACK_PADS: usize = 5;
pub(crate) const SCRIPT_BACK: u32 = PAD_BACK << BACK_PADS;
const BACK_SOURCES: u32 = BACK | SCRIPT_BACK | (((1 << BACK_PADS) - 1) * PAD_BACK);

#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct BackPads {
    pub held: u32,
    pub ids: [u64; BACK_PADS],
}

const DIRECTIONS: u32 = UP | DOWN | LEFT | RIGHT;
/// A direction held repeats after this, then this often.
const REPEAT_AFTER: Duration = Duration::from_millis(350);
const REPEAT_EVERY: Duration = Duration::from_millis(90);
/// Bound the wait for neutral input after closing (#1078, @oVolkra's #1118).
const SWALLOW_MAX: Duration = Duration::from_secs(2);

const COLUMNS: u16 = 76;
/// Options shown at once; the list scrolls past them.
const VISIBLE: usize = 14;
const LABEL_AT: u16 = 2;
const VALUE_AT: u16 = 34;
const WHEN_AT: u16 = 60;
/// Rows of the selected option's description.
const ABOUT_ROWS: usize = 2;
/// Rows of when its change takes effect.
const EFFECT_ROWS: usize = 2;

const PICTURE_PAGE: usize = 0;
const HDR_FX_PAGE: usize = 1;
const UNTESTED_PAGE: usize = 2;
const CONTROLS_PAGE: usize = 3;
const PAGE_COUNT: usize = 4;
const PAGE_NAMES: [&str; PAGE_COUNT] = ["Picture", "HDR & FX", "Untested", "Controls"];

const AIM_SENS_STEPS: &[f32] = &[
    0.0004, 0.0006, 0.0008, 0.0010, 0.0012, 0.0015, 0.0018, 0.0022, 0.0026, 0.0030, 0.0040, 0.0050,
    0.0060,
];

const STICK_SENS_STEPS: &[f32] = &[0.045, 0.075, 0.100, 0.135, 0.175, 0.220, 0.280, 0.350];

#[derive(Clone, Copy, Debug)]
enum ControlRow {
    AimSensitivity,
    StickSensitivity,
    InvertY,
    SprintMode,
    KeyboardDriving,
    VehicleAutoCenter,
    NativeActions,
    WheelWeaponSwitch,
    AutoPadLayout,
    PromptStyle,
    Pad(PadControl),
    Bind(usize),
    ResetDefaults,
}

fn control_rows() -> Vec<ControlRow> {
    let mut rows = vec![
        ControlRow::AimSensitivity,
        ControlRow::StickSensitivity,
        ControlRow::InvertY,
        ControlRow::SprintMode,
        ControlRow::KeyboardDriving,
        ControlRow::VehicleAutoCenter,
        ControlRow::NativeActions,
        ControlRow::WheelWeaponSwitch,
        ControlRow::AutoPadLayout,
        ControlRow::PromptStyle,
    ];
    rows.extend(PadControl::ALL.map(ControlRow::Pad));
    for i in 0..mnk::CONTROLS.len() {
        rows.push(ControlRow::Bind(i));
    }
    rows.push(ControlRow::ResetDefaults);
    rows
}

fn nearest_idx(steps: &[f32], cur: f32) -> usize {
    steps
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - cur).abs().total_cmp(&(*b - cur).abs()))
        .map_or(0, |(i, _)| i)
}

#[derive(Debug)]
struct Rebind {
    control_idx: usize,
    /// Wait for the Enter/A press that started rebinding to be released first.
    wait_release: bool,
    /// A key already down when capture starts is not the player's next press.
    ignored: Vec<u8>,
}

impl Rebind {
    fn next_key(&mut self, raw_vks: &[u8]) -> Option<u8> {
        self.ignored.retain(|key| raw_vks.contains(key));
        let mut fresh = raw_vks.iter().copied().filter(|vk| *vk != 0 && !self.ignored.contains(vk));
        fresh.clone().find(|&vk| !matches!(vk, 0x10..=0x12 | 0xA0..=0xA5)).or_else(|| fresh.next())
    }
}

struct CloseHold {
    /// Only closing buttons held continuously since close can outlast the deadline.
    sources: u32,
    deadline: Instant,
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
// settings::install builds Menu after applying the saved screen effects.
// Keep the composite masks in the shader even for a launch with vignette=off.
// The first input poll has the installed options and can set their strength.
#[derive(PartialEq)]
enum Vignette {
    LaunchOnly,
    Pending,
    Live,
    Preview(f32),
}

fn picture() -> &'static LivePicture {
    LIVE_PICTURE.get_or_init(LivePicture::default)
}

impl Vignette {
    fn initial() -> Self {
        if picture().vignette.is_some() {
            larp_gpu::shader_cache::ask_vignette(true);
            Self::Pending
        } else {
            Self::LaunchOnly
        }
    }

    fn controls(&self, key: &str) -> bool {
        key == "vignette" && *self != Self::LaunchOnly
    }

    fn apply(choice: Option<f64>) {
        if let Some(control) = picture().vignette {
            (control.write)(choice);
        }
    }

    fn strength() -> f32 {
        (picture().vignette.expect("live vignette").read)()
    }

    fn cancel(&mut self) {
        if let Self::Preview(original) = *self {
            Self::apply(Some(f64::from(original)));
            *self = Self::Live;
        }
    }
}

pub(super) struct Menu {
    open: bool,
    page: usize,
    /// Per page: the option the cursor is on and the first one shown.
    cursor: [usize; PAGE_COUNT],
    top: [usize; PAGE_COUNT],
    /// While a value is being chosen: its index in the option's picks
    /// (0 the default on settings pages).
    edit: Option<usize>,
    // Session-only choices have no Target in the settings.ini dispatcher.
    rr_mode: Pick,
    rr_preset: Pick,
    /// Original value, including off-grid launch overrides, until Enter.
    preview: Option<(Visual, f64)>,
    vignette: Vignette,
    /// Present only while the FOV row is visible on HDR & FX.
    slider: Option<fov::Slider>,
    /// While listening for a key or Mouse1..Mouse5 click to rebind.
    rebind: Option<Rebind>,
    /// What was held at the last poll.
    held: u32,
    back_ids: [u64; BACK_PADS],
    /// The direction repeating and when it repeats next.
    repeat: Option<(u32, Instant)>,
    swallow: Option<CloseHold>,
    /// A line for the next panel (status / feedback note).
    note: Option<String>,
    /// The advisor's generation the `Limiter:` row was drawn at
    /// (`larp_gpu::overlay::advisor::generation`).
    limiter_seen: u64,
    /// Left and right mouse buttons at the last poll (clicks on rows and tabs).
    mouse_held: [bool; 2],
}

impl Default for Menu {
    fn default() -> Self {
        // settings::install runs before the first title block. Resolve the coming
        // backend on every TAA apply so a later fallback restores the saved 0.
        // `answers` is the old one until the frame reset after a change here.
        larp_game::settings::set_external_upscaler_query(dlss::external_requested);
        Self {
            open: false,
            page: PICTURE_PAGE,
            cursor: [0; PAGE_COUNT],
            top: [0; PAGE_COUNT],
            edit: None,
            rr_mode: None,
            rr_preset: None,
            preview: None,
            vignette: Vignette::initial(),
            slider: None,
            rebind: None,
            held: 0,
            back_ids: [0; BACK_PADS],
            repeat: None,
            swallow: None,
            note: None,
            limiter_seen: 0,
            mouse_held: [false; 2],
        }
    }
}

/// Split `[picture]` only in F10. New settings stay on Picture unless routed here.
fn picture_page(key: &str) -> usize {
    match key {
        "hdr" | "hdr_peak_brightness" | "hdr_black_level" | "hdr_brightness" | "hdr_paper_white"
        | "gamma" | "first_person" | "first_person_fov" | "depth_of_field" | "vignette"
        | "aim_vignette" | "dark_edges" | "heat_haze" | "motion_blur" | "motion_blur_limit"
        | "motion_blur_scale" | "scaling_mode" | "taa" | "sync_interval" | "rain_fix"
        | "panel_scale" | "perf_alerts" => HDR_FX_PAGE,
        _ => PICTURE_PAGE,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Entry {
    Saved(usize),
    Visual(Visual),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Visual {
    RrMode,
    RrPreset,
    Exposure,
    Peak,
    Brightness,
    Mapper,
}

const BRIGHTNESS: &[Choice] = &[
    Choice {
        text: "0.25x",
        value: 0.25,
    },
    Choice {
        text: "0.50x",
        value: 0.50,
    },
    Choice {
        text: "0.75x",
        value: 0.75,
    },
    Choice {
        text: "0.875x",
        value: 0.875,
    },
    Choice {
        text: "1.00x",
        value: 1.0,
    },
    Choice {
        text: "1.125x",
        value: 1.125,
    },
    Choice {
        text: "1.25x",
        value: 1.25,
    },
    Choice {
        text: "1.50x",
        value: 1.50,
    },
    Choice {
        text: "1.75x",
        value: 1.75,
    },
    Choice {
        text: "2.00x",
        value: 2.0,
    },
    Choice {
        text: "2.50x",
        value: 2.5,
    },
    Choice {
        text: "3.00x",
        value: 3.0,
    },
    Choice {
        text: "3.50x",
        value: 3.5,
    },
    Choice {
        text: "4.00x",
        value: 4.0,
    },
];

const MAPPERS: &[Choice] = &[
    Choice {
        text: "Bypass",
        value: -1.0,
    },
    Choice {
        text: "Game",
        value: 0.0,
    },
    Choice {
        text: "RenoDRT",
        value: 1.0,
    },
    Choice {
        text: "ACES",
        value: 2.0,
    },
    Choice {
        text: "DICE",
        value: 3.0,
    },
    Choice {
        text: "Reinhard",
        value: 4.0,
    },
    Choice {
        text: "RenoDX",
        value: 5.0,
    },
    Choice {
        text: "PsychoV-22",
        value: 6.0,
    },
];

const PEAKS: &[Choice] = &[
    Choice {
        text: "Display",
        value: 0.0,
    },
    Choice {
        text: "100",
        value: 100.0,
    },
    Choice {
        text: "200",
        value: 200.0,
    },
    Choice {
        text: "300",
        value: 300.0,
    },
    Choice {
        text: "400",
        value: 400.0,
    },
    Choice {
        text: "500",
        value: 500.0,
    },
    Choice {
        text: "600",
        value: 600.0,
    },
    Choice {
        text: "700",
        value: 700.0,
    },
    Choice {
        text: "800",
        value: 800.0,
    },
    Choice {
        text: "900",
        value: 900.0,
    },
    Choice {
        text: "1000",
        value: 1000.0,
    },
    Choice {
        text: "1200",
        value: 1200.0,
    },
    Choice {
        text: "1400",
        value: 1400.0,
    },
    Choice {
        text: "1500",
        value: 1500.0,
    },
    Choice {
        text: "1600",
        value: 1600.0,
    },
    Choice {
        text: "2000",
        value: 2000.0,
    },
    Choice {
        text: "3000",
        value: 3000.0,
    },
    Choice {
        text: "4000",
        value: 4000.0,
    },
    Choice {
        text: "10000",
        value: 10000.0,
    },
];

fn presentation(target: PresentationTarget) -> &'static Setting<PresentationTarget> {
    PRESENTATION_SETTINGS
        .iter()
        .find(|d| d.target == target)
        .expect("presentation setting")
}

impl Visual {
    fn details(self) -> (&'static str, &'static str, &'static [Choice]) {
        let (label, target) = match self {
            Self::RrMode => ("RR Mode", PresentationTarget::RrScale),
            Self::RrPreset => ("RR Preset", PresentationTarget::RrPreset),
            Self::Exposure => ("Exposure (EV)", PresentationTarget::Exposure),
            Self::Brightness => {
                return (
                    "HDR Brightness Multiplier",
                    "Scale HDR scene exposure from 0.25x to 4x. The highlight limit and HUD brightness stay the same.",
                    BRIGHTNESS,
                );
            }
            Self::Peak => {
                return (
                    "HDR Peak Nits",
                    "Set the highlight limit for HDR tone mapping. Display follows the reported peak.",
                    PEAKS,
                );
            }
            Self::Mapper => {
                return (
                    "HDR Tone Mapper",
                    "Choose a highlight curve for HDR10. Bypass uses the original picture without the HDR layer.",
                    MAPPERS,
                );
            }
        };
        let def = presentation(target);
        (label, def.about, def.choices)
    }

    // These two launch overrides win even over the live DLSS setters.
    fn locked(self) -> Option<(&'static str, &'static str)> {
        use std::sync::OnceLock;
        static MODE: OnceLock<Option<String>> = OnceLock::new();
        static PRESET: OnceLock<Option<String>> = OnceLock::new();
        let (slot, def) = match self {
            Self::RrMode => (&MODE, presentation(PresentationTarget::RrScale)),
            Self::RrPreset => (&PRESET, presentation(PresentationTarget::RrPreset)),
            _ => return None,
        };
        let key = def.env?;
        let value = slot.get_or_init(|| {
            let text = std::env::var(key).ok()?.trim().to_ascii_lowercase();
            if let Some(c) = def.choices.iter().find(|c| c.text == text) {
                return Some(c.text.to_owned());
            }
            match self {
                Self::RrMode => text
                    .parse::<f32>()
                    .ok()
                    .filter(|v| (0.33..=1.0).contains(v))
                    .map(|v| format!("{:.1}%", 100.0 * v)),
                Self::RrPreset => match text.as_str() {
                    "default" | "0" => Some("auto".into()),
                    "4" => Some("D".into()),
                    "5" => Some("E".into()),
                    "6" => Some("F".into()),
                    _ => None,
                },
                _ => None,
            }
        });
        Some((key, value.as_deref()?))
    }

    fn control(self) -> Option<LiveControl> {
        match self {
            Self::Exposure => picture().exposure,
            Self::Brightness => picture().brightness,
            Self::Peak => picture().peak,
            Self::Mapper => picture().mapper,
            _ => None,
        }
    }

    fn available(self) -> bool {
        match self {
            Self::RrMode => picture().rr_scale.is_some(),
            Self::RrPreset => picture().rr_preset.is_some(),
            _ => self.control().is_some(),
        }
    }

    fn live_value(self) -> Option<f64> {
        Some(f64::from((self.control()?.read)()))
    }

    fn current(self, menu: &Menu) -> Pick {
        match self {
            Self::RrMode => menu.rr_mode,
            Self::RrPreset => menu.rr_preset,
            _ => {
                let value = self.live_value()?;
                self.details().2.iter().position(|c| c.value == value)
            }
        }
    }

    fn hidden(self, at: usize) -> bool {
        self == Self::RrMode
            && pick(at).is_some_and(|i| self.details().2[i].value == 1.0)
            && !dlss::native_available()
    }

    fn text(self, menu: &Menu, edit: Option<usize>) -> String {
        let label = match edit {
            Some(e) if menu.preview.is_some() || matches!(self, Self::RrMode | Self::RrPreset) => {
                pick(e)
            }
            _ => self.current(menu),
        };
        if let Some(i) = label {
            let choice = self.details().2[i];
            return match self {
                Self::RrPreset if choice.value != 0.0 => choice.text.to_ascii_uppercase(),
                Self::Exposure => format!("{} EV", choice.text),
                Self::Peak if choice.value > 0.0 => format!("{} nits", choice.text),
                _ => choice.text.to_owned(),
            };
        }
        match self {
            Self::RrMode => "Follow upscaler".into(),
            Self::Exposure => format!("{:+.2} EV", self.live_value().expect("available control")),
            Self::Brightness if edit.is_none() || menu.preview.is_none() => {
                format!("{:.3}x", self.live_value().expect("available control"))
            }
            Self::Peak if edit.is_none() || menu.preview.is_none() => {
                format!("{:.0} nits", self.live_value().expect("available control"))
            }
            _ => "Launch default".into(),
        }
    }

    fn apply(self, menu: &mut Menu, choice: Pick) {
        let value = choice.map(|i| self.details().2[i].value);
        match self {
            Self::RrMode => {
                (picture().rr_scale.expect("RR mode"))(value);
                menu.rr_mode = choice;
            }
            Self::RrPreset => {
                (picture().rr_preset.expect("RR preset"))(value.map(|v| v as u32));
                menu.rr_preset = choice;
            }
            _ => self.preview(value),
        }
    }

    fn preview(self, value: Option<f64>) {
        (self.control().expect("only scalar controls preview").write)(value);
    }

    fn adjust(self, menu: &mut Menu, e: usize, act: u32) {
        let choices = self.details().2;
        if act & BACK != 0 {
            cancel_preview(menu);
            menu.edit = None;
        } else if act & CONFIRM != 0 {
            if matches!(self, Self::RrMode | Self::RrPreset) {
                if self.hidden(e) {
                    menu.note =
                        Some("Native mode is unavailable on this profile or backend.".into());
                } else {
                    self.apply(menu, pick(e));
                }
            }
            menu.preview = None;
            menu.edit = None;
        } else if act & DIRECTIONS != 0 {
            let n = choices.len() + 1;
            let back = act & (UP | LEFT) != 0;
            let step = if back { n - 1 } else { 1 };
            let original = self.live_value();
            let mut next = (e + step) % n;
            // A custom launch value may lie between stops. The first
            // arrow moves to the adjacent stop in the requested direction.
            if e == 0
                && menu.preview.is_none()
                && let Some(value) = original
            {
                let below = choices.partition_point(|c| c.value < value);
                next = (below + usize::from(!back)) % n;
            }
            if (self == Self::Exposure && next == 0) || self.hidden(next) {
                next = (next + step) % n;
            }
            menu.edit = Some(next);
            if let Some(old) = original {
                menu.preview.get_or_insert((self, old));
                self.apply(menu, pick(next));
            }
        }
    }
}

fn cancel_preview(menu: &mut Menu) {
    menu.vignette.cancel();
    if let Some((setting, original)) = menu.preview.take() {
        setting.preview(Some(original));
    }
}

/// Insert session controls beside their related settings without changing
/// the title's option indices or the four-page navigation model.
fn on_page(s: &State, page: usize) -> Vec<Entry> {
    let mut rows = Vec::with_capacity(s.opts.len());
    for (i, opt) in s.opts.iter().enumerate() {
        let def = opt.def;
        if def.at_launch() || def.ini_only() {
            continue;
        }
        let target_page = match def.page {
            Page::Picture => picture_page(def.key),
            Page::Untested => UNTESTED_PAGE,
        };
        if target_page != page {
            continue;
        }
        rows.push(Entry::Saved(i));
        let extra: &[Visual] = match def.key {
            "ray_reconstruction" => &[Visual::RrMode, Visual::RrPreset],
            "hdr_paper_white" => &[
                Visual::Peak,
                Visual::Mapper,
                Visual::Brightness,
                Visual::Exposure,
            ],
            _ => &[],
        };
        rows.extend(
            extra
                .iter()
                .copied()
                .filter(|v| v.available())
                .map(Entry::Visual),
        );
    }
    rows
}

fn index(pick: Pick) -> usize {
    pick.map_or(0, |i| i + 1)
}

fn pick(index: usize) -> Pick {
    index.checked_sub(1)
}

/// Hide Native when the active profile, output or backend cannot use it.
/// Recheck on confirmation too, in case the backend changed while editing.
fn hidden(def: &larp_game::settings::Setting, index: usize) -> bool {
    matches!(def.target, Target::UpscalerScale)
        && pick(index).is_some_and(|i| def.choices[i].value == 1.0)
        && !larp_gpu::dlss::native_available()
}

/// The next choice from `from` by `step` (1 or `n - 1`) of `n`, past those
/// the menu leaves out.
fn step_choice(def: &larp_game::settings::Setting, from: usize, step: usize, n: usize) -> usize {
    let mut at = from;
    for _ in 0..n {
        at = (at + step) % n;
        if !hidden(def, at) {
            break;
        }
    }
    at
}

/// The menu's share of a poll of the input (without raw keyboard keys).
pub fn input(held: u32, anything: bool) -> bool {
    input_with_keys(held, anything, &[])
}

/// The menu's share of a poll of the input: `held` actions, `anything` pressed,
/// and `raw_vks` (currently held keyboard virtual keys for live key rebinding).
/// Returns true if the title is to get no input from this poll.
pub fn input_with_keys(held: u32, anything: bool, raw_vks: &[u8]) -> bool {
    input_with_pad_ids(held, anything, raw_vks, [0; BACK_PADS]).0
}

/// Return full capture and the individual closing presses still hidden
/// from gameplay together, using the same poll and connection identities.
pub(crate) fn input_with_pad_ids(held: u32, anything: bool, raw_vks: &[u8], ids: [u64; BACK_PADS]) -> (bool, u32) {
    let mut guard = state();
    let Some(s) = guard.as_mut() else {
        return (false, 0);
    };
    let taken = poll_with_pad_ids(s, held, anything, raw_vks, ids);
    (taken, s.menu.swallow.as_ref().map_or(0, |hold| hold.sources))
}

fn poll_with_pad_ids(s: &mut State, held: u32, anything: bool, raw_vks: &[u8], ids: [u64; BACK_PADS]) -> bool {
    if s.menu.vignette == Vignette::Pending {
        if let Some(opt) = s.opts.iter().find(|o| o.def.key == "vignette") {
            Vignette::apply(opt.written());
        }
        s.menu.vignette = Vignette::Live;
    }
    // Retire a replaced connection permanently, even if it returns during grace.
    // Leave the navigation mask alone so uninterrupted B is still one Back edge.
    if let Some(hold) = &mut s.menu.swallow {
        for (slot, (&old, &new)) in s.menu.back_ids.iter().zip(&ids).enumerate() {
            if old != new {
                hold.sources &= !(PAD_BACK << slot);
            }
        }
    }
    s.menu.back_ids = ids;
    poll(s, held, anything, raw_vks)
}

fn poll(s: &mut State, held: u32, anything: bool, raw_vks: &[u8]) -> bool {
    // Switching between Escape and B without releasing both is still one
    // Back action, but a different button must not prolong the closing press.
    let escape_pressed = held & BACK != 0 && s.menu.held & BACK == 0;
    let mut pressed = held & !s.menu.held & !BACK_SOURCES;
    if held & BACK_SOURCES != 0 && s.menu.held & BACK_SOURCES == 0 {
        pressed |= BACK;
    }
    s.menu.held = held;

    // F10 is reserved even while waiting for Enter/A to go up or capturing
    // a new binding. Neither a stuck key nor a simultaneous click can trap it.
    if pressed & TOGGLE != 0 {
        if s.menu.open {
            close_with(s, TOGGLE);
        } else {
            s.menu.open = true;
            s.menu.swallow = None;
            // A button held since before is no click.
            s.menu.mouse_held = click::held();
            show(s);
        }
        return true;
    }

    // While listening for a rebind, capture the next keyboard key or Mouse1..Mouse5 click.
    if s.menu.open
        && let Some(rb) = &mut s.menu.rebind
    {
        // A fresh Escape cancels even on the exact poll that releases
        // Enter/A. Otherwise it becomes an ignored key and a later click
        // or keystroke can silently save a binding.
        if rb.wait_release && !escape_pressed {
            mnk::set_capturing_rebind(false);
            let _ = mnk::take_rebind_mouse_vk();
            if held & CONFIRM == 0 {
                rb.wait_release = false;
                rb.ignored.extend_from_slice(raw_vks);
                mnk::set_capturing_rebind(true);
            }
            return true;
        }
        let mouse = mnk::take_rebind_mouse_vk();
        let key_vk = if escape_pressed { Some(0x1b) } else { mouse.or_else(|| rb.next_key(raw_vks)) };
        if let Some(vk) = key_vk {
            mnk::set_capturing_rebind(false);
            let meta = mnk::CONTROLS[rb.control_idx];
            // The next poll uses rising edges against this poll's held mask.
            // The captured key cannot navigate or repeat until pressed again.
            s.menu.rebind = None;
            s.menu.repeat = None;
            if vk == 0x1B /* Esc */ {
                s.menu.note = Some("Rebind cancelled.".to_owned());
            } else if vk == 0x2E /* Delete */ {
                s.menu.note = Some(match mnk::set_binding(meta.key, None) {
                    Ok(path) => format!(
                        "Cleared {} (saved {}).",
                        meta.label,
                        path.file_name().and_then(|n| n.to_str()).unwrap_or("bindings.ini")
                    ),
                    Err(e) => format!("Cleared {}, could not save ({e}).", meta.label),
                });
            } else {
                let name = mnk::vk_name(vk);
                s.menu.note = Some(match mnk::set_binding(meta.key, Some(vk)) {
                    Ok(path) => format!(
                        "Bound {} -> {name} ({}).",
                        meta.label,
                        path.file_name().and_then(|n| n.to_str()).unwrap_or("bindings.ini")
                    ),
                    Err(e) => format!("Could not bind {} -> {name} ({e}).", meta.label),
                });
            }
            show(s);
        }
        return true;
    }

    if pressed & FIRST_PERSON != 0
        && let Some(o) = s.opts.iter().position(|o| o.def.target == Target::FirstPerson)
    {
        change(s, o, Some(usize::from(!crate::firstperson::on())));
        if s.menu.open {
            show(s);
        }
    }
    if !s.menu.open {
        if let Some(hold) = &mut s.menu.swallow {
            hold.sources &= held;
            if anything && Instant::now() < hold.deadline {
                return true;
            }
            // The grace period is bounded even if Escape, F10 or a single
            // pad's B never comes up. GameInput filters just those sources.
            if hold.sources == 0 {
                s.menu.swallow = None;
            }
        }
        return false;
    }
    let now = Instant::now();
    let mut act = pressed;
    match s.menu.repeat {
        _ if pressed & DIRECTIONS != 0 => {
            let d = pressed & DIRECTIONS;
            s.menu.repeat = Some((d & d.wrapping_neg(), now + REPEAT_AFTER));
        }
        Some((d, _)) if held & d == 0 => s.menu.repeat = None,
        Some((d, at)) if now >= at => {
            act |= d;
            s.menu.repeat = Some((d, now + REPEAT_EVERY));
        }
        _ => {}
    }
    if act != 0 {
        act_on(s, act);
        if s.menu.open {
            show(s);
        }
    } else if click::click(s) || fov::mouse(s) || s.menu.limiter_seen != advisor::generation() {
        // The `Limiter:` row follows the advisor's samples (twice a
        // second at most, only when its text changed).
        show(s);
    }
    true
}

fn close(s: &mut State) {
    close_with(s, BACK_SOURCES);
}

fn close_with(s: &mut State, sources: u32) {
    cancel_preview(&mut s.menu);
    fov::cancel(s);
    s.menu.slider = None;
    mnk::set_capturing_rebind(false);
    s.menu.open = false;
    s.menu.edit = None;
    s.menu.rebind = None;
    s.menu.repeat = None;
    s.menu.note = None;
    s.menu.swallow = Some(CloseHold {
        sources: s.menu.held & sources,
        deadline: Instant::now() + SWALLOW_MAX,
    });
    overlay::hide();
}

fn control_choice_count(row: ControlRow) -> usize {
    match row {
        ControlRow::Pad(control) => control.choices().len(),
        ControlRow::AimSensitivity => AIM_SENS_STEPS.len(),
        ControlRow::StickSensitivity => STICK_SENS_STEPS.len(),
        ControlRow::InvertY
        | ControlRow::KeyboardDriving
        | ControlRow::NativeActions
        | ControlRow::AutoPadLayout
        | ControlRow::WheelWeaponSwitch => 2,
        ControlRow::SprintMode => mnk::SprintMode::ALL.len(),
        ControlRow::VehicleAutoCenter => 3,
        ControlRow::PromptStyle => mnk::PromptMode::ALL.len(),
        ControlRow::Bind(_) | ControlRow::ResetDefaults => 0,
    }
}

fn control_current_idx(row: ControlRow) -> usize {
    match row {
        ControlRow::Pad(control) => control.current(),
        ControlRow::AimSensitivity => nearest_idx(AIM_SENS_STEPS, mnk::aim_sensitivity()),
        ControlRow::StickSensitivity => nearest_idx(STICK_SENS_STEPS, mnk::stick_sensitivity()),
        ControlRow::InvertY => usize::from(mnk::invert_y()),
        ControlRow::SprintMode => mnk::SprintMode::ALL
            .iter()
            .position(|&m| m == mnk::sprint_mode())
            .unwrap_or(0),
        ControlRow::KeyboardDriving => usize::from(mnk::keyboard_driving_setting()),
        ControlRow::VehicleAutoCenter => match mnk::vehicle_auto_center_mode() {
            AutoCenterMode::Off => 0,
            AutoCenterMode::Auto => 1,
            AutoCenterMode::On => 2,
        },
        ControlRow::NativeActions => usize::from(mnk::native_actions_enabled()),
        ControlRow::WheelWeaponSwitch => usize::from(mnk::wheel_weapon_switch_enabled()),
        ControlRow::AutoPadLayout => usize::from(mnk::auto_pad_layout_enabled()),
        ControlRow::PromptStyle => mnk::PromptMode::ALL
            .iter()
            .position(|&m| m == mnk::prompt_mode())
            .unwrap_or(0),
        ControlRow::Bind(_) | ControlRow::ResetDefaults => 0,
    }
}

fn control_choice_text(row: ControlRow, idx: usize) -> String {
    match row {
        ControlRow::Pad(control) => control.choices()[idx].to_owned(),
        ControlRow::AimSensitivity => {
            format!("{:.4}", AIM_SENS_STEPS[idx.min(AIM_SENS_STEPS.len() - 1)])
        }
        ControlRow::StickSensitivity => {
            format!("{:.3}", STICK_SENS_STEPS[idx.min(STICK_SENS_STEPS.len() - 1)])
        }
        ControlRow::InvertY
        | ControlRow::KeyboardDriving
        | ControlRow::NativeActions
        | ControlRow::AutoPadLayout
        | ControlRow::WheelWeaponSwitch => {
            if idx != 0 { "on" } else { "off" }.to_owned()
        }
        ControlRow::SprintMode => mnk::SprintMode::ALL
            .get(idx)
            .copied()
            .unwrap_or_default()
            .as_str()
            .to_owned(),
        ControlRow::VehicleAutoCenter => match idx {
            0 => "off",
            1 => "auto (1.5s)",
            _ => "on",
        }
        .to_owned(),
        ControlRow::PromptStyle => mnk::PromptMode::ALL
            .get(idx)
            .copied()
            .unwrap_or_default()
            .as_str()
            .to_owned(),
        ControlRow::Bind(_) | ControlRow::ResetDefaults => String::new(),
    }
}

fn apply_control_choice(s: &mut State, row: ControlRow, idx: usize) {
    let file_label = |p: &std::path::Path| {
        p.file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("bindings.ini")
            .to_owned()
    };
    let res = match row {
        ControlRow::Pad(control) => {
            control.apply(idx);
            s.menu.note = Some("Applied for this session.".into());
            return;
        }
        ControlRow::AimSensitivity => {
            let v = AIM_SENS_STEPS[idx.min(AIM_SENS_STEPS.len() - 1)];
            mnk::set_aim_sensitivity(v).map(|p| format!("AimSensitivity -> {v:.4} ({})", file_label(&p)))
        }
        ControlRow::StickSensitivity => {
            let v = STICK_SENS_STEPS[idx.min(STICK_SENS_STEPS.len() - 1)];
            mnk::set_stick_sensitivity(v).map(|p| format!("Sensitivity -> {v:.3} ({})", file_label(&p)))
        }
        ControlRow::InvertY => {
            let on = idx != 0;
            mnk::set_invert_y(on).map(|p| {
                format!("InvertY -> {} ({})", if on { "on" } else { "off" }, file_label(&p))
            })
        }
        ControlRow::SprintMode => {
            let mode = mnk::SprintMode::ALL.get(idx).copied().unwrap_or_default();
            mnk::set_sprint_mode(mode)
                .map(|p| format!("SprintMode -> {} ({})", mode.as_str(), file_label(&p)))
        }
        ControlRow::KeyboardDriving => {
            let on = idx != 0;
            mnk::set_keyboard_driving(on).map(|p| {
                format!("KeyboardDriving -> {} ({})", if on { "on" } else { "off" }, file_label(&p))
            })
        }
        ControlRow::VehicleAutoCenter => {
            let mode = match idx {
                0 => AutoCenterMode::Off,
                1 => AutoCenterMode::Auto,
                _ => AutoCenterMode::On,
            };
            mnk::set_vehicle_auto_center_mode(mode)
                .map(|p| format!("VehicleAutoCenter -> {} ({})", mode.as_str(), file_label(&p)))
        }
        ControlRow::NativeActions => {
            let on = idx != 0;
            mnk::set_native_actions_enabled(on).map(|p| {
                format!("NativeActions -> {} ({})", if on { "on" } else { "off" }, file_label(&p))
            })
        }
        ControlRow::WheelWeaponSwitch => {
            let on = idx != 0;
            mnk::set_wheel_weapon_switch_enabled(on).map(|p| {
                format!(
                    "WheelWeaponSwitch -> {} ({})",
                    if on { "on" } else { "off" },
                    file_label(&p)
                )
            })
        }
        ControlRow::AutoPadLayout => {
            let on = idx != 0;
            mnk::set_auto_pad_layout(on).map(|p| {
                format!("AutoPadLayout -> {} ({})", if on { "on" } else { "off" }, file_label(&p))
            })
        }
        ControlRow::PromptStyle => {
            let mode = mnk::PromptMode::ALL.get(idx).copied().unwrap_or_default();
            mnk::set_prompt_mode(mode).map(|p| {
                format!("Prompts -> {} (next start, {})", mode.as_str(), file_label(&p))
            })
        }
        ControlRow::Bind(_) | ControlRow::ResetDefaults => return,
    };
    s.menu.note = Some(match res {
        Ok(msg) => msg,
        Err(e) => format!("Could not save bindings.ini ({e})."),
    });
}

fn act_on_controls(s: &mut State, act: u32) {
    let list = control_rows();
    let at = s.menu.cursor[CONTROLS_PAGE].min(list.len().saturating_sub(1));
    let Some(&row) = list.get(at) else { return };
    s.menu.note = None;

    if let Some(e) = s.menu.edit {
        let n = control_choice_count(row).max(1);
        if act & (UP | LEFT) != 0 {
            s.menu.edit = Some((e + n - 1) % n);
        } else if act & (DOWN | RIGHT) != 0 {
            s.menu.edit = Some((e + 1) % n);
        } else if act & CONFIRM != 0 {
            s.menu.edit = None;
            apply_control_choice(s, row, e);
        } else if act & BACK != 0 {
            s.menu.edit = None;
        }
        return;
    }

    if act & UP != 0 {
        s.menu.cursor[CONTROLS_PAGE] = (at + list.len() - 1) % list.len();
    } else if act & DOWN != 0 {
        s.menu.cursor[CONTROLS_PAGE] = (at + 1) % list.len();
    } else if act & (LEFT | PREV_PAGE) != 0 {
        s.menu.page = (s.menu.page + PAGE_COUNT - 1) % PAGE_COUNT;
    } else if act & (RIGHT | NEXT_PAGE) != 0 {
        s.menu.page = (s.menu.page + 1) % PAGE_COUNT;
    } else if act & CONFIRM != 0 {
        if !matches!(row, ControlRow::Pad(_)) && !mnk::enabled() {
            s.menu.note = Some("Mouse & Keyboard inactive (check Enabled=1 or bindings.ini syntax).".to_owned());
            return;
        }
        match row {
            ControlRow::Bind(i) => {
                s.menu.rebind = Some(Rebind { control_idx: i, wait_release: true, ignored: Vec::new() });
                return;
            }
            ControlRow::ResetDefaults => {
                s.menu.note = Some(match mnk::reset_defaults() {
                    Ok(p) => format!(
                        "Reset controls to defaults ({}).",
                        p.file_name().and_then(|n| n.to_str()).unwrap_or("bindings.ini")
                    ),
                    Err(e) => format!("Could not reset bindings.ini ({e})."),
                });
            }
            _ => s.menu.edit = Some(control_current_idx(row)),
        }
    } else if act & BACK != 0 {
        close(s);
        return;
    }

    let page = s.menu.page;
    let at = s.menu.cursor[page];
    let top = &mut s.menu.top[page];
    if at < *top {
        *top = at;
    } else if at >= *top + VISIBLE {
        *top = at + 1 - VISIBLE;
    }
}

fn act_on(s: &mut State, act: u32) {
    let page = s.menu.page;
    if page == CONTROLS_PAGE {
        act_on_controls(s, act);
        return;
    }
    let list = on_page(s, page);
    let at = s.menu.cursor[page].min(list.len().saturating_sub(1));
    let Some(&entry) = list.get(at) else { return };
    s.menu.note = None;
    if let Some(e) = s.menu.edit {
        let o = match entry {
            Entry::Visual(v) => return v.adjust(&mut s.menu, e, act),
            Entry::Saved(o) => o,
        };
        let def = s.opts[o].def;
        if def.target == Target::FirstPersonFov {
            fov::adjust(s, o, e, act);
            return;
        }
        if s.menu.vignette.controls(def.key) {
            if act & BACK != 0 {
                s.menu.vignette.cancel();
                s.menu.edit = None;
            } else if act & CONFIRM != 0 {
                s.menu.edit = None;
                change(s, o, pick(e));
            } else if act & DIRECTIONS != 0 {
                if !matches!(s.menu.vignette, Vignette::Preview(_)) {
                    s.menu.vignette = Vignette::Preview(Vignette::strength());
                }
                let n = def.choices.len() + 1;
                let next = (e + if act & (UP | LEFT) != 0 { n - 1 } else { 1 }) % n;
                s.menu.edit = Some(next);
                Vignette::apply(pick(next).map(|i| def.choices[i].value));
            }
            return;
        }
        let n = def.choices.len() + 1;
        if act & (UP | LEFT) != 0 {
            s.menu.edit = Some(step_choice(def, e, n - 1, n));
        } else if act & (DOWN | RIGHT) != 0 {
            s.menu.edit = Some(step_choice(def, e, 1, n));
        } else if act & CONFIRM != 0 {
            s.menu.edit = None;
            if !hidden(def, e) {
                change(s, o, pick(e));
            }
        } else if act & BACK != 0 {
            s.menu.edit = None;
        }
        return;
    }
    if act & UP != 0 {
        s.menu.cursor[page] = (at + list.len() - 1) % list.len();
    } else if act & DOWN != 0 {
        s.menu.cursor[page] = (at + 1) % list.len();
    } else if act & (LEFT | PREV_PAGE) != 0 {
        s.menu.page = (page + PAGE_COUNT - 1) % PAGE_COUNT;
    } else if act & (RIGHT | NEXT_PAGE) != 0 {
        s.menu.page = (page + 1) % PAGE_COUNT;
    } else if act & CONFIRM != 0 {
        let o = match entry {
            Entry::Visual(v) => {
                if let Some((key, _)) = v.locked() {
                    s.menu.note = Some(format!("Fixed by {key} in the environment."));
                } else {
                    s.menu.edit = Some(index(v.current(&s.menu)));
                }
                return;
            }
            Entry::Saved(o) => o,
        };
        let opt = &s.opts[o];
        if s.menu.vignette.controls(opt.def.key) && opt.env.is_some() {
            // An explicit launch override makes F10 edits session-only.
            let on = Vignette::strength() > 0.0;
            s.menu.edit = Some(index(
                opt.def.choices.iter().position(|c| (c.value > 0.0) == on),
            ));
            return;
        }
        match opt.def.env.filter(|_| opt.env.is_some()) {
            Some(var) => {
                s.menu.note = Some(format!(
                    "Fixed by {var} in the environment: not changed here."
                ))
            }
            None => {
                let opt = &s.opts[o];
                let current = index(opt.wanted);
                // A saved Native may have come from a different profile.
                // Open on the effective choice without overwriting the file.
                s.menu.edit = Some(if hidden(opt.def, current) {
                    index(opt.def.choices.iter().position(|c| c.text == "quality"))
                } else {
                    current
                });
            }
        }
    } else if act & BACK != 0 {
        close(s);
        return;
    }
    let page = s.menu.page;
    let at = s.menu.cursor[page];
    let top = &mut s.menu.top[page];
    if at < *top {
        *top = at;
    } else if at >= *top + VISIBLE {
        *top = at + 1 - VISIBLE;
    }
}

fn dof_enabled() -> bool {
    (picture().dof.expect("live depth of field").read)() > 0.0
}

impl super::Opt {
    // A frame reset rebuilds render targets but does not guarantee fresh GI
    // probe state. Keep the running tier through unrelated settings applies.
    // Use this policy for both saving and every menu indication of timing.
    fn menu_when(&self, live: bool) -> When {
        if self.def.key == "global_illumination_quality" {
            When::Start("changing GI during play can cause moving lights")
        } else if self.held().is_some() && self.trees_patched_next_start() {
            When::Start("trees above the title's own quality need a patch made at the start")
        } else {
            self.when(live)
        }
    }

    /// The file's number, where it has one.
    fn saved(&self) -> Option<f64> {
        self.wanted.map(|i| self.def.choices[i].value)
    }

    /// The number the title gets in place of the saved one, where the layer holds it.
    fn held(&self) -> Option<f64> {
        let saved = self.saved().filter(|_| self.def.target.in_block() && self.env.is_none())?;
        super::effective_block_value(self.def.key, Some(saved), self.title).filter(|v| (v - saved).abs() > 1e-4)
    }

    /// [`super::trees_asked`] is true at the next start by this option.
    fn trees_patched_next_start(&self) -> bool {
        matches!(self.def.key, "tree_quality" | "imposter_quality")
            && self.saved().is_some_and(|v| v >= super::TREES_ABOVE)
    }

    /// [`Opt::held`] where the next start does not change it. The global
    /// illumination says it in [`Opt::running_text`].
    fn held_for_good(&self) -> Option<f64> {
        self.held().filter(|_| self.def.key != "global_illumination_quality" && !self.trees_patched_next_start())
    }

    fn running_text(&self) -> String {
        // A saved Ultra is held at High unless explicitly enabled at launch.
        if self.def.key == "global_illumination_quality"
            && let Some(tier) = super::effective_block_value(self.def.key, self.written(), self.title)
        {
            return self.number(tier);
        }
        self.text(self.running)
    }
}

/// The file's value of option `o` becomes `to`: written to the file at
/// once, and given to the title at once or at the next start.
fn change(s: &mut State, o: usize, to: Pick) {
    let opt = &mut s.opts[o];
    let vignette = s.menu.vignette.controls(opt.def.key);
    if vignette && (opt.env.is_some() || opt.wanted == to) {
        Vignette::apply(to.map(|i| opt.def.choices[i].value));
        s.menu.vignette = Vignette::Live;
        return;
    }
    let dof = picture().dof.filter(|_| opt.def.key == "depth_of_field");
    if opt.wanted == to {
        // The launch override may differ from the saved explicit choice.
        if let Some(dof) = dof {
            (dof.write)(to.map(|i| opt.def.choices[i].value));
        }
        return;
    }
    let (was, def) = (opt.text(opt.wanted), opt.def);
    let text = to.map_or("default", |i| def.choices[i].text);
    if let Err(e) = save_choice(&s.path, &mut s.file, def, text) {
        // Restore live previews on a failed save so retry stays possible.
        s.menu.vignette.cancel();
        if def.target == Target::FirstPersonFov {
            super::ours(def.target, opt.written());
        }
        s.menu.note = Some("Could not save settings.ini. Check file access and try again.".into());
        tracing::warn!(path = %s.path.display(), %e, "settings: menu choice not saved");
        return;
    }
    opt.wanted = to;
    let saved = format!("written to {}", s.path.display());
    let when = match (dof, opt.menu_when(s.live)) {
        _ if vignette => {
            opt.running = to;
            Vignette::apply(opt.written());
            s.menu.vignette = Vignette::Live;
            "at once, by the live vignette switch".to_owned()
        }
        // The saved setting still controls translation on the next launch.
        // Change only the draw/dispatch switch now, leaving the shader cache
        // and the record of which shaders were stripped at startup alone.
        (Some(dof), _) => {
            (dof.write)(to.map(|i| def.choices[i].value));
            "at once, by the live depth of field switch".to_owned()
        }
        (None, w @ (When::Now | When::Reset)) if !def.target.in_block() => {
            opt.running = to;
            super::ours(def.target, to.map(|i| def.choices[i].value));
            if w == When::Now { "at once, by the layer" } else { "at the title's frame reset, which the layer asks for" }
                .to_owned()
        }
        (None, w @ (When::Now | When::Reset)) => {
            opt.queued = Some(to);
            QUEUED.store(true, std::sync::atomic::Ordering::Release);
            if w == When::Now { "at once" } else { "at once, by the title's frame reset" }.to_owned()
        }
        (None, When::Start(why)) => format!("at the next start ({why})"),
    };
    let when = opt.held_for_good().map_or(when, |v| format!("held at {}", opt.number(v)));
    println!(
        "settings       menu: {} {} -> {}, {when}; {saved}",
        def.key,
        was,
        opt.text(to)
    );
    if def.target == Target::Upscaler && opt.running == to {
        super::upscaler_changed(&mut s.opts);
    }
}

fn wrap(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    for word in text.split_whitespace() {
        let line = lines.last_mut().expect("one line at least");
        if !line.is_empty() && line.len() + 1 + word.len() > width {
            lines.push(word.to_owned());
        } else {
            if !line.is_empty() {
                line.push(' ');
            }
            line.push_str(word);
        }
    }
    lines
}

fn span(column: u16, text: impl Into<String>, tone: Tone) -> Span {
    Span { column, text: text.into(), tone }
}

fn row(band: Band, spans: Vec<Span>) -> Row {
    Row { band, spans }
}

fn rule() -> Row {
    row(Band::Rule, Vec::new())
}

fn when_text(when: When) -> (&'static str, Tone) {
    match when {
        When::Now => ("now", Tone::Now),
        When::Reset => ("now, resets", Tone::Now),
        When::Start(_) => ("next start", Tone::Later),
    }
}

fn title_bar(page: usize) -> Row {
    let mut title = vec![span(1, "Settings", Tone::Heading)];
    // Reserve two bracket columns per tab and one space after each.
    let mut column = COLUMNS - PAGE_NAMES.iter().map(|name| name.len() as u16 + 3).sum::<u16>();
    for (i, name) in PAGE_NAMES.iter().enumerate() {
        let tone = if i == page { Tone::Value } else { Tone::Dim };
        let text = if i == page {
            format!("[{name}]")
        } else {
            format!(" {name} ")
        };
        let width = text.len() as u16 + 1;
        title.push(span(column, text, tone));
        column += width;
    }
    row(Band::Title, title)
}

/// Where the `Limiter:` row's text starts: after its label, the text has
/// [`advisor::SUMMARY_MOST`] columns.
const LIMITER_AT: u16 = 10;

/// What limits the frame rate now (`larp_gpu::overlay::advisor`), under
/// the title on every page, so opening F10 says what to change.
fn limiter_row() -> Row {
    let (text, tone) = advisor::limiter();
    row(Band::Plain, vec![span(1, "Limiter:", Tone::Dim), span(LIMITER_AT, text, tone)])
}

fn control_row_view(r: ControlRow) -> (&'static str, String, &'static str, &'static str) {
    match r {
        ControlRow::Pad(control) => {
            let (label, help) = match control {
                PadControl::XboxLed => (
                    "Other controllers LED",
                    "Auto runs Xbox Guide and GameSir/PadLights RGB when no DualSense is detected. Dynamic/color overrides always run.",
                ),
                PadControl::Lightbar => (
                    "PlayStation light bar",
                    "Dynamic follows game effects. Launch default restores the original light bar setting.",
                ),
                PadControl::TriggerStrength => (
                    "DualSense trigger strength",
                    "Change resistance and vibration on adaptive triggers. Requires DualSense trigger effects.",
                ),
            };
            (
                label,
                control.choices()[control.current()].into(),
                "now",
                help,
            )
        }
        ControlRow::AimSensitivity => (
            "Aim sensitivity",
            format!("{:.4}", mnk::aim_sensitivity()),
            "now",
            "1:1 native mouse sensitivity (rad/count). Hotkeys: [ / ] adjust live.",
        ),
        ControlRow::StickSensitivity => (
            "Stick sensitivity",
            format!("{:.3}", mnk::stick_sensitivity()),
            "now",
            "Mouse-to-right-stick speed (used on weapon wheel and Alt RightStickMouse).",
        ),
        ControlRow::InvertY => (
            "Invert Y",
            if mnk::invert_y() { "on" } else { "off" }.to_owned(),
            "now",
            "Invert vertical 1:1 mouse aiming.",
        ),
        ControlRow::SprintMode => (
            "Sprint mode",
            mnk::sprint_mode().as_str().to_owned(),
            "now",
            "Optional Auto-Sprint mode: tap (auto-tap A), holda (hold A), click/hold (LS for Standard FPS).",
        ),
        ControlRow::KeyboardDriving => (
            "Keyboard driving",
            if mnk::keyboard_driving_setting() { "on" } else { "off" }.to_owned(),
            "now",
            "W/S gas/brake or throttle, Shift/Ctrl lean or pitch, Space handbrake/boat jump, Q/E yaw, G gear. F5 toggles.",
        ),
        ControlRow::VehicleAutoCenter => (
            "Vehicle auto-center",
            match mnk::vehicle_auto_center_mode() {
                AutoCenterMode::Off => "off",
                AutoCenterMode::Auto => "auto (1.5s)",
                AutoCenterMode::On => "on",
            }
            .to_owned(),
            if crate::vehicle::auto_center_hook_active() { "now" } else { "next start" },
            "Vehicle follow camera: auto (1.5s mouse hold), off (never), or on (stock). F8 cycles live.",
        ),
        ControlRow::NativeActions => (
            "Native PC actions",
            if mnk::native_actions_enabled() { "on" } else { "off" }.to_owned(),
            "now",
            "Direct PC native controls: wheel weapon switch, H headlights, G quick-throw, X shoulder, Ctrl dive, RMB car aim.",
        ),
        ControlRow::WheelWeaponSwitch => (
            "Wheel weapon switch",
            if mnk::wheel_weapon_switch_enabled() { "on" } else { "off" }.to_owned(),
            "now",
            "Scroll wheel cycles weapons on foot and items inside Weapon Wheel (Map zoom and Menus unaffected).",
        ),
        ControlRow::AutoPadLayout => (
            "Automatic controller layout",
            if mnk::auto_pad_layout_enabled() { "on" } else { "off" }.to_owned(),
            "now",
            "Adapt on-foot keys to the controller layout. Turn off to send the buttons you mapped.",
        ),
        ControlRow::PromptStyle => (
            "Button prompts",
            mnk::prompt_mode().as_str().to_owned(),
            "next start",
            "On-screen icon style: auto (PC key caps with bindings.ini), keys, xbox, or playstation.",
        ),
        ControlRow::Bind(i) => {
            let m = mnk::CONTROLS[i];
            (m.label, mnk::format_binding(m.key), "rebind", m.about)
        }
        ControlRow::ResetDefaults => (
            "Reset controls to defaults",
            "press Enter".to_owned(),
            "now",
            "Restore all default Mouse & Keyboard settings and bindings in bindings.ini.",
        ),
    }
}

fn show_controls(s: &State) {
    let list = control_rows();
    let at = s.menu.cursor[CONTROLS_PAGE].min(list.len().saturating_sub(1));
    let top = s.menu.top[CONTROLS_PAGE];
    let mut rows = Vec::new();
    rows.push(title_bar(CONTROLS_PAGE));
    rows.push(limiter_row());
    rows.push(row(
        Band::Plain,
        vec![
            span(
                1,
                "Controller and mouse & keyboard (use Classic for bindings).",
                Tone::Dim,
            ),
            span(WHEN_AT + 6, format!("{}/{}", at + 1, list.len()), Tone::Dim),
        ],
    ));
    rows.push(rule());

    for slot in 0..VISIBLE {
        let Some(&item) = list.get(top + slot) else {
            rows.push(row(Band::Plain, Vec::new()));
            continue;
        };
        let selected = top + slot == at;
        let (label, value, when, _) = control_row_view(item);
        let label_tone = if selected { Tone::Heading } else { Tone::Text };
        let when_tone = match when {
            "next start" => Tone::Later,
            "rebind" => Tone::Dim,
            _ => Tone::Now,
        };
        let mut spans = vec![span(LABEL_AT, label, label_tone)];
        if selected && s.menu.rebind.is_some() {
            spans.push(span(VALUE_AT, "[ Press key... ]", Tone::Later));
            spans.push(span(WHEN_AT, "listening", Tone::Later));
        } else if let Some(e) = s.menu.edit.filter(|_| selected) {
            spans.push(span(VALUE_AT, format!("< {} >", control_choice_text(item, e)), Tone::Value));
            spans.push(span(WHEN_AT, when, when_tone));
        } else {
            spans.push(span(VALUE_AT, value, Tone::Value));
            spans.push(span(WHEN_AT, when, when_tone));
        }
        rows.push(row(if selected { Band::Selected } else { Band::Plain }, spans));
    }

    rows.push(rule());
    let about_text = list.get(at).map_or("", |&item| control_row_view(item).3);
    let mut about = wrap(about_text, (COLUMNS - 2) as usize);
    about.resize(ABOUT_ROWS, String::new());
    for line in about.into_iter().take(ABOUT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Text)]));
    }

    let effect_text = if s.menu.rebind.is_some() {
        "Press any keyboard key or Mouse1..Mouse5 to bind. Esc cancels; Delete clears.".to_owned()
    } else if matches!(list.get(at), Some(ControlRow::Pad(_))) {
        "Confirm to apply for this session. Launch settings are unchanged.".to_owned()
    } else if let Some(ControlRow::Bind(i)) = list.get(at).copied() {
        format!("Default: {}. Applies immediately and saves to bindings.ini.", mnk::CONTROLS[i].default_text)
    } else {
        "Applies immediately and saves to bindings.ini. Hotkeys: F5 on-foot, F6 cursor, F8 auto-center, [/] sens.".to_owned()
    };
    let mut effect = wrap(&effect_text, (COLUMNS - 2) as usize);
    effect.resize(EFFECT_ROWS, String::new());
    for line in effect.into_iter().take(EFFECT_ROWS) {
        rows.push(row(
            Band::Plain,
            vec![span(1, line, if s.menu.rebind.is_some() { Tone::Later } else { Tone::Now })],
        ));
    }

    let status = s.menu.note.clone().unwrap_or_else(|| match mnk::bindings_path() {
        _ if matches!(list.get(at), Some(ControlRow::Pad(_))) => String::new(),
        Some(p) => format!("File: {}", p.display()),
        None => "Inactive: Mouse & Keyboard disabled (LARP_MNK=0, Enabled=0, or invalid bindings.ini).".to_owned(),
    });
    let max_status = (COLUMNS - 2) as usize;
    let status = if status.chars().count() > max_status {
        let tail: String = status
            .chars()
            .rev()
            .take(max_status - 3)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        format!("...{tail}")
    } else {
        status
    };
    rows.push(row(Band::Plain, vec![span(1, status, Tone::Later)]));
    rows.push(rule());
    let hints = if s.menu.rebind.is_some() {
        "Press key or Mouse1-5   Esc cancel   Delete clear"
    } else if s.menu.edit.is_some() {
        "Left/Right choose   A/Enter set   B/Esc cancel"
    } else {
        "Up/Down move  Left/Right tab  Enter edit/rebind  Esc close  F10 hide"
    };
    rows.push(row(Band::Plain, vec![span(1, hints, Tone::Dim)]));
    overlay::show(Panel { columns: COLUMNS, rows });
}

impl Visual {
    fn row(self, menu: &Menu, selected: bool) -> Row {
        let label = span(
            LABEL_AT,
            self.details().0,
            if selected { Tone::Heading } else { Tone::Text },
        );
        let (value, when) = if let Some((_, text)) = self.locked() {
            (
                span(VALUE_AT, text, Tone::Fixed),
                span(WHEN_AT, "environment", Tone::Fixed),
            )
        } else {
            let edit = menu.edit.filter(|_| selected);
            let text = self.text(menu, edit);
            let value = if edit.is_some() {
                format!("< {text} >")
            } else {
                text
            };
            let timing = match self {
                Self::RrMode => span(WHEN_AT, "now, resets", Tone::Now),
                Self::Peak | Self::Mapper | Self::Brightness if !larp_gpu::hdr::hdr_active() => {
                    span(WHEN_AT, "HDR only", Tone::Dim)
                }
                _ => span(WHEN_AT, "now", Tone::Now),
            };
            (span(VALUE_AT, value, Tone::Value), timing)
        };
        row(
            if selected {
                Band::Selected
            } else {
                Band::Plain
            },
            vec![label, value, when],
        )
    }

    fn inspector(self) -> (String, Tone, String) {
        if let Some((key, text)) = self.locked() {
            return (
                format!("Fixed by {key}={text} at launch."),
                Tone::Fixed,
                larp_gpu::rr::status(),
            );
        }
        let (effect, status) = match self {
            Self::RrMode => (
                "Applies this session at the next DLSS frame reset when RR is active.",
                larp_gpu::rr::status(),
            ),
            Self::RrPreset => (
                "Applies this session on the next RR dispatch.",
                larp_gpu::rr::status(),
            ),
            Self::Exposure => (
                "Preview live. Confirm to keep this exposure for this session.",
                String::new(),
            ),
            Self::Peak | Self::Mapper | Self::Brightness if !larp_gpu::hdr::hdr_active() => {
                return (
                    "Requires HDR10 output and tone mapping enabled at launch.".into(),
                    Tone::Dim,
                    "HDR10 is inactive.".into(),
                );
            }
            Self::Peak | Self::Mapper | Self::Brightness => (
                "Preview live. Confirm to keep this setting for this session.",
                larp_gpu::hdr::status(),
            ),
        };
        (effect.into(), Tone::Now, status)
    }
}

/// The panel for the menu as it stands, shown from the next present.
fn show(s: &mut State) {
    let page = s.menu.page;
    s.menu.limiter_seen = advisor::generation();
    let mut previous = s.menu.slider.take();
    if page == CONTROLS_PAGE {
        show_controls(s);
        return;
    }
    let list = on_page(s, page);
    let at = s.menu.cursor[page].min(list.len().saturating_sub(1));
    let top = s.menu.top[page];
    let mut rows = Vec::new();
    rows.push(title_bar(page));
    rows.push(limiter_row());
    let about_page = match page {
        PICTURE_PAGE => "Display, performance, upscaling, and world density.",
        HDR_FX_PAGE => "HDR, camera, screen effects, and overlay options.",
        UNTESTED_PAGE => "Read by the title; their effect on this host is not known.",
        _ => unreachable!("Controls has its own panel"),
    };
    rows.push(row(
        Band::Plain,
        vec![
            span(1, about_page, Tone::Dim),
            span(WHEN_AT + 6, format!("{}/{}", at + 1, list.len()), Tone::Dim),
        ],
    ));
    rows.push(rule());
    for slot in 0..VISIBLE {
        let selected = top + slot == at;
        let o = match list.get(top + slot) {
            Some(Entry::Saved(o)) => *o,
            Some(Entry::Visual(v)) => {
                rows.push(v.row(&s.menu, selected));
                continue;
            }
            None => {
                rows.push(row(Band::Plain, Vec::new()));
                continue;
            }
        };
        let opt = &s.opts[o];
        if opt.def.target == Target::FirstPersonFov {
            let edit = s.menu.edit.filter(|_| selected);
            rows.push(fov::row(opt, selected, edit));
            if selected || s.menu.edit.is_none() {
                s.menu.slider = Some(previous.take().unwrap_or_else(|| fov::Slider::new(top + slot, o)));
            }
            continue;
        }
        let label_tone = if selected { Tone::Heading } else { Tone::Text };
        let vignette = s.menu.vignette.controls(opt.def.key);
        let label = if vignette {
            "Vignette (Dark Edges)"
        } else {
            opt.def.label
        };
        let mut spans = vec![span(LABEL_AT, label, label_tone)];
        match (&opt.env, s.menu.edit.filter(|_| selected)) {
            (_, edit) if vignette => {
                let state = if Vignette::strength() > 0.0 {
                    "on"
                } else {
                    "off"
                };
                let text = match edit {
                    Some(0) => format!("< default ({state}) >"),
                    Some(e) => format!("< {} >", opt.text(pick(e))),
                    None if opt.wanted.is_none() && opt.env.is_none() => {
                        format!("default ({state})")
                    }
                    None => state.to_owned(),
                };
                spans.push(span(VALUE_AT, text, Tone::Value));
                spans.push(span(WHEN_AT, "now", Tone::Now));
            }
            (Some((text, _)), _) => {
                spans.push(span(VALUE_AT, text.clone(), Tone::Fixed));
                spans.push(span(WHEN_AT, "environment", Tone::Fixed));
            }
            (None, edit) if opt.def.key == "depth_of_field" && picture().dof.is_some() => {
                let text = if let Some(e) = edit {
                    format!("< {} >", opt.text(pick(e)))
                } else {
                    let state = if dof_enabled() { "on" } else { "off" };
                    if opt.wanted.is_none() {
                        format!("default ({state})")
                    } else {
                        state.to_owned()
                    }
                };
                spans.push(span(VALUE_AT, text, Tone::Value));
                spans.push(span(WHEN_AT, "now", Tone::Now));
            }
            (None, Some(e)) => {
                spans.push(span(
                    VALUE_AT,
                    format!("< {} >", opt.text(pick(e))),
                    Tone::Value,
                ));
                let (w, t) = when_text(opt.menu_when(s.live));
                spans.push(span(WHEN_AT, w, t));
            }
            (None, None) => {
                spans.push(span(VALUE_AT, opt.text(opt.wanted), Tone::Value));
                let (w, t) = match opt.held_for_good() {
                    Some(v) => (format!("held at {}", opt.number(v)), Tone::Fixed),
                    None => {
                        let (w, t) = when_text(opt.menu_when(s.live));
                        (w.to_owned(), t)
                    }
                };
                spans.push(span(WHEN_AT, w, t));
            }
        }
        rows.push(row(
            if selected {
                Band::Selected
            } else {
                Band::Plain
            },
            spans,
        ));
    }
    rows.push(rule());
    let (selected, visual, description) = match list.get(at) {
        Some(Entry::Saved(i)) if s.menu.vignette.controls(s.opts[*i].def.key) => (
            Some(&s.opts[*i]),
            None,
            "Darken the corners in SDR and HDR. The screen gradient and aim vignette have separate controls.",
        ),
        Some(Entry::Saved(i)) => (Some(&s.opts[*i]), None, s.opts[*i].def.about),
        Some(Entry::Visual(v)) => (None, Some(*v), v.details().1),
        None => (None, None, ""),
    };
    let mut about = wrap(description, (COLUMNS - 2) as usize);
    about.resize(ABOUT_ROWS, String::new());
    for line in about.into_iter().take(ABOUT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, Tone::Text)]));
    }
    let (effect, effect_tone, state_line) = match selected {
        Some(o) => match (&o.env, o.def.env) {
            _ if s.menu.vignette.controls(o.def.key) => {
                let help = if o.env.is_some() {
                    "Preview live. LARP_VIGNETTE sets the launch value. Changes last for this session."
                } else {
                    "Preview live. Confirm to save to settings.ini."
                };
                (help.into(), Tone::Now, String::new())
            }
            (Some((text, _)), Some(var)) => (
                format!("Fixed by {var}={text} in the environment; the file's value is not used."),
                Tone::Fixed,
                if o.def.target == Target::UpscalerScale {
                    super::ours_status(o.def)
                } else {
                    String::new()
                },
            ),
            _ if o.def.key == "depth_of_field" && picture().dof.is_some() => {
                let status = if o.written() == Some(0.0) && dof_enabled() {
                    "Started with blur stripped. Restart with depth of field on to restore it."
                } else {
                    "Off skips the depth of field blur passes."
                };
                ("Applies now and saves to settings.ini. Launch overrides still take priority.".into(), Tone::Now, status.into())
            }
            _ if let Some(v) = o.held_for_good() => (
                format!("Saved, but the title gets {}: the layer holds this option for a known problem. The log says which.", o.number(v)),
                Tone::Fixed,
                super::ours_status(o.def),
            ),
            _ => {
                let when = o.menu_when(s.live);
                let tone = if matches!(when, When::Now | When::Reset) {
                    Tone::Now
                } else {
                    Tone::Later
                };
                let running = if o.wanted != o.running && !matches!(when, When::Now | When::Reset) {
                    format!("This run: {}.", o.running_text())
                } else {
                    super::ours_status(o.def)
                };
                (file::when(when), tone, running)
            }
        },
        None => visual.map_or_else(|| (String::new(), Tone::Dim, String::new()), Visual::inspector),
    };
    let mut effect = wrap(&effect, (COLUMNS - 2) as usize);
    effect.resize(EFFECT_ROWS, String::new());
    for line in effect.into_iter().take(EFFECT_ROWS) {
        rows.push(row(Band::Plain, vec![span(1, line, effect_tone)]));
    }
    let line = s.menu.note.clone().unwrap_or(state_line);
    rows.push(row(Band::Plain, vec![span(1, line, Tone::Later)]));
    if s.menu.note.is_none() && s.manager.is_none() && selected.is_some_and(|o| o.def.target.in_block()) {
        let last = rows.len() - 1;
        rows[last] = row(
            Band::Plain,
            vec![span(
                1,
                "No hooks for this build: the title's settings are not changed.",
                Tone::Fixed,
            )],
        );
    }
    rows.push(rule());
    let live_preview = matches!(
        visual,
        Some(Visual::Exposure | Visual::Peak | Visual::Mapper | Visual::Brightness)
    ) || selected.is_some_and(|o| s.menu.vignette.controls(o.def.key));
    let hints = if s.menu.edit.is_some() && live_preview {
        "Left/Right preview   A/Enter keep   B/Esc cancel"
    } else if s.menu.edit.is_some()
        && selected.is_some_and(|o| o.def.target == Target::FirstPersonFov)
    {
        "Left/Right adjust   Down reset   A/Enter save   B/Esc cancel"
    } else if s.menu.edit.is_some() {
        "Left/Right choose   A/Enter set   B/Esc cancel"
    } else {
        "Up/Down move   Left/Right page   A/Enter change   B/Esc close   F10 hide"
    };
    rows.push(row(Band::Plain, vec![span(1, hints, Tone::Dim)]));
    overlay::show(Panel {
        columns: COLUMNS,
        rows,
    });
}

#[cfg(test)]
mod tests;
