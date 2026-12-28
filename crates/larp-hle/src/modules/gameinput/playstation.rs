// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
//! PlayStation pads read straight from HID: the PS4's DualShock 4 (both
//! revisions and Sony's wireless adapter) and the PS5's DualSense and
//! DualSense Edge. They are not XInput devices, so without a remapper (Steam
//! Input, DS4Windows) XInput never lists them. Reports can be USB or
//! Bluetooth. A scan thread looks for new pads every [`SCAN`]; each pad has a
//! reader thread that keeps its latest state until the pad goes away, and
//! sends the pad the motor speeds the title last asked for. Auto samples
//! HID beside host pads. New HID button and trigger presses wait up to
//! two polls for a host translation. Sticks and a lone HID pad stay live.
//!
//! Unset, `LARP_DS_TRIGGERS` defaults to on when a PlayStation controller is
//! detected (forwarding the title's PS5 adaptive-trigger effects, R2
//! vehicle notch and PS5 rumble curve); set `0` to turn them off.
//!
//! The DualShock 4 reading and the rumble reports (both pads, with the CRC
//! that Bluetooth output reports carry) are ported from
//! FrancescoGelosoEterea/VIscosity, commit d8db7a0 (`gameinput/hid.rs`, by
//! marquezini), GPL-3.0 like this crate. Its report layouts are the ones
//! Linux's `hid-playstation` and `hid-sony` drivers read and write. This
//! reader opens Sony's pads only; other HID pads are [`super::generic`]'s.

use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y, xbox_led,
};

const SONY: u16 = 0x054C;
/// The DualShock 4 wireless adapter: a USB device that sends the USB
/// reports of the pad paired with it, and reports while no pad is.
const DONGLE: u16 = 0x0BA0;

/// The pads we read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Sony {
    DualShock4,
    DualSense,
}

impl Sony {
    /// The pad with this vendor and product id, `None` for anything else.
    pub(super) fn of(vendor: u16, product: u16) -> Option<Sony> {
        match (vendor, product) {
            // Both revisions, and the wireless adapter.
            (SONY, 0x05C4 | 0x09CC | DONGLE) => Some(Sony::DualShock4),
            // DualSense and DualSense Edge.
            (SONY, 0x0CE6 | 0x0DF2) => Some(Sony::DualSense),
            _ => None,
        }
    }

    /// The calibration feature report: asking for it switches a pad on
    /// Bluetooth from its short reports to the full ones.
    fn full_reports_feature(self) -> u8 {
        match self {
            Sony::DualShock4 => 0x02,
            Sony::DualSense => 0x05,
        }
    }

    /// The feature report with the pad's Bluetooth address at 1..7: the
    /// DualSense's on both transports, the DualShock 4's over USB only.
    fn pairing_feature(self) -> u8 {
        match self {
            Sony::DualShock4 => 0x12,
            Sony::DualSense => 0x09,
        }
    }

    fn name(self) -> &'static str {
        match self {
            Sony::DualShock4 => "DualShock 4",
            Sony::DualSense => "DualSense",
        }
    }
}

/// One DualSense adaptive-trigger effect: the eleven bytes Sony's output
/// report carries (mode, then ten parameters).
pub(super) type Trigger = [u8; 11];

/// The latest effect on each trigger. Zero mode means no active effect.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Triggers {
    pub left: Trigger,
    pub right: Trigger,
}

/// Real adaptive-trigger & lightbar presets as the title's PlayStation version sets them
/// (its control settings), for the 1.0.2.1 build.
pub(super) mod title_presets {
    use super::{Trigger, encode_multi_position};

    /// 10-zone `Strength` curves (`0` = disabled, `1..=8` = resistance level).
    pub const RIFLE_SHOTGUN_SNIPER: [u8; 10] = [1, 1, 1, 1, 1, 1, 1, 2, 2, 1];
    pub const VEH_BRAKE_HEAVY: [u8; 10] = [0, 0, 0, 2, 3, 5, 5, 3, 2, 2];

    /// Lightbar RGB colors from `<Category>lightEffects</Category>`.
    pub const LIGHTBAR_MAGENTA: [u8; 3] = [0xF3, 0x30, 0xD9];
    pub const LIGHTBAR_RED: [u8; 3] = [0xFF, 0x00, 0x00];
    pub const LIGHTBAR_AMBER: [u8; 3] = [0x94, 0x4F, 0x00];
    pub const LIGHTBAR_WHITE: [u8; 3] = [0xFF, 0xFF, 0xFF];

    pub fn resistance(strengths: [u8; 10]) -> Trigger {
        encode_multi_position(0x21, strengths, 0)
    }
}

/// `LARP_DS_TRIGGERS` parsed setting (whitespace-trimmed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TriggerSetting {
    Off,
    Auto,
    ForceOn,
    Test,
    Demo,
}

fn parse_trigger_setting(raw: Option<&str>) -> TriggerSetting {
    let Some(val) = raw.map(str::trim) else {
        return TriggerSetting::Auto;
    };
    if val.is_empty() {
        return TriggerSetting::Auto;
    }
    if val == "0"
        || val.eq_ignore_ascii_case("off")
        || val.eq_ignore_ascii_case("false")
        || val.eq_ignore_ascii_case("no")
    {
        return TriggerSetting::Off;
    }
    match val {
        "1" => TriggerSetting::ForceOn,
        "2" => TriggerSetting::Test,
        "3" => TriggerSetting::Demo,
        _ if val.eq_ignore_ascii_case("on")
            || val.eq_ignore_ascii_case("true")
            || val.eq_ignore_ascii_case("yes") =>
        {
            TriggerSetting::ForceOn
        }
        _ => TriggerSetting::Auto,
    }
}

fn trigger_setting() -> TriggerSetting {
    static SETTING: std::sync::LazyLock<TriggerSetting> = std::sync::LazyLock::new(|| {
        parse_trigger_setting(std::env::var("LARP_DS_TRIGGERS").ok().as_deref())
    });
    *SETTING
}

/// Trimmed boolean flag parser (`1`/`on`/`true`/`yes`).
pub(super) fn parse_flag(raw: Option<&str>) -> bool {
    raw.map(str::trim).is_some_and(|v| {
        v == "1"
            || v.eq_ignore_ascii_case("on")
            || v.eq_ignore_ascii_case("true")
            || v.eq_ignore_ascii_case("yes")
    })
}

pub(super) fn env_flag(name: &str) -> bool {
    parse_flag(std::env::var(name).ok().as_deref())
}

/// Whether a PlayStation pad is currently connected (initialized from
/// [`present`] at startup and updated dynamically by the HID scan/reader
/// threads when pads connect or disconnect after launch).
static CONNECTED_NOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set when the process is exiting so every open pad sends a trigger release
/// (`0x05`) and motor stop `(0, 0)` before termination.
static RELEASING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Whether the startup trigger/notch/rumble hooks should be placed (active
/// immediately if a pad is present or forced on, otherwise in standby until a
/// PlayStation pad connects). `false` when `LARP_DS_TRIGGERS=0`, or in auto
/// mode when `LARP_DUALSENSE=0`.
pub(super) fn hooks_enabled() -> bool {
    match trigger_setting() {
        TriggerSetting::Off => false,
        TriggerSetting::ForceOn | TriggerSetting::Test | TriggerSetting::Demo => true,
        TriggerSetting::Auto => {
            mode() != Mode::Off
        }
    }
}

/// `LARP_DS_TRIGGERS=0`: disable adaptive triggers, R2 notch and PS5 rumble curve.
/// `LARP_DS_TRIGGERS=1`: forward the title's DualSense effects & trigger rumble (default when a PlayStation controller is connected, including pads connected after launch).
/// `LARP_DS_TRIGGERS=2`: fixed strong feedback test on both triggers.
/// `LARP_DS_TRIGGERS=3`: the title's PlayStation preset demo (left = brake curve, right = rifle break).
pub(super) fn enabled() -> bool {
    use std::sync::atomic::Ordering;
    match trigger_setting() {
        TriggerSetting::Off => false,
        TriggerSetting::ForceOn | TriggerSetting::Test | TriggerSetting::Demo => true,
        TriggerSetting::Auto => {
            mode() != Mode::Off && CONNECTED_NOW.load(Ordering::Acquire)
        }
    }
}

fn sync_active_hooks() {
    let active = enabled();
    larp_loader::vehicle_notch::set_active(active);
    larp_loader::ps5_rumble::set_active(active);
}

pub(super) fn clear_triggers() {
    *HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Triggers::default();
    *LEVELS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Triggers::default();
}

fn clear_effects() {
    clear_triggers();
    xbox_led::title(None);
}

pub(super) fn parse_lightbar_color(raw: &str) -> Option<[u8; 3]> {
    let s = raw.trim();
    if s.eq_ignore_ascii_case("off") {
        return Some([0, 0, 0]);
    }
    if s.eq_ignore_ascii_case("blue") {
        return Some(LIGHTBAR_DEFAULT);
    }
    if s.eq_ignore_ascii_case("red") {
        return Some(title_presets::LIGHTBAR_RED);
    }
    if s.eq_ignore_ascii_case("amber") || s.eq_ignore_ascii_case("orange") {
        return Some(title_presets::LIGHTBAR_AMBER);
    }
    if s.eq_ignore_ascii_case("magenta")
        || s.eq_ignore_ascii_case("pink")
        || s.eq_ignore_ascii_case("tequila")
    {
        return Some(title_presets::LIGHTBAR_MAGENTA);
    }
    if s.eq_ignore_ascii_case("white") {
        return Some(title_presets::LIGHTBAR_WHITE);
    }
    let hex = s.strip_prefix('#').unwrap_or(s);
    if hex.len() != 6 || !hex.is_ascii() {
        return None;
    }
    let r = u8::from_str_radix(&hex[0..2], 16).ok()?;
    let g = u8::from_str_radix(&hex[2..4], 16).ok()?;
    let b = u8::from_str_radix(&hex[4..6], 16).ok()?;
    Some([r, g, b])
}

/// A strong vibration on both triggers: full force on every zone. It stays
/// until the process ends, so a pad that takes it is easy to tell from one
/// that does not.
fn test_effect() -> Triggers {
    Triggers {
        left: zone_effect(0x21, 7, 0),
        right: zone_effect(0x21, 7, 0),
    }
}

/// Sends real the title's own PlayStation presets (left = heavy brake curve, right = rifle break).
fn title_demo_effect() -> Triggers {
    Triggers {
        left: title_presets::resistance(title_presets::VEH_BRAKE_HEAVY),
        right: title_presets::resistance(title_presets::RIFLE_SHOTGUN_SNIPER),
    }
}

/// Cleanly disables an adaptive trigger motor (DualSense mode `0x05`).
pub(super) const fn effect_off() -> Trigger {
    [0x05, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
}

/// Encodes a 10-zone `Strength` array (`0` = zone inactive, `1..=8` = force)
/// into DualSense's 11-byte multi-position payload (`0x21` Feedback,
/// `0x25` Weapon, or `0x26` Vibration with `frequency_hz` at byte 9).
pub(super) fn encode_multi_position(mode: u8, strengths: [u8; 10], frequency_hz: u8) -> Trigger {
    let mut effect = [0u8; 11];
    let mut mask = 0u16;
    let mut packed = 0u32;
    for (zone, &strength) in strengths.iter().enumerate() {
        if strength == 0 {
            continue;
        }
        mask |= 1u16 << zone;
        let force = u32::from(strength.min(8) - 1);
        packed |= force << (3 * zone);
    }
    if mask == 0 {
        return effect_off();
    }
    effect[0] = mode;
    effect[1] = (mask & 0xFF) as u8;
    effect[2] = ((mask >> 8) & 0x03) as u8;
    effect[3..7].copy_from_slice(&packed.to_le_bytes());
    effect[9] = frequency_hz;
    effect
}

/// Sony's uniform zone-bitmask form across all 10 zones (`force` in `0..=7`).
fn zone_effect(mode: u8, force: u8, frequency: u8) -> Trigger {
    let mut effect = [0u8; 11];
    effect[0] = mode;
    effect[1] = 0xFF; // zones 0..7
    effect[2] = 0x03; // zones 8..9
    let force = u32::from(force.min(7));
    let mut bits = 0u32;
    for zone in 0..10 {
        bits |= force << (3 * zone);
    }
    effect[3..7].copy_from_slice(&bits.to_le_bytes());
    effect[9] = frequency;
    effect
}

static HOOKED: std::sync::Mutex<Triggers> = std::sync::Mutex::new(Triggers {
    left: [0; 11],
    right: [0; 11],
});
static LEVELS: std::sync::Mutex<Triggers> = std::sync::Mutex::new(Triggers {
    left: [0; 11],
    right: [0; 11],
});

fn lock_triggers(slot: &'static std::sync::Mutex<Triggers>) -> Triggers {
    *slot
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Live PS5-style trigger effect intensity (`0xFF` = not overridden live; falls
/// back to `LARP_DS_TRIGGER_STRENGTH` env var, defaulting to `Strong`).
static LIVE_TRIGGER_INTENSITY: std::sync::atomic::AtomicU8 =
    std::sync::atomic::AtomicU8::new(0xFF);

fn configured_trigger_intensity() -> super::ps5_trigger::Intensity {
    static INTENSITY: std::sync::LazyLock<super::ps5_trigger::Intensity> =
        std::sync::LazyLock::new(|| {
            let word = larp_core::switch::word(
                "LARP_DS_TRIGGER_STRENGTH",
                &["strong", "medium", "weak", "off"],
            );
            super::ps5_trigger::Intensity::parse(word)
        });
    *INTENSITY
}

pub(super) fn trigger_intensity() -> super::ps5_trigger::Intensity {
    let raw = LIVE_TRIGGER_INTENSITY.load(std::sync::atomic::Ordering::Acquire);
    if raw == 0xFF {
        configured_trigger_intensity()
    } else {
        super::ps5_trigger::Intensity::from_raw(raw)
    }
}

/// Updates the DualSense trigger effect intensity live from the F10 menu.
pub(super) fn set_live_trigger_intensity(spec: &str) {
    let intensity = super::ps5_trigger::Intensity::parse(Some(spec));
    LIVE_TRIGGER_INTENSITY.store(intensity as u8, std::sync::atomic::Ordering::Release);
}

/// The effects to send: the title's own effects (from the hook) when it
/// built any this frame, otherwise the trigger levels GameInput's
/// `SetRumble` carries, scaled by the active [`trigger_intensity`].
pub(super) fn triggers() -> Triggers {
    if RELEASING.load(std::sync::atomic::Ordering::Acquire)
        || !super::Feedback::current().enabled()
        || !enabled()
    {
        return Triggers::default();
    }
    // Debug sanity modes (`LARP_DS_TRIGGERS=2` test, `3` demo) bypass intensity
    // scaling so hardware checks stay deterministic even when strength is Off.
    match trigger_setting() {
        TriggerSetting::Test => return test_effect(),
        TriggerSetting::Demo => return title_demo_effect(),
        _ => {}
    }
    let intensity = trigger_intensity();
    if intensity == super::ps5_trigger::Intensity::Off {
        return Triggers::default();
    }
    let raw = per_trigger(lock_triggers(&HOOKED), lock_triggers(&LEVELS));
    Triggers {
        left: super::ps5_trigger::scale_encoded(raw.left, intensity),
        right: super::ps5_trigger::scale_encoded(raw.right, intensity),
    }
}

/// Each trigger's effect: the title's own (from the hook) when it has one on
/// that trigger, else the level `SetRumble` carries for it. The title keeps
/// an effect until it changes or releases it, so an effect on one trigger
/// must not hide the other trigger's level.
fn per_trigger(built: Triggers, levels: Triggers) -> Triggers {
    let pick = |own: Trigger, level: Trigger| if own[0] != 0 { own } else { level };
    Triggers {
        left: pick(built.left, levels.left),
        right: pick(built.right, levels.right),
    }
}

/// Resolves the hardware report triggers from the previous sent state and the
/// newly desired state: if a previously active trigger (`mode != 0 && mode != 0x05`)
/// drops to zero, emit `effect_off()` (`0x05`) so the hardware releases it.
pub(super) fn resolve_trigger_transition(sent: Triggers, wanted: Triggers) -> Triggers {
    let transition = |prev: Trigger, next: Trigger| -> Trigger {
        if next[0] != 0 {
            next
        } else if prev[0] != 0 && prev[0] != 0x05 {
            effect_off()
        } else {
            [0u8; 11]
        }
    };
    Triggers {
        left: transition(sent.left, wanted.left),
        right: transition(sent.right, wanted.right),
    }
}

/// The title's trigger levels from `SetRumble` (`params[2]`, `params[3]`).
pub(super) fn set_levels(feedback: super::Feedback, left: f32, right: f32) {
    if RELEASING.load(std::sync::atomic::Ordering::Acquire) {
        return;
    }
    let mut levels = LEVELS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if !feedback.allows() {
        return;
    }
    *levels = Triggers {
        left: vibration(left),
        right: vibration(right),
    };
}

/// `LARP_DS_TRIGGER_RUMBLE=wall`, as [`larp_core::switch::word`] reads it.
fn parse_wall_mode(raw: Option<&str>) -> bool {
    let raw = raw.map(std::ffi::OsStr::new);
    larp_core::switch::word_in("LARP_DS_TRIGGER_RUMBLE", raw, &["wall"]).is_some()
}

fn trigger_rumble_wall() -> bool {
    static WALL: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        parse_wall_mode(std::env::var("LARP_DS_TRIGGER_RUMBLE").ok().as_deref())
    });
    *WALL
}

/// Maps a scalar trigger rumble level (`0.0..=1.0`) to DualSense adaptive-trigger
/// vibration (`0x26`) with dynamic frequency (`28..=80` Hz), or `0x21` rigid wall
/// when `LARP_DS_TRIGGER_RUMBLE=wall`.
fn vibration(level: f32) -> Trigger {
    vibration_for_mode(level, trigger_rumble_wall())
}

fn vibration_for_mode(level: f32, wall: bool) -> Trigger {
    if level <= 0.0 {
        return [0u8; 11];
    }
    let clamped = level.clamp(0.0, 1.0);
    let force = (clamped * 7.0).round() as u8;
    // Preserve #875: never emit all-zones-enabled mode 0x26/0x21 with packed
    // force=0, which DualSense latches as resistance level 1.
    if force == 0 {
        return [0u8; 11];
    }
    if wall {
        zone_effect(0x21, force, 0)
    } else {
        let freq = (28.0 + clamped * 52.0).round() as u8;
        zone_effect(0x26, force, freq)
    }
}

/// Where the title's `pad` class apply lives in the 1.0.2.1 image, and the
/// vtable slot that holds it (also the base vtable's slot 22).
const APPLY_RVA: usize = 0xc16250;
const APPLY_SLOT_RVA: usize = 0x65f1cf0;
/// Upper bound on the mapped image, for validating pointers the title passes.
const IMAGE_MAX: usize = 0xb06c200;

/// A live F10 selection takes priority over environment defaults.
pub(super) fn set_live_lightbar(spec: Option<&str>) {
    xbox_led::set_live(true, spec);
}

pub(super) fn lightbar() -> Option<[u8; 3]> {
    xbox_led::desired_color(true)
}

pub(super) const LIGHTBAR_DEFAULT: [u8; 3] = [0, 0, 0x40];

/// Points the title's pad apply at [`apply_hook`], which forwards the effects
/// it builds after calling the original. Light-only capture is independent of
/// PlayStation detection. The notch and rumble patches stay in standby until
/// enabled, including when a Sony controller connects after startup.
pub(super) fn install_hook() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};

    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    CONNECTED_NOW.store(present(), Ordering::Release);
    if !hooks_enabled() && !xbox_led::enabled() {
        return;
    }
    let active = enabled();
    let Some(base) = crate::runtime::main_image() else {
        return;
    };
    let size = crate::runtime::image_size(base);
    if APPLY_SLOT_RVA + std::mem::size_of::<usize>() > size {
        return;
    }
    let slot = (base + APPLY_SLOT_RVA) as *mut usize;
    let original = base + APPLY_RVA;
    // SAFETY: the slot is in the mapped image's read-only data.
    if unsafe { std::ptr::read_volatile(slot) } != original {
        tracing::debug!("adaptive triggers: the pad apply slot is not this build's");
        return;
    }
    let mut old = 0;
    // SAFETY: the slot is inside the mapped image.
    if unsafe {
        VirtualProtect(
            slot.cast(),
            std::mem::size_of::<usize>(),
            PAGE_READWRITE,
            &mut old,
        )
    } == 0
    {
        tracing::warn!("adaptive triggers: could not make the pad apply slot writable");
        return;
    }
    // SAFETY: writable now, and the original is called before it is replaced.
    unsafe { std::ptr::write_volatile(slot, apply_hook as *const () as usize) };
    // SAFETY: restore the page's protection.
    unsafe { VirtualProtect(slot.cast(), std::mem::size_of::<usize>(), old, &mut old) };
    ORIGINAL.store(original, Ordering::Release);
    if !hooks_enabled() {
        return;
    }
    if active {
        tracing::info!("adaptive triggers: forwarding the title's DualSense effects");
    } else {
        tracing::info!(
            "adaptive triggers: hooks ready in standby (will activate automatically when a PlayStation pad connects; LARP_DS_TRIGGERS=0 disables)"
        );
    }
    let log = env_flag("LARP_PAD_EFFECTS_LOG");
    // SAFETY: `base` is the mapped title image (`size` bytes) and title
    // code is not running yet.
    unsafe {
        larp_loader::vehicle_notch::install(base, size, log, active);
        larp_loader::ps5_rumble::install(base, size, active);
    }
}

static ORIGINAL: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

unsafe extern "system" fn apply_hook(
    pad: *mut std::ffi::c_void,
    list: *const std::ffi::c_void,
) -> u8 {
    use std::sync::atomic::Ordering;
    let triggers_active = enabled();
    if triggers_active {
        larp_loader::vehicle_notch::set_pad(pad as usize);
    }
    let original = ORIGINAL.load(Ordering::Acquire);
    if original == 0 {
        return 0;
    }
    // SAFETY: the slot held this function until [`install_hook`] replaced it.
    let original: unsafe extern "system" fn(*mut std::ffi::c_void, *const std::ffi::c_void) -> u8 =
        unsafe { std::mem::transmute(original) };
    // SAFETY: forwarded from the title's call.
    let result = unsafe { original(pad, list) };
    if (triggers_active || xbox_led::enabled())
        && !RELEASING.load(Ordering::Acquire)
        && let Some(base) = crate::runtime::main_image()
    {
        // SAFETY: the list is the title's, and `capture` checks every pointer.
        unsafe { capture(base, list, triggers_active) };
    }
    result
}

/// Logs each effect kind and target the first time the title sends it.
fn note_target(ty: i32, target: u32) {
    static SEEN: std::sync::Mutex<Vec<(i32, u32)>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if seen.len() < 64 && !seen.contains(&(ty, target)) {
        seen.push((ty, target));
        tracing::info!(
            kind = ty,
            target,
            "adaptive triggers: first effect of this kind for this target (0/1 motors, 2 L2, 3 R2, 4 light bar)"
        );
    }
}

/// Reads the effect objects the title built and keeps the last one of each
/// trigger. The list is `{ pointer, count }` at `list`.
unsafe fn capture(base: usize, list: *const std::ffi::c_void, triggers_active: bool) {
    // The title sends an effect when it changes, not every frame: a trigger
    // keeps its effect until the title sends another or releases it.
    if list.is_null() {
        return;
    }
    // SAFETY: the title passes this layout.
    let objects =
        unsafe { std::ptr::read_unaligned(list.cast::<*const *const std::ffi::c_void>()) };
    let count = unsafe { std::ptr::read_unaligned((list as *const u8).add(8).cast::<u32>()) };
    if objects.is_null() || count == 0 || count > 64 {
        return;
    }
    let in_image = |address: usize, size: usize| {
        address >= base && address.saturating_add(size) <= base.saturating_add(IMAGE_MAX)
    };
    let mut triggers =
        triggers_active.then(|| (super::Feedback::current(), lock_triggers(&HOOKED)));
    for index in 0..count as usize {
        // SAFETY: checked pointer array.
        let object = unsafe { std::ptr::read_unaligned(objects.add(index)) };
        // The objects are heap allocations; only their vtable and getter
        // have to be in the title image.
        if object.is_null() {
            continue;
        }
        // SAFETY: the object starts with its vtable.
        let vtable = unsafe { std::ptr::read_unaligned(object.cast::<usize>()) };
        if !in_image(vtable, 16) {
            continue;
        }
        // SAFETY: every effect has a target at +8. Skip non-light
        // objects before invoking even their getter on the Xbox path.
        let target =
            unsafe { std::ptr::read_unaligned((object as *const u8).add(8).cast::<u32>()) };
        if !triggers_active && target != 4 {
            continue;
        }
        // SAFETY: the type getter is the object's second vtable method.
        let getter = unsafe { std::ptr::read_unaligned((vtable as *const usize).add(1)) };
        if !in_image(getter, 1) {
            continue;
        }
        let getter: unsafe extern "system" fn(*const std::ffi::c_void) -> i32 =
            unsafe { std::mem::transmute(getter) };
        // SAFETY: a method of this object's vtable.
        let ty = unsafe { getter(object) };
        if target == 4 {
            note_target(ty, target);
            match ty {
                1 => {
                    // SAFETY: a type 1 light effect contains RGB at +0x10.
                    let rgb = unsafe {
                        std::ptr::read_unaligned((object as *const u8).add(0x10).cast::<[u8; 3]>())
                    };
                    xbox_led::title(Some(rgb));
                }
                2 => xbox_led::title(None),
                _ => {}
            }
            continue;
        }
        let Some((_, found)) = &mut triggers else {
            continue;
        };
        note_target(ty, target);
        let slot = match target {
            2 => &mut found.left,
            3 => &mut found.right,
            _ => continue,
        };
        // SAFETY: only a trigger effect needs the full 16-byte payload.
        let values =
            unsafe { std::ptr::read_unaligned((object as *const u8).add(0x10).cast::<[u8; 16]>()) };
        let Some(effect) = super::ps5_trigger::decode(ty, &values) else {
            continue;
        };
        // A release is no effect: the pad loop sends the pad its release.
        let bytes = super::ps5_trigger::encode(effect);
        *slot = if bytes[0] == 0x05 { [0; 11] } else { bytes };
    }
    let Some((feedback, found)) = triggers else {
        return;
    };
    let mut hooked = HOOKED
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    if feedback.allows() {
        *hooked = found;
    }
}

/// The D-pad hat (low nibble of the first button byte): 0 up, clockwise in
/// eighths, 8 and above centred.
fn hat(value: u8) -> u32 {
    match value & 0xF {
        0 => UP,
        1 => UP | RIGHT,
        2 => RIGHT,
        3 => RIGHT | DOWN,
        4 => DOWN,
        5 => DOWN | LEFT,
        6 => LEFT,
        7 => LEFT | UP,
        _ => 0,
    }
}

/// Face buttons in the first button byte, the rest in the second and third
/// (the PS button and the mute button have no console pad button). Both pads
/// lay the three bytes out alike; the DualShock 4's Share is the
/// DualSense's Create.
const BUTTONS: [(usize, u8, u32); 11] = [
    (0, 0x10, X), // square
    (0, 0x20, A), // cross
    (0, 0x40, B), // circle
    (0, 0x80, Y), // triangle
    (1, 0x01, LEFT_SHOULDER),
    (1, 0x02, RIGHT_SHOULDER),
    (1, 0x10, VIEW), // create
    (1, 0x20, MENU), // options
    (1, 0x40, LEFT_STICK),
    (1, 0x80, RIGHT_STICK),
    (2, 0x02, VIEW), // touchpad click
];

/// Offsets of `(sticks, triggers, buttons)` inside a Sony HID input report.
fn report_offsets(pad: Sony, report_id: u8, bluetooth: bool) -> Option<(usize, usize, usize)> {
    match (pad, report_id, bluetooth) {
        (Sony::DualSense, 0x01, false) => Some((1, 5, 8)),
        (Sony::DualSense, 0x31, true) => Some((2, 6, 9)),
        (Sony::DualSense, 0x01, true) => Some((1, 8, 5)),
        (Sony::DualShock4, 0x01, _) => Some((1, 8, 5)),
        (Sony::DualShock4, 0x11, _) => Some((3, 10, 7)),
        _ => None,
    }
}

/// Raw `(create_or_share_held, touchpad_click_held)` bits for a Sony HID report.
fn raw_clicks(pad: Sony, report: &[u8], bluetooth: bool) -> (bool, bool) {
    let Some(&report_id) = report.first() else {
        return (false, false);
    };
    let Some((_, _, buttons)) = report_offsets(pad, report_id, bluetooth) else {
        return (false, false);
    };
    if report.len() < buttons + 3 {
        return (false, false);
    }
    let bytes = &report[buttons..buttons + 3];
    (bytes[1] & 0x10 != 0, bytes[2] & 0x02 != 0)
}

/// Applies a split-click right-half override (`VIEW` -> `MENU`) while keeping
/// `VIEW` set if Create/Share is held simultaneously.
fn apply_split_click(state: &mut PadState, create_held: bool) {
    if !create_held {
        state.buttons &= !VIEW;
    }
    state.buttons |= MENU;
}

/// A stick byte (0 to 255, the hardware's centre 128) as -1 to 1 with the
/// centre exactly 0: 128 steps below it, 127 above. Centred on 127.5 instead,
/// a stick at rest read +0.0039 on every axis.
fn stick_axis(v: u8) -> f32 {
    let from_centre = f32::from(v) - 128.0;
    (from_centre / if v < 128 { 128.0 } else { 127.0 }).clamp(-1.0, 1.0)
}

/// The pad in one input report, `None` for a report of another kind.
/// `bluetooth`: the pad is connected over Bluetooth, where the DualSense's
/// full report is 0x31 (one byte further in) and 0x01 is the short report
/// the pad sends before it was asked for the full one. The DualShock 4's
/// 0x01 is the same report over USB and Bluetooth (buttons before the
/// triggers, as in the DualSense's short one), and its full Bluetooth report
/// 0x11 is that two bytes further in; 0x11 is never a USB report, so it
/// needs no transport.
pub(super) fn parse(pad: Sony, report: &[u8], bluetooth: bool) -> Option<PadState> {
    // Offsets of the sticks (LX LY RX RY), the triggers (L2 R2) and the
    // three button bytes.
    let (sticks, triggers, buttons) = report_offsets(pad, *report.first()?, bluetooth)?;
    if report.len() < sticks + 4 || report.len() < triggers + 2 || report.len() < buttons + 3 {
        return None;
    }
    let bytes = &report[buttons..buttons + 3];
    // 0 to 255 with 128 centred; down is positive on the pad, up here.
    let axis = stick_axis;
    Some(PadState {
        buttons: BUTTONS
            .iter()
            .filter(|&&(byte, mask, _)| bytes[byte] & mask != 0)
            .fold(hat(bytes[0]), |all, &(_, _, bit)| all | bit),
        left_trigger: f32::from(report[triggers]) / 255.0,
        right_trigger: f32::from(report[triggers + 1]) / 255.0,
        left_x: axis(report[sticks]),
        left_y: -axis(report[sticks + 1]),
        right_x: axis(report[sticks + 2]),
        right_y: -axis(report[sticks + 3]),
    })
}

/// The Bluetooth address in a pairing feature report (0x09, the address at
/// 1..7 on both transports), `None` when it is too short or all zeros.
fn mac(pairing: &[u8]) -> Option<[u8; 6]> {
    let mac: [u8; 6] = pairing.get(1..7)?.try_into().ok()?;
    (mac != [0; 6]).then_some(mac)
}

/// The Bluetooth address in the serial number Windows gives a Bluetooth HID
/// device (twelve hex digits, the first byte first as the address is
/// written; separators allowed), in the pairing report's order (last byte
/// first), `None` for anything else. A DualShock 4 on Bluetooth has no
/// pairing report to ask, and without the address its USB twin is not
/// recognised: only that is lost when this reads nothing.
fn serial_mac(serial: &str) -> Option<[u8; 6]> {
    let digits: Vec<u8> = serial
        .bytes()
        .filter(|c| !matches!(c, b':' | b'-'))
        .map(|c| char::from(c).to_digit(16).map(|d| d as u8))
        .collect::<Option<_>>()?;
    if digits.len() != 12 {
        return None;
    }
    let mut mac = [0u8; 6];
    // Last byte first.
    for (byte, pair) in mac.iter_mut().rev().zip(digits.chunks(2)) {
        *byte = pair[0] << 4 | pair[1];
    }
    (mac != [0; 6]).then_some(mac)
}

/// The DualShock 4 adapter's report while no pad is paired with it: bit 2
/// of byte 31 of its 64-byte USB report, which a pad (wired or through the
/// adapter) leaves clear (as Linux's `hid-sony` reads it).
fn dongle_empty(report: &[u8]) -> bool {
    report.len() >= 64 && report[0] == 0x01 && report[31] & 0x04 != 0
}

/// CRC-32 (IEEE) as Sony's Bluetooth output reports carry it.
fn crc32(parts: &[&[u8]]) -> u32 {
    let mut crc = !0u32;
    for byte in parts.iter().flat_map(|p| p.iter()) {
        crc ^= u32::from(*byte);
        for _ in 0..8 {
            crc = (crc >> 1) ^ (0xEDB8_8320 & (crc & 1).wrapping_neg());
        }
    }
    !crc
}

/// The output report that sets the motors (`low` the left, heavy one;
/// `high` the right, light one) and, on a DualSense, the adaptive-trigger
/// effects in `triggers`. Over Bluetooth the report is 78 bytes ending in
/// its CRC (seeded with 0xA2, the HID output header). Windows takes a write
/// as long as the device's longest output report (`length`, 547 bytes for
/// these pads over Bluetooth), so the report is padded with zeros to that
/// after the CRC, which stays at 74.
#[cfg(test)]
pub(super) fn rumble_report(
    pad: Sony,
    bluetooth: bool,
    length: usize,
    low: u16,
    high: u16,
    triggers: Triggers,
) -> Vec<u8> {
    rumble_report_with_lightbar(pad, bluetooth, length, low, high, triggers, None)
}

pub(super) fn rumble_report_with_lightbar(
    pad: Sony,
    bluetooth: bool,
    length: usize,
    low: u16,
    high: u16,
    triggers: Triggers,
    lightbar: Option<[u8; 3]>,
) -> Vec<u8> {
    output_report(pad, bluetooth, length, Some((low, high)), triggers, lightbar)
}

/// The output report as [`rumble_report_with_lightbar`] builds it; with
/// `motors` `None` (haptics streaming) a DualSense report leaves the
/// compatible-vibration and haptics-select bits clear and its motors still,
/// so the pad stays in haptics mode and plays its actuators and speaker.
pub(super) fn output_report(
    pad: Sony,
    bluetooth: bool,
    length: usize,
    motors: Option<(u16, u16)>,
    triggers: Triggers,
    lightbar: Option<[u8; 3]>,
) -> Vec<u8> {
    let haptics_mode = pad == Sony::DualSense && motors.is_none();
    let (low, high) = motors.unwrap_or_default();
    let (low, high) = ((low >> 8) as u8, (high >> 8) as u8);
    let min_usb = if pad == Sony::DualSense && lightbar.is_some() {
        48
    } else {
        32
    };
    let mut r = vec![0u8; if bluetooth { 78 } else { length.max(min_usb) }];
    // Where the part both transports share (flags, then the motors) starts.
    let common = match (pad, bluetooth) {
        (Sony::DualSense, false) => {
            r[0] = 0x02;
            1
        }
        (Sony::DualSense, true) => {
            r[0] = 0x31;
            r[1] = 0x00; // sequence 0
            r[2] = 0x10; // the tag Sony's driver sends
            3
        }
        (Sony::DualShock4, false) => {
            r[0] = 0x05;
            1
        }
        (Sony::DualShock4, true) => {
            r[0] = 0x11;
            r[1] = 0xC0; // a HID report, with a CRC
            3
        }
    };
    // DualSense: compatible vibration and haptics select, plus the triggers
    // that carry an effect. DualShock 4: motors, plus RGB light bar when set.
    r[common] = match pad {
        Sony::DualSense if haptics_mode => 0x00,
        Sony::DualSense => 0x03,
        Sony::DualShock4 => 0x01,
    };
    let motors = match pad {
        Sony::DualSense => common + 2,
        Sony::DualShock4 => common + 3,
    };
    r[motors] = high;
    r[motors + 1] = low;
    match pad {
        Sony::DualSense => {
            if triggers.right[0] != 0 {
                r[common] |= 0x04;
                r[common + 10..common + 21].copy_from_slice(&triggers.right);
            }
            if triggers.left[0] != 0 {
                r[common] |= 0x08;
                r[common + 21..common + 32].copy_from_slice(&triggers.left);
            }
            if let Some([red, green, blue]) = lightbar
                && r.len() > common + 46
            {
                // DS_OUTPUT_VALID_FLAG1_LIGHTBAR_CONTROL_ENABLE (0x04)
                // Keep player one steady during fast title flashes.
                r[common + 1] |= 0x04 | 0x10;
                r[common + 43] = if [red, green, blue] == [0; 3] { 0 } else { 0x04 };
                r[common + 38] |= 0x02; // lightbar setup enable
                r[common + 41] = 0x02; // enable LEDs immediately
                r[common + 44] = red;
                r[common + 45] = green;
                r[common + 46] = blue;
            }
        }
        Sony::DualShock4 => {
            if let Some([red, green, blue]) = lightbar
                && r.len() > common + 7
            {
                // DS4_OUTPUT_VALID_FLAG0_LED (0x02): RGB at common+5..=common+7
                // (USB bytes 6..=8, Bluetooth bytes 8..=10).
                r[common] |= 0x02;
                r[common + 5] = red;
                r[common + 6] = green;
                r[common + 7] = blue;
            }
        }
    }
    if bluetooth {
        let crc = crc32(&[&[0xA2], &r[..74]]);
        r[74..].copy_from_slice(&crc.to_le_bytes());
        r.resize(length.max(78), 0);
    }
    r
}

/// Signed actuator samples in one Bluetooth haptics report: 32 stereo frames
/// at 3 kHz, left first.
pub(super) const HAPTICS_SAMPLES: usize = 64;

/// The Bluetooth DualSense haptics report (0x32, 142 bytes ending in its
/// CRC): a control packet with a running `counter`, then the samples; padded
/// to `length`. The layout is Sdore's SAxense research.
pub(super) fn haptics_report(counter: u8, samples: &[i8; HAPTICS_SAMPLES], length: usize) -> Vec<u8> {
    let mut r = vec![0u8; 142];
    r[0] = 0x32;
    r[1] = counter << 4;
    r[2..11].copy_from_slice(&[0x91, 7, 0xFE, 0, 0, 0, 0, 0xFF, counter]);
    r[11] = 0x92;
    r[12] = HAPTICS_SAMPLES as u8;
    for (to, &sample) in r[13..].iter_mut().zip(samples) {
        *to = sample as u8;
    }
    let crc = crc32(&[&[0xA2], &r[..138]]);
    r[138..142].copy_from_slice(&crc.to_le_bytes());
    r.resize(length.max(142), 0);
    r
}

/// Builds the shutdown output report sent when the game exits: stops both
/// rumble motors, explicitly releases both DualSense adaptive triggers (`0x05`),
/// and optionally restores the default light bar colour if the title changed it.
pub(super) fn release_report(
    pad: Sony,
    bluetooth: bool,
    length: usize,
    reset_lightbar: bool,
) -> Vec<u8> {
    let mut report = rumble_report_with_lightbar(
        pad,
        bluetooth,
        length,
        0,
        0,
        Triggers {
            left: effect_off(),
            right: effect_off(),
        },
        reset_lightbar.then_some(LIGHTBAR_DEFAULT),
    );
    if reset_lightbar && pad == Sony::DualSense {
        report[if bluetooth { 46 } else { 44 }] = 0;
        if bluetooth {
            let crc = crc32(&[&[0xA2], &report[..74]]);
            report[74..78].copy_from_slice(&crc.to_le_bytes());
        }
    }
    report
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AudioPath {
    Jack,
    Speaker,
}

pub(super) fn audio_path(speaker_live: bool, headphones: bool) -> AudioPath {
    if speaker_live && !headphones {
        AudioPath::Speaker
    } else {
        AudioPath::Jack
    }
}

/// Whether a DualSense (USB or Bluetooth) should receive an explicit audio-path output report.
/// Starts with `sent = None` so the first report always sets the controller's hardware
/// audio path (forcing `AudioPath::Jack` when `LARP_DS_SPEAKER=0`, even if a previous
/// session left the pad routed to its internal speaker — larp-more-better #163).
pub(super) fn should_send_audio_path(
    dualsense: bool,
    sent: Option<AudioPath>,
    wanted: AudioPath,
) -> bool {
    dualsense && sent != Some(wanted)
}

pub(super) fn with_audio_path(report: &mut [u8], pad: Sony, bluetooth: bool, path: AudioPath) {
    const AUDIO_CONTROL_ENABLE: u8 = 0x80;
    const SPEAKER_VOLUME_ENABLE: u8 = 0x20;
    const AUDIO_CONTROL2_ENABLE: u8 = 0x80;
    const SPEAKER_VOLUME: u8 = 0x64;
    const SPEAKER_OUTPUT_PATH: u8 = 3 << 4;
    const SPEAKER_PREAMP: u8 = 0x02;
    if pad != Sony::DualSense {
        return;
    }
    let common = if bluetooth {
        if report.first() != Some(&0x31) || report.len() < 78 {
            return;
        }
        3
    } else {
        if report.first() != Some(&0x02) || report.len() <= 1 + 37 {
            return;
        }
        1
    };
    let volume = common + 5;
    let control = common + 7;
    let control2 = common + 37;
    report[common] |= AUDIO_CONTROL_ENABLE;
    match path {
        AudioPath::Speaker => {
            report[common] |= SPEAKER_VOLUME_ENABLE;
            report[volume] = SPEAKER_VOLUME;
            report[control] = SPEAKER_OUTPUT_PATH;
            report[common + 1] |= AUDIO_CONTROL2_ENABLE;
            report[control2] = SPEAKER_PREAMP;
        }
        AudioPath::Jack => report[control] = 0,
    }
    if bluetooth {
        let crc = crc32(&[&[0xA2], &report[..74]]);
        report[74..78].copy_from_slice(&crc.to_le_bytes());
    }
}

/// Applies DualSense speaker audio-routing flags with a custom volume to a
/// Bluetooth `0x31` output report (`COMMON = 3`) and recomputes the CRC-32.
#[cfg(test)]
pub(super) fn with_bt_audio_path(report: &mut [u8], path: AudioPath, speaker_volume: u8) {
    with_audio_path(report, Sony::DualSense, true, path);
    if path == AudioPath::Speaker && report.first() == Some(&0x31) && report.len() >= 78 {
        report[3 + 5] = speaker_volume;
        let crc = crc32(&[&[0xA2], &report[..74]]);
        report[74..78].copy_from_slice(&crc.to_le_bytes());
    }
}

/// Builds a Bluetooth DualSense audio/haptics TLV output report (`0x34` = 270 B,
/// `0x35` = 334 B, `0x36` = 398 B), appends its `0xA2`-seeded CRC-32 at the
/// protocol boundary, and zero-pads to `length` for Windows `bthhid.sys`.
pub(super) fn bluetooth_audio_report(
    report_id: u8,
    seq: u8,
    counter: u8,
    haptics: Option<&[i8; HAPTICS_SAMPLES]>,
    opus: &[u8],
    length: usize,
) -> Vec<u8> {
    let proto_len = match report_id {
        0x34 => 270,
        0x35 => 334,
        0x36 => 398,
        _ => panic!("unsupported Bluetooth audio report id: {report_id:#x}"),
    };
    let mut r = vec![0u8; proto_len];
    r[0] = report_id;
    r[1] = seq << 4;
    let mut pos = 2;
    r[pos..pos + 9].copy_from_slice(&[0x91, 7, 0xFE, 0, 0, 0, 0, 0xFF, counter]);
    pos += 9;
    if let Some(samples) = haptics {
        r[pos] = 0x92;
        r[pos + 1] = HAPTICS_SAMPLES as u8;
        pos += 2;
        for &sample in samples {
            r[pos] = sample as u8;
            pos += 1;
        }
    }
    if !opus.is_empty() {
        let opus_len = u8::try_from(opus.len()).expect("opus frame <= 255");
        r[pos] = 0x93;
        r[pos + 1] = opus_len;
        pos += 2;
        r[pos..pos + opus.len()].copy_from_slice(opus);
        pos += opus.len();
    }
    assert!(
        pos <= proto_len - 4,
        "TLV payload ({pos} B) exceeds report {report_id:#x} body ({} B)",
        proto_len - 4
    );
    let crc = crc32(&[&[0xA2], &r[..proto_len - 4]]);
    r[proto_len - 4..proto_len].copy_from_slice(&crc.to_le_bytes());
    r.resize(length.max(proto_len), 0);
    r
}

pub(super) fn headphones_in(pad: Sony, report: &[u8], bluetooth: bool) -> bool {
    let at = match (pad, report.first(), bluetooth) {
        (Sony::DualSense, Some(0x01), false) => 54,
        (Sony::DualSense, Some(0x31), true) => 55,
        _ => return false,
    };
    report.get(at).is_some_and(|status| status & 0x01 != 0)
}

pub(super) use host::{
    BluetoothHaptics, dualsense_transport, hid_paths, pads_into, rumble, stop_rumble,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Mode {
    Off,
    Auto,
    Both,
    Native,
}

fn parse_dualsense_mode(raw: Option<&str>) -> Mode {
    let Some(val) = raw.map(str::trim) else {
        return Mode::Auto;
    };
    if val == "0"
        || val.eq_ignore_ascii_case("off")
        || val.eq_ignore_ascii_case("false")
        || val.eq_ignore_ascii_case("no")
    {
        return Mode::Off;
    }
    if val == "1" {
        return Mode::Both;
    }
    if val.eq_ignore_ascii_case("native") {
        return Mode::Native;
    }
    Mode::Auto
}

/// `LARP_DUALSENSE`, named before the DualShock 4 was read and kept for
/// both: 0 disables HID, 1 combines it with host pads, native prefers
/// reporting HID pads exclusively. Auto allows HID beside idle host pads
/// and defers to nearby host button and trigger changes. SDL PlayStation pads
/// always prevent a second reading over HID.
pub(super) fn mode() -> Mode {
    static MODE: std::sync::LazyLock<Mode> = std::sync::LazyLock::new(|| {
        parse_dualsense_mode(std::env::var("LARP_DUALSENSE").ok().as_deref())
    });
    *MODE
}

/// Whether a PlayStation pad (DualSense, DualSense Edge or DualShock 4) is
/// connected, read from the HID device paths alone, without opening one:
/// the runner draws PlayStation prompts at the start when it is (unless
/// `LARP_PROMPTS=xbox`).
/// None with `LARP_DUALSENSE=0`, which reads no PlayStation pad.
/// [`present`] for the runner (VODKA's name for it).
pub fn connected() -> bool {
    present()
}

/// Whether the HID reader has a PlayStation pad, as its scan and its readers
/// note it ([`CONNECTED_NOW`]): for what is asked during play.
pub(super) fn connected_now() -> bool {
    CONNECTED_NOW.load(std::sync::atomic::Ordering::Acquire)
}

pub(super) fn present() -> bool {
    mode() != Mode::Off && hid_paths().iter().any(|path| in_path(&String::from_utf16_lossy(path)).is_some())
}

/// The PlayStation pad a HID device path names by its vendor and product
/// id: `vid_054c&pid_0ce6` on USB, `vid&0002054c_pid&0ce6` on Bluetooth.
pub(super) fn in_path(path: &str) -> Option<Sony> {
    let path = path.to_ascii_lowercase();
    let hex = |key: &str| -> Option<u16> {
        let at = path.find(key)? + key.len();
        u16::from_str_radix(path.get(at..at + 4)?, 16).ok()
    };
    let vendor = hex("vid_").or_else(|| hex("vid&0002"))?;
    let product = hex("pid_").or_else(|| hex("pid&"))?;
    Sony::of(vendor, product)
}

/// In Both mode retain HID slot assignments unless claimed by XInput.
#[cfg(test)]
fn slots(
    mut xinput: [Option<PadState>; super::PADS],
    assigned: &mut [Option<u64>; super::PADS],
    hid: impl FnOnce() -> Vec<(u64, PadState)>,
) -> [Option<PadState>; super::PADS] {
    let pads = hid();
    for (slot, owner) in xinput.iter_mut().zip(assigned.iter_mut()) {
        if slot.is_none()
            && let Some((_, state)) = pads.iter().find(|(id, _)| Some(*id) == *owner)
        {
            *slot = Some(*state);
        } else {
            *owner = None;
        }
    }
    for (id, state) in pads {
        if assigned.contains(&Some(id)) {
            continue;
        }
        let Some(slot) = xinput.iter().position(Option::is_none) else {
            break;
        };
        xinput[slot] = Some(state);
        assigned[slot] = Some(id);
    }
    xinput
}

mod host;

#[cfg(test)]
mod tests;
