use std::time::{Duration, Instant};

use windows_sys::Win32::System::Threading::GetCurrentProcessId;
use windows_sys::Win32::System::SystemInformation::GetTickCount;
use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
    GetAsyncKeyState, GetLastInputInfo, LASTINPUTINFO, MAPVK_VK_TO_VSC_EX, MapVirtualKeyW,
};
use windows_sys::Win32::UI::Input::XboxController::{
    XINPUT_GAMEPAD, XINPUT_GAMEPAD_A, XINPUT_GAMEPAD_B, XINPUT_GAMEPAD_BACK,
    XINPUT_GAMEPAD_DPAD_DOWN, XINPUT_GAMEPAD_DPAD_LEFT, XINPUT_GAMEPAD_DPAD_RIGHT,
    XINPUT_GAMEPAD_DPAD_UP, XINPUT_GAMEPAD_LEFT_SHOULDER, XINPUT_GAMEPAD_LEFT_THUMB,
    XINPUT_GAMEPAD_RIGHT_SHOULDER, XINPUT_GAMEPAD_RIGHT_THUMB, XINPUT_GAMEPAD_START,
    XINPUT_GAMEPAD_X, XINPUT_GAMEPAD_Y, XINPUT_STATE, XINPUT_VIBRATION, XInputGetState,
    XInputSetState,
};
use windows_sys::Win32::UI::WindowsAndMessaging::{
    GetForegroundWindow, GetWindowThreadProcessId,
};

use super::*;

/// Asking XInput about an empty slot is slow (up to 67 ms),
/// so a thread of its own does it, this often
/// ([`empty_slots`]); the poll thread asks only about slots with a pad.
const EMPTY_SLOT_RECHECK: Duration = Duration::from_secs(1);
/// Per host slot: a pad was there when it was last asked about.
static CONNECTED: [std::sync::atomic::AtomicBool; PADS] = [const { std::sync::atomic::AtomicBool::new(false) }; PADS];
/// A trigger pressed past this counts as down in the edge lines.
const TRIGGER_DOWN: u8 = 128;

/// Asks XInput about every slot that had no pad when last asked.
fn empty_slots() {
    for (slot, connected) in CONNECTED.iter().enumerate() {
        if connected.load(Ordering::Relaxed) {
            continue;
        }
        let mut state = XINPUT_STATE::default();
        let asked = Instant::now();
        // SAFETY: room for the state.
        let found = unsafe { XInputGetState(slot as u32, &mut state) } == 0;
        stats::get_state(asked.elapsed(), false);
        connected.store(found, Ordering::Relaxed);
    }
}

const BUTTONS: [(u16, u32); 14] = [
    (XINPUT_GAMEPAD_START, MENU),
    (XINPUT_GAMEPAD_BACK, VIEW),
    (XINPUT_GAMEPAD_A, A),
    (XINPUT_GAMEPAD_B, B),
    (XINPUT_GAMEPAD_X, X),
    (XINPUT_GAMEPAD_Y, Y),
    (XINPUT_GAMEPAD_DPAD_UP, UP),
    (XINPUT_GAMEPAD_DPAD_DOWN, DOWN),
    (XINPUT_GAMEPAD_DPAD_LEFT, LEFT),
    (XINPUT_GAMEPAD_DPAD_RIGHT, RIGHT),
    (XINPUT_GAMEPAD_LEFT_SHOULDER, LEFT_SHOULDER),
    (XINPUT_GAMEPAD_RIGHT_SHOULDER, RIGHT_SHOULDER),
    (XINPUT_GAMEPAD_LEFT_THUMB, LEFT_STICK),
    (XINPUT_GAMEPAD_RIGHT_THUMB, RIGHT_STICK),
];

/// Raw values, no dead zone: titles apply their own.
pub(super) fn convert(pad: &XINPUT_GAMEPAD) -> PadState {
    let stick = |v: i16| (f32::from(v) / 32767.0).max(-1.0);
    PadState {
        buttons: BUTTONS
            .iter()
            .filter(|(host, _)| pad.wButtons & host != 0)
            .fold(0, |all, (_, bit)| all | bit),
        left_trigger: f32::from(pad.bLeftTrigger) / 255.0,
        right_trigger: f32::from(pad.bRightTrigger) / 255.0,
        left_x: stick(pad.sThumbLX),
        left_y: stick(pad.sThumbLY),
        right_x: stick(pad.sThumbRX),
        right_y: stick(pad.sThumbRY),
    }
}

/// Our button bits as XInput's.
pub(super) fn xinput_buttons(buttons: u32) -> u16 {
    BUTTONS.iter().filter(|(_, bit)| buttons & bit != 0).fold(0, |all, (host, _)| all | host)
}

#[derive(Default)]
pub(super) struct Host {
    packets: Packets,
}

impl Source for Host {
    fn pad(&mut self, slot: usize) -> Option<(PadState, u32)> {
        // The slots are asked about once here, so that the first poll
        // sees the pads there are, then by a thread of their own.
        static EMPTY: std::sync::Once = std::sync::Once::new();
        EMPTY.call_once(|| {
            empty_slots();
            std::thread::spawn(|| {
                larp_tracy::thread_name("gameinput: empty slots");
                loop {
                    std::thread::sleep(EMPTY_SLOT_RECHECK);
                    empty_slots();
                }
            });
        });
        if !CONNECTED[slot].load(Ordering::Relaxed) {
            return None;
        }
        let mut state = XINPUT_STATE::default();
        let asked = Instant::now();
        // SAFETY: room for the state.
        let failed = unsafe { XInputGetState(slot as u32, &mut state) } != 0;
        stats::get_state(asked.elapsed(), !failed);
        if failed {
            CONNECTED[slot].store(false, Ordering::Relaxed);
            self.packets.gone(slot);
            return None;
        }
        let down = u32::from(state.Gamepad.wButtons)
            | (u32::from(state.Gamepad.bLeftTrigger >= TRIGGER_DOWN) << 16)
            | (u32::from(state.Gamepad.bRightTrigger >= TRIGGER_DOWN) << 17);
        let pad = convert(&state.Gamepad);
        self.packets.read(slot, state.dwPacketNumber, down);
        Some((pad, 0))
    }

    fn keys(&mut self) -> Vec<KeyState> {
        keys()
    }

    fn rumbler(&self) -> Rumbler {
        Box::new(|slot, request| {
            // Every slot is asked to rumble; XInput is slow on an empty one.
            if !CONNECTED[slot].load(Ordering::Relaxed) {
                return;
            }
            let (low, high) = request.speeds();
            let speeds = XINPUT_VIBRATION {
                wLeftMotorSpeed: low,
                wRightMotorSpeed: high,
            };
            let asked = Instant::now();
            // SAFETY: a valid vibration; an empty slot just fails.
            unsafe { XInputSetState(slot as u32, &speeds) };
            stats::set_state(asked.elapsed());
        })
    }
}

/// Keys held down while our process has focus, none without it.
pub(super) fn keys() -> Vec<KeyState> {
    /// The last look at the keys, for `LARP_KEYS_ON_EVENT=1`.
    static LAST: Mutex<Option<(KeyLook, Vec<KeyState>)>> = Mutex::new(None);
    if !focused() {
        *lock(&LAST) = None;
        return Vec::new();
    }
    if !keys_on_event() {
        return held_keys();
    }
    let mut last = lock(&LAST);
    // The event is read before the keys: one that comes in between
    // changes it and gives another look.
    let look = KeyLook { event: last_event(), at: tick() };
    match &*last {
        Some((seen, keys)) if !look.needed_after(*seen) => keys.clone(),
        _ => {
            let keys = held_keys();
            *last = Some((look, keys.clone()));
            keys
        }
    }
}

/// Whether the keys are asked for only after a keyboard or mouse event
/// (`LARP_KEYS_ON_EVENT=1`, off by default). Each look asks Windows for
/// 244 keys one by one, 250 times a second, also with only a pad in use,
/// and the pad's new state waits behind it.
fn keys_on_event() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = std::env::var("LARP_KEYS_ON_EVENT").is_ok_and(|v| matches!(v.trim(), "1" | "on" | "true"));
        if on {
            tracing::info!("input: the keys are asked for after an input event only (LARP_KEYS_ON_EVENT=1)");
        }
        on
    })
}

/// When the keys were looked at, and the session's last keyboard or
/// mouse event then, both in milliseconds of the tick count.
#[derive(Clone, Copy)]
pub(super) struct KeyLook {
    pub(super) event: u32,
    pub(super) at: u32,
}

impl KeyLook {
    /// Whether the keys can differ from those `seen` found: there was an
    /// event since, or it looked so soon after its event that another
    /// may carry the same tick (one lasts up to 16 ms). Looks again now
    /// and then in any case, for events with a time of the sender's own.
    pub(super) fn needed_after(self, seen: Self) -> bool {
        const SETTLED: i32 = 50;
        const AGAIN: u32 = 100;
        self.event != seen.event
            || (seen.at.wrapping_sub(seen.event) as i32) < SETTLED
            || self.at.wrapping_sub(seen.at) >= AGAIN
    }
}

fn tick() -> u32 {
    // SAFETY: a plain query.
    unsafe { GetTickCount() }
}

/// The tick of the last keyboard or mouse event, now if Windows does not
/// say: the keys are looked at then. Read from memory Windows shares
/// with the process, without a system call.
fn last_event() -> u32 {
    let mut info = LASTINPUTINFO { cbSize: size_of::<LASTINPUTINFO>() as u32, dwTime: 0 };
    // SAFETY: a structure of the size it says.
    if unsafe { GetLastInputInfo(&mut info) } != 0 { info.dwTime } else { tick() }
}

/// Alt+Enter is the window's (borderless or not), so neither key is the title's until both are
/// up: the Enter confirmed the lit menu row.
/// Adapted from LarpCity bb541ca3d (gamingwithhomie, GPL-3.0-or-later).
#[derive(Clone, Copy, Default, PartialEq)]
enum Enter {
    #[default]
    Up,
    Title,
    Window,
}

impl Enter {
    /// The state after a look that found the keys `held`.
    fn after(self, held: &[u8]) -> Self {
        let any = |keys: [u8; 2]| keys.iter().any(|vk| held.contains(vk));
        let (enter, alt) = (held.contains(&0x0D), any([0xA4, 0xA5]));
        match self {
            Self::Window if enter || alt => Self::Window,
            _ if !enter => Self::Up,
            // With Ctrl too (AltGr) Windows sends the window no Alt+Enter.
            Self::Up if alt && !any([0xA2, 0xA3]) => Self::Window,
            Self::Up => Self::Title,
            held_on => held_on,
        }
    }

    /// Whether the title gets the held key `vk`.
    fn passes(self, vk: u8) -> bool {
        self != Self::Window || !matches!(vk, 0x0D | 0xA4 | 0xA5)
    }
}

fn held_keys() -> Vec<KeyState> {
    static ENTER: Mutex<Enter> = Mutex::new(Enter::Up);
    // Left/right modifier keys only, as devices report them; no mouse buttons (below 0x08).
    let held = (0x08..=0xFE_u8)
        .filter(|vk| !(0x10..=0x12).contains(vk))
        // SAFETY: plain queries.
        .filter(|&vk| unsafe { GetAsyncKeyState(i32::from(vk)) } < 0)
        .collect::<Vec<_>>();
    let mut enter = lock(&ENTER);
    *enter = enter.after(&held);
    let now = *enter;
    drop(enter);
    key_states(held.into_iter().filter(|&vk| now.passes(vk)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keys_are_looked_at_again_only_when_they_can_differ() {
        let look = |event, at| KeyLook { event, at };
        // Settled since the last event: the answer holds.
        assert!(!look(1000, 1064).needed_after(look(1000, 1060)));
        assert!(!look(1000, 9099).needed_after(look(1000, 9000)));
        // A new event, also one with an earlier time.
        assert!(look(1064, 1064).needed_after(look(1000, 1060)));
        assert!(look(900, 1064).needed_after(look(1000, 1060)));
        // Too soon after the event: another may have the same tick.
        assert!(look(1000, 1020).needed_after(look(1000, 1016)));
        assert!(look(1000, 1064).needed_after(look(1000, 1049)));
        // An event's time ahead of the clock never settles.
        assert!(look(2000, 1064).needed_after(look(2000, 1060)));
        // Again after a while without events.
        assert!(look(1000, 9100).needed_after(look(1000, 9000)));
        // Across the tick count's wrap.
        assert!(!look(u32::MAX - 100, 9).needed_after(look(u32::MAX - 100, 5)));
    }

    #[test]
    fn alt_enter_is_the_windows_until_both_are_up() {
        const ENTER: u8 = 0x0D;
        const ALT: u8 = 0xA4;
        const W: u8 = b'W';
        let run = |looks: &[&[u8]]| {
            let mut state = Enter::Up;
            looks.iter().map(|held| {
                state = state.after(held);
                held.iter().copied().filter(|&vk| state.passes(vk)).collect::<Vec<_>>()
            }).collect::<Vec<_>>()
        };
        // Alt goes too: held without its Enter it is the mouse's right stick (mnk's
        // `manual_stick_held`), and W would be no throttle until Alt is up.
        assert_eq!(run(&[&[W, ALT], &[ENTER, W, ALT], &[W, ALT], &[W]]), [vec![W, ALT], vec![W], vec![W], vec![W]]);
        // The window's again while Alt stays down.
        assert_eq!(run(&[&[ENTER, ALT], &[ALT], &[ENTER, ALT], &[], &[ALT]]), [vec![], vec![], vec![], vec![], vec![ALT]]);
        // Alt goes up first and Enter stays down; pressed anew it is the title's.
        assert_eq!(run(&[&[ENTER, ALT], &[ENTER], &[], &[ENTER]]), [vec![], vec![], vec![], vec![ENTER]]);
        // An Enter the title already has stays its own, and so does one with AltGr.
        assert_eq!(run(&[&[ENTER], &[ENTER, ALT], &[ENTER]]), [vec![ENTER], vec![ENTER, ALT], vec![ENTER]]);
        assert_eq!(run(&[&[ENTER, 0xA2, 0xA5]]), [[ENTER, 0xA2, 0xA5]]);
    }

    #[test]
    fn key_states_preserve_order_and_virtual_keys() {
        let keys = key_states([b'A', b'B', b'Z'].into_iter());

        assert_eq!(
            keys.iter().map(|key| key.virtual_key).collect::<Vec<_>>(),
            [b'A', b'B', b'Z']
        );
        assert!(keys.iter().all(|key| key.code_point == 0 && !key.dead_key));
    }
}

fn key_states(held: impl Iterator<Item = u8>) -> Vec<KeyState> {
    held.map(|vk| KeyState {
        // SAFETY: plain query.
        scan_code: super::extended_scan_code(
            vk,
            unsafe { MapVirtualKeyW(u32::from(vk), MAPVK_VK_TO_VSC_EX) },
        ),
        virtual_key: vk,
        // shortcut: no characters (code point 0);
        // the title reads scan codes and virtual keys only.
        ..Default::default()
    })
    .collect()
}

/// The foreground window is one of ours (the title's or our fallback).
fn focused() -> bool {
    let mut process = 0;
    // SAFETY: plain queries; a null window gives process 0.
    unsafe {
        GetWindowThreadProcessId(GetForegroundWindow(), &mut process);
        process == GetCurrentProcessId()
    }
}
