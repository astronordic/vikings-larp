// Ported from larp-more-better v0.8.1, GPL-3.0-or-later
//! DualSense haptics (`LARP_DS_HAPTICS`, default on when a PlayStation
//! controller is detected; `0` disables): the PS5 build's haptic sounds,
//! played on the controller's actuators. Windows HID haptics output (GPL-3.0-or-later).
//!
//! Sounds meant for the pad's actuators carry effect route 7, which both
//! builds' mixers send to the `PadHaptics` mix group. A mix group is one of
//! the title's software submixes: per channel, a buffer of 256 floats each
//! mixer frame (pointers at group+0x670, channel count at group+0x7d0). The
//! PS5 build hands that stereo submix to its pad's haptics port; the Xbox
//! build makes the same group but gives it no output (no sends, nothing at
//! group+0x7b0), so it reaches no speaker.
//!
//! A hook in front of the mixer's per-group output step (`0x144e59960`, run
//! on the title's mixer thread once per frame for each live group) copies
//! that group's two channels into a ring; a thread of ours plays the ring on
//! channels 3 and 4 (the actuators) of the controller's 4-channel USB audio
//! endpoint, "Speakers (DualSense Wireless Controller)", through WASAPI in
//! shared mode. Channels 1 and 2 (the pad's speaker) stay silent. When the
//! group has nothing to play the title skips it, and the endpoint plays
//! silence.
//!
//! Gain: the title's audio settings give haptics +14 dB on PC with a PS5
//! controller (`Haptics_PC_With_PS5_Controller_Gain`, our case: Windows
//! audio to the controller) and +20 dB on the PS5 (`Haptics_PS5_Gain`); the
//! Xbox build applies neither. With the PS5 feel (`super::feel`) the title
//! mixes at the PS5's gain and ours defaults to 0 dB; without it, +8 dB.
//! `LARP_HAPTICS_GAIN_DB` overrides it. `LARP_HAPTICS_LOG=1` logs the
//! group's state once and the levels and frame counts every few seconds.
//!
//! A DualSense plays its actuators and speaker only in haptics mode: while a
//! stream is open, its output reports leave the rumble-emulation bits clear
//! (`super::playstation`) and the motors the title asks for play here as a
//! low hum. Over Bluetooth, which has no audio endpoint, the actuators get
//! 3 kHz samples in HID report 0x32. Both links are low-passed below the
//! pad's fold-back (`super::band`) with the PS5 feel on.
//!
//! `dualsense-ps5.dll` in a mods folder does all of this itself: with it,
//! nothing here is placed.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Condvar;
use std::sync::Mutex;

/// The mixer's per-group output step (title offset) and its first 17 bytes
/// (`push rsi; push rdi; push rbx; sub rsp, 0xa0; mov rsi, [rcx+0x7b0]`, all
/// position independent).
const OUTPUT_STEP: usize = 0x4e5_9960;
const OUTPUT_PROLOGUE: [u8; 17] = [
    0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xa0, 0x00, 0x00, 0x00, 0x48, 0x8b, 0xb1, 0xb0, 0x07, 0x00,
    0x00,
];
/// The mix group manager (a pointer, title offset) and the `PadHaptics`
/// group's index (u16, a field of the audio engine object at 0x14aa31d00).
const MANAGER: usize = 0xa92_4088;
const PAD_HAPTICS_ID: usize = 0xaa3_6944;
/// In the manager: group count (u32) and the groups (pointer).
const GROUP_COUNT: usize = 0x14;
const GROUPS: usize = 0x18;
const GROUP_SIZE: usize = 0x820;
/// In a group: channel buffer pointers, channel count, output object,
/// output (send) count.
const GROUP_BUFFERS: usize = 0x670;
const GROUP_CHANNELS: usize = 0x7d0;
const GROUP_OUTPUT: usize = 0x7b0;
const GROUP_SENDS: usize = 0x7cc;
const GROUP_CAPACITY: usize = 0x10;
const REGISTERED: usize = 0x1240;
const REGISTERED_COUNT: usize = 0x12d0;
const REGISTERED_MAX: i32 = ((REGISTERED_COUNT - REGISTERED) / 8) as i32;

const PAD_HAPTICS_TAIL: usize = 0x5cb_302b;
const PAD_HAPTICS_TAIL_BYTES: [u8; 5] = [0xe9, 0x70, 0x8a, 0xc4, 0xff];
const REGISTER_GROUP: usize = 0x58f_baa0;
const REGISTER_GROUP_PROLOGUE: [u8; 7] = [0x48, 0x63, 0x81, 0xd0, 0x12, 0x00, 0x00];
const CREATE_GROUP: usize = 0x180_e380;
const CREATE_GROUP_PROLOGUE: [u8; 12] = [
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x38,
];
const ROUTE_TABLE: usize = 0x674_f470;
const ROUTE_FIRST: usize = 2;
const ROUTE_SPEAKER: usize = 6;
const ROUTE_HAPTICS: usize = 7;
const ROUTE_NONE_TARGET: usize = 0x4de_7317;
const ROUTE_HAPTICS_TARGET: usize = 0x4de_7344;
const ROUTE_REWRITE: usize = 0x4de_69cf;
const ROUTE_REWRITE_BYTES: [u8; 10] = [0xbf, 0x02, 0x00, 0x00, 0x00, 0xe9, 0xdf, 0xfd, 0xff, 0xff];
const ROUTE_REWRITE_NEXT: usize = 0x4de_67b8;
const ROUTE6_BRANCH: usize = 0x4de_6bc0;
const ROUTE6_BRANCH_BYTES: [u8; 6] = [0x0f, 0x84, 0xf6, 0x03, 0x00, 0x00];
const ROUTE6_CASE: usize = 0x4de_6fbc;
const SEND: usize = 0x4de_7800;
const SEND_PROLOGUE: [u8; 9] = [0x48, 0x83, 0xec, 0x48, 0x83, 0xf9, 0xff, 0x74, 0x43];
const NO_GROUP: u32 = u32::MAX;
const PAD_CHANNELS: u32 = 2;

const RADIO_GROUP_STORE: usize = 0xb9_a3bd;
const RADIO_GROUP_STORE_BYTES: [u8; 9] = [0x66, 0x41, 0x89, 0x84, 0x24, 0x82, 0x03, 0x00, 0x00];
const RADIO_GROUP_STORE_NEXT: usize = RADIO_GROUP_STORE + RADIO_GROUP_STORE_BYTES.len();
const RADIO_ROUTE_STORE: [u8; 9] = [0x41, 0xc6, 0x84, 0x24, 0x94, 0x03, 0x00, 0x00, 0x06];
const RADIO_UPDATE: usize = 0xb9_9f80;
const RADIO_UPDATE_PROLOGUE: [u8; 19] = [
    0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56, 0x57, 0x55, 0x53, 0x48, 0x81, 0xec, 0x08,
    0x04, 0x00, 0x00,
];
const RADIO_SOUND_B: usize = 0x18;
const SOUND_OF_HANDLE: usize = 0x4da_31b0;
const SOUND_OF_HANDLE_PROLOGUE: [u8; 5] = [0x44, 0x0f, 0xb6, 0x41, 0x06];
const SOUND_STOP: usize = 0x95_19a0;
const SOUND_STOP_PROLOGUE: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const SOUND_STOP_HASH: u32 = 0x7585_d45d;
const RADIO_SEEN_MAX: usize = 64;

/// Samples per channel in a mixer frame.
const FRAME: usize = 256;
/// The mixer's and the controller's rate.
const RATE: u32 = 48_000;
/// Ring capacity in stereo frames (~85 ms); older audio is dropped beyond it.
const RING: usize = 4096;
/// Most frames kept waiting for the player (~43 ms).
const BACKLOG: usize = 2048;
const DEFAULT_GAIN_DB: f32 = 8.0;
/// Safe clamp range for `LARP_HAPTICS_GAIN_DB` (dB).
const GAIN_DB_RANGE: std::ops::RangeInclusive<f32> = -24.0..=24.0;

static IMAGE: AtomicUsize = AtomicUsize::new(0);
static TRAMPOLINE: AtomicUsize = AtomicUsize::new(0);
static HOOKED: AtomicBool = AtomicBool::new(false);
static PLAYER_STARTED: AtomicBool = AtomicBool::new(false);
static ACTIVE: AtomicBool = AtomicBool::new(false);
static STOPPING: AtomicBool = AtomicBool::new(false);
static LOG: AtomicBool = AtomicBool::new(false);
static DESCRIBED: AtomicBool = AtomicBool::new(false);
/// Linear gain, as f32 bits.
static GAIN: AtomicU32 = AtomicU32::new(0);
static SPEAKER_GAIN: AtomicU32 = AtomicU32::new(0x3f80_0000);
static SPEAKER: AtomicBool = AtomicBool::new(true);
static BT_SPEAKER: AtomicBool = AtomicBool::new(true);
static PLAYING: AtomicBool = AtomicBool::new(false);
static BT_SPEAKER_LIVE: AtomicBool = AtomicBool::new(false);
static PAD_GROUP: AtomicUsize = AtomicUsize::new(0);
static PAD_ROUTE: AtomicU32 = AtomicU32::new(NO_GROUP);
static PAD_MANAGER: AtomicUsize = AtomicUsize::new(0);
static PAD_DESCRIBED: AtomicBool = AtomicBool::new(false);
static ROUTED: AtomicU32 = AtomicU32::new(0);
static ROUTE_SLOT: AtomicUsize = AtomicUsize::new(0);
static RADIO: AtomicBool = AtomicBool::new(true);
static RADIO_SLOT: AtomicUsize = AtomicUsize::new(0);
static RADIO_GEN: AtomicU32 = AtomicU32::new(0);
static RADIO_WAS_ON: AtomicBool = AtomicBool::new(false);
static RADIO_SEEN: Mutex<Vec<(usize, u32)>> = Mutex::new(Vec::new());
static RADIO_ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static RADIO_BASE: AtomicUsize = AtomicUsize::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum HapticsSetting {
    Off,
    Auto,
    ForceOn,
}

fn parse_haptics_setting(raw: Option<&str>) -> HapticsSetting {
    let Some(val) = raw.map(str::trim) else {
        return HapticsSetting::Auto;
    };
    if val.is_empty() {
        return HapticsSetting::Auto;
    }
    if val == "0"
        || val.eq_ignore_ascii_case("off")
        || val.eq_ignore_ascii_case("false")
        || val.eq_ignore_ascii_case("no")
    {
        return HapticsSetting::Off;
    }
    if val == "1"
        || val.eq_ignore_ascii_case("on")
        || val.eq_ignore_ascii_case("true")
        || val.eq_ignore_ascii_case("yes")
    {
        return HapticsSetting::ForceOn;
    }
    HapticsSetting::Auto
}

/// Stereo frames from the mixer to the player.
struct Ring {
    data: Box<[[f32; 2]]>,
    start: usize,
    len: usize,
    /// For the log: mixer frames seen, frames dropped, peak before gain.
    frames: u64,
    dropped: u64,
    peak: f32,
}

impl Ring {
    fn new(capacity: usize) -> Self {
        Self {
            data: vec![[0.0; 2]; capacity].into_boxed_slice(),
            start: 0,
            len: 0,
            frames: 0,
            dropped: 0,
            peak: 0.0,
        }
    }

    fn push(&mut self, left: &[f32], right: &[f32]) {
        let cap = self.data.len();
        for (&l, &r) in left.iter().zip(right) {
            if self.len == cap {
                self.start = (self.start + 1) % cap;
                self.len -= 1;
                self.dropped += 1;
            }
            self.data[(self.start + self.len) % cap] = [l, r];
            self.len += 1;
            self.peak = self.peak.max(l.abs()).max(r.abs());
        }
        self.frames += 1;
    }

    /// Takes up to `out.len()` frames; returns how many.
    fn pop_into(&mut self, out: &mut [[f32; 2]]) -> usize {
        let n = out.len().min(self.len);
        let cap = self.data.len();
        for (i, o) in out[..n].iter_mut().enumerate() {
            *o = self.data[(self.start + i) % cap];
        }
        self.start = (self.start + n) % cap;
        self.len -= n;
        n
    }

    /// Drops the oldest frames beyond `max`, so latency stays bounded when
    /// the mixer runs a little faster than the controller.
    fn trim(&mut self, max: usize) {
        if self.len > max {
            let extra = self.len - max;
            self.start = (self.start + extra) % self.data.len();
            self.len = max;
            self.dropped += extra as u64;
        }
    }

    fn clear(&mut self) {
        self.start = 0;
        self.len = 0;
    }
}

static RING_STATE: Mutex<Option<Ring>> = Mutex::new(None);

fn lock() -> std::sync::MutexGuard<'static, Option<Ring>> {
    RING_STATE.lock().unwrap_or_else(|e| e.into_inner())
}

static SPEAKER_RING: Mutex<Option<Ring>> = Mutex::new(None);

fn lock_speaker() -> std::sync::MutexGuard<'static, Option<Ring>> {
    SPEAKER_RING.lock().unwrap_or_else(|e| e.into_inner())
}

fn clear_rings() {
    if let Some(ring) = lock().as_mut() {
        ring.clear();
    }
    if let Some(ring) = lock_speaker().as_mut() {
        ring.clear();
    }
}

fn interleave(
    haptics: &[[f32; 2]],
    speaker: &[[f32; 2]],
    gain: f32,
    speaker_gain: f32,
    channels: usize,
    out: &mut [f32],
) {
    out.fill(0.0);
    if channels < 4 {
        return;
    }
    for (i, o) in out.chunks_exact_mut(channels).enumerate() {
        if let Some(frame) = speaker.get(i) {
            o[0] = (frame[0] * speaker_gain).clamp(-1.0, 1.0);
            o[1] = (frame[1] * speaker_gain).clamp(-1.0, 1.0);
        }
        if let Some(frame) = haptics.get(i) {
            o[2] = (frame[0] * gain).clamp(-1.0, 1.0);
            o[3] = (frame[1] * gain).clamp(-1.0, 1.0);
        }
    }
}

fn decibels_to_gain(raw: Option<&str>, default_db: f32) -> f32 {
    let db = raw
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|db| db.is_finite())
        .map(|db| db.clamp(*GAIN_DB_RANGE.start(), *GAIN_DB_RANGE.end()))
        .unwrap_or(default_db);
    10f32.powf(db / 20.0)
}

#[cfg(test)]
fn gain_from_text(raw: Option<&str>) -> f32 {
    decibels_to_gain(raw, DEFAULT_GAIN_DB)
}

fn speaker_gain_from_text(raw: Option<&str>) -> f32 {
    decibels_to_gain(raw, 0.0)
}

fn gain_from_env(ps5_gain: bool) -> f32 {
    decibels_to_gain(
        std::env::var("LARP_HAPTICS_GAIN_DB").ok().as_deref(),
        default_gain_db(ps5_gain),
    )
}

fn speaker_gain_from_env() -> f32 {
    speaker_gain_from_text(std::env::var("LARP_DS_SPEAKER_GAIN_DB").ok().as_deref())
}

/// Drops queued `PadHaptics` audio when the title's Vibration & Haptics Strength
/// slider is moved to 0 (#17).
pub(super) fn clear_pending() {
    if let Some(ring) = lock().as_mut() {
        ring.clear();
    }
}

/// The `PadHaptics` group, once the title has made it.
///
/// # Safety
/// The title's image is mapped at `base`.
unsafe fn pad_haptics_group(base: usize) -> Option<usize> {
    // SAFETY: globals of the mapped image; the manager and its groups are the
    // title's, alive while its mixer runs.
    unsafe {
        let manager = std::ptr::read_volatile((base + MANAGER) as *const usize);
        if manager == 0 {
            return None;
        }
        let id = std::ptr::read_volatile((base + PAD_HAPTICS_ID) as *const u16);
        let count = std::ptr::read_volatile((manager + GROUP_COUNT) as *const u32);
        let groups = std::ptr::read_volatile((manager + GROUPS) as *const usize);
        (id != 0xffff && u32::from(id) < count && groups != 0)
            .then(|| groups + usize::from(id) * GROUP_SIZE)
    }
}

/// In front of the mixer's per-group output step.
unsafe extern "system" fn output_step(group: usize) -> usize {
    if ACTIVE.load(Ordering::Relaxed) {
        let base = IMAGE.load(Ordering::Relaxed);
        unsafe {
            if pad_haptics_group(base) == Some(group) {
                let feedback = super::Feedback::current();
                if ENABLED.load(Ordering::Acquire) && feedback.enabled() {
                    take(group, feedback);
                }
            } else if SPEAKER.load(Ordering::Relaxed)
                && group != 0
                && PAD_GROUP.load(Ordering::Acquire) == group
            {
                take_speaker(group);
            }
        }
    }
    let original = TRAMPOLINE.load(Ordering::Relaxed);
    // SAFETY: our trampoline executes the displaced prologue and jumps back.
    unsafe { std::mem::transmute::<usize, unsafe extern "system" fn(usize) -> usize>(original)(group) }
}

/// Copies the group's frame into the ring.
///
/// # Safety
/// `group` is the title's `PadHaptics` group, during its output step.
unsafe fn take(group: usize, feedback: super::Feedback) {
    // SAFETY: fields of the title's group; its buffers hold FRAME floats each.
    unsafe {
        let channels = std::ptr::read_volatile((group + GROUP_CHANNELS) as *const u32) as usize;
        let buffers = (group + GROUP_BUFFERS) as *const *const f32;
        if LOG.load(Ordering::Relaxed) && !DESCRIBED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                group = format_args!("{group:#x}"),
                channels,
                output = format_args!(
                    "{:#x}",
                    std::ptr::read_volatile((group + GROUP_OUTPUT) as *const usize)
                ),
                sends = std::ptr::read_volatile((group + GROUP_SENDS) as *const u32),
                "haptics: first PadHaptics frame"
            );
        }
        if channels == 0 {
            return;
        }
        let left = *buffers;
        let right = if channels >= 2 { *buffers.add(1) } else { left };
        if left.is_null() || right.is_null() {
            return;
        }
        let left = std::slice::from_raw_parts(left, FRAME);
        let right = std::slice::from_raw_parts(right, FRAME);
        let mut guard = lock();
        if feedback.allows()
            && let Some(ring) = guard.as_mut()
        {
            ring.push(left, right);
        }
    }
}

unsafe fn take_speaker(group: usize) {
    unsafe {
        if LOG.load(Ordering::Relaxed) && !PAD_DESCRIBED.swap(true, Ordering::Relaxed) {
            tracing::info!(
                group = format_args!("{group:#x}"),
                channels = std::ptr::read_volatile((group + GROUP_CHANNELS) as *const u32),
                "haptics: first Pad (speaker) frame"
            );
        }
        if let Some(ring) = lock_speaker().as_mut() {
            take_mono(group, ring);
        }
    }
}

unsafe fn take_mono(group: usize, ring: &mut Ring) {
    unsafe {
        let channels = std::ptr::read_volatile((group + GROUP_CHANNELS) as *const u32);
        if channels == 0 {
            return;
        }
        let first = std::ptr::read_volatile((group + GROUP_BUFFERS) as *const *const f32);
        if first.is_null() {
            return;
        }
        let mono = std::slice::from_raw_parts(first, FRAME);
        ring.push(mono, mono);
    }
}

type CreateGroup = unsafe extern "system" fn(usize, *const u8, u32, u8, u8, i32) -> usize;
type RegisterGroup = unsafe extern "system" fn(usize, usize) -> usize;

unsafe extern "system" fn after_pad_haptics(manager: usize, group: usize) -> usize {
    let base = IMAGE.load(Ordering::Relaxed);
    unsafe {
        let register = std::mem::transmute::<usize, RegisterGroup>(base + REGISTER_GROUP);
        let result = register(manager, group);
        make_pad_group(
            manager,
            std::mem::transmute::<usize, CreateGroup>(base + CREATE_GROUP),
            register,
        );
        result
    }
}

unsafe fn make_pad_group(manager: usize, create: CreateGroup, register: RegisterGroup) {
    if manager == 0 || PAD_MANAGER.swap(manager, Ordering::AcqRel) == manager {
        return;
    }
    unsafe {
        let capacity = std::ptr::read_volatile((manager + GROUP_CAPACITY) as *const u32);
        let count = std::ptr::read_volatile((manager + GROUP_COUNT) as *const u32);
        let registered = std::ptr::read_volatile((manager + REGISTERED_COUNT) as *const i32);
        if count >= capacity || !(0..REGISTERED_MAX).contains(&registered) {
            tracing::warn!(
                count,
                capacity,
                registered,
                "haptics: no room for the Pad group; the pad speaker's sounds stay on the TV"
            );
            return;
        }
        let group = create(manager, c"Pad".as_ptr().cast(), PAD_CHANNELS, 1, 0, -1);
        let groups = std::ptr::read_volatile((manager + GROUPS) as *const usize);
        if group == 0
            || groups == 0
            || group < groups
            || !(group - groups).is_multiple_of(GROUP_SIZE)
        {
            tracing::warn!("haptics: the title did not make the Pad group");
            return;
        }
        register(manager, group);
        let Ok(id) = u32::try_from((group - groups) / GROUP_SIZE) else {
            return;
        };
        PAD_ROUTE.store(id, Ordering::Release);
        PAD_GROUP.store(group, Ordering::Release);
        refresh_route_six();
        tracing::info!(
            id,
            channels = PAD_CHANNELS,
            group = format_args!("{group:#x}"),
            "haptics: made the Pad group (route 6, the pad speaker's sounds)"
        );
    }
}

fn should_hook_pad_speaker(speaker_enabled: bool) -> bool {
    speaker_enabled
}

pub(super) fn speaker_live_for(bluetooth: bool) -> bool {
    let output_ready = if bluetooth {
        BT_SPEAKER_LIVE.load(Ordering::Acquire)
    } else {
        PLAYING.load(Ordering::Acquire)
    };
    ACTIVE.load(Ordering::Relaxed)
        && output_ready
        && SPEAKER.load(Ordering::Relaxed)
        && PAD_GROUP.load(Ordering::Acquire) != 0
        && PAD_ROUTE.load(Ordering::Acquire) != NO_GROUP
}

pub(super) fn speaker_live() -> bool {
    ACTIVE.load(Ordering::Relaxed)
        && (PLAYING.load(Ordering::Relaxed) || BT_SPEAKER_LIVE.load(Ordering::Relaxed))
        && SPEAKER.load(Ordering::Relaxed)
        && PAD_GROUP.load(Ordering::Acquire) != 0
        && PAD_ROUTE.load(Ordering::Acquire) != NO_GROUP
}

fn route_six() -> u32 {
    if speaker_live() { 6 } else { 2 }
}

fn radio_on() -> bool {
    RADIO.load(Ordering::Relaxed) && speaker_live()
}

fn refresh_route_six() {
    let slot = ROUTE_SLOT.load(Ordering::Acquire);
    if slot != 0 {
        unsafe { (*(slot as *const AtomicU32)).store(route_six(), Ordering::Relaxed) };
    }
    let slot = RADIO_SLOT.load(Ordering::Acquire);
    if slot != 0 {
        unsafe { (*(slot as *const AtomicU32)).store(u32::from(radio_on()), Ordering::Relaxed) };
    }
    let on = radio_on();
    if RADIO_WAS_ON.swap(on, Ordering::Relaxed) != on {
        RADIO_GEN.fetch_add(1, Ordering::Relaxed);
    }
}

fn set_playing(playing: bool) {
    PLAYING.store(playing, Ordering::Release);
    refresh_route_six();
}

fn set_bt_speaker_live(live: bool) {
    if BT_SPEAKER_LIVE.swap(live, Ordering::AcqRel) != live {
        refresh_route_six();
    }
}

extern "system" fn speaker_route(_engine: usize, _route: u32, _flag: u32) -> i32 {
    if speaker_live() {
        ROUTED.fetch_add(1, Ordering::Relaxed);
        PAD_ROUTE.load(Ordering::Acquire) as i32
    } else {
        0
    }
}

fn radio_needs_restart(seen: &mut Vec<(usize, u32)>, emitter: usize, generation: u32) -> bool {
    if generation == 0 {
        return false;
    }
    if let Some(entry) = seen.iter_mut().find(|(e, _)| *e == emitter) {
        if entry.1 == generation {
            return false;
        }
        entry.1 = generation;
        return true;
    }
    if seen.len() >= RADIO_SEEN_MAX {
        seen.remove(0);
    }
    seen.push((emitter, generation));
    true
}

extern "system" fn radio_update(emitter: usize, a: usize, b: usize, c: usize) -> usize {
    let generation = RADIO_GEN.load(Ordering::Relaxed);
    let restart = emitter != 0
        && radio_needs_restart(
            &mut RADIO_SEEN.lock().unwrap_or_else(|e| e.into_inner()),
            emitter,
            generation,
        );
    let base = RADIO_BASE.load(Ordering::Acquire);
    if restart && base != 0 {
        unsafe {
            let sound_of: extern "system" fn(usize) -> usize =
                std::mem::transmute(base + SOUND_OF_HANDLE);
            let stop: extern "system" fn(usize, u8, u32) = std::mem::transmute(base + SOUND_STOP);
            let sound = sound_of(emitter + RADIO_SOUND_B);
            if sound != 0 {
                stop(sound, 1, SOUND_STOP_HASH);
                tracing::info!(
                    emitter = format_args!("{emitter:#x}"),
                    "haptics: police radio restarted on its new route"
                );
            }
        }
    }
    let original: extern "system" fn(usize, usize, usize, usize) -> usize =
        unsafe { std::mem::transmute(RADIO_ORIGINAL.load(Ordering::Acquire)) };
    original(emitter, a, b, c)
}

fn radio_stub(at: usize, flag: usize, back: usize) -> Option<[u8; 44]> {
    let disp = i32::try_from(flag as i64 - (at + 19) as i64).ok()?;
    let mut c = [0u8; 44];
    c[0..9].copy_from_slice(&RADIO_GROUP_STORE_BYTES);
    c[9..11].copy_from_slice(&[0xf7, 0x05]);
    c[11..15].copy_from_slice(&disp.to_le_bytes());
    c[15..19].copy_from_slice(&1u32.to_le_bytes());
    c[19..21].copy_from_slice(&[0x74, 30 - 21]);
    c[21..30].copy_from_slice(&RADIO_ROUTE_STORE);
    c[30..32].copy_from_slice(&[0xff, 0x25]);
    c[36..44].copy_from_slice(&(back as u64).to_le_bytes());
    Some(c)
}

const SELECTOR_SIX_LEN: usize = 94;

fn selector_six(route: usize, send: usize, case: usize) -> [u8; SELECTOR_SIX_LEN] {
    let mut c = [0u8; SELECTOR_SIX_LEN];
    c[0..7].copy_from_slice(&[0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51]);
    c[7..11].copy_from_slice(&[0x48, 0x83, 0xec, 0x48]);
    c[11..17].copy_from_slice(&[0xc5, 0xf8, 0x11, 0x44, 0x24, 0x20]);
    c[17..23].copy_from_slice(&[0xc5, 0xf8, 0x11, 0x4c, 0x24, 0x30]);
    c[23..25].copy_from_slice(&[0x48, 0xb8]);
    c[25..33].copy_from_slice(&(route as u64).to_le_bytes());
    c[33..35].copy_from_slice(&[0x8b, 0x08]);
    c[35..39].copy_from_slice(&[0xc5, 0xca, 0x58, 0xce]);
    c[39..42].copy_from_slice(&[0x49, 0x89, 0xf8]);
    c[42..45].copy_from_slice(&[0x45, 0x31, 0xc9]);
    c[45..47].copy_from_slice(&[0x48, 0xb8]);
    c[47..55].copy_from_slice(&(send as u64).to_le_bytes());
    c[55..57].copy_from_slice(&[0xff, 0xd0]);
    c[57..63].copy_from_slice(&[0xc5, 0xf8, 0x10, 0x44, 0x24, 0x20]);
    c[63..69].copy_from_slice(&[0xc5, 0xf8, 0x10, 0x4c, 0x24, 0x30]);
    c[69..73].copy_from_slice(&[0x48, 0x83, 0xc4, 0x48]);
    c[73..80].copy_from_slice(&[0x41, 0x59, 0x41, 0x58, 0x5a, 0x59, 0x58]);
    c[80..86].copy_from_slice(&[0xff, 0x25, 0x00, 0x00, 0x00, 0x00]);
    c[86..94].copy_from_slice(&(case as u64).to_le_bytes());
    c
}

fn branch_to(at: usize, target: usize) -> Option<[u8; 6]> {
    let rel = i32::try_from(target as i64 - (at + ROUTE6_BRANCH_BYTES.len()) as i64).ok()?;
    let mut je = [0x0f, 0x84, 0, 0, 0, 0];
    je[2..].copy_from_slice(&rel.to_le_bytes());
    Some(je)
}

/// Starts the WASAPI player thread and enables ring capture once (at startup
/// when a PlayStation pad is present or `LARP_DS_HAPTICS=1`, or later when a
/// PlayStation pad connects after launch).
fn start_player() {
    if STOPPING.load(Ordering::Acquire) || PLAYER_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    *lock() = Some(Ring::new(RING));
    *lock_speaker() = Some(Ring::new(RING));
    ACTIVE.store(true, Ordering::Release);
    if let Err(e) = std::thread::Builder::new()
        .name("larp-haptics".into())
        .spawn(player::run)
    {
        ACTIVE.store(false, Ordering::Release);
        PLAYER_STARTED.store(false, Ordering::Release);
        tracing::warn!(error = %e, "haptics: the player thread did not start");
        return;
    }
    tracing::info!(
        gain_db = format_args!(
            "{:.1}",
            20.0 * f32::from_bits(GAIN.load(Ordering::Relaxed)).log10()
        ),
        speaker = SPEAKER.load(Ordering::Relaxed),
        police_radio = RADIO.load(Ordering::Relaxed),
        log = LOG.load(Ordering::Relaxed),
        "haptics: PadHaptics goes to the DualSense's actuators, the Pad group (route 6) to its speaker (LARP_DS_HAPTICS, LARP_DS_SPEAKER, LARP_DS_POLICE_RADIO, LARP_HAPTICS_GAIN_DB, LARP_DS_SPEAKER_GAIN_DB, LARP_HAPTICS_LOG)"
    );
}

static WAKE_SEQ: Mutex<u64> = Mutex::new(0);
static WAKE: Condvar = Condvar::new();

fn wake_seq() -> u64 {
    *WAKE_SEQ
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

pub(super) fn wake_player() {
    let mut seq = WAKE_SEQ
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    *seq = seq.wrapping_add(1);
    WAKE.notify_all();
}

fn wait_for_retry(since_seq: u64, timeout: std::time::Duration) {
    let guard = WAKE_SEQ
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let _ = WAKE.wait_timeout_while(guard, timeout, |seq| {
        *seq == since_seq && !STOPPING.load(Ordering::Acquire)
    });
}

static ENABLED: AtomicBool = AtomicBool::new(true);
static BLUETOOTH_STREAMING: AtomicBool = AtomicBool::new(false);
static MOTORS: AtomicU32 = AtomicU32::new(0);
static BAND: AtomicBool = AtomicBool::new(false);
static DEFERRED: AtomicBool = AtomicBool::new(false);

/// File names the standalone DualSense PS5 mod goes by in a mods folder; it
/// plays the haptics, the pad speaker and the PS5 feel itself.
pub const DUALSENSE_MOD: [&str; 2] = ["dualsense-ps5.dll", "dualsense_ps5.dll"];

/// Whether haptics stream to a DualSense on this link now: its output
/// reports must then leave the rumble-emulation bits clear.
pub(super) fn streaming(bluetooth: bool) -> bool {
    if bluetooth {
        BLUETOOTH_STREAMING.load(Ordering::Acquire)
    } else {
        PLAYING.load(Ordering::Acquire)
    }
}

/// The motor speeds (heavy, light) the title asks of a streaming DualSense,
/// played as a hum.
pub(super) fn set_motors((heavy, light): (u16, u16)) {
    MOTORS.store(u32::from(heavy >> 8) << 8 | u32::from(light >> 8), Ordering::Relaxed);
}

fn motors() -> (f32, f32) {
    let m = MOTORS.load(Ordering::Relaxed);
    (f32::from((m >> 8) as u8) / 255.0, f32::from(m as u8) / 255.0)
}

/// Leaves haptics, the pad speaker and the PS5 feel to [`DUALSENSE_MOD`].
pub(super) fn defer_to_mod() {
    DEFERRED.store(true, Ordering::Release);
}

fn dualsense_mod_loaded() -> bool {
    use windows_sys::Win32::System::LibraryLoader::GetModuleHandleW;
    DUALSENSE_MOD.iter().any(|name| {
        let wide: Vec<u16> = name.encode_utf16().chain([0]).collect();
        !unsafe { GetModuleHandleW(wide.as_ptr()) }.is_null()
    })
}

fn yields_to_mod() -> bool {
    DEFERRED.load(Ordering::Acquire) || dualsense_mod_loaded()
}

#[derive(Default)]
struct Hum {
    t: u32,
}

impl Hum {
    const HEAVY_HZ: f32 = 60.0;
    const LIGHT_HZ: f32 = 160.0;
    const LEVEL: f32 = 0.5;

    fn add(&mut self, frames: &mut [[f32; 2]], (heavy, light): (f32, f32), scale: f32) -> bool {
        if heavy == 0.0 && light == 0.0 {
            self.t = 0;
            return false;
        }
        let step = std::f32::consts::TAU / RATE as f32;
        for frame in frames {
            let t = self.t as f32 * step;
            frame[0] += heavy * Self::LEVEL * scale * (Self::HEAVY_HZ * t).sin();
            frame[1] += light * Self::LEVEL * scale * (Self::LIGHT_HZ * t).sin();
            self.t = (self.t + 1) % (RATE / 20);
        }
        true
    }
}

const BT_STEP: usize = 16;
const BT_BLOCK: usize = BT_STEP * super::playstation::HAPTICS_SAMPLES / 2;
/// DualSense plays each 480-sample Opus frame over one `512 / 48_000 s` tick
/// (`10.6667 ms`, effectively 45 kHz), so resample `512 -> 480` (ratio 16:15).
const BT_SPEAKER_FRAMES: usize = 480;
const BT_SPEAKER_BITRATE: i32 = 160_000;
/// Number of silence frames (~213 ms) sent after speaker audio ends so the
/// controller's Opus decoder decays cleanly before dropping back to `0x32`.
const BT_SPEAKER_TAIL: u32 = 20;
/// The longest Opus frame that fits report `0x35` beside the haptics (a frame at
/// [`BT_SPEAKER_BITRATE`] is 200 bytes).
const BT_SPEAKER_FRAME_MAX: usize = 251;

fn catmull_rom(y0: f32, y1: f32, y2: f32, y3: f32, t: f32) -> f32 {
    0.5 * ((2.0 * y1)
        + (-y0 + y2) * t
        + (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3) * t * t
        + (-y0 + 3.0 * y1 - 3.0 * y2 + y3) * t * t * t)
}

#[derive(Default)]
struct SpeakerResampler {
    hist: [f32; 3],
}

impl SpeakerResampler {
    fn reset(&mut self) {
        self.hist = [0.0; 3];
    }

    fn process(&mut self, input: &[f32; BT_BLOCK], out: &mut [f32; BT_SPEAKER_FRAMES]) {
        let mut buf = [0.0f32; BT_BLOCK + 3];
        buf[..3].copy_from_slice(&self.hist);
        buf[3..].copy_from_slice(input);
        for (k, dst) in out.iter_mut().enumerate() {
            let num = k * 16;
            let idx = num / 15;
            let t = (num % 15) as f32 / 15.0;
            let base = 2 + idx;
            *dst = catmull_rom(buf[base - 1], buf[base], buf[base + 1], buf[base + 2], t)
                .clamp(-1.0, 1.0);
        }
        self.hist.copy_from_slice(&input[BT_BLOCK - 3..]);
    }
}

fn bluetooth_samples(
    band: &mut super::band::Band,
    frames: &[[f32; 2]; BT_BLOCK],
    gain: f32,
) -> [i8; super::playstation::HAPTICS_SAMPLES] {
    let mut out = [0i8; super::playstation::HAPTICS_SAMPLES];
    for (chunk, pair) in frames.chunks_exact(BT_STEP).zip(out.chunks_exact_mut(2)) {
        let mut last = [0.0; 2];
        for frame in chunk {
            last = band.push([frame[0] * gain, frame[1] * gain]);
        }
        for (sample, value) in pair.iter_mut().zip(last) {
            *sample = (value * 127.0).round() as i8;
        }
    }
    out
}

fn default_gain_db(ps5_gain: bool) -> f32 {
    if ps5_gain { 0.0 } else { DEFAULT_GAIN_DB }
}

#[cfg(test)]
fn set_haptics(on: bool) {
    ENABLED.store(on, Ordering::Release);
    if on && HOOKED.load(Ordering::Acquire) && super::playstation::present() {
        start_player();
    } else if !on {
        clear_pending();
    }
    wake_player();
}

/// Called by [`super::playstation`] when a PlayStation pad connects after
/// launch so USB PadHaptics starts automatically even if the pad was asleep or
/// unplugged at startup, and wakes an already-running player thread immediately
/// on USB replug instead of waiting out the 3-second retry sleep.
pub(super) fn on_playstation_connected() {
    if ENABLED.load(Ordering::Acquire) && HOOKED.load(Ordering::Acquire) && !STOPPING.load(Ordering::Acquire) {
        start_player();
        wake_player();
    }
}

/// Stops ring capture and signals the WASAPI player thread to stop on exit.
/// Safe and idempotent when called repeatedly or when haptics was never started.
pub(super) fn stop() {
    STOPPING.store(true, Ordering::Release);
    ACTIVE.store(false, Ordering::Release);
    BLUETOOTH_STREAMING.store(false, Ordering::Release);
    set_playing(false);
    set_bt_speaker_live(false);
    clear_rings();
    wake_player();
}

#[cfg(test)]
pub(super) fn player_started_for_test() -> bool {
    PLAYER_STARTED.load(Ordering::Acquire)
}

#[cfg(test)]
pub(super) fn reset_for_test() {
    STOPPING.store(false, Ordering::Release);
    ACTIVE.store(false, Ordering::Release);
    BLUETOOTH_STREAMING.store(false, Ordering::Release);
    set_bt_speaker_live(false);
}

fn ps5_feel_enabled(
    mode: super::playstation::Mode,
    setting: Option<&str>,
    sony_present: impl FnOnce() -> bool,
) -> bool {
    mode != super::playstation::Mode::Off && super::feel::wanted(setting, sony_present)
}

/// Puts the hook in front of the mixer's output step and starts the player
/// when enabled (on by default when a PlayStation controller is detected or
/// connects later; `LARP_DS_HAPTICS=0` disables it).
///
/// # Safety
/// The image of `size` bytes at `base` stays mapped and nothing of it runs yet.
pub(super) unsafe fn apply_asked(base: usize, size: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc, VirtualProtect,
    };
    let setting = parse_haptics_setting(std::env::var("LARP_DS_HAPTICS").ok().as_deref());
    ENABLED.store(setting != HapticsSetting::Off, Ordering::Release);
    if yields_to_mod() {
        tracing::info!(
            "haptics: dualsense-ps5.dll is in the mods; its haptics, pad speaker and PS5 feel are used instead of ours"
        );
        return;
    }
    let mut sony_at_boot = None;
    let mut sony_present = || *sony_at_boot.get_or_insert_with(super::playstation::present);
    let pad_mode = super::playstation::mode();
    let ps5_feel = ps5_feel_enabled(pad_mode, std::env::var("LARP_DS_PS5_FEEL").ok().as_deref(), &mut sony_present);
    let feel = if ps5_feel {
        // SAFETY: the title is mapped and has yet to start.
        unsafe { super::feel::install(base, size) }
    } else {
        super::feel::Placed::default()
    };
    tracing::info!(
        ps5_gain = feel.gain,
        engine_haptics = feel.engine,
        shake_levels = feel.shake,
        "haptics: DualSense PS5 feel"
    );
    if setting != HapticsSetting::ForceOn && pad_mode == super::playstation::Mode::Off {
        return;
    }
    LOG.store(super::playstation::env_flag("LARP_HAPTICS_LOG"), Ordering::Relaxed);
    if OUTPUT_STEP + OUTPUT_PROLOGUE.len() > size {
        return;
    }
    let at = base + OUTPUT_STEP;
    // SAFETY: inside the mapped image (checked above); nothing runs yet.
    let found = unsafe { std::slice::from_raw_parts(at as *const u8, OUTPUT_PROLOGUE.len()) };
    if found != OUTPUT_PROLOGUE {
        tracing::warn!(
            "haptics: not hooked, the mixer's output step is not the expected code (another build?)"
        );
        return;
    }
    let jump = |to: usize| -> [u8; 14] {
        let mut j = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        j[6..].copy_from_slice(&(to as u64).to_le_bytes());
        j
    };
    // SAFETY: a fresh page of our own for the trampoline.
    let trampoline = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            64,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    }
    .cast::<u8>();
    if trampoline.is_null() {
        return;
    }
    // SAFETY: our page: the displaced prologue, then a jump back after it.
    unsafe {
        std::ptr::copy_nonoverlapping(OUTPUT_PROLOGUE.as_ptr(), trampoline, OUTPUT_PROLOGUE.len());
        let back = jump(at + OUTPUT_PROLOGUE.len());
        std::ptr::copy_nonoverlapping(
            back.as_ptr(),
            trampoline.add(OUTPUT_PROLOGUE.len()),
            back.len(),
        );
    }
    BAND.store(ps5_feel, Ordering::Relaxed);
    GAIN.store(
        gain_from_env(feel.gain).to_bits(),
        Ordering::Relaxed,
    );
    let speaker = parse_haptics_setting(std::env::var("LARP_DS_SPEAKER").ok().as_deref());
    SPEAKER.store(speaker != HapticsSetting::Off, Ordering::Relaxed);
    let bt_speaker = parse_haptics_setting(std::env::var("LARP_DS_BT_SPEAKER").ok().as_deref());
    BT_SPEAKER.store(bt_speaker != HapticsSetting::Off, Ordering::Relaxed);
    SPEAKER_GAIN.store(speaker_gain_from_env().to_bits(), Ordering::Relaxed);
    let radio = parse_haptics_setting(std::env::var("LARP_DS_POLICE_RADIO").ok().as_deref());
    RADIO.store(radio != HapticsSetting::Off, Ordering::Relaxed);
    TRAMPOLINE.store(trampoline as usize, Ordering::Relaxed);
    IMAGE.store(base, Ordering::Relaxed);
    let mut patch = [0x90u8; OUTPUT_PROLOGUE.len()];
    patch[..14].copy_from_slice(&jump(
        output_step as unsafe extern "system" fn(usize) -> usize as usize,
    ));
    let mut old = 0;
    // SAFETY: the title's function head (checked above), made writable for the write and put back.
    unsafe {
        if VirtualProtect(
            at as *const _,
            patch.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            tracing::warn!("haptics: not hooked, the mixer's code would not become writable");
            return;
        }
        std::ptr::copy_nonoverlapping(patch.as_ptr(), at as *mut u8, patch.len());
        VirtualProtect(at as *const _, patch.len(), old, &mut old);
    }
    if should_hook_pad_speaker(speaker != HapticsSetting::Off) {
        if !unsafe { hook_pad_speaker(base, size) } {
            tracing::warn!(
                "haptics: the pad speaker is not hooked (another build?); its sounds stay on the TV"
            );
        }
    } else {
        tracing::info!(
            "haptics: pad speaker disabled (LARP_DS_SPEAKER=0); controller-speaker and police-radio audio stay on main output"
        );
    }
    HOOKED.store(true, Ordering::Release);
    if setting == HapticsSetting::ForceOn || (setting != HapticsSetting::Off && sony_present()) {
        start_player();
    } else {
        tracing::info!(
            "haptics: mixer hook ready in standby (will start automatically when a PlayStation pad connects; LARP_DS_HAPTICS=0 disables)"
        );
    }
}

pub(super) unsafe fn alloc_near(base: usize) -> *mut u8 {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READWRITE, VirtualAlloc,
    };
    const GRANULE: usize = 0x1_0000;
    const REACH: usize = 0x6000_0000;
    let mut at = (base & !(GRANULE - 1)).saturating_sub(GRANULE);
    let lowest = base.saturating_sub(REACH).max(GRANULE);
    while at >= lowest {
        let page = unsafe {
            VirtualAlloc(
                at as *const _,
                0x1000,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };
        if !page.is_null() {
            return page.cast();
        }
        at -= GRANULE;
    }
    std::ptr::null_mut()
}

pub(super) unsafe fn write_image(at: usize, bytes: &[u8]) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READWRITE, VirtualProtect};
    let mut old = 0;
    unsafe {
        if VirtualProtect(
            at as *const _,
            bytes.len(),
            PAGE_EXECUTE_READWRITE,
            &mut old,
        ) == 0
        {
            return false;
        }
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as *const _, bytes.len(), old, &mut old);
    }
    true
}

pub(super) fn absolute_jump(to: usize) -> [u8; 14] {
    let mut j = [0xff, 0x25, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    j[6..].copy_from_slice(&(to as u64).to_le_bytes());
    j
}

unsafe fn hook_pad_speaker(base: usize, size: usize) -> bool {
    let entry = |route: usize| ROUTE_TABLE + (route - ROUTE_FIRST) * 4;
    let in_image = |at: usize, len: usize| at + len <= size;
    if !in_image(PAD_HAPTICS_TAIL, PAD_HAPTICS_TAIL_BYTES.len())
        || !in_image(ROUTE_REWRITE, ROUTE_REWRITE_BYTES.len())
        || !in_image(ROUTE6_BRANCH, ROUTE6_BRANCH_BYTES.len())
        || !in_image(SEND, SEND_PROLOGUE.len())
        || !in_image(RADIO_GROUP_STORE, RADIO_GROUP_STORE_BYTES.len())
        || !in_image(RADIO_UPDATE, RADIO_UPDATE_PROLOGUE.len())
        || !in_image(SOUND_OF_HANDLE, SOUND_OF_HANDLE_PROLOGUE.len())
        || !in_image(SOUND_STOP, SOUND_STOP_PROLOGUE.len())
        || !in_image(REGISTER_GROUP, REGISTER_GROUP_PROLOGUE.len())
        || !in_image(CREATE_GROUP, CREATE_GROUP_PROLOGUE.len())
        || !in_image(entry(ROUTE_HAPTICS), 4)
    {
        return false;
    }
    let bytes =
        |at: usize, len: usize| unsafe { std::slice::from_raw_parts((base + at) as *const u8, len) };
    let table =
        |route: usize| unsafe { std::ptr::read_unaligned((base + entry(route)) as *const i32) };
    let points_at = |route: usize, target: usize| {
        (ROUTE_TABLE as i64 + i64::from(table(route))) == target as i64
    };
    if bytes(PAD_HAPTICS_TAIL, PAD_HAPTICS_TAIL_BYTES.len()) != PAD_HAPTICS_TAIL_BYTES
        || bytes(ROUTE_REWRITE, ROUTE_REWRITE_BYTES.len()) != ROUTE_REWRITE_BYTES
        || bytes(ROUTE6_BRANCH, ROUTE6_BRANCH_BYTES.len()) != ROUTE6_BRANCH_BYTES
        || bytes(SEND, SEND_PROLOGUE.len()) != SEND_PROLOGUE
        || bytes(RADIO_GROUP_STORE, RADIO_GROUP_STORE_BYTES.len()) != RADIO_GROUP_STORE_BYTES
        || bytes(RADIO_UPDATE, RADIO_UPDATE_PROLOGUE.len()) != RADIO_UPDATE_PROLOGUE
        || bytes(SOUND_OF_HANDLE, SOUND_OF_HANDLE_PROLOGUE.len()) != SOUND_OF_HANDLE_PROLOGUE
        || bytes(SOUND_STOP, SOUND_STOP_PROLOGUE.len()) != SOUND_STOP_PROLOGUE
        || bytes(REGISTER_GROUP, REGISTER_GROUP_PROLOGUE.len()) != REGISTER_GROUP_PROLOGUE
        || bytes(CREATE_GROUP, CREATE_GROUP_PROLOGUE.len()) != CREATE_GROUP_PROLOGUE
        || !points_at(ROUTE_SPEAKER, ROUTE_NONE_TARGET)
        || !points_at(ROUTE_HAPTICS, ROUTE_HAPTICS_TARGET)
    {
        return false;
    }
    let page = unsafe { alloc_near(base) };
    if page.is_null() {
        return false;
    }
    let page = page as usize;
    let tail_stub = page;
    let route_stub = page + 16;
    let rewrite_stub = page + 32;
    let slot = page + 64;
    let radio_flag = page + 72;
    let radio_at = page + 96;
    let update_trampoline = page + 160;
    let update_stub = page + 208;
    let selector_stub = page + 240;
    let rel = |from: usize, to: usize| i32::try_from(to as i64 - from as i64).ok();
    let (Some(tail_rel), Some(route_rel), Some(rewrite_rel), Some(slot_rel)) = (
        rel(base + PAD_HAPTICS_TAIL + PAD_HAPTICS_TAIL_BYTES.len(), tail_stub),
        rel(base + ROUTE_TABLE, route_stub),
        rel(base + ROUTE_REWRITE + 5, rewrite_stub),
        rel(rewrite_stub + 6, slot),
    ) else {
        return false;
    };
    let Some(update_rel) = rel(base + RADIO_UPDATE + 5, update_stub) else {
        return false;
    };
    let (Some(radio), Some(radio_rel)) = (
        radio_stub(radio_at, radio_flag, base + RADIO_GROUP_STORE_NEXT),
        rel(base + RADIO_GROUP_STORE + 5, radio_at),
    ) else {
        return false;
    };
    let Some(selector_branch) = branch_to(base + ROUTE6_BRANCH, selector_stub) else {
        return false;
    };
    let selector = selector_six(
        std::ptr::from_ref(&PAD_ROUTE) as usize,
        base + SEND,
        base + ROUTE6_CASE,
    );
    unsafe {
        let after =
            absolute_jump(after_pad_haptics as unsafe extern "system" fn(usize, usize) -> usize as usize);
        std::ptr::copy_nonoverlapping(after.as_ptr(), tail_stub as *mut u8, after.len());
        let route =
            absolute_jump(speaker_route as extern "system" fn(usize, u32, u32) -> i32 as usize);
        std::ptr::copy_nonoverlapping(route.as_ptr(), route_stub as *mut u8, route.len());
        let mut load = [0x8b, 0x3d, 0, 0, 0, 0];
        load[2..].copy_from_slice(&slot_rel.to_le_bytes());
        std::ptr::copy_nonoverlapping(load.as_ptr(), rewrite_stub as *mut u8, load.len());
        let on = absolute_jump(base + ROUTE_REWRITE_NEXT);
        std::ptr::copy_nonoverlapping(on.as_ptr(), (rewrite_stub + 6) as *mut u8, on.len());
        (*(slot as *const AtomicU32)).store(2, Ordering::Relaxed);
        std::ptr::copy_nonoverlapping(radio.as_ptr(), radio_at as *mut u8, radio.len());
        (*(radio_flag as *const AtomicU32)).store(0, Ordering::Relaxed);
        let prologue = RADIO_UPDATE_PROLOGUE;
        std::ptr::copy_nonoverlapping(
            prologue.as_ptr(),
            update_trampoline as *mut u8,
            prologue.len(),
        );
        let back = absolute_jump(base + RADIO_UPDATE + prologue.len());
        std::ptr::copy_nonoverlapping(
            back.as_ptr(),
            (update_trampoline + prologue.len()) as *mut u8,
            back.len(),
        );
        let ours = absolute_jump(
            radio_update as extern "system" fn(usize, usize, usize, usize) -> usize as usize,
        );
        std::ptr::copy_nonoverlapping(ours.as_ptr(), update_stub as *mut u8, ours.len());
        std::ptr::copy_nonoverlapping(selector.as_ptr(), selector_stub as *mut u8, selector.len());
    }
    ROUTE_SLOT.store(slot, Ordering::Release);
    RADIO_SLOT.store(radio_flag, Ordering::Release);
    RADIO_ORIGINAL.store(update_trampoline, Ordering::Release);
    RADIO_BASE.store(base, Ordering::Release);
    let mut update_jump = [0xe9, 0, 0, 0, 0];
    update_jump[1..].copy_from_slice(&update_rel.to_le_bytes());
    let mut radio_jump = [0xe9, 0, 0, 0, 0, 0x0f, 0x1f, 0x40, 0x00];
    radio_jump[1..5].copy_from_slice(&radio_rel.to_le_bytes());
    let mut tail = [0xe9, 0, 0, 0, 0];
    tail[1..].copy_from_slice(&tail_rel.to_le_bytes());
    let mut rewrite = [0xe9, 0, 0, 0, 0];
    rewrite[1..].copy_from_slice(&rewrite_rel.to_le_bytes());
    unsafe {
        write_image(base + PAD_HAPTICS_TAIL, &tail)
            && write_image(base + entry(ROUTE_SPEAKER), &route_rel.to_le_bytes())
            && write_image(base + ROUTE6_BRANCH, &selector_branch)
            && write_image(base + ROUTE_REWRITE, &rewrite)
            && write_image(base + RADIO_GROUP_STORE, &radio_jump)
            && write_image(base + RADIO_UPDATE, &update_jump)
    }
}

/// Plays the ring on the controller's audio endpoint.
mod player;

/// Hooks the mixer when `LARP_DS_HAPTICS` is on (default on when a PlayStation
/// controller is detected; `0` disables), once, in the main image.
pub(super) fn install() {
    static INSTALLED: AtomicBool = AtomicBool::new(false);
    if INSTALLED.swap(true, Ordering::AcqRel) {
        return;
    }
    let Some(base) = crate::runtime::main_image() else {
        return;
    };
    // SAFETY: called while the HLE modules are set up, before the title runs.
    unsafe { apply_asked(base, crate::runtime::image_size(base)) };
}

#[cfg(test)]
mod tests;
