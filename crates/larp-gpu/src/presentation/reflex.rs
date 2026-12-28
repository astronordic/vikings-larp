// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later.
//! Reflex (NVIDIA's low latency mode): the driver holds the title's update
//! thread at the start of a game tick until the card can take the frame that
//! tick makes, so the frame's input is read as late as it can be and no
//! frame waits in the queue behind another.
//!
//! The driver needs two things from an application: a call in which it may
//! sleep, just before a frame's simulation reads its input, and markers that
//! say where a frame's simulation, its submission and its present begin and
//! end, each with the frame's number. The title has neither (a console has
//! no such driver), so the layer gives both from what it knows of the
//! title's frame:
//!
//! - The sleep and the simulation's markers stand around the title's
//!   in-game tick (`larp_game::hooks::Hooks::ingame_tick`), on its update
//!   thread: the tick runs the job graph that reads the pads, updates the
//!   game, then waits for the render thread and builds the frame's draws.
//! - The submit thread takes the frame at the origin event
//!   ([`crate::frame`]), but its submission is marked as beginning only when
//!   the blocking wait for the flip before its present has returned
//!   ([`submit_begin`]): the frame pacer's sleep there is the layer's, not
//!   the title's work, and counted as submission it would have the driver's
//!   predictor sleep the next tick for it as well. Where no such wait comes,
//!   the submission is marked as beginning at the present. It ends at its
//!   present; the present's markers stand around the layer's present of it.
//!   Passing the pacer's interval to the driver is opt-in ([`frame_limit`]).
//!   With frame generation that is where the frame is handed over: the driver puts the
//!   number on the swap chain's next present, whichever picture that shows.
//!
//! A frame's number is given at its tick and has to stand on its present,
//! which another thread makes a tick or two later. It goes there with the
//! frame, by the three places where the title hands a frame on:
//!
//! - The update thread flips the frame heaps once in the tick, when the
//!   render thread has finished the frame before and before it is let into
//!   this one ([`frame_built`]): the tick's number waits there for the
//!   render thread. A number still waiting from an earlier flip is of a
//!   frame the render thread never began.
//! - The render thread begins a frame by posting its token item to the
//!   submit thread ([`frame_posted`], `Hooks::post_frame_token`): the
//!   number joins a queue in the items' order, or with no number waiting
//!   (a frame no tick built: the loading screen) a new one does.
//! - The submit thread runs that item as the origin event and takes the
//!   queue's oldest number; the present that follows carries it.
//!
//! A tick that builds no frame (a change of the game's state) marks a
//! simulation whose number no present takes. A present of a frame no tick
//! simulated (the loading screen) has its simulation marked, empty, just
//! before its submission, so no number carries submission and present
//! markers without a simulation before them.
//!
//! The calls are NVAPI's (`nvapi64.dll`), the driver's own. The frames'
//! numbers come from one counter, first marked at their ticks and presented
//! in the ticks' order, except where frames of ticks and frames of none mix
//! (into and out of the loading screen).
//!
//! While the processor limits the frame rate there is no queue in front of
//! the card to keep short, and the driver's sleep only delays the next
//! frame. [`CpuBound`] tells such stretches by the card's idle time, and
//! the tick then goes without the sleep. The driver's low latency mode is
//! paused with it ([`Frames::pace`]): left on, the driver makes up for the
//! missing sleep by blocking inside `Present`. The markers go on, and with
//! them the reports [`CpuBound`] reads. Streamline follows a separate
//! policy for unlocked DLSS-G ([`sl_sleep_now`]).
//!
//! The mode is asked for ([`set`]: off, on, or on with boost, which also
//! holds the card at its highest clock whatever the load) by the layer's
//! settings, at the start and from its menu while the title runs. What is
//! asked for is given to the driver by the title's thread that next comes
//! to a tick, an origin event or a present, so these calls are first made
//! where the host device is sure to be there; the driver profile
//! has loaded NVAPI before the device (`crate::nvprofile`).

use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock, PoisonError};
use std::time::{Duration, Instant};

use windows::core::Interface;

use crate::framewarp::mfg::{self, Arch};

/// NVAPI's functions, by their numbers for `nvapi_QueryInterface`.
const INITIALIZE: u32 = 0x0150_E828;
const SET_SLEEP_MODE: u32 = 0xAC1C_A9E0;
const SLEEP: u32 = 0x852C_D1D2;
const SET_LATENCY_MARKER: u32 = 0xD998_4C05;
const GET_LATENCY: u32 = 0x1A58_7F9C;

/// `NV_SET_SLEEP_MODE_PARAMS_V1`.
#[repr(C)]
struct SleepMode {
    version: u32,
    low_latency: u8,
    boost: u8,
    /// The shortest frame the driver's sleep allows, 0 for no limit.
    minimum_interval_us: u32,
    use_markers: u8,
    use_min_queue_time: u8,
    reserved: [u8; 30],
}

/// `NV_LATENCY_MARKER_PARAMS_V1`.
#[repr(C)]
struct Marker {
    version: u32,
    frame: u64,
    kind: u32,
    reserved0: u64,
    reserved: [u8; 56],
}

/// `NV_LATENCY_RESULT_PARAMS_V1::FrameReport`: what the driver saw of one
/// frame, by the number its markers carried.
#[repr(C)]
#[derive(Clone, Copy)]
struct FrameReport {
    frame: u64,
    input_sample: u64,
    /// Each pair a start and an end.
    simulation: [u64; 2],
    submit: [u64; 2],
    present: [u64; 2],
    driver: [u64; 2],
    os_queue: [u64; 2],
    gpu_start: u64,
    gpu_end: u64,
    /// From `gpu_start` to `gpu_end` without the idle stretches between.
    gpu_active_us: u32,
    /// From the `gpu_end` of the frame before to this one's.
    gpu_frame_us: u32,
    reserved: [u8; 120],
}

impl FrameReport {
    const ZERO: Self = Self {
        frame: 0,
        input_sample: 0,
        simulation: [0; 2],
        submit: [0; 2],
        present: [0; 2],
        driver: [0; 2],
        os_queue: [0; 2],
        gpu_start: 0,
        gpu_end: 0,
        gpu_active_us: 0,
        gpu_frame_us: 0,
        reserved: [0; 120],
    };

    fn has_gpu_times(&self) -> bool {
        self.gpu_start != 0 && self.gpu_end > self.gpu_start && self.gpu_active_us != 0
    }
}

/// `NV_LATENCY_RESULT_PARAMS_V1`: the newest finished frame is the last
/// report, and all are zero until the driver has enough of them.
#[repr(C)]
struct LatencyResults {
    version: u32,
    reports: [FrameReport; REPORTS],
    reserved: [u8; 32],
}

const REPORTS: usize = 64;

const _: () = assert!(size_of::<SleepMode>() == 44 && size_of::<Marker>() == 88);
// The sizes and places a C++ compiler gives NVIDIA's `nvapi.h`.
const _: () = {
    use std::mem::offset_of;
    assert!(size_of::<FrameReport>() == 240);
    assert!(offset_of!(FrameReport, simulation) == 16);
    assert!(offset_of!(FrameReport, submit) == 32);
    assert!(offset_of!(FrameReport, present) == 48);
    assert!(offset_of!(FrameReport, driver) == 64);
    assert!(offset_of!(FrameReport, os_queue) == 80);
    assert!(offset_of!(FrameReport, gpu_start) == 96);
    assert!(offset_of!(FrameReport, gpu_end) == 104);
    assert!(offset_of!(FrameReport, gpu_active_us) == 112);
    assert!(offset_of!(FrameReport, gpu_frame_us) == 116);
    assert!(offset_of!(FrameReport, reserved) == 120);
    assert!(size_of::<LatencyResults>() == 15_400 && align_of::<LatencyResults>() == 8);
    assert!(offset_of!(LatencyResults, reports) == 8);
    assert!(offset_of!(LatencyResults, reserved) == 15_368);
    assert!(version::<LatencyResults>() == 0x1_3C28);
};

/// A structure's version word: its size, and version 1 above it.
pub(crate) const fn version<T>() -> u32 {
    size_of::<T>() as u32 | 1 << 16
}

/// `NV_LATENCY_MARKER_TYPE`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
enum Kind {
    SimulationStart = 0,
    SimulationEnd = 1,
    SubmitStart = 2,
    SubmitEnd = 3,
    PresentStart = 4,
    PresentEnd = 5,
}

impl SleepMode {
    fn new(low_latency: bool, boost: bool, limit: u32) -> Self {
        Self {
            version: version::<Self>(),
            low_latency: u8::from(low_latency),
            boost: u8::from(boost),
            minimum_interval_us: if low_latency { limit } else { 0 },
            use_markers: 1,
            use_min_queue_time: 0,
            reserved: [0; 30],
        }
    }
}

struct Api {
    /// The host device (it lives as long as the process), as NVAPI takes it.
    device: usize,
    set_sleep_mode: unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32,
    sleep: unsafe extern "C" fn(*mut c_void) -> i32,
    marker: unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32,
    /// Not there with an old driver: Reflex works without it, and the
    /// automatic policy then keeps the sleep.
    latency: Option<unsafe extern "C" fn(*mut c_void, *mut LatencyResults) -> i32>,
}

impl Api {
    /// Gives the driver its low latency mode: NVAPI's status.
    fn give_mode(&self, low_latency: bool, boost: bool, limit: u32) -> i32 {
        let mut mode = SleepMode::new(low_latency, boost, limit);
        // SAFETY: the host device and a structure of the version it names.
        // The mode is the device's: a swap chain made later takes it.
        unsafe { (self.set_sleep_mode)(self.device as *mut c_void, &mut mode) }
    }
}

/// What the driver's low latency mode is asked to be.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Mode {
    Off = 0,
    On = 1,
    /// On, and the card held at its highest clock.
    Boost = 2,
}

/// NVAPI's calls, or why there are none; looked for when the mode is first
/// asked to be on.
static API: OnceLock<Result<Api, String>> = OnceLock::new();
/// The mode asked for, the one last given to the driver (`NONE` before the
/// first), and whether the driver took it. A pause while the processor limits
/// the frame rate changes none of them: it is in [`Frames`] alone.
static WANTED: AtomicU8 = AtomicU8::new(Mode::On as u8);
static GIVEN: AtomicU8 = AtomicU8::new(NONE);
static ACTIVE: AtomicBool = AtomicBool::new(false);
const NONE: u8 = u8::MAX;

/// The shortest frame the driver's sleep is to allow (microseconds, 0: no
/// limit): the frame pacer's interval ([`frame_limit`]); and the one last
/// given with the mode on.
static INTERVAL_US: AtomicU32 = AtomicU32::new(0);
static GIVEN_LIMIT_US: AtomicU32 = AtomicU32::new(0);

/// Whether the card is to be kept awake whatever the mode
/// ([`crate::cardawake`]), and whether the driver was last told so.
static LIFT: AtomicBool = AtomicBool::new(false);
static GIVEN_LIFT: AtomicBool = AtomicBool::new(false);

/// Asks that the card stay at its highest performance state whatever the load,
/// or no longer. The driver hears of it as it does of the mode, at the title's
/// next tick or present ([`give_lift`]).
pub(crate) fn lift(awake: bool) {
    LIFT.store(awake, Relaxed);
}

/// One thread at a time gives the driver a mode ([`give`], [`give_lift`]).
static GIVING: Mutex<()> = Mutex::new(());

/// The frame pacer's interval (`crate::frame`: the title's, or the
/// `frame_rate` cap) changed. By default (`LARP_REFLEX_FRAME_LIMIT` unset,
/// matching VODKA v0.7.7 `minimum_interval_us = 0`), Reflex does NOT enforce a
/// second frame cap alongside `frame::Clock` (preventing double frame-capping
/// and phase beating against `LARP_FLIP_REBASE`). Explicit
/// `LARP_REFLEX_FRAME_LIMIT=1|on|true|yes` opts into passing `interval` to
/// NVAPI/Streamline. Active frame generation always
/// suppresses this limit so it cannot cap generated output.
pub(crate) fn frame_limit(interval: Duration) {
    INTERVAL_US.store(limit_us(interval, true), Relaxed);
}

/// `LARP_REFLEX_FRAME_LIMIT`: opt-in (`1|on|true|yes`, default off).
fn limit_switch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| default_off(std::env::var("LARP_REFLEX_FRAME_LIMIT").ok().as_deref()))
}

fn default_off(asked: Option<&str>) -> bool {
    asked
        .map(str::trim)
        .is_some_and(|v| ["1", "on", "true", "yes"].iter().any(|k| v.eq_ignore_ascii_case(k)))
}

/// The shared opt-in is suppressed during generation because the driver
/// counts generated presents too. An explicit Streamline override can
/// instead select the base interval, the output interval or a fixed limit.
fn limit_now(wanted: u8) -> u32 {
    if wanted == Mode::Off as u8 {
        return 0;
    }
    let interval = INTERVAL_US.load(Relaxed);
    if crate::streamline::active() {
        // Explicit Streamline limits are separate from the shared opt-in.
        // Respect the same hard opt-out as streamline::reflex_options.
        static LIMIT: OnceLock<Limit> = OnceLock::new();
        let policy = *LIMIT.get_or_init(|| {
            if std::env::var("LARP_REFLEX_FRAME_LIMIT").is_ok_and(|v| {
                ["0", "off", "false", "no"].iter().any(|k| v.trim().eq_ignore_ascii_case(k))
            }) {
                return Limit::Off;
            }
            parse_limit(&std::env::var("LARP_SL_REFLEX_LIMIT").unwrap_or_default())
        });
        if policy != Limit::Off {
            let generated = if policy == Limit::Output && crate::dlssfg::running() { crate::dlssfg::generated_each() } else { 0 };
            return sl_limit_us(policy, true, interval, generated);
        }
    }
    if limit_switch() { output_limit(interval, interval != 0 && fg_now()) } else { 0 }
}

fn output_limit(limit: u32, fg: bool) -> u32 {
    if fg { 0 } else { limit }
}

/// DLSS frame generation through Streamline: given with the options, which
/// then also leave out the marker optimization (`crate::streamline`) and
/// promote Reflex `Off` to `On`.
fn streamline_fg_now() -> bool {
    crate::streamline::active() && crate::dlssfg::dlss_wanted()
}

fn any_fg(asked: bool, generated_each: u32) -> bool {
    asked || generated_each != 0
}

/// Whether frame generation is asked for or still active.
fn fg_now() -> bool {
    any_fg(streamline_fg_now(), crate::dlssfg::generated_each())
}

/// [`streamline_fg_now`] as last given to Streamline.
static GIVEN_FG: AtomicBool = AtomicBool::new(false);

/// Whether the Streamline frame generation state differs from now while on.
fn fg_stale(wanted: u8) -> bool {
    wanted != Mode::Off as u8
        && crate::streamline::active()
        && (GIVEN_FG.load(Relaxed) != crate::dlssfg::dlss_wanted()
            || GIVEN_OWN.load(Relaxed) != own_hold_now(GIVEN_LIMIT_US.load(Relaxed)))
}

/// The driver's `minimum_interval_us` for a pacer interval.
fn limit_us(interval: Duration, on: bool) -> u32 {
    if on { u32::try_from(interval.as_micros()).unwrap_or(u32::MAX) } else { 0 }
}

/// Whether the mode has to be given again: what is asked for changed, or,
/// with the mode on, the frame limit did.
fn stale(given: u8, wanted: u8, given_limit: u32, limit: u32) -> bool {
    given != wanted || (wanted != Mode::Off as u8 && given_limit != limit)
}

/// Asks for `mode`, from any thread at any time.
pub fn set(mode: Mode) {
    WANTED.store(mode as u8, Relaxed);
}

/// For the settings menu: how the mode stands now.
pub fn status() -> String {
    let wanted = wanted_now();
    let missing = API.get().and_then(|api| api.as_ref().err());
    status_of(wanted, GIVEN.load(Relaxed), ACTIVE.load(Relaxed), missing.map(String::as_str))
}

fn status_of(wanted: u8, given: u8, active: bool, missing: Option<&str>) -> String {
    if given != wanted {
        return "Given to the driver at the title's next frame.".to_owned();
    }
    match missing {
        Some(why) if wanted != Mode::Off as u8 => format!("Not there: {why}."),
        _ if wanted != Mode::Off as u8 && !active => "The driver refused the mode.".to_owned(),
        _ => String::new(),
    }
}

/// Where the calls go: Streamline's where it is set up
/// (`crate::streamline`: DLSS frame generation needs Reflex to go through
/// it), else NVAPI's.
#[derive(Clone, Copy)]
enum Backend {
    Nvapi(&'static Api),
    Streamline,
}

/// Effective Reflex mode: while DLSS frame generation through Streamline is
/// enabled, `Off` is promoted to `On`, because DLSS-G requires Reflex.
fn effective(wanted: u8, dlss: bool) -> u8 {
    if wanted == Mode::Off as u8 && dlss { Mode::On as u8 } else { wanted }
}

fn wanted_now() -> u8 {
    let wanted = WANTED.load(Relaxed);
    effective(wanted, wanted == Mode::Off as u8 && streamline_fg_now())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Limit {
    Off,
    Base,
    Output,
    Fixed(u32),
}

fn parse_limit(value: &str) -> Limit {
    match value.trim() {
        "" | "0" | "off" => Limit::Off,
        "base" => Limit::Base,
        "output" => Limit::Output,
        other => match other.parse::<u32>() {
            Ok(us @ 1_000..=200_000) => Limit::Fixed(us),
            _ => {
                tracing::warn!(value, "Invalid LARP_SL_REFLEX_LIMIT, leaving the Streamline limit off");
                Limit::Off
            }
        },
    }
}

fn sl_limit_us(limit: Limit, on: bool, interval_us: u32, generated_each: u32) -> u32 {
    if !on || interval_us == 0 {
        return 0;
    }
    match limit {
        Limit::Off => 0,
        Limit::Base => interval_us,
        Limit::Output => interval_us.div_ceil(generated_each.saturating_add(1)),
        Limit::Fixed(us) => us,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlSleep {
    /// The layer's own hold ([`crate::tickhold`]) while nothing limits the
    /// frame rate and no frames are generated, or by native 2x DLSS-G only
    /// ([`own_hold`]). Else call
    /// `slReflexSleep` normally on native RTX 40/50 DLSS-G (and whenever
    /// `LARP_SL_REFLEX_LIMIT` is active), and skip
    /// `slReflexSleep` only while a non-native DLSS-G unlocker (MFG Unlocker or
    /// DLSS INT8 FG proxy) owns presentation. Keeps `slReflexSetOptions` and
    /// every Reflex frame marker in all cases.
    ///
    /// The RTX 4090 native 2x ABBA test measured 17-20 stutters per lap
    /// without sleep and 3.5-4 with sleep. In the RTX 3070 unlocker VIrage
    /// A/B, skipping sleep improved frame pacing.
    Auto,
    Always,
    Off,
    /// The layer's own hold whatever generates frames.
    Hold,
}

fn parse_sl_sleep(value: &str) -> SlSleep {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => SlSleep::Auto,
        "1" | "on" | "true" | "always" => SlSleep::Always,
        "0" | "off" | "false" => SlSleep::Off,
        "hold" => SlSleep::Hold,
        _ => {
            tracing::warn!(value, "Invalid LARP_SL_REFLEX_SLEEP, using auto");
            SlSleep::Auto
        }
    }
}

const fn should_sl_sleep(
    policy: SlSleep,
    dlss_fg_running: bool,
    dlss_fg_unlocker: bool,
    limit_active: bool,
) -> bool {
    match policy {
        SlSleep::Auto => !(dlss_fg_running && dlss_fg_unlocker) || limit_active,
        SlSleep::Always => true,
        SlSleep::Off => false,
        // What the hold does not take ([`own_hold`]) is the driver's.
        SlSleep::Hold => true,
    }
}

/// Whether the layer holds the ticks itself ([`crate::tickhold`]) with the
/// mode on through Streamline, in place of the driver's sleep. The driver's
/// low latency mode is then off and the markers go on: with it on a present
/// stands until the card is nearly done with its frame, and what the title's
/// thread sends behind it comes too late for the card.
///
/// Standing still at DLSS Quality with ray tracing on a 16 GB card: 35.9 fps
/// with the driver's sleep, the card without work for 1.8 ms of a frame, and
/// 39.5 with the hold, 0.01 ms; the time from one frame's end on the card to
/// the next changed by over 2 ms in 34 % and 0.5 % of the frames; a frame
/// done 46 and 50 ms after its tick began. With native 2x DLSS-G on top
/// 28.8 and 35.4 fps of the title's own frames, the card without work for
/// 5.1 and 0.5 ms of each, a frame done 56 and 55 ms after its tick; with
/// neural rendering too 22.2 and 23.6 fps, 65 and 74 ms, and nine of ten
/// pictures on the screen 20.4 to 24.5 and 20.0 to 22.4 ms after the one
/// before.
///
/// Not with a frame rate limit, a screen's refresh to wait for or a hold that
/// found its presents standing whatever it did: those are the driver's to
/// pace. Nor with a generator it was not measured with (`other_fg`), unless
/// asked for.
const fn own_hold(policy: SlSleep, other_fg: bool, limited: bool, refresh: bool, given_up: bool) -> bool {
    let wanted = match policy {
        SlSleep::Auto => !other_fg,
        SlSleep::Hold => true,
        SlSleep::Always | SlSleep::Off => false,
    };
    wanted && !limited && !refresh && !given_up
}

/// Whether what generates frames is something else than DLSS-G as the card
/// has it, one frame to each of the title's: more of them, or DLSS-G unlocked.
fn other_fg(any: bool, dlss_each: u32, unlocker: bool) -> bool {
    any && (dlss_each != 1 || unlocker)
}

/// Whether the hold does better than the driver's sleep: asked for by name it
/// has the ticks whatever it is good for; with frames generated as
/// [`crate::tickhold::useful`] says; with none always. The
/// driver's mode costs frames even where its sleep does nothing: standing still
/// with the title's threads the limit 42.0 fps, a frame done 55.0 ms after its
/// tick, and 44.9 fps, 56.6 ms with the hold; the time of a frame changed by 1.4
/// and 0.9 ms (median) from one to the next.
const fn hold_is_better(policy: SlSleep, generated: bool, useful: bool) -> bool {
    matches!(policy, SlSleep::Hold) || !generated || useful
}

/// [`own_hold`] as things stand, and as last given to the driver.
fn own_hold_now(limit: u32) -> bool {
    let refresh = crate::host::vsync_requested() && !crate::tickhold::roomy();
    let any = fg_now();
    let each = paced_as(crate::dlssfg::dlss_wanted_count(), native_most(mfg::arch()));
    let other = any && other_fg(any, each, unlocker_skips_sleep());
    let policy = sl_sleep_policy();
    hold_is_better(policy, any, crate::tickhold::useful())
        && own_hold(policy, other, limit != 0, refresh, crate::tickhold::given_up())
}

static GIVEN_OWN: AtomicBool = AtomicBool::new(false);

fn sl_sleep_policy() -> SlSleep {
    static POLICY: OnceLock<SlSleep> = OnceLock::new();
    *POLICY.get_or_init(|| {
        let policy = parse_sl_sleep(&std::env::var("LARP_SL_REFLEX_SLEEP").unwrap_or_default());
        match policy {
            SlSleep::Auto => {}
            SlSleep::Always => {
                tracing::info!("LARP_SL_REFLEX_SLEEP=1 forces slReflexSleep even while an unlocked DLSS Frame Generation stack is active");
            }
            SlSleep::Off => {
                tracing::info!("LARP_SL_REFLEX_SLEEP=0 disables slReflexSleep through Streamline, keeping frame markers");
            }
            SlSleep::Hold => {
                tracing::info!("LARP_SL_REFLEX_SLEEP=hold: the layer holds the game ticks itself whatever generates frames");
            }
        }
        policy
    })
}

/// The most frames to each of the title's that DLSS-G makes on a card of this
/// family with nothing unlocked.
const fn native_most(arch: Arch) -> u32 {
    match arch {
        Arch::Blackwell => 5,
        Arch::Ada => 1,
        Arch::AmpereTuring | Arch::Other => 0,
    }
}

/// An RTX 40 with its gate opened is paced in 3x and 4x like in its own 2x.
/// What an RTX 50 makes above 2x stays the driver's to pace.
const fn paced_as(each: u32, native: u32) -> u32 {
    if native == 1 && each > 1 { 1 } else { each }
}

/// Whether an unlocker's generation goes without hold and sleep: only on a card
/// that makes no frame itself, or with the INT8 proxy.
const fn skips_sleep(proxy: bool, unlocked: bool, native: u32) -> bool {
    unlocked && (proxy || native == 0)
}

/// Whether the frames generated now are an unlocker's work. One that is only
/// there does not count: the launcher loads it whatever is asked for, and the
/// built-in Ada gate opens before any extra frame is. Up to the card's own
/// count ([`native_most`]) the regular sleep stays. Without it no tick was held
/// back at 2x on an RTX 40, and a frame was done 63 to 90 ms after its tick.
/// `proxy`: the INT8 one, which makes every generated frame itself.
const fn unlocked_generation(proxy: bool, unlocker: bool, generated_each: u32, native: u32) -> bool {
    proxy || (unlocker && generated_each > native)
}

fn int8_proxy() -> bool {
    // The INT8 loader runs before Streamline. Check actual residency too:
    // a requested proxy that failed to load must never change native pacing.
    static INT8_FG: OnceLock<bool> = OnceLock::new();
    *INT8_FG.get_or_init(|| {
        let enabled = match std::env::var("LARP_DLSS_INT8_FG").as_deref().map(str::trim) {
            Ok("1") => true,
            Ok("0") => false,
            _ => std::env::var_os("LARP_MFG_UNLOCKER").is_some_and(|p| !p.is_empty()),
        };
        // SAFETY: a terminated module name. We only test the returned handle.
        enabled && !unsafe { windows_sys::Win32::System::LibraryLoader::GetModuleHandleW(
            windows::core::w!("dlssg_sm86.dll").as_ptr()
        ) }.is_null()
    })
}

fn unlocker_active() -> bool {
    let unlocker = crate::streamline::mfg_unlocker_resident() || mfg::external_loaded() || mfg::gate_patched();
    unlocked_generation(int8_proxy(), unlocker, crate::dlssfg::generated_each(), native_most(mfg::arch()))
}

fn unlocker_skips_sleep() -> bool {
    skips_sleep(int8_proxy(), unlocker_active(), native_most(mfg::arch()))
}

fn sl_sleep_now() -> bool {
    let policy = sl_sleep_policy();
    let limited = GIVEN_LIMIT_US.load(Relaxed) != 0;
    let running = policy == SlSleep::Auto && !limited && crate::dlssfg::running();
    should_sl_sleep(policy, running, running && unlocker_skips_sleep(), limited)
}

/// `LARP_REFLEX_CPU_SLEEP`: the driver's sleep while the processor limits
/// the frame rate, through NVAPI only.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CpuSleep {
    /// None while [`CpuBound`] says so.
    Auto,
    /// Before every tick.
    Always,
    /// None, whatever the limit.
    Never,
}

fn parse_cpu_sleep(value: &str) -> CpuSleep {
    match value.trim().to_ascii_lowercase().as_str() {
        "" | "auto" => CpuSleep::Auto,
        "always" => CpuSleep::Always,
        "never" => CpuSleep::Never,
        _ => {
            tracing::warn!(value, "Invalid LARP_REFLEX_CPU_SLEEP, using auto");
            CpuSleep::Auto
        }
    }
}

fn cpu_sleep_policy() -> CpuSleep {
    static POLICY: OnceLock<CpuSleep> = OnceLock::new();
    *POLICY.get_or_init(|| parse_cpu_sleep(&std::env::var("LARP_REFLEX_CPU_SLEEP").unwrap_or_default()))
}

/// Whether a tick sleeps through NVAPI. `held`: frame generation or a limit
/// paces the frames by this sleep, so it stays in every policy.
const fn should_sleep(policy: CpuSleep, cpu_bound: bool, held: bool) -> bool {
    held || match policy {
        CpuSleep::Auto => !cpu_bound,
        CpuSleep::Always => true,
        CpuSleep::Never => false,
    }
}

/// What needs the sleep for its own pacing.
#[derive(Clone, Copy, Default)]
struct Pacing {
    /// A limit was given to the driver.
    limit: bool,
    /// Frames are generated now.
    generating: bool,
    /// The generator is asked for, also before the present that starts it.
    dlss: bool,
}

impl Pacing {
    const fn holds(self) -> bool {
        self.limit || self.generating || self.dlss
    }
}

fn sleep_held() -> bool {
    Pacing {
        limit: GIVEN_LIMIT_US.load(Relaxed) != 0,
        generating: crate::dlssfg::running() || crate::dlssfg::generated_each() != 0,
        dlss: streamline_fg_now(),
    }
    .holds()
}

/// One presented frame's waits, in microseconds.
#[derive(Clone, Copy, Default)]
pub(crate) struct Load {
    /// The submitting thread stood waiting for the card.
    pub(crate) gpu_wait_us: u64,
    /// Inside the swap chain's `Present`, which blocks on a full queue.
    pub(crate) present_us: u64,
    /// The frame cap's waits.
    pub(crate) paced_us: u64,
}

/// The card's busy share by the driver's reports of its last
/// [`SHARE_FRAMES`] finished frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Reading {
    busy: u64,
    /// The newest report's frame, and how many numbers it is behind the last
    /// one presented: counted again at every frame ([`Reading::at`]).
    newest: u64,
    behind: u64,
}

impl Reading {
    /// This reading with `presented` as the last frame presented, while it
    /// still says something of the card.
    fn at(self, presented: u64) -> Result<Self, Unread> {
        // A number never presented wraps to a large distance.
        let behind = presented.wrapping_sub(self.newest);
        if behind > STALE { Err(Unread::Stale(behind)) } else { Ok(Self { behind, ..self }) }
    }
}

/// Why there is no [`Reading`]. The card counts as busy then.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unread {
    /// Not asked yet.
    Not,
    NoFunction,
    /// NVAPI's status.
    Refused(i32),
    /// Too few frames finished since the mode was turned on.
    Few,
    /// The newest report is this many frame numbers behind.
    Stale(u64),
    /// The newest report is still this frame's, as at the reading before.
    Frozen(u64),
    /// Our reports out of order or twice for one frame.
    Disordered,
    /// Other markers left too few of our frames or no reliable GPU times.
    Foreign,
    /// A report without the card's times.
    Untimed,
}

/// How far the newest report may be behind the last frame presented. The
/// driver's header wants some 90 frames for its 64 reports, which leaves
/// about this many on their way.
const STALE: u64 = 32;

/// Wait for a full window of our reports so a warm-up with only overlay
/// markers does not use up the session's diagnostic sample.
fn log_foreign(own: &[&FrameReport], foreign: &[&FrameReport]) {
    static LOG: std::sync::Once = std::sync::Once::new();
    LOG.call_once(|| {
        let game = own[own.len() - 1];
        let overlay = foreign.iter().rev().copied().find(|r| r.has_gpu_times()).unwrap_or(foreign[0]);
        tracing::info!(
            own = own.len(),
            timed_own = own.iter().filter(|r| r.has_gpu_times()).count(),
            foreign = foreign.len(),
            timed_foreign = foreign.iter().filter(|r| r.has_gpu_times()).count(),
            own_frame = game.frame,
            own_gpu_start = game.gpu_start,
            own_gpu_end = game.gpu_end,
            own_gpu_active_us = game.gpu_active_us,
            own_gpu_frame_us = game.gpu_frame_us,
            foreign_frame = %format_args!("{:#018x}", overlay.frame),
            foreign_gpu_start = overlay.gpu_start,
            foreign_gpu_end = overlay.gpu_end,
            foreign_gpu_active_us = overlay.gpu_active_us,
            foreign_gpu_frame_us = overlay.gpu_frame_us,
            "Reflex: foreign latency markers in the driver's reports"
        );
    });
}

/// Compare the driver's raw clock with its microsecond fields without
/// assuming increasing end times on the clean path.
fn log_clean_times(previous: &FrameReport, last: &FrameReport) {
    static LOG: std::sync::Once = std::sync::Once::new();
    LOG.call_once(|| {
        tracing::info!(
            frame = last.frame,
            gpu_end_delta = %(i128::from(last.gpu_end) - i128::from(previous.gpu_end)),
            gpu_frame_us = last.gpu_frame_us,
            gpu_end_minus_start = last.gpu_end - last.gpu_start,
            gpu_active_us = last.gpu_active_us,
            "Reflex: clean latency report GPU clock sample"
        );
    });
}

/// The card's busy share from the driver's reports: how long it ran each
/// frame's work, without the gaps inside the frame, against the time from
/// frame to frame. Work sent in many small pieces all through a frame
/// (`LARP_SEND_AS_PREPARED`) keeps something on the queues nearly all the
/// time, so the queues' fences show a busy card where this does not.
///
/// The newest [`WINDOW`] reports have to be good. The share is the mean over
/// up to [`SHARE_FRAMES`], as far back as good reports go on: with the
/// processor at its limit the frames' lengths jitter so much that the mean of
/// only [`WINDOW`] of them shows a busy card every few seconds.
///
/// `since` is the last frame number from before the mode was given.
/// Our ticks can issue numbers ahead of `presented`. Ignore these until
/// their present. Only numbers above `last_issued` must be someone else's.
fn gpu_busy(
    reports: &[FrameReport; REPORTS],
    since: u64,
    presented: u64,
    last_issued: u64,
) -> Result<Reading, Unread> {
    let mut own = smallvec::SmallVec::<[&FrameReport; REPORTS]>::new();
    let mut foreign = smallvec::SmallVec::<[&FrameReport; REPORTS]>::new();
    for r in reports {
        if r.frame > last_issued {
            foreign.push(r);
        } else if r.frame > since && r.frame <= presented {
            own.push(r);
        }
    }
    let mixed = !foreign.is_empty();
    if own.len() < WINDOW {
        return Err(if mixed { Unread::Foreign } else { Unread::Few });
    }
    if mixed {
        log_foreign(&own, &foreign);
    }
    let mut from = own.len() - WINDOW;
    let newest = &own[from..];
    if newest.windows(2).any(|pair| pair[0].frame >= pair[1].frame) {
        return Err(Unread::Disordered);
    }
    let timed = |r: &FrameReport| r.has_gpu_times() && (mixed || r.gpu_frame_us != 0);
    if newest.iter().any(|r| !timed(r)) || (mixed && newest.windows(2).any(|pair| pair[0].gpu_end >= pair[1].gpu_end)) {
        return Err(if mixed { Unread::Foreign } else { Unread::Untimed });
    }

    // With other markers, gpu_frame_us can start at the overlay's end.
    // Take one extra end as the start of our first complete interval.
    let limit = SHARE_FRAMES + usize::from(mixed);
    while from > 0 && own.len() - from < limit {
        let older = own[from - 1];
        if older.frame >= own[from].frame || !timed(older) || (mixed && older.gpu_end >= own[from].gpu_end) {
            break;
        }
        from -= 1;
    }
    let last = newest[WINDOW - 1];
    let counted = &own[from + usize::from(mixed)..];
    let span = if mixed {
        // Sum of consecutive end deltas, checked for strict increase above.
        last.gpu_end - own[from].gpu_end
    } else {
        counted.iter().map(|r| u64::from(r.gpu_frame_us)).sum()
    };
    let mut active: u64 = counted.iter().map(|r| u64::from(r.gpu_active_us)).sum();
    // An overlay marking inside Present can be credited with part of our
    // GPU work. Count ends in (anchor, last] unless our report owns that end.
    for r in &foreign {
        if r.has_gpu_times()
            && r.gpu_end > own[from].gpu_end
            && r.gpu_end <= last.gpu_end
            && counted.binary_search_by_key(&r.gpu_end, |game| game.gpu_end).is_err()
        {
            active += u64::from(r.gpu_active_us);
        }
    }
    let busy = active * 100 / span;
    let reading = Reading { busy: busy.min(100), newest: last.frame, behind: 0 }.at(presented)?;
    if !mixed {
        log_clean_times(newest[WINDOW - 2], last);
    }
    Ok(reading)
}

/// Why the sleep stays, or comes back.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Keeps {
    /// Frame generation or a limit needs it ([`Pacing`]).
    Pacing = 0,
    /// Nothing is known of the card ([`Unread`]).
    Unread = 1,
    GpuBusy = 2,
    GpuWait = 3,
    Present = 4,
    /// The frame cap holds the frames back, whatever the card does.
    Cap = 5,
}

impl Keeps {
    /// Whether the card may be the limit, or is not known not to be.
    const fn card(self) -> bool {
        !matches!(self, Self::Pacing | Self::Cap)
    }
}

/// What a presented frame changed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Change {
    /// The ticks go without the sleep from here.
    Begins,
    Ends(Keeps),
}

/// Tells the stretches in which the processor limits the frame rate.
///
/// The waits for the card alone cannot: the title waits for its frame fence
/// by reading its memory, and the driver's sleep keeps the queue short, so
/// the submitting thread seldom waits even with the card at its limit. The
/// card's busy share ([`gpu_busy`]) tells the two apart, and the waits only
/// end a stretch early. Going without the sleep takes [`CpuBound::need`]
/// frames in a row; the sleep is back at the first frame that waits, or
/// once the card was read as busy for [`BUSY_FRAMES`] in a row.
struct CpuBound {
    presents: [u64; WINDOW],
    at: usize,
    /// Frames in a row that let a stretch begin, and how many it takes.
    calm: u32,
    need: u32,
    /// Frames in a row with the card's share at the upper mark of
    /// [`BUSY_PERCENT`].
    busy: u32,
    /// How many more calm frames than busy ones the sleep had since `need`
    /// last changed ([`EASE_FRAMES`]).
    eased: u32,
    /// Frames of the stretch under way, `None` while the tick sleeps.
    without: Option<u32>,
    /// Frames per [`Keeps`] since the last line.
    kept: [u32; 6],
}

/// Frames from one call for the reports to the next.
const WINDOW: usize = 4;
// A mixed window needs at least two ends to measure one interval.
const _: () = assert!(WINDOW >= 2);
/// The frames the card's busy share is a mean of.
const SHARE_FRAMES: usize = 16;
/// More than [`SHARE_FRAMES`]: one long frame with an idle card lowers every
/// share it is part of, and alone must not begin a stretch.
const CALM_FRAMES: u32 = 32;
const _: () = assert!(SHARE_FRAMES <= REPORTS && CALM_FRAMES as usize >= SHARE_FRAMES + 2 * WINDOW);
/// A busy card ends a stretch with the fourth reading in a row that shows it.
/// With the share's own delay the sleep is back about 30 frames after the
/// card became the limit.
const BUSY_FRAMES: u32 = 3 * WINDOW as u32 + 1;
/// A stretch the card ends before this many frames doubles what the next
/// one takes, up to [`CALM_MOST`]: a scene at the edge of both limits does
/// not switch back and forth. The frame cap says nothing of the card, so a
/// stretch it ends costs the next one nothing.
const SHORT_STRETCH: u32 = 240;
const CALM_MOST: u32 = 128;
/// This many more calm frames than busy ones with the sleep halve what the
/// next stretch takes, down to [`CALM_FRAMES`]: a busy scene that is over
/// does not hold back the rest of the session. Busy is from the lower mark of
/// [`BUSY_PERCENT`] here: the driver's sleep leaves gaps, and a card at its
/// limit then often shows only some 90 %.
const EASE_FRAMES: u32 = 128;
/// The card's busy share in percent, and a wait in microseconds: below the
/// first a stretch may begin, from the second on it ends.
const BUSY_PERCENT: [u64; 2] = [88, 96];
const WAIT_US: [u64; 2] = [500, 2_000];
const PRESENT_US: [u64; 2] = [2_000, 5_000];

impl CpuBound {
    const fn new() -> Self {
        Self { presents: [0; WINDOW], at: 0, calm: 0, need: CALM_FRAMES, busy: 0, eased: 0, without: None, kept: [0; 6] }
    }

    /// The mean `Present` of the last [`WINDOW`] frames.
    fn present_us(&self) -> u64 {
        self.presents.iter().sum::<u64>() / WINDOW as u64
    }

    /// What speaks for the sleep at this frame. The cap comes last: with a
    /// busy card too, the card is the reason. In a stretch a busy card alone
    /// has to last ([`BUSY_FRAMES`]), the waits do not.
    fn keeps(&self, load: Load, busy: Option<u64>, held: bool) -> Option<Keeps> {
        let level = usize::from(self.without.is_some());
        if held {
            return Some(Keeps::Pacing);
        }
        let Some(busy) = busy else { return Some(Keeps::Unread) };
        let waits = [
            (load.gpu_wait_us >= WAIT_US[level], Keeps::GpuWait),
            (self.present_us() >= PRESENT_US[level], Keeps::Present),
            (load.paced_us >= WAIT_US[level], Keeps::Cap),
        ]
        .into_iter()
        .find_map(|(over, why)| over.then_some(why));
        if busy < BUSY_PERCENT[level] || (waits.is_none() && level == 1 && self.busy < BUSY_FRAMES) {
            return waits;
        }
        Some(Keeps::GpuBusy)
    }

    /// A frame with the sleep, and what spoke for it. A wait, a pacer or an
    /// unknown card says nothing here.
    fn ease(&mut self, keeps: Option<Keeps>) {
        match keeps {
            None => self.eased += 1,
            Some(Keeps::GpuBusy) => self.eased = self.eased.saturating_sub(1),
            Some(_) => {}
        }
        if self.eased >= EASE_FRAMES {
            self.eased = 0;
            self.need = (self.need / 2).max(CALM_FRAMES);
        }
    }

    /// A frame was presented, with the card's busy share as last read
    /// (`None`: not known). Whether a stretch began or ended with it.
    fn frame(&mut self, load: Load, busy: Option<u64>, held: bool) -> Option<Change> {
        self.presents[self.at] = load.present_us;
        self.at = (self.at + 1) % WINDOW;
        let full = busy.is_some_and(|busy| busy >= BUSY_PERCENT[1]);
        self.busy = if full { self.busy.saturating_add(1) } else { 0 };
        let keeps = self.keeps(load, busy, held);
        if let Some(why) = keeps {
            self.kept[why as usize] += 1;
        }
        let Some(frames) = self.without else {
            self.calm = if keeps.is_none() { self.calm + 1 } else { 0 };
            self.ease(keeps);
            if self.calm < self.need {
                return None;
            }
            self.calm = 0;
            self.without = Some(0);
            return Some(Change::Begins);
        };
        let Some(why) = keeps else {
            let frames = frames.saturating_add(1);
            self.without = Some(frames);
            if frames >= SHORT_STRETCH {
                self.need = CALM_FRAMES;
            }
            return None;
        };
        if why.card() && frames < SHORT_STRETCH {
            self.need = (self.need * 2).min(CALM_MOST);
        }
        self.eased = 0;
        self.without = None;
        Some(Change::Ends(why))
    }
}

/// What the driver's reports are held against, kept with [`Frames`].
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
struct Stamp {
    /// Counts each time a mode was given to the driver: on, off, or on with
    /// another boost. 0 before the first. Nothing read or concluded in one
    /// generation counts in another.
    generation: u64,
    /// The last frame number given before this generation.
    since: u64,
    /// The highest frame number whose present has begun.
    presented: u64,
}

/// [`CpuBound`] with the driver's reports it goes by, for one generation of
/// the mode ([`Stamp`]).
struct Watch {
    generation: u64,
    bound: CpuBound,
    /// As of the last frame: too old a reading is none, also between two
    /// calls.
    reading: Result<Reading, Unread>,
    /// The newest report's frame at the last usable call.
    seen: u64,
    /// Frames until the reports are read again: one call returns the last
    /// [`REPORTS`], so every [`WINDOW`] frames is enough.
    next: usize,
    /// Reports up to this frame number are from before the generation.
    since: u64,
    /// Since the last line: readings, those that gave a busy share, the sum
    /// of these shares, and the calls' microseconds and the longest.
    readings: u64,
    usable: u64,
    busy_sum: u64,
    read_us: u64,
    read_longest_us: u64,
    /// Kept here: large for the stack of a title's thread.
    results: LatencyResults,
}

static WATCH: Mutex<Watch> = Mutex::new(Watch::new());

impl Watch {
    const fn new() -> Self {
        Self {
            generation: 0,
            bound: CpuBound::new(),
            reading: Err(Unread::Not),
            seen: 0,
            next: 0,
            since: 0,
            readings: 0,
            usable: 0,
            busy_sum: 0,
            read_us: 0,
            read_longest_us: 0,
            results: LatencyResults { version: 0, reports: [FrameReport::ZERO; REPORTS], reserved: [0; 32] },
        }
    }

    /// Starts anew for `generation` (0: for none, with nothing to follow):
    /// nothing measured before, and no report up to `since`, counts in it.
    fn reset(&mut self, generation: u64, since: u64) {
        self.generation = generation;
        self.bound = CpuBound::new();
        self.reading = Err(Unread::Not);
        self.seen = 0;
        self.next = 0;
        self.since = self.since.max(since);
    }

    /// One presented frame: whether a stretch began or ended with it, in
    /// [`Watch::generation`]. `stamp` gives [`Frames`]' stamp as it is when
    /// asked. The mode can change during the driver's call, so it is asked
    /// again after it, and a reading from across a change is dropped.
    fn frame(&mut self, api: &Api, load: Load, held: bool, stamp: impl Fn() -> Stamp) -> Option<Change> {
        let now = stamp();
        if self.generation != now.generation {
            self.reset(now.generation, now.since);
        }
        if self.due() {
            self.read(api, now.presented);
            let after = stamp();
            if self.generation != after.generation {
                self.reset(after.generation, after.since);
                return None;
            }
        }
        self.reading = self.reading.and_then(|r| r.at(now.presented));
        self.bound.frame(load, self.reading.ok().map(|r| r.busy), held)
    }

    /// One more frame. Whether the reports are read at it.
    fn due(&mut self) -> bool {
        let due = self.next == 0;
        self.next = if due { WINDOW - 1 } else { self.next - 1 };
        due
    }

    /// Reads the reports, with `presented` as the last frame presented.
    fn read(&mut self, api: &Api, presented: u64) {
        let Some(latency) = api.latency else {
            self.reading = Err(Unread::NoFunction);
            return;
        };
        // Nothing of an earlier call is taken for this one's.
        self.results.reports.fill(FrameReport::ZERO);
        self.results.version = version::<LatencyResults>();
        let before = Instant::now();
        // SAFETY: the host device and a structure of the version it names.
        let status = unsafe { latency(api.device as *mut c_void, &mut self.results) };
        let us = before.elapsed().as_micros() as u64;
        self.read_us += us;
        self.read_longest_us = self.read_longest_us.max(us);
        self.readings += 1;
        self.reading = if status == 0 {
            // Read after the call to include numbers issued while it ran.
            gpu_busy(&self.results.reports, self.since, presented, LAST.load(Relaxed).max(presented))
        } else {
            Err(Unread::Refused(status))
        };
        let Ok(reading) = self.reading else { return };
        // A stretch begins only with reports that go on. One under way may
        // outlast a call without a new report, until the last is too old.
        if reading.newest <= self.seen && self.bound.without.is_none() {
            self.reading = Err(Unread::Frozen(reading.newest));
            return;
        }
        self.seen = self.seen.max(reading.newest);
        self.usable += 1;
        self.busy_sum += reading.busy;
    }
}

/// The generation ([`Stamp`]) whose ticks go without the driver's sleep
/// ([`CpuBound`]), 0 for none. It says nothing in any other generation, so a
/// verdict stored late, after the mode changed, has no effect.
static CPU_BOUND: AtomicU64 = AtomicU64::new(0);

/// Whether `verdict` ([`CPU_BOUND`]) is of `generation`.
const fn cpu_bound_in(verdict: u64, generation: u64) -> bool {
    generation != 0 && verdict == generation
}

/// Whether [`CpuBound`] has a say in the sleep: with the mode on, through
/// NVAPI and in the automatic policy.
const fn follows_cpu_bound(active: bool, streamline: bool, policy: CpuSleep) -> bool {
    active && !streamline && matches!(policy, CpuSleep::Auto)
}

fn follows_cpu_bound_now() -> bool {
    follows_cpu_bound(ACTIVE.load(Relaxed), crate::streamline::active(), cpu_sleep_policy())
}

/// A frame of the title's was presented.
pub(crate) fn frame_load(load: Load) {
    if cpu_sleep_policy() != CpuSleep::Auto {
        return;
    }
    let mut watch = WATCH.lock().unwrap_or_else(PoisonError::into_inner);
    let api = if follows_cpu_bound_now() { API.get().and_then(|api| api.as_ref().ok()) } else { None };
    let Some(api) = api else {
        CPU_BOUND.store(0, Relaxed);
        watch.reset(0, LAST.load(Relaxed));
        return;
    };
    // Lock order: [`WATCH`], then [`Frames`].
    let Some(change) = watch.frame(api, load, sleep_held(), || frames().stamp) else { return };
    CPU_BOUND.store(if change == Change::Begins { watch.generation } else { 0 }, Relaxed);
    // Now, not at the next tick: a busy card has its low latency mode back
    // for the frames already on their way.
    let (_, sleeps) = pace_now(api);
    let reading = watch.reading;
    let present_us = watch.bound.present_us();
    let need = watch.bound.need;
    drop(watch);
    match (change, sleeps) {
        (Change::Begins, false) => tracing::info!(
            ?reading,
            present_us,
            "Reflex: the processor limits the frame rate; low latency mode paused, game ticks go without the driver's sleep"
        ),
        (Change::Ends(why), true) => tracing::info!(
            ?why,
            ?reading,
            present_us,
            gpu_wait_us = load.gpu_wait_us,
            paced_us = load.paced_us,
            next = need,
            "Reflex: low latency mode resumed, the driver's sleep is back before each game tick"
        ),
        _ => tracing::warn!(
            ?change,
            sleeps,
            ?reading,
            present_us,
            "Reflex: the driver refused the low latency mode transition, retrying next tick"
        ),
    }
}

/// The log's line of what the automatic policy went by since the last.
fn auto_line(unslept: u64) {
    if !follows_cpu_bound_now() {
        return;
    }
    let mut watch = WATCH.lock().unwrap_or_else(PoisonError::into_inner);
    let [pacing, unread, busy, wait, present, cap] = std::mem::take(&mut watch.bound.kept);
    let readings = std::mem::take(&mut watch.readings);
    let usable = std::mem::take(&mut watch.usable);
    let gpu_busy = std::mem::take(&mut watch.busy_sum) / usable.max(1);
    let read_us = std::mem::take(&mut watch.read_us) / readings.max(1);
    let longest_us = std::mem::take(&mut watch.read_longest_us);
    tracing::info!(
        last = ?watch.reading,
        next = watch.bound.need,
        "Reflex auto since the last line: the GPU {gpu_busy}% busy by the driver's reports ({usable} of {readings} readings usable, \
         {read_us} us each, the longest {longest_us} us); ticks without a sleep {unslept}; frames that kept the sleep: frame \
         generation or a limit {pacing}, no reading {unread}, a busy GPU {busy}, waits for the GPU {wait}, a blocked present \
         {present}, the frame cap {cap}"
    );
}

/// The calls while the mode is on. A change of what is asked for is given
/// to the driver first.
fn api() -> Option<Backend> {
    let wanted = wanted_now();
    if stale(GIVEN.load(Relaxed), wanted, GIVEN_LIMIT_US.load(Relaxed), limit_now(wanted)) || fg_stale(wanted) {
        give();
    }
    if LIFT.load(Relaxed) != GIVEN_LIFT.load(Relaxed) && GIVEN.load(Relaxed) != NONE {
        give_lift();
    }
    if !ACTIVE.load(Relaxed) {
        return None;
    }
    if crate::streamline::active() {
        return Some(Backend::Streamline);
    }
    API.get()?.as_ref().ok().map(Backend::Nvapi)
}

/// The frame the present being made carries (0: none), for its constants
/// (`crate::dlssfg`, with Streamline).
static PRESENTING: AtomicU64 = AtomicU64::new(0);

pub(crate) fn presenting_frame() -> u64 {
    PRESENTING.load(Relaxed)
}

/// Gives the mode asked for to the driver: one thread at a time. The call
/// that gives it and the change of activation are made under the
/// [`Frames`] lock, which every marker is made under: no marker goes to
/// the driver after it took off, nor before the activation it took on
/// begins. NVAPI is loaded before that lock is taken, and the driver's sleep
/// ([`tick_begin`]) never holds it. Lock order: this one, then [`Frames`].
#[cold]
fn give() {
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    // Re-sample under the lock so a delayed caller cannot undo a newer change.
    let wanted = wanted_now();
    let limit = limit_now(wanted);
    if !stale(GIVEN.load(Relaxed), wanted, GIVEN_LIMIT_US.load(Relaxed), limit) && !fg_stale(wanted) {
        return;
    }
    let on = wanted != Mode::Off as u8;
    if crate::streamline::active() {
        // Through Streamline. Off is given to it too, and then nothing: no
        // sleep and no markers. DLSS-G, which needs them, has the mode
        // promoted to on ([`effective`]), so its markers keep going.
        let mut frames = frames();
        GIVEN_FG.store(streamline_fg_now(), Relaxed);
        let own = on && own_hold_now(limit);
        let fg = GIVEN_FG.load(Relaxed);
        let given = crate::streamline::reflex_mode_with_limit(if own && !fg { 0 } else { u32::from(wanted) }, limit);
        if given && own && fg {
            // DLSS-G wants the mode on from Streamline. The driver itself is
            // told to leave it off, behind Streamline.
            let status = API.get_or_init(load).as_ref().map(|api| api.give_mode(false, wanted == Mode::Boost as u8, 0));
            tracing::info!(?status, "Reflex: the driver's low latency mode off behind Streamline");
        }
        GIVEN_OWN.store(own, Relaxed);
        if !given {
            tracing::warn!(limit_us = limit, "Reflex: Streamline refused the mode; no sleep and no markers");
        } else if on {
            let unlocker = unlocker_active();
            let sleep = sl_sleep_policy();
            tracing::info!(
                mode = ?[Mode::Off, Mode::On, Mode::Boost][usize::from(wanted.min(2))],
                limit_us = limit,
                own_hold = own,
                ?sleep,
                unlocker,
                sleep_with_dlss_fg = should_sl_sleep(sleep, true, unlocker_skips_sleep(), limit != 0),
                "Reflex: through Streamline"
            );
        } else {
            tracing::info!(limit_us = limit, "Reflex: off through Streamline; no sleep and no markers");
        }
        set_active(&mut frames, active_after(wanted, given));
        GIVEN_LIMIT_US.store(limit, Relaxed);
        GIVEN.store(wanted, Relaxed);
        // The mode just given has taken the lift away.
        GIVEN_LIFT.store(false, Relaxed);
        return;
    }
    // Off with NVAPI never loaded: nothing to tell the driver.
    let api = if on { Some(API.get_or_init(load)) } else { API.get() };
    let mut frames = frames();
    let active = match api {
        None => false,
        Some(Err(why)) => {
            if on {
                tracing::info!("Reflex: not available: {why}");
            }
            false
        }
        Some(Ok(api)) => {
            let boost = wanted == Mode::Boost as u8;
            let status = api.give_mode(on, boost, limit);
            if status != 0 {
                tracing::warn!(status, "Reflex: NvAPI_D3D_SetSleepMode refused the low latency mode (status -3: the driver has none)");
                false
            } else if on {
                tracing::info!(
                    boost,
                    limit_us = limit,
                    sleep = ?cpu_sleep_policy(),
                    "Reflex: low latency mode on"
                );
                true
            } else {
                tracing::info!("Reflex: low latency mode off");
                false
            }
        }
    };
    set_active(&mut frames, active_after(wanted, active));
    GIVEN_LIMIT_US.store(limit, Relaxed);
    GIVEN.store(wanted, Relaxed);
    GIVEN_LIFT.store(false, Relaxed);
}

/// Tells the driver of [`lift`]: the boost of the mode as it was last given,
/// and nothing else of it. No activation, frame or verdict changes. Where the
/// mode is Streamline's it goes through Streamline; where the title's own hold
/// has the ticks, or the mode is off, to the driver itself, whose boost does
/// not need its low latency mode.
#[cold]
fn give_lift() {
    let _one = GIVING.lock().unwrap_or_else(PoisonError::into_inner);
    let lift = LIFT.load(Relaxed);
    if GIVEN_LIFT.swap(lift, Relaxed) == lift {
        return;
    }
    let mode = GIVEN.load(Relaxed);
    let boost = lift || mode == Mode::Boost as u8;
    let limit = GIVEN_LIMIT_US.load(Relaxed);
    let streamline = crate::streamline::active();
    let given = if streamline && mode != Mode::Off as u8 && !GIVEN_OWN.load(Relaxed) {
        crate::streamline::reflex_mode_with_limit(u32::from(if boost { Mode::Boost as u8 } else { mode }), limit)
    } else {
        API.get_or_init(load).as_ref().is_ok_and(|api| {
            let frames = frames();
            let low_latency = !streamline && frames.active && !frames.paused;
            api.give_mode(low_latency, boost, limit) == 0
        })
    };
    tracing::info!(awake = lift, given, "the card's clocks: kept up while the title draws next to nothing");
}

/// Whether the mode as given leaves anything to do: the driver's sleep and
/// the markers only while the mode is on and the backend took it. Off is
/// off through Streamline too: `reflex = off` must not leave
/// `slReflexSleep` called before every tick. Adapted from
/// recompdev/tequila v0.3.0 (49973e7, GPL-3.0).
fn active_after(wanted: u8, given: bool) -> bool {
    given && wanted != Mode::Off as u8
}

/// Records whether the driver has the mode on, under the [`Frames`] lock
/// [`give`] holds across its call to the driver; a change either way starts
/// a new activation and forgets every frame on its way ([`Frames::change`]).
/// Any mode given, also another boost, starts a new generation ([`Stamp`]),
/// and with it [`WATCH`] and [`CPU_BOUND`] anew. [`ACTIVE`] changes only
/// under that lock.
fn set_active(frames: &mut Frames, active: bool) {
    if frames.active != active {
        PRESENTING.store(0, Relaxed);
        GPU_WAIT_US.store(0, Relaxed);
        DXGI_US.store(0, Relaxed);
        PACED_US.store(0, Relaxed);
    }
    frames.change(active);
    frames.given(LAST.load(Relaxed));
    ACTIVE.store(active, Relaxed);
}

/// NVAPI's one export, which takes a function's number and returns the
/// function or null.
pub(crate) type Query = unsafe extern "C" fn(u32) -> *mut c_void;

/// NVAPI (`nvapi64.dll`), loaded and initialised: its export, for this
/// module's calls and the driver profile's (`crate::nvprofile`). `Err`
/// where the library or its driver is not there.
pub(crate) fn interface() -> Result<Query, String> {
    static QUERY: OnceLock<Result<Query, String>> = OnceLock::new();
    QUERY
        .get_or_init(|| {
            use windows_sys::Win32::System::LibraryLoader::{GetProcAddress, LoadLibraryW};
            let name: Vec<u16> = "nvapi64.dll\0".encode_utf16().collect();
            // SAFETY: a terminated name.
            let module = unsafe { LoadLibraryW(name.as_ptr()) };
            if module.is_null() {
                return Err("no nvapi64.dll: the card's driver is not NVIDIA's".into());
            }
            // SAFETY: a loaded module and a terminated name.
            let query = unsafe { GetProcAddress(module, c"nvapi_QueryInterface".as_ptr().cast()) }
                .ok_or("nvapi64.dll has no nvapi_QueryInterface")?;
            // SAFETY: the export is of that signature.
            let query: Query = unsafe { std::mem::transmute(query) };
            // SAFETY: as above.
            let initialize = unsafe { query(INITIALIZE) };
            if initialize.is_null() {
                return Err("NVAPI has no NvAPI_Initialize".into());
            }
            // SAFETY: NVAPI's initialisation, which takes nothing.
            let status = unsafe { std::mem::transmute::<*mut c_void, unsafe extern "C" fn() -> i32>(initialize)() };
            if status != 0 {
                return Err(format!("NvAPI_Initialize: status {status}"));
            }
            Ok(query)
        })
        .clone()
}

fn load() -> Result<Api, String> {
    let host = crate::host::host().ok_or("no host device")?;
    let query = interface()?;
    let find = |id: u32, name: &str| {
        // SAFETY: NVAPI's export ([`Query`]).
        let f = unsafe { query(id) };
        if f.is_null() { Err(format!("NVAPI has no {name}")) } else { Ok(f) }
    };
    // SAFETY: as below.
    let latency = find(GET_LATENCY, "NvAPI_D3D_GetLatency").ok().map(|f| unsafe {
        std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut LatencyResults) -> i32>(f)
    });
    // SAFETY: each is NVAPI's function of that number, with its signature
    // from NVAPI's header.
    let (set_sleep_mode, sleep, marker) = unsafe {
        (
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut SleepMode) -> i32>(find(
                SET_SLEEP_MODE,
                "NvAPI_D3D_SetSleepMode",
            )?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void) -> i32>(find(SLEEP, "NvAPI_D3D_Sleep")?),
            std::mem::transmute::<*mut c_void, unsafe extern "C" fn(*mut c_void, *mut Marker) -> i32>(find(
                SET_LATENCY_MARKER,
                "NvAPI_D3D_SetLatencyMarker",
            )?),
        )
    };
    Ok(Api { device: host.device.as_raw() as usize, set_sleep_mode, sleep, marker, latency })
}

/// The counter the frames' numbers come from (the first is 1).
static LAST: AtomicU64 = AtomicU64::new(0);

fn number() -> u64 {
    LAST.fetch_add(1, Relaxed) + 1
}

/// A frame's number, and whether a tick gave it.
type Frame = (u64, bool);

/// A frame on its way from its tick to its present, by the three places
/// where the title hands a frame on (the module's notes), for one
/// activation of the mode: a change of [`ACTIVE`] either way starts a new
/// activation and forgets all of it ([`Frames::change`]). Every write here
/// and every marker is made under its lock and only in the activation it
/// was begun in, so a thread that was overtaken by an off and an on (a
/// post, a heap flip, a tick's sleep) neither carries a number from the
/// earlier activation into the new one nor marks an end whose start the
/// driver did not see in the same activation.
#[derive(Default)]
struct Frames {
    /// Whether the driver has the mode on, as [`ACTIVE`] (which is read
    /// without the lock), and the activation's number.
    active: bool,
    activation: u64,
    /// For the automatic policy's readings; outlives an activation.
    stamp: Stamp,
    /// The driver's low latency mode is off for now, with the mode still on
    /// for everything else ([`Frames::pace`]).
    paused: bool,
    /// The frame of the tick being run (only the update thread ticks), and
    /// the last one whose heaps flipped.
    tick: Option<u64>,
    flipped: u64,
    /// The frame whose simulation's end was marked at its heaps' flip
    /// ([`ends_at_flip`]).
    ended: u64,
    /// The frame the update thread has built and the render thread has not
    /// begun, 0 for none.
    built: u64,
    /// Frames whose token item the render thread has posted and the submit
    /// thread has not run, oldest first, and the frame the submit thread is in.
    posted: VecDeque<Frame>,
    current: Option<(Frame, bool)>,
    /// Only a present begun in this activation may end here.
    presenting: Option<(u64, Instant)>,
}

impl Frames {
    /// The mode turned on or off: a new activation, with nothing in it.
    fn change(&mut self, active: bool) {
        if self.active != active {
            let activation = self.activation.wrapping_add(1);
            *self = Frames { active, activation, stamp: self.stamp, ..Frames::default() };
        }
    }

    /// A mode was given to the driver, with `last` the last number given
    /// to a frame. Frames on their way stay ([`Frames::change`] forgets
    /// them), but their reports do not count.
    fn given(&mut self, last: u64) {
        self.stamp.generation += 1;
        self.stamp.since = last;
        self.paused = false;
    }

    /// Whether ticks sleep through NVAPI now ([`should_sleep`]), with the
    /// driver's low latency mode paused while they do not and back, with
    /// `boost`, when they do. No mode is given by that: the activation, its
    /// frames and the generation stay, so the readings and the verdict that
    /// led here go on. `verdict` is [`CPU_BOUND`]'s, read under this lock so
    /// that a thread with an older one cannot undo a newer.
    ///
    /// A call the driver refused is made again at the next tick. Until then
    /// the sleep goes by the mode the driver really has.
    fn pace(&mut self, api: &Api, boost: bool, policy: CpuSleep, verdict: u64, held: bool) -> bool {
        // Recheck the limit under the same lock as give(). A cap can
        // have been enabled since the caller sampled frame generation.
        let limit = GIVEN_LIMIT_US.load(Relaxed);
        let sleeps = should_sleep(policy, cpu_bound_in(verdict, self.stamp.generation), held || limit != 0);
        if self.active && sleeps == self.paused {
            if api.give_mode(sleeps, sleeps && boost || GIVEN_LIFT.load(Relaxed), limit) == 0 {
                self.paused = !sleeps;
            } else {
                REFUSED.fetch_add(1, Relaxed);
            }
        }
        !self.paused
    }

    /// The activation a tick about to sleep belongs to, `None` with the
    /// mode off.
    fn tick_activation(&self) -> Option<u64> {
        self.active.then_some(self.activation)
    }

    /// A tick of `activation` has slept and begins `frame`: its
    /// simulation's start, unless the mode changed during the sleep.
    fn tick_begun(&mut self, activation: u64, frame: u64, mark: &mut impl FnMut(u64, Kind)) -> bool {
        if !self.active || self.activation != activation {
            return false;
        }
        self.tick = Some(frame);
        mark(frame, Kind::SimulationStart);
        true
    }

    /// The tick has returned: its simulation's end, if its start was in
    /// this activation.
    fn tick_ended(&mut self, mark: &mut impl FnMut(u64, Kind)) {
        if let Some(frame) = self.tick.take()
            && frame != self.ended
        {
            mark(frame, Kind::SimulationEnd);
        }
    }

    /// The update thread flipped the heaps ([`frame_built`]): the frame, at
    /// its tick's first flip.
    fn built(&mut self) -> Option<u64> {
        let frame = self.tick?;
        if std::mem::replace(&mut self.flipped, frame) == frame {
            return None;
        }
        if std::mem::replace(&mut self.built, frame) != 0 {
            NOT_BEGUN.fetch_add(1, Relaxed);
        }
        Some(frame)
    }

    /// The render thread posted a frame's token item ([`frame_posted`]): the
    /// frame, if a tick made it.
    fn posted(&mut self, token: u64, number: impl FnOnce() -> u64) -> Option<u64> {
        let built = std::mem::take(&mut self.built);
        if token != 0 {
            NOT_BEGUN.fetch_add(u64::from(built != 0), Relaxed);
            return None;
        }
        if !self.active {
            return None;
        }
        let frame = if built != 0 { (built, true) } else { (number(), false) };
        self.posted.push_back(frame);
        while self.posted.len() > POSTED {
            self.posted.pop_front();
            NOT_RUN.fetch_add(1, Relaxed);
        }
        (built != 0).then_some(built)
    }

    /// The origin event: the submit thread is in the oldest posted frame,
    /// or with none posted one of its own. Nothing is marked yet.
    fn origin(&mut self, number: impl FnOnce() -> u64) {
        if !self.active {
            return;
        }
        let frame = self.posted.pop_front().unwrap_or_else(|| (number(), false));
        self.current = Some((frame, false));
    }

    /// The submission of the frame the submit thread is in begins (once).
    /// Outside a frame (a wait after a present, before the next origin
    /// event), nothing: no number is made that no present would end.
    fn submit_start(&mut self, mark: &mut impl FnMut(u64, Kind)) {
        if let Some((frame, started)) = &mut self.current
            && !*started
        {
            *started = true;
            begin(*frame, mark);
        }
    }

    /// The present: the frame it ends, with its submission begun first if
    /// nothing began it, or with no frame at all one of the present's own.
    fn present(&mut self, number: impl FnOnce() -> u64, mark: &mut impl FnMut(u64, Kind)) -> Frame {
        let (frame, started) = self.current.take().unwrap_or_else(|| ((number(), false), false));
        if !started {
            begin(frame, mark);
        }
        mark(frame.0, Kind::SubmitEnd);
        mark(frame.0, Kind::PresentStart);
        self.stamp.presented = self.stamp.presented.max(frame.0);
        self.presenting = Some((frame.0, Instant::now()));
        frame
    }

    fn present_end(&mut self, frame: u64, mark: &mut impl FnMut(u64, Kind)) -> Option<u64> {
        let (opened, started) = self.presenting?;
        if opened != frame {
            return None;
        }
        let elapsed = started.elapsed().as_micros() as u64;
        self.presenting = None;
        mark(frame, Kind::PresentEnd);
        Some(elapsed)
    }
}

/// A frame's submission begins. One no tick simulated first has its
/// simulation, empty, so that its number never carries submission and
/// present markers without a simulation's before them.
fn begin((frame, ticked): Frame, mark: &mut impl FnMut(u64, Kind)) {
    if !ticked {
        mark(frame, Kind::SimulationStart);
        mark(frame, Kind::SimulationEnd);
    }
    mark(frame, Kind::SubmitStart);
}

/// The render thread ends a frame only when the submit thread has made the
/// present before last (one present is in flight), so more posted frames
/// than this are of items that did not come to the origin event.
const POSTED: usize = 4;

fn frames() -> std::sync::MutexGuard<'static, Frames> {
    static FRAMES: OnceLock<Mutex<Frames>> = OnceLock::new();
    FRAMES.get_or_init(Mutex::default).lock().unwrap_or_else(PoisonError::into_inner)
}

/// Since the last line: sleeps, their microseconds and the longest; presents
/// that carried a tick's number and those that carried their own; built
/// frames the render thread did not begin and posted ones the submit thread
/// did not; calls NVAPI refused.
static SLEEPS: AtomicU64 = AtomicU64::new(0);
static SLEPT_US: AtomicU64 = AtomicU64::new(0);
static LONGEST_US: AtomicU64 = AtomicU64::new(0);
static OF_A_TICK: AtomicU64 = AtomicU64::new(0);
static OF_THEIR_OWN: AtomicU64 = AtomicU64::new(0);
static NOT_BEGUN: AtomicU64 = AtomicU64::new(0);
static NOT_RUN: AtomicU64 = AtomicU64::new(0);
static REFUSED: AtomicU64 = AtomicU64::new(0);
/// Ticks since the last line that went without the sleep ([`should_sleep`],
/// [`sl_sleep_now`]).
static UNSLEPT: AtomicU64 = AtomicU64::new(0);

fn mark(api: Backend, frame: u64, kind: Kind) {
    let given = match api {
        Backend::Streamline => crate::streamline::marker(kind as u32, frame),
        Backend::Nvapi(api) => {
            let mut marker = Marker { version: version::<Marker>(), frame, kind: kind as u32, reserved0: 0, reserved: [0; 56] };
            // SAFETY: the host device and a structure of the version it names.
            unsafe { (api.marker)(api.device as *mut c_void, &mut marker) == 0 }
        }
    };
    if !given {
        REFUSED.fetch_add(1, Relaxed);
    }
}

/// [`Frames::pace`] as things stand: the activation, `None` with the mode
/// off, and whether its ticks sleep.
fn pace_now(api: &Api) -> (Option<u64>, bool) {
    let policy = cpu_sleep_policy();
    let held = policy != CpuSleep::Always && sleep_held();
    let mut frames = frames();
    // [`give`] changes it under this lock.
    let boost = GIVEN.load(Relaxed) == Mode::Boost as u8;
    let sleeps = frames.pace(api, boost, policy, CPU_BOUND.load(Relaxed), held);
    (frames.tick_activation(), sleeps)
}

/// The title's update thread is about to run a game tick: the driver's
/// sleep, then the simulation of a new frame begins.
pub fn tick_begin() {
    let Some(api) = api() else { return };
    let own = matches!(api, Backend::Streamline) && GIVEN_OWN.load(Relaxed);
    let (activation, sleeps) = match api {
        Backend::Streamline => {
            // Release the marker lock before querying the generator and loader.
            let activation = frames().tick_activation();
            (activation, !own && sl_sleep_now())
        }
        Backend::Nvapi(api) => pace_now(api),
    };
    let Some(activation) = activation else { return };
    // Numbered first: Streamline's sleep is for the frame about to begin.
    let frame = number();
    let mut driver_us = 0;
    if !sleeps {
        UNSLEPT.fetch_add(1, Relaxed);
    } else {
        let _zone = larp_tracy::zone!("Reflex: the driver's sleep before the game tick");
        let before = Instant::now();
        let slept_ok = match api {
            Backend::Streamline => crate::streamline::reflex_sleep(frame),
            // SAFETY: the host device.
            Backend::Nvapi(api) => unsafe { (api.sleep)(api.device as *mut c_void) == 0 },
        };
        if !slept_ok {
            REFUSED.fetch_add(1, Relaxed);
        }
        let slept = before.elapsed().as_micros() as u64;
        crate::host::note_hitch_us(crate::host::HITCH_REFLEX, slept);
        SLEEPS.fetch_add(1, Relaxed);
        SLEPT_US.fetch_add(slept, Relaxed);
        LONGEST_US.fetch_max(slept, Relaxed);
        driver_us = slept;
    }
    let held = crate::tickhold::tick(frame, own, driver_us);
    if held != 0 {
        crate::host::note_hitch_us(crate::host::HITCH_REFLEX, held);
    }
    frames().tick_begun(activation, frame, &mut |frame, kind| mark(api, frame, kind));
}

/// The game tick [`tick_begin`] opened has returned.
pub fn tick_end() {
    // A tick begun with the mode on and ended after a change has nothing
    // left: the change forgot it.
    let Some(api) = api() else { return };
    frames().tick_ended(&mut |frame, kind| mark(api, frame, kind));
}

/// `LARP_REFLEX_SIM_END=flip` (the default) or `tick`: a simulation ends for
/// the driver as its frame is ready for the render thread, not as its tick
/// returns, which it does only after it has waited for the render thread to
/// take the frame. With that wait inside it the simulation looks as long as
/// the whole frame, and the driver does not know that it could begin later.
/// VODKA, NEAT and LMB mark it there too (GPL-3.0-or-later).
fn ends_at_flip() -> bool {
    static FLIP: OnceLock<bool> = OnceLock::new();
    *FLIP.get_or_init(|| !std::env::var("LARP_REFLEX_SIM_END").is_ok_and(|v| v.trim().eq_ignore_ascii_case("tick")))
}

/// The update thread flips the frame heaps: the tick it is in has a frame
/// for the render thread. Outside a tick (the title's start and end) and at
/// a tick's second flip, nothing.
pub fn frame_built() {
    // Before the [`Frames`] lock: a change of the mode is given under it ([`give`]).
    let Some(api) = api() else { return };
    let mut frames = frames();
    let Some(frame) = frames.built() else { return };
    if ends_at_flip() {
        frames.ended = frame;
        mark(api, frame, Kind::SimulationEnd);
    }
    drop(frames);
    crate::tickhold::built(frame);
}

/// The render thread posts a frame's token item, with the token the frame's
/// record has: 0 for a new frame, whose item the submit thread runs as the
/// origin event. A record that has its token is shown again with no origin
/// event; its present takes a number of its own.
pub fn frame_posted(token: u64) {
    // With the mode off nothing is built or posted (a change forgets both).
    if ACTIVE.load(Relaxed) {
        let frame = frames().posted(token, number);
        if let Some(frame) = frame {
            crate::tickhold::taken(frame);
        }
    }
}

/// The title's submit thread begins a frame at the origin event: the oldest
/// posted one, or with none posted one of its own. Its submission is marked
/// later ([`submit_begin`], [`present_begin`]).
pub(crate) fn frame_origin() {
    if api().is_none() {
        return;
    }
    frames().origin(number);
}

/// The blocking wait before the present (the flip) has returned: the
/// submission of the frame begun at the origin event begins here, after the
/// frame pacer's sleep, which is not the title's to count.
pub(crate) fn submit_begin() {
    let Some(api) = api() else { return };
    frames().submit_start(&mut |frame, kind| mark(api, frame, kind));
}

/// The title presents: the frame its submission ends and its present
/// begins with, for [`present_end`]; 0 without the mode.
pub(crate) fn present_begin() -> u64 {
    let Some(api) = api() else { return 0 };
    let mut frames = frames();
    if !frames.active {
        return 0;
    }
    let (frame, ticked) = frames.present(number, &mut |frame, kind| mark(api, frame, kind));
    if ticked { &OF_A_TICK } else { &OF_THEIR_OWN }.fetch_add(1, Relaxed);
    PRESENTING.store(frame, Relaxed);
    frame
}

// Until the host meter supplies DXGI-only timings, count the whole host
// present conservatively. A long preparation also keeps the driver awake.
static PACED_US: AtomicU64 = AtomicU64::new(0);
static GPU_WAIT_US: AtomicU64 = AtomicU64::new(0);
static DXGI_US: AtomicU64 = AtomicU64::new(0);

/// Collect waits independently of the optional hitch diagnostics.
pub(crate) fn note_wait(slot: usize, us: u64) {
    if us != 0 && ACTIVE.load(Relaxed) && !crate::streamline::active() {
        match slot {
            crate::host::HITCH_GPU_WAIT => &GPU_WAIT_US,
            crate::host::HITCH_PRESENT => &DXGI_US,
            crate::host::HITCH_FRAME_WAIT => &PACED_US,
            _ => return,
        }.fetch_add(us, Relaxed);
    }
}

/// The present opened by present_begin has been made.
pub(crate) fn present_end(frame: u64) {
    PRESENTING.store(0, Relaxed);
    if frame == 0 {
        return;
    }
    let Some(api) = api() else { return };
    let present_us = frames().present_end(frame, &mut |frame, kind| mark(api, frame, kind));
    if let (Backend::Nvapi(_), Some(present_us)) = (api, present_us) {
        let dxgi = DXGI_US.swap(0, Relaxed);
        frame_load(Load {
            gpu_wait_us: GPU_WAIT_US.swap(0, Relaxed),
            present_us: if dxgi == 0 { present_us } else { dxgi },
            paced_us: PACED_US.swap(0, Relaxed),
        });
    }
}

/// Diagnostics, for a build that times zones and `LARP_FRAME_REPORTS=1`: what
/// the driver saw of each frame, by either backend, once a second. Every time
/// in microseconds, from the frame's simulation start.
pub(crate) fn reports_second() {
    static ON: OnceLock<bool> = OnceLock::new();
    static SEEN: AtomicU64 = AtomicU64::new(0);
    if !larp_tracy::ZONES || !*ON.get_or_init(|| std::env::var_os("LARP_FRAME_REPORTS").is_some_and(|v| v == "1")) {
        return;
    }
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let Ok(api) = API.get_or_init(load) else { return };
    let Some(latency) = api.latency else { return };
    let mut results = LatencyResults { version: version::<LatencyResults>(), reports: [FrameReport::ZERO; REPORTS], reserved: [0; 32] };
    // SAFETY: the host device and a structure of the version it names.
    if unsafe { latency(api.device as *mut c_void, &mut results) } != 0 {
        return;
    }
    let seen = SEEN.load(Relaxed);
    let mut newest = seen;
    for r in results.reports.iter().filter(|r| r.frame > seen) {
        newest = newest.max(r.frame);
        let from = |t: u64| t as i64 - r.simulation[0] as i64;
        let pair = |p: [u64; 2]| p.map(from);
        tracing::info!(
            "frame report|{}|{}|{:?}|{:?}|{:?}|{:?}|{:?}|{:?}|{}|{}",
            r.frame,
            r.simulation[0],
            pair(r.simulation),
            pair(r.submit),
            pair(r.present),
            pair(r.driver),
            pair(r.os_queue),
            pair([r.gpu_start, r.gpu_end]),
            r.gpu_active_us,
            r.gpu_frame_us
        );
    }
    SEEN.store(newest, Relaxed);
}

/// The log's line of what was counted since the last, while the mode is on.
pub(crate) fn line() {
    if !ACTIVE.load(Relaxed) {
        return;
    }
    let sleeps = SLEEPS.swap(0, Relaxed);
    let avg_ms = SLEPT_US.swap(0, Relaxed) as f64 / 1e3 / sleeps.max(1) as f64;
    let longest_ms = LONGEST_US.swap(0, Relaxed) as f64 / 1e3;
    let ticked = OF_A_TICK.swap(0, Relaxed);
    let own = OF_THEIR_OWN.swap(0, Relaxed);
    let not_begun = NOT_BEGUN.swap(0, Relaxed);
    let not_run = NOT_RUN.swap(0, Relaxed);
    let refused = REFUSED.swap(0, Relaxed);
    let unslept = UNSLEPT.swap(0, Relaxed);
    let limit_us = GIVEN_LIMIT_US.load(Relaxed);
    if (sleeps > 0 && (avg_ms >= 3.0 || longest_ms >= 10.0)) || not_begun > 0 || not_run > 0 || refused > 0 {
        tracing::info!(
            limit_us,
            "Reflex since the last line: {sleeps} sleeps before a game tick, {avg_ms:.1} ms on average, the longest {longest_ms:.1} ms; \
             presents with a tick's frame number {ticked} and with one of their own {own}; built frames the render thread did not begin {not_begun} \
             and posted ones the submit thread did not {not_run}; calls refused {refused}; ticks without a sleep {unslept}"
        );
    } else {
        tracing::debug!(
            limit_us,
            "Reflex since the last line: {sleeps} sleeps before a game tick, {avg_ms:.1} ms on average, the longest {longest_ms:.1} ms; \
             presents with a tick's frame number {ticked} and with one of their own {own}; built frames the render thread did not begin {not_begun} \
             and posted ones the submit thread did not {not_run}; calls refused {refused}; ticks without a sleep {unslept}"
        );
    }
    auto_line(unslept);
}

#[cfg(test)]
mod tests;
