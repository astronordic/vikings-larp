//! A fixed flight of the camera for benchmarks, build 1.0.2.1 only:
//! `LARP_BENCH_ROUTE=flight`. Without the variable nothing is hooked.
//!
//! Every lap is the same three legs of [`FLY`] seconds: a road through open
//! country, the streets of the city, and a fast road into it. Before each
//! one the camera waits [`HOLD`] seconds at its start while the place
//! streams in. The first lap only fills the caches and is flown faster
//! ([`FIRST_LAP`]). The flight goes by the clock, not by the frames: a slower
//! build sees the same places in the same time. It is always noon under a
//! clear sky; traffic and people still differ from run to run.
//!
//! Only the camera moves. The title gets our pose in the frame it is about
//! to publish, marked as the place to stream around, so the player and the
//! mission stay where the save has them.
//!
//! `scripts/bench.py` starts the flight with the file [`GO`], reads the
//! `bench route:` lines of the log and scores each leg. The flight moves
//! the clock and the weather and the title saves by itself, so it only runs
//! in a data folder that script made for one run ([`check_copy`]).
//!
//! Adapted from VIrage 753f9a4 (fixafail, GPL-3.0-or-later): the camera frame, the clock, the
//! weather, their addresses and the city's streets.
//! Adapted from VIrage a96efbc (Fournet Enzo, GPL-3.0-or-later): the two roads.
//! Adapted from larpcity ab6467f1f (gamingwithhomie and ExzoTikStyle, GPL-3.0-or-later): a flight
//! by the clock on a copy of the save only.
//! Adapted from larpcity 6b06a1bab (Tang and vanya890, GPL-3.0-or-later): every long gap between
//! two steps is reported, so that a hang can be told from a pause.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use larp_loader::callhook::{self, Regs};

use crate::native_actions::joaat;

/// The image the addresses below belong to (its BLAKE3).
const BUILD: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// In the data folder: the path of that folder, written by the script that
/// made it as a copy.
const MARKER: &str = "bench-copy";
/// In the data folder: the flight starts when this file is there.
const GO: &str = "bench-go";

/// Seconds the camera waits at the start of a leg, and seconds it flies.
const HOLD: f64 = 20.0;
const FLY: f64 = 60.0;
/// The first lap: seconds of each wait, and times the speed. With one lap
/// after it the flight takes 315 s: 330 s after the start or a little later
/// the title ends the mission of the boat route's save, which nobody plays,
/// and loads the save again.
const FIRST_LAP: (f64, f64) = (5.0, 3.0);
/// Metres ahead on the path the camera looks at.
const LOOK_AHEAD: f64 = 25.0;
/// The vertical field of view, in degrees.
const FOV: f32 = 50.0;
/// Published frames that say the camera has jumped.
const CUT_FRAMES: u32 = 3;
/// Two steps further apart than this are reported.
const GAP: Duration = Duration::from_secs(3);

/// `camManager::CommitRenderedFrame(camFrame*)`, and its first instructions.
/// `apps/larp/src/first_person_fov.rs` hooks the one call of it.
const PUBLISH: usize = 0x00f5_1cb0;
const PUBLISH_PROLOGUE: [u8; 9] = [0x56, 0x57, 0x48, 0x81, 0xec, 0xf8, 0, 0, 0];
/// `scrThread::UpdateAll`, once a frame before the scripts run.
const SCRIPTS: usize = 0x03de_c110;
const SCRIPTS_PROLOGUE: [u8; 14] = [
    0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x81, 0xec, 0xa0, 0, 0, 0,
];
/// `(hour, minute, second)`.
const SET_TIME: usize = 0x01ab_9b20;
const SET_TIME_HEAD: [u8; 15] = [
    0x56, 0x57, 0x53, 0x48, 0x83, 0xec, 0x50, 0xc5, 0xfc, 0x10, 0x05, 0x91, 0x32, 0x0a, 0x09,
];
/// The index of a weather type, by its name's hash.
const FIND_WEATHER: usize = 0x01cd_5210;
const FIND_WEATHER_HEAD: [u8; 11] = [
    0x8b, 0x05, 0xbe, 0x0c, 0xe7, 0x08, 0x48, 0x85, 0xc0, 0x74, 0x1d,
];
/// `(hash, persist, now, blend, seconds, _, dry)`.
const SET_WEATHER: usize = 0x03e9_50f0;
const SET_WEATHER_HEAD: [u8; 15] = [
    0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xec, 0x28, 0x89, 0xcd, 0xb1, 0x01, 0x44, 0x89, 0xcf,
];
/// Hour, minute and second (`i32` each); whether a script has just set them,
/// and whether one stopped them.
const CLOCK: usize = 0x0ab5_cdd0;
const CLOCK_SET: usize = 0x092e_0030;
const CLOCK_STOPPED: usize = 0x092e_0031;
/// How many weather types there are; the last, the next and the forced one.
const WEATHERS: usize = 0x0ab4_5e80;
const WEATHER_HELD: [usize; 3] = [0x0ab4_6190, 0x0ab4_6194, 0x0ab4_61cc];
const WEATHER_FROZEN: usize = 0x0ab4_61d0;
/// The player's pause, a menu's, the front end, and the title's own (whose
/// bit 1 is a wait for streaming, which is no pause).
const PAUSES: [(usize, u8); 4] = [
    (0x0abb_e2e0, 0xff),
    (0x0abb_e2e1, 0xff),
    (0x0984_8c01, 0xff),
    (0x0744_6278, 0x01),
];

/// The camera frame the title publishes: right, forward and up, the packed
/// position, the field of view, the depth of field and the flags.
mod frame {
    #[cfg(test)]
    pub const SIZE: usize = 0xb0;
    pub const RIGHT: usize = 0x00;
    pub const FORWARD: usize = 0x10;
    pub const UP: usize = 0x20;
    pub const POSITION: usize = 0x30;
    pub const FOV: usize = 0x50;
    pub const DEPTH_OF_FIELD: usize = 0x60;
    pub const FLAGS: usize = 0xa4;
    /// The world streams around this camera (the title clears the place it
    /// was given last when the bit is off, `0xf52230`).
    pub const FOCUS: u16 = 0x0001;
    pub const CUT: u16 = 0x000c;
    pub const SHALLOW: u16 = 0x0020;
    /// The depth of field of a new frame: none.
    pub const SHARP: [f32; 16] = [
        1.5, 0.0, 1.0e8, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
}

/// One leg: its name in the log, metres a second, how far the camera tips
/// (degrees, down is negative), and the way.
struct Leg {
    name: &'static str,
    speed: f64,
    pitch: f32,
    path: &'static [[f32; 3]],
}

const LEGS: [Leg; 3] = [
    Leg {
        name: "open",
        speed: 30.0,
        pitch: -6.0,
        path: &OPEN,
    },
    Leg {
        name: "city",
        speed: 100.0 / 3.6,
        pitch: -1.0,
        path: &CITY,
    },
    Leg {
        name: "fast",
        speed: 220.0 / 3.6,
        pitch: -6.0,
        path: &FAST,
    },
];

// Upstream's samples, less those within a metre (half a metre in the city)
// of the line between their neighbours.
#[rustfmt::skip]
const OPEN: [[f32; 3]; 25] = [
    [-2054.6, -5476.8, 16.7], [-2050.1, -5407.0, 16.6], [-2053.8, -5347.2, 16.6], [-2059.2, -5312.6, 16.8],
    [-2067.5, -5273.5, 17.0], [-2087.8, -5206.5, 17.3], [-2104.2, -5164.6, 17.7], [-2126.5, -5114.3, 19.0],
    [-2238.6, -4874.9, 36.2], [-2270.1, -4801.4, 40.0], [-2296.3, -4742.0, 41.0], [-2326.6, -4673.4, 39.6],
    [-2355.8, -4604.4, 35.9], [-2416.8, -4468.3, 19.9], [-2432.8, -4431.8, 16.9], [-2448.9, -4389.8, 16.7],
    [-2462.4, -4341.7, 18.5], [-2470.6, -4297.5, 19.2], [-2476.8, -4242.9, 17.7], [-2480.7, -4183.0, 15.5],
    [-2481.4, -4123.1, 14.5], [-2472.1, -3943.3, 16.1], [-2465.6, -3793.5, 19.2], [-2461.1, -3733.7, 21.1],
    [-2454.4, -3684.2, 23.3],
];

#[rustfmt::skip]
const CITY: [[f32; 3]; 39] = [
    [-432.0, 737.0, 5.5], [-433.5, 671.9, 5.5], [-433.0, 639.0, 5.5], [-431.2, 615.5, 5.5],
    [-424.1, 555.0, 5.5], [-422.1, 515.5, 5.5], [-422.0, 219.7, 5.5], [-416.7, 113.6, 5.5],
    [-416.0, 79.2, 5.5], [-417.1, 56.6, 5.5], [-419.7, 38.8, 5.5], [-424.1, 22.3, 5.5],
    [-435.7, -9.9, 5.5], [-439.7, -23.8, 5.5], [-448.2, -63.3, 5.5], [-451.8, -93.4, 5.5],
    [-452.2, -111.1, 5.5], [-451.3, -131.0, 5.5], [-442.3, -228.3, 5.5], [-440.1, -316.1, 5.5],
    [-440.4, -356.2, 5.5], [-441.8, -390.7, 5.5], [-445.0, -428.2, 5.3], [-449.6, -464.1, 5.1],
    [-455.4, -498.0, 5.2], [-461.7, -524.5, 6.1], [-498.4, -632.8, 12.7], [-508.5, -657.9, 13.0],
    [-530.4, -706.0, 10.9], [-534.3, -718.3, 10.1], [-542.3, -749.5, 7.5], [-549.5, -767.3, 6.2],
    [-558.6, -781.1, 5.6], [-571.7, -794.5, 5.2], [-587.7, -807.6, 5.1], [-628.5, -838.1, 5.3],
    [-647.3, -854.3, 5.4], [-660.9, -869.4, 5.5], [-671.3, -885.1, 5.5],
];

#[rustfmt::skip]
const FAST: [[f32; 3]; 55] = [
    [-1284.9, -1218.5, 20.9], [-1255.3, -1138.9, 20.1], [-1215.7, -1030.9, 21.6], [-1185.4, -940.9, 22.5],
    [-1156.4, -850.6, 27.4], [-1121.4, -757.2, 35.2], [-1104.5, -721.1, 38.0], [-1064.7, -646.1, 41.4],
    [-1000.0, -533.3, 41.6], [-979.0, -493.6, 41.0], [-964.7, -461.6, 40.3], [-954.4, -433.5, 39.6],
    [-945.8, -404.7, 38.7], [-938.2, -370.6, 37.6], [-931.5, -316.1, 35.5], [-931.1, -261.2, 33.2],
    [-936.1, -211.5, 31.2], [-957.1, -98.5, 27.4], [-963.8, -38.9, 25.7], [-965.8, 11.0, 24.2],
    [-965.9, 81.0, 22.3], [-963.7, 211.0, 22.9], [-956.0, 335.7, 22.9], [-940.2, 504.8, 14.7],
    [-932.0, 619.5, 15.0], [-916.7, 763.5, 21.6], [-906.4, 883.0, 24.5], [-894.6, 957.0, 24.9],
    [-878.9, 1030.4, 23.7], [-864.8, 1078.3, 22.4], [-845.1, 1129.6, 21.6], [-784.0, 1266.4, 14.9],
    [-750.8, 1333.6, 15.7], [-713.7, 1404.3, 20.9], [-682.9, 1455.8, 23.1], [-646.5, 1509.6, 23.6],
    [-583.7, 1593.7, 23.7], [-558.6, 1631.1, 24.2], [-539.5, 1666.2, 24.9], [-521.9, 1707.6, 26.0],
    [-510.7, 1740.7, 26.9], [-502.1, 1774.6, 28.0], [-496.0, 1809.0, 29.0], [-492.2, 1848.8, 30.2],
    [-491.6, 1878.8, 31.2], [-493.1, 1908.7, 32.3], [-503.7, 1993.0, 34.7], [-506.9, 2032.9, 35.0],
    [-506.1, 2072.9, 34.6], [-501.2, 2107.5, 34.0], [-495.0, 2131.7, 33.5], [-486.8, 2155.3, 33.0],
    [-460.1, 2214.5, 32.2], [-428.5, 2271.3, 32.0], [-396.1, 2315.7, 32.0],
];

/// Where the camera is and where it looks.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Pose {
    at: [f32; 3],
    forward: [f32; 3],
}

/// A stage of the flight: the lap (from 1), the leg, and whether the camera
/// flies it or waits at its start.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stage {
    lap: u32,
    leg: usize,
    flying: bool,
}

/// The stage `seconds` after the start, and the metres flown in it.
fn stage_at(seconds: f64) -> (Stage, f64) {
    let (mut lap, mut leg, mut left) = (1, 0, seconds.max(0.0));
    loop {
        let (hold, faster) = if lap == 1 { FIRST_LAP } else { (HOLD, 1.0) };
        let one = hold + FLY / faster;
        if left < one {
            let into = left - hold;
            let flying = into >= 0.0;
            let metres = into.max(0.0) * LEGS[leg].speed * faster;
            return (Stage { lap, leg, flying }, metres);
        }
        left -= one;
        leg += 1;
        if leg == LEGS.len() {
            (lap, leg) = (lap + 1, 0);
        }
    }
}

/// The lap `seconds` after the start, and the seconds into it: every lap after
/// the first is at the same place after the same time.
fn lap_at(seconds: f64) -> (u32, f64) {
    let lasts = |(hold, faster): (f64, f64)| LEGS.len() as f64 * (hold + FLY / faster);
    let (first, other) = (lasts(FIRST_LAP), lasts((HOLD, 1.0)));
    let after = seconds - first;
    if after < 0.0 {
        return (1, seconds.max(0.0));
    }
    (2 + (after / other) as u32, after % other)
}

/// The point `metres` along `path`, or its end.
fn along(path: &[[f32; 3]], metres: f64) -> [f32; 3] {
    let mut left = metres.max(0.0) as f32;
    for pair in path.windows(2) {
        let (a, b) = (pair[0], pair[1]);
        let step = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let long = step.iter().map(|v| v * v).sum::<f32>().sqrt();
        if left < long {
            return std::array::from_fn(|i| a[i] + step[i] * left / long);
        }
        left -= long;
    }
    path[path.len() - 1]
}

fn pose(leg: &Leg, metres: f64) -> Pose {
    let at = along(leg.path, metres);
    let to = along(leg.path, metres + LOOK_AHEAD);
    let (x, y) = (to[0] - at[0], to[1] - at[1]);
    let flat = x.hypot(y).max(1e-3);
    let (up, level) = leg.pitch.to_radians().sin_cos();
    Pose {
        at,
        forward: [x / flat * level, y / flat * level, up],
    }
}

/// The title's packed position: metres within a 32 m sector, and the
/// sectors, cut towards zero, in the two halves of the fourth number.
fn packed(at: [f32; 3]) -> [f32; 4] {
    const SECTOR: f32 = 32.0;
    let (x, y) = ((at[0] / SECTOR).trunc(), (at[1] / SECTOR).trunc());
    let sectors = u32::from(x as i16 as u16) | u32::from(y as i16 as u16) << 16;
    [
        at[0] - x * SECTOR,
        at[1] - y * SECTOR,
        at[2],
        f32::from_bits(sectors),
    ]
}

/// Puts `pose` into the camera frame at `to`.
///
/// # Safety
/// `to` is a camera frame (0xb0 bytes) nobody else uses meanwhile.
unsafe fn write(to: *mut u8, pose: Pose, cut: bool) {
    let [x, y, z] = pose.forward;
    let level = x.hypot(y).max(1e-3);
    let right = [y / level, -x / level, 0.0, 0.0];
    // Right times forward.
    let up = [
        right[1] * z,
        -right[0] * z,
        right[0] * y - right[1] * x,
        0.0,
    ];
    // SAFETY: every field lies within the frame the caller promises.
    unsafe {
        to.add(frame::RIGHT)
            .cast::<[f32; 4]>()
            .write_unaligned(right);
        to.add(frame::FORWARD)
            .cast::<[f32; 4]>()
            .write_unaligned([x, y, z, 0.0]);
        to.add(frame::UP).cast::<[f32; 4]>().write_unaligned(up);
        to.add(frame::POSITION)
            .cast::<[f32; 4]>()
            .write_unaligned(packed(pose.at));
        to.add(frame::FOV).cast::<f32>().write_unaligned(FOV);
        to.add(frame::DEPTH_OF_FIELD)
            .cast::<[f32; 16]>()
            .write_unaligned(frame::SHARP);
        let flags = to.add(frame::FLAGS).cast::<u16>();
        let kept = flags.read_unaligned() & !(frame::CUT | frame::SHALLOW);
        flags.write_unaligned(kept | frame::FOCUS | if cut { frame::CUT } else { 0 });
    }
}

/// The flight, once it has started.
struct Flight {
    start: Instant,
    last: Instant,
    stage: Option<Stage>,
    /// Frames left that say the camera has jumped.
    cut: u32,
    /// Frames of this leg in which the title was paused.
    paused: u32,
}

impl Flight {
    fn new(now: Instant) -> Flight {
        Flight {
            start: now,
            last: now,
            stage: None,
            cut: 0,
            paused: 0,
        }
    }

    /// One published frame, at `now` (`unix_ms` by the clock of the frame
    /// times): the camera, whether it has just jumped, and what to log.
    fn step(&mut self, now: Instant, unix_ms: u64, paused: bool) -> (Pose, bool, Vec<String>) {
        let mut say = Vec::new();
        let since = now.duration_since(self.last);
        self.last = now;
        if since > GAP {
            say.push(format!(
                "gap from_ms={} to_ms={unix_ms}",
                unix_ms.saturating_sub(since.as_millis() as u64)
            ));
        }
        let (stage, metres) = stage_at(now.duration_since(self.start).as_secs_f64());
        let leg = &LEGS[stage.leg];
        if self.stage != Some(stage) {
            if let Some(old) = self.stage.filter(|s| s.flying) {
                let name = LEGS[old.leg].name;
                say.push(format!(
                    "lap {} {name} end unix_ms={unix_ms} paused={}",
                    old.lap, self.paused
                ));
            }
            let what = if stage.flying { "start" } else { "hold" };
            say.push(format!(
                "lap {} {} {what} unix_ms={unix_ms}",
                stage.lap, leg.name
            ));
            if self
                .stage
                .is_none_or(|s| (s.lap, s.leg) != (stage.lap, stage.leg))
            {
                self.cut = CUT_FRAMES;
            }
            (self.stage, self.paused) = (Some(stage), 0);
        }
        self.paused += u32::from(paused);
        let cut = self.cut > 0;
        self.cut = self.cut.saturating_sub(1);
        (pose(leg, metres), cut, say)
    }
}

enum Phase {
    /// The file that starts the flight, and when it was last looked for.
    Waiting(PathBuf, Option<Instant>),
    Flying(Flight),
}

static BASE: AtomicUsize = AtomicUsize::new(0);
/// Used by the thread that publishes the camera only.
static PHASE: Mutex<Option<Phase>> = Mutex::new(None);
/// The clock and the weather are held.
static HELD: AtomicBool = AtomicBool::new(false);

/// Where a global of the title is.
fn global<T: Copy>(rva: usize) -> *mut T {
    (BASE.load(Ordering::Relaxed) + rva) as *mut T
}

fn paused() -> bool {
    // SAFETY: bytes of the title's data, at their places in this build.
    PAUSES
        .iter()
        .any(|&(at, bits)| unsafe { global::<u8>(at).read_volatile() } & bits != 0)
}

/// Before the title publishes the camera of a frame.
unsafe extern "C" fn before_publish(regs: *mut Regs) {
    // SAFETY: the saved registers; rcx is the frame, on the caller's stack.
    let to = unsafe { (*regs).rcx } as *mut u8;
    let _ = std::panic::catch_unwind(|| {
        let mut phase = PHASE.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if let Some(Phase::Waiting(go, looked)) = &mut *phase {
            if looked.is_some_and(|at| now.duration_since(at) < Duration::from_millis(250)) {
                return;
            }
            *looked = Some(now);
            if !go.exists() {
                return;
            }
            HELD.store(true, Ordering::Release);
            *phase = Some(Phase::Flying(Flight::new(now)));
        }
        let Some(Phase::Flying(flight)) = &mut *phase else {
            return;
        };
        let unix_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(0, |d| d.as_millis() as u64);
        let (lap, into) = lap_at(now.duration_since(flight.start).as_secs_f64());
        larp_gpu::abtest::at(lap, Duration::from_secs_f64(into));
        let (pose, cut, say) = flight.step(now, unix_ms, paused());
        for line in say {
            tracing::info!("bench route: {line}");
        }
        if !to.is_null() {
            // SAFETY: the frame of this very call.
            unsafe { write(to, pose, cut) };
        }
    });
}

/// Before the scripts of a frame run: noon, the clock stopped, a clear sky.
unsafe extern "C" fn before_scripts(_: *mut Regs) {
    if !HELD.load(Ordering::Acquire) {
        return;
    }
    const SKY: u32 = joaat("sunny");
    let base = BASE.load(Ordering::Relaxed);
    type SetTime = extern "system" fn(i32, i32, i32);
    type FindWeather = extern "system" fn(u32) -> u32;
    type SetWeather = extern "system" fn(u32, u32, u32, u32, f32, u32, u32);
    // SAFETY: the title's own setters, whose first bytes `hook` compared, on
    // the thread its scripts call them from, and its globals.
    unsafe {
        let set_time = std::mem::transmute::<usize, SetTime>(base + SET_TIME);
        let find = std::mem::transmute::<usize, FindWeather>(base + FIND_WEATHER);
        let set_weather = std::mem::transmute::<usize, SetWeather>(base + SET_WEATHER);
        if global::<[i32; 3]>(CLOCK).read_volatile() != [12, 0, 0] {
            set_time(12, 0, 0);
            global::<u8>(CLOCK_SET).write_volatile(1);
        }
        global::<u8>(CLOCK_STOPPED).write_volatile(1);
        let sky = find(SKY);
        if sky >= global::<u32>(WEATHERS).read_volatile() {
            static UNKNOWN: std::sync::Once = std::sync::Once::new();
            UNKNOWN.call_once(|| {
                tracing::warn!("bench route: stopped: the title has no weather by that name")
            });
            return;
        }
        if WEATHER_HELD
            .iter()
            .any(|&at| global::<u32>(at).read_volatile() != sky)
        {
            set_weather(SKY, 1, 1, 0, 0.0, 0, 1);
        }
        global::<u8>(WEATHER_FROZEN).write_volatile(1);
    }
}

/// `LARP_BENCH_ROUTE`, read once.
fn asked() -> bool {
    static ASKED: OnceLock<bool> = OnceLock::new();
    *ASKED.get_or_init(|| larp_core::switch::word("LARP_BENCH_ROUTE", &["flight"]).is_some())
}

/// Refuses every data folder but one the benchmark script made for this
/// run: [`MARKER`] holds the folder's own path, so a folder made from such a
/// copy does not pass for one, and no link leads out of it into a player's.
fn check_copy(data: &Path) -> Result<(), String> {
    let marker = data.join(MARKER);
    let named = std::fs::read_to_string(&marker)
        .map_err(|_| format!("{} is no copy scripts/bench.py made", data.display()))?;
    let real =
        |path: &Path| std::fs::canonicalize(path).map_err(|e| format!("{}: {e}", path.display()));
    if real(Path::new(named.trim()))? != real(data)? {
        return Err(format!("{} was made for another folder", marker.display()));
    }
    let mut folders = vec![data.to_owned()];
    while let Some(folder) = folders.pop() {
        let entries =
            std::fs::read_dir(&folder).map_err(|e| format!("{}: {e}", folder.display()))?;
        for entry in entries.flatten() {
            let kind = entry.file_type().map_err(|e| e.to_string())?;
            if kind.is_symlink() {
                return Err(format!("{} is a link", entry.path().display()));
            }
            if kind.is_dir() {
                folders.push(entry.path());
            }
        }
    }
    Ok(())
}

/// Readies the flight if `LARP_BENCH_ROUTE` asks for it and `data` is a copy
/// made for a benchmark. Otherwise the title starts as ever.
///
/// # Safety
/// `base` is the mapped title image with this hash, and no title thread runs yet.
pub unsafe fn install(blake3_hex: &str, base: usize, data: &Path) {
    if !asked() {
        return;
    }
    // SAFETY: the caller's promise.
    match check_copy(data).and_then(|()| unsafe { hook(blake3_hex, base, data) }) {
        Ok(()) => tracing::info!("bench route: ready, {} legs", LEGS.len()),
        Err(why) => tracing::warn!("bench route: not flown: {why}"),
    }
}

/// # Safety
/// As [`install`].
unsafe fn hook(blake3_hex: &str, base: usize, data: &Path) -> Result<(), String> {
    if !blake3_hex.eq_ignore_ascii_case(BUILD) {
        return Err("only for game build 1.0.2.1".into());
    }
    let heads: [(usize, &[u8]); 3] = [
        (SET_TIME, &SET_TIME_HEAD),
        (FIND_WEATHER, &FIND_WEATHER_HEAD),
        (SET_WEATHER, &SET_WEATHER_HEAD),
    ];
    for (at, head) in heads {
        // SAFETY: the hash pins these ranges to mapped code of the title.
        if unsafe { std::slice::from_raw_parts((base + at) as *const u8, head.len()) } != head {
            return Err(format!("unexpected code at title+{at:#x}"));
        }
    }
    BASE.store(base, Ordering::Relaxed);
    *PHASE.lock().unwrap_or_else(|e| e.into_inner()) = Some(Phase::Waiting(data.join(GO), None));
    // SAFETY: function entries of the idle image; `hook_entry` compares their
    // first instructions, which hold no address.
    unsafe {
        callhook::hook_entry(base + PUBLISH, &PUBLISH_PROLOGUE, before_publish)
            .map_err(|e| format!("{e:#}"))?;
        callhook::hook_entry(base + SCRIPTS, &SCRIPTS_PROLOGUE, before_scripts)
            .map_err(|e| format!("{e:#}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn length(path: &[[f32; 3]]) -> f64 {
        path.windows(2)
            .map(|p| f64::from(distance(p[0], p[1])))
            .sum()
    }

    fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y) * (x - y))
            .sum::<f32>()
            .sqrt()
    }

    #[test]
    fn a_lap_is_three_legs_with_a_wait_before_each() {
        let at = |s: f64| {
            let (Stage { lap, leg, flying }, _) = stage_at(s);
            (lap, leg, flying)
        };
        assert_eq!(
            [at(0.0), at(4.0), at(6.0)],
            [(1, 0, false), (1, 0, false), (1, 0, true)]
        );
        assert_eq!([at(26.0), at(74.0)], [(1, 1, false), (1, 2, true)]);
        // From the second lap on.
        assert_eq!(
            [at(76.0), at(94.0), at(96.0)],
            [(2, 0, false), (2, 0, false), (2, 0, true)]
        );
        assert_eq!([at(156.0), at(314.0)], [(2, 1, false), (2, 2, true)]);
        assert_eq!(
            [at(316.0), at(554.0), at(556.0)],
            [(3, 0, false), (3, 2, true), (4, 0, false)]
        );
        // The way depends on the time alone.
        assert_eq!(stage_at(94.0).1, 0.0);
        assert!((stage_at(105.0).1 - 300.0).abs() < 1e-6);
    }

    #[test]
    fn the_time_into_a_lap_names_the_same_place_in_every_lap_after_the_first() {
        assert_eq!([lap_at(-1.0), lap_at(74.0), lap_at(75.0)], [(1, 0.0), (1, 74.0), (2, 0.0)]);
        for tenth in 0..9_000 {
            let seconds = f64::from(tenth) / 10.0;
            let ((lap, into), (stage, metres)) = (lap_at(seconds), stage_at(seconds));
            // (within a rounding of the lap's end both are right)
            if into > 1e-6 && into < 240.0 - 1e-6 {
                assert_eq!(lap, stage.lap, "{seconds} s");
            }
            if lap > 1 && into > 1e-6 {
                let (same, there) = stage_at(75.0 + into);
                assert_eq!((same.leg, same.flying), (stage.leg, stage.flying), "{seconds} s");
                assert!((there - metres).abs() < 1e-3, "{seconds} s: {there} and {metres}");
            }
        }
    }

    #[test]
    fn the_first_lap_goes_the_whole_way_and_the_second_ends_before_the_save_is_loaded_again() {
        for (i, leg) in LEGS.iter().enumerate() {
            let whole = leg.speed * FLY;
            let (stage, metres) = stage_at(25.0 * (i as f64 + 1.0) - 1e-6);
            assert_eq!((stage.lap, stage.leg, stage.flying), (1, i, true));
            assert!((metres - whole).abs() < 0.01, "{metres} of {whole}");
        }
        // The mission of the boat save ended 330 s after the start at the earliest.
        assert_eq!(stage_at(320.0).0.lap, 3);
    }

    #[test]
    fn every_path_is_longer_than_its_leg() {
        for leg in &LEGS {
            assert!(
                length(leg.path) >= leg.speed * FLY + LOOK_AHEAD,
                "{}: {}",
                leg.name,
                length(leg.path)
            );
        }
    }

    #[test]
    fn the_camera_moves_evenly_and_never_jumps_within_a_leg() {
        for leg in &LEGS {
            let mut before = pose(leg, 0.0);
            for frame in 1..=(FLY * 60.0) as u32 {
                let now = pose(leg, f64::from(frame) / 60.0 * leg.speed);
                let moved = f64::from(distance(before.at, now.at)) * 60.0;
                assert!(
                    moved > leg.speed * 0.9 && moved < leg.speed * 1.01,
                    "{} at {frame}: {moved}",
                    leg.name
                );
                let turn: f32 = before
                    .forward
                    .iter()
                    .zip(now.forward)
                    .map(|(a, b)| a * b)
                    .sum();
                assert!(
                    turn > 0.995,
                    "{} turns too fast at {frame}: {turn}",
                    leg.name
                );
                before = now;
            }
        }
    }

    #[test]
    fn a_position_is_packed_in_sectors_cut_towards_zero() {
        // VIrage's own example.
        let [x, y, z, sectors] = packed([-432.0, 737.0, 5.5]);
        assert_eq!([x, y, z], [-16.0, 1.0, 5.5]);
        assert_eq!(
            (
                sectors.to_bits() as u16 as i16,
                (sectors.to_bits() >> 16) as u16 as i16
            ),
            (-13, 23)
        );
    }

    #[test]
    fn the_frame_gets_the_pose_and_only_our_flags_change() {
        let mut bytes = [0xaau8; frame::SIZE];
        bytes[frame::FLAGS..frame::FLAGS + 2].copy_from_slice(&0x012cu16.to_le_bytes());
        let north = Pose {
            at: [-432.0, 737.0, 5.5],
            forward: [0.0, 1.0, 0.0],
        };
        // SAFETY: a whole frame of our own.
        unsafe { write(bytes.as_mut_ptr(), north, false) };
        let f = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        assert_eq!([f(0x00), f(0x04), f(0x08)], [1.0, 0.0, 0.0]);
        assert_eq!([f(0x10), f(0x14), f(0x18)], [0.0, 1.0, 0.0]);
        assert_eq!([f(0x20), f(0x24), f(0x28)], [0.0, 0.0, 1.0]);
        assert_eq!(
            [f(0x30), f(0x34), f(0x38), f(0x50), f(0x60)],
            [-16.0, 1.0, 5.5, FOV, 1.5]
        );
        assert_eq!(u16::from_le_bytes([bytes[0xa4], bytes[0xa5]]), 0x0101);
        // What lies between and after the fields is the title's.
        assert!(
            bytes[0x40..0x50]
                .iter()
                .chain(&bytes[0x54..0x60])
                .chain(&bytes[0xa6..])
                .all(|&b| b == 0xaa)
        );
        // SAFETY: as above.
        unsafe { write(bytes.as_mut_ptr(), north, true) };
        assert_eq!(u16::from_le_bytes([bytes[0xa4], bytes[0xa5]]), 0x010d);
    }

    #[test]
    fn the_log_has_each_leg_by_the_clock() {
        let start = Instant::now();
        let mut flight = Flight::new(start);
        let mut at = |s: f64, paused| {
            let (_, cut, say) = flight.step(
                start + Duration::from_secs_f64(s),
                (s * 1000.0) as u64,
                paused,
            );
            (cut, say)
        };
        assert_eq!(
            at(0.0, false),
            (true, vec!["lap 1 open hold unix_ms=0".to_owned()])
        );
        assert_eq!(
            (at(0.1, false), at(0.2, false).0, at(0.3, false).0),
            ((true, vec![]), true, false)
        );
        for s in 1..5 {
            at(f64::from(s), true);
        }
        assert_eq!(
            at(5.0, false),
            (false, vec!["lap 1 open start unix_ms=5000".to_owned()])
        );
        for s in 6..25 {
            assert_eq!(at(f64::from(s), s == 10), (false, vec![]));
        }
        // The pause of the wait does not count, that of the leg does.
        assert_eq!(
            at(25.0, false),
            (
                true,
                vec![
                    "lap 1 open end unix_ms=25000 paused=1".to_owned(),
                    "lap 1 city hold unix_ms=25000".to_owned()
                ]
            )
        );
        assert_eq!(at(29.0, false).1, ["gap from_ms=25000 to_ms=29000"]);
    }

    struct Folder(PathBuf);

    impl Folder {
        fn new(name: &str) -> Folder {
            let at =
                std::env::temp_dir().join(format!("larp-benchroute-{name}-{}", std::process::id()));
            std::fs::create_dir_all(at.join("data/7952987A/saves")).unwrap();
            Folder(at)
        }

        fn data(&self) -> PathBuf {
            self.0.join("data")
        }

        fn mark(&self, path: &Path) {
            std::fs::write(self.data().join(MARKER), path.to_str().unwrap()).unwrap();
        }
    }

    impl Drop for Folder {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn only_a_folder_marked_with_its_own_path_is_a_copy() {
        let folder = Folder::new("marked");
        // A player's folder has no marker.
        assert!(
            check_copy(&folder.data())
                .unwrap_err()
                .contains("is no copy")
        );
        folder.mark(&folder.data());
        assert_eq!(check_copy(&folder.data()), Ok(()));
        // One made from a run's copy brings the marker of that copy.
        folder.mark(&folder.0);
        assert!(
            check_copy(&folder.data())
                .unwrap_err()
                .contains("another folder")
        );
        folder.mark(&folder.0.join("gone"));
        assert!(check_copy(&folder.data()).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn a_link_out_of_the_copy_is_refused() {
        let folder = Folder::new("link");
        folder.mark(&folder.data());
        let real = folder.0.join("real-saves");
        std::fs::create_dir(&real).unwrap();
        // A junction needs no rights.
        let link = folder.data().join("7952987A").join("storage");
        let made = std::process::Command::new("cmd")
            .args(["/c", "mklink", "/J"])
            .args([&link, &real])
            .output()
            .unwrap();
        assert!(made.status.success(), "{made:?}");
        assert!(
            check_copy(&folder.data())
                .unwrap_err()
                .contains("is a link")
        );
        std::fs::remove_dir(&link).unwrap();
        assert_eq!(check_copy(&folder.data()), Ok(()));
    }

    #[test]
    fn another_build_is_not_touched() {
        // SAFETY: refused before the image is read.
        assert!(unsafe { hook("00", 0, Path::new("")) }.is_err());
    }
}
