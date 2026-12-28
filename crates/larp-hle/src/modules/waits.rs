//! The title's `Sleep`, passed to the host with the call's place in the
//! title noted for the frame's waits (`larp_gpu::framewaits`): its
//! polls sleep where its render thread ends a frame and where one of its
//! pools has run out, and only the place tells those apart.
//!
//! LARP_WAIT_SPIN_US opts into short non-alertable single-object polling.
//! LARP_AUDIO_PACER_HIRES=0 restores native Sleep at the two audio sites.
//! LARP_SHORT_SLEEP_HIRES=0 restores native non-audio sleeps and single-object timeouts of 1–2 ms.
//! LARP_LOAD_POLL_US sets the timer of the title's loading polls (0: as for its other 1 ms sleeps).
//! LARP_LOAD_HAND_OVER=0 lets the two sleeps around a loading tick's hand-over run their time.
//! LARP_CS_SPIN_FLOOR enables bounded probes for low-spin title locks.
// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
#![allow(non_snake_case)]

use std::hint::spin_loop;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{HANDLE, WAIT_TIMEOUT};
use windows_sys::Win32::System::Threading::{
    WaitForSingleObject as host_wait_for_single_object,
    WaitForSingleObjectEx as host_wait_for_single_object_ex,
};

use super::apu::workers;
use crate::{HleModule, hle_export, runtime};

/// `Sleep(ms)`: the return address is the place, and it is on the stack
/// only here, before any frame of ours.
#[unsafe(naked)]
extern "system" fn Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<false>)
}

// Choose the entry point when registering imports. Regular Sleep calls
// skip producer timing. Only eligible short sleeps look up a timer.
#[unsafe(naked)]
extern "system" fn timed_Sleep(_ms: u32) {
    core::arch::naked_asm!("mov rdx, [rsp]", "jmp {from}", from = sym sleep_from::<true>)
}

/// `Sleep(ms)` called from `caller`.
extern "system" fn sleep_from<const TIMED: bool>(ms: u32, caller: usize) {
    // An offset past the image's end is a caller above the title, and
    // reads as one.
    let place = runtime::main_image()
        .and_then(|base| caller.checked_sub(base))
        .unwrap_or(0);
    let sleep = || {
        let use_hires = if audio_pacer_wait(place, ms) {
            audio_pacer_hires_enabled()
        } else {
            short_sleep_hires_wait(ms) && short_sleep_hires_enabled()
        };
        let us = if load_poll(place, ms) { load_poll_us() } else { ms.saturating_mul(1000) };
        let slept = use_hires
            && match hand_over_side(place, ms).zip(hand_over_events()) {
                Some((side, events)) => hand_over_sleep(events, side, us),
                None => sleep_precise(us),
            };
        if !slept {
            // SAFETY: unchanged host wait, including unsupported timer hosts.
            unsafe { windows_sys::Win32::System::Threading::Sleep(ms) };
        }
    };
    larp_gpu::framewaits::title_sleep(place, ms, || {
        if TIMED {
            workers::timed_sleep(place, ms, sleep);
        } else {
            sleep();
        }
    });
}

/// Only these two return addresses call the title's Sleep import thunk from
/// audio pacing code. Their opt-out takes precedence over general short waits.
fn audio_pacer_wait(place: usize, ms: u32) -> bool {
    matches!(place, 0x1e9_51bb | 0x43a_e2ad) && (1..=10).contains(&ms)
}

fn audio_pacer_hires_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("LARP_AUDIO_PACER_HIRES")
            .ok()
            .is_none_or(|s| s.trim() != "0")
    })
}

/// The places where the title's main thread looks, sleeps and looks again while it loads: until
/// all that it asked its streaming for is there (0x1e1_0090 and its caller 0x1c8_2b20; three of
/// the sleeps come even when nothing is left to wait for), and until its render thread is
/// through, at every tick of a loading screen (0x23c_f6a0).
fn load_poll(place: usize, ms: u32) -> bool {
    ms == 1
        && matches!(
            place,
            0x1e1_011f | 0x1e1_018f | 0x1e1_01d7 | 0x1e1_0287 | 0x1c8_2ba3 | 0x1c8_2c00 | 0x23c_f729
        )
}

/// What the timer is set to for a [`load_poll`]. It ends on the clock's half milliseconds: set
/// to 1000 µs in such a loop it takes 1.57 ms, to 800 µs 1.02 ms, and to 400 µs or less 0.55 ms.
fn load_poll_us() -> u32 {
    static US: OnceLock<u32> = OnceLock::new();
    *US.get_or_init(|| {
        let us = parse_load_poll_us(std::env::var("LARP_LOAD_POLL_US").ok().as_deref());
        tracing::info!(us, "the title's loading polls: timer (LARP_LOAD_POLL_US)");
        us
    })
}

fn parse_load_poll_us(raw: Option<&str>) -> u32 {
    match raw.and_then(|s| s.trim().parse().ok()) {
        None => 800,
        Some(0) => 1000,
        Some(us) => us.min(1000),
    }
}

/// The two sides of the hand-over that every tick goes through while a loading screen is up. The
/// title's main thread posts the tick to its render thread and looks each millisecond whether
/// that has answered (0x23c_f729). The render thread draws the screen, and looks for a post only
/// after each Sleep(2) towards the next picture (0x12_073e). Left to the timers, the main thread
/// slept 2.2 to 3.7 ms of each such tick here, 0.8 to 1.6 s of a load.
fn hand_over_side(place: usize, ms: u32) -> Option<usize> {
    match (place, ms) {
        (0x23c_f729, 1) => Some(0),
        (0x12_073e, 2) => Some(1),
        _ => None,
    }
}

/// An event for each side's sleep, set by the other side when it comes to its own: the render
/// thread has been posted to by then, and the main thread been answered. One wake too many is
/// harmless, both look again.
fn hand_over_events() -> Option<&'static [OwnedHandle; 2]> {
    static EVENTS: OnceLock<Option<[OwnedHandle; 2]>> = OnceLock::new();
    EVENTS
        .get_or_init(|| {
            let on = std::env::var("LARP_LOAD_HAND_OVER").ok().is_none_or(|s| s.trim() != "0");
            tracing::info!(on, "the title's loading ticks: hand-over by events (LARP_LOAD_HAND_OVER)");
            if on { event_pair() } else { None }
        })
        .as_ref()
}

fn event_pair() -> Option<[OwnedHandle; 2]> {
    use windows_sys::Win32::System::Threading::CreateEventW;
    let event = || {
        // SAFETY: default security attributes, auto-reset, not signaled and no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        // SAFETY: a successful CreateEventW transfers one handle.
        (!event.is_null()).then(|| unsafe { OwnedHandle::from_raw_handle(event) })
    };
    Some([event()?, event()?])
}

/// Sleeps at most `us`, until the other side comes to its sleep.
fn hand_over_sleep(events: &[OwnedHandle; 2], side: usize, us: u32) -> bool {
    use windows_sys::Win32::Foundation::WAIT_FAILED;
    // SAFETY: an event of ours, open as long as `events` is.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(events[1 - side].as_raw_handle()) };
    precise_object_wait_us(events[side].as_raw_handle(), us).is_some_and(|status| status != WAIT_FAILED)
}

fn parse_short_sleep_hires(raw: Option<&str>) -> bool {
    raw.is_none_or(|s| matches!(s.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
}

fn short_sleep_hires_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = parse_short_sleep_hires(std::env::var("LARP_SHORT_SLEEP_HIRES").ok().as_deref());
        if on {
            tracing::info!("high-resolution timers enabled for 1–2 ms sleeps and non-alertable single-object timeouts");
        }
        on
    })
}

/// General high-resolution timer scope.
/// Never alters `Sleep(0)` or longer frame-pacing/idle sleeps.
fn short_sleep_hires_wait(ms: u32) -> bool {
    (1..=2).contains(&ms)
}

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (PR #219).
// The TLS owner closes its timer on thread exit, including early wait failures.
struct PacerTimer(OwnedHandle);

impl PacerTimer {
    fn open() -> Option<Self> {
        use windows_sys::Win32::System::Threading::{
            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, CreateWaitableTimerExW,
        };
        // SYNCHRONIZE | TIMER_MODIFY_STATE. The unnamed timer auto-resets.
        // SAFETY: default security attributes and no name.
        let timer = unsafe {
            CreateWaitableTimerExW(
                std::ptr::null(),
                std::ptr::null(),
                CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                0x0010_0002,
            )
        };
        // Construct the owner only on success. Eager then_some would drop
        // a null handle when the host lacks high-resolution timers.
        // SAFETY: a successful CreateWaitableTimerExW transfers one handle.
        (!timer.is_null()).then(|| Self(unsafe { OwnedHandle::from_raw_handle(timer) }))
    }

    fn arm(&self, us: u32) -> bool {
        use windows_sys::Win32::System::Threading::SetWaitableTimer;
        let due = -i64::from(us) * 10;
        let timer = self.0.as_raw_handle();
        // SAFETY: the calling thread owns this handle. Negative due times
        // are relative, in 100 ns units. The wait never polls or spins.
        unsafe { SetWaitableTimer(timer, &due, 0, None, std::ptr::null(), 0) != 0 }
    }
}

thread_local! {
    static PACER_TIMER: Option<PacerTimer> = PacerTimer::open();
}

fn sleep_precise(us: u32) -> bool {
    use windows_sys::Win32::System::Threading::INFINITE;
    // Timer creation and arming may change the thread's Win32 error.
    let saved = unsafe { windows_sys::Win32::Foundation::GetLastError() };
    let waited = PACER_TIMER
        .try_with(|timer| timer.as_ref().is_some_and(|timer| {
            // SAFETY: the thread owns the armed timer until the wait returns.
            timer.arm(us) && unsafe { host_wait_for_single_object(timer.0.as_raw_handle(), INFINITE) } == 0
        }))
        .unwrap_or(false);
    unsafe { windows_sys::Win32::Foundation::SetLastError(saved) };
    waited
}

/// Wait for either the original object or the precise deadline. Index zero
/// gives the object priority on ties and preserves WAIT_ABANDONED_0. Never
/// probe first: an auto-reset signal must be consumed exactly once.
fn precise_object_wait(handle: HANDLE, ms: u32) -> Option<u32> {
    precise_object_wait_us(handle, ms * 1000)
}

fn precise_object_wait_us(handle: HANDLE, us: u32) -> Option<u32> {
    use windows_sys::Win32::Foundation::{GetLastError, SetLastError, WAIT_FAILED, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{CancelWaitableTimer, INFINITE, WaitForMultipleObjects};
    let saved = unsafe { GetLastError() };
    let mut error = saved;
    let result = PACER_TIMER.try_with(|timer| {
        let timer = timer.as_ref()?;
        if !timer.arm(us) {
            return None;
        }
        let handles = [handle, timer.0.as_raw_handle()];
        // SAFETY: the array and thread-owned timer live through this synchronous
        // wait. The guest handle has the original single-object wait lifetime.
        let status = unsafe { WaitForMultipleObjects(2, handles.as_ptr(), 0, INFINITE) };
        if status == WAIT_OBJECT_0 + 1 {
            return Some(WAIT_TIMEOUT);
        }
        if status == WAIT_FAILED {
            error = unsafe { GetLastError() };
        }
        // Avoid a redundant expiry after a signal. Rearming resets a timer
        // that raced the cancellation and became signaled.
        unsafe { CancelWaitableTimer(handles[1]) };
        Some(status)
    }).ok().flatten();
    unsafe { SetLastError(error) };
    result
}

#[cfg(test)]
#[test]
fn only_short_audio_pacer_calls_use_the_precise_wait() {
    for place in [0x1e9_51bb, 0x43a_e2ad] {
        assert!(audio_pacer_wait(place, 1));
        assert!(audio_pacer_wait(place, 10));
        assert!(!audio_pacer_wait(place, 0));
        assert!(!audio_pacer_wait(place, 11));
        assert!(!audio_pacer_wait(place, u32::MAX));
        assert!(!audio_pacer_wait(place + 1, 1));
    }
    assert!(!audio_pacer_wait(0x43c_4140, 4));
}

// Keep this host override out of the HLE export table so a denied DLL stays denied.
pub mod spin_floor;

/// Maximum spin window accepted from the environment. Longer windows
/// have already shown diminishing returns and can steal time from workers.
const MAX_WAIT_SPIN_US: u32 = 200;

// Back off after early misses. Bound both kernel transitions and PAUSE
// instructions independently of clock progress, even on a stalled clock.
const MAX_POLLS: u32 = 16;
const MAX_PAUSES_PER_POLL: usize = 512;

/// Parse the opt-in spin window, keeping malformed values and unset values off.
fn parse_wait_spin_us(raw: Option<&str>) -> u32 {
    raw.and_then(|value| value.trim().parse::<u32>().ok())
        .unwrap_or(0)
        .min(MAX_WAIT_SPIN_US)
}

/// The spin window is fixed at module initialization, before title imports are resolved.
fn wait_spin_us() -> u32 {
    static SPIN_US: OnceLock<u32> = OnceLock::new();
    *SPIN_US.get_or_init(|| {
        let raw = std::env::var("LARP_WAIT_SPIN_US").ok();
        let requested = raw
            .as_deref()
            .and_then(|value| value.trim().parse::<u32>().ok());
        let spin_us = parse_wait_spin_us(raw.as_deref());

        if let Some(requested) = requested {
            if requested > MAX_WAIT_SPIN_US {
                tracing::warn!(
                    requested_us = requested,
                    max_us = MAX_WAIT_SPIN_US,
                    "LARP_WAIT_SPIN_US was clamped"
                );
            }
        } else if raw.is_some() {
            tracing::warn!("invalid LARP_WAIT_SPIN_US; wait polling remains disabled");
        }

        if spin_us != 0 {
            tracing::info!(
                spin_us,
                "opt-in title wait polling enabled (non-alertable single-object waits)"
            );
        }
        spin_us
    })
}

/// Poll a waitable object briefly before making the requested blocking wait.
///
/// A zero-timeout wait is not a peek: if the object is signaled, the call
/// performs the normal acquisition/auto-reset and that result belongs to
/// the caller. Only WAIT_TIMEOUT is safe to retry. If the object is signaled
/// after the last poll, it remains signaled for the final blocking wait.
///
/// Keep fractional milliseconds in the blocking wait (Win32 rounds to ms),
/// but charge whole milliseconds lost to preemption against finite timeouts.
#[inline]
fn wait_with_spin(timeout_ms: u32, spin_us: u32, wait: impl FnMut(u32) -> u32) -> u32 {
    poll_then_wait(timeout_ms, spin_us, wait, Instant::now)
}

#[inline]
fn poll_then_wait(
    timeout_ms: u32,
    spin_us: u32,
    mut wait: impl FnMut(u32) -> u32,
    mut clock: impl FnMut() -> Instant,
) -> u32 {
    if timeout_ms == 0 || spin_us == 0 {
        return wait(timeout_ms);
    }

    let start = clock();
    let deadline = start + Duration::from_micros(u64::from(spin_us));
    'poll: for attempt in 0..MAX_POLLS {
        let result = wait(0);
        if result != WAIT_TIMEOUT {
            return result;
        }
        let now = clock();
        let next_poll = now + Duration::from_micros(1 << attempt.min(4));
        if attempt + 1 == MAX_POLLS || next_poll >= deadline {
            break;
        }
        for _ in 0..MAX_PAUSES_PER_POLL {
            spin_loop();
            let now = clock();
            if now >= deadline {
                break 'poll;
            }
            if now >= next_poll {
                continue 'poll;
            }
        }
        break;
    }

    if timeout_ms == u32::MAX {
        return wait(timeout_ms);
    }
    let elapsed_ms = clock().duration_since(start).as_millis();
    if elapsed_ms >= u128::from(timeout_ms) {
        return WAIT_TIMEOUT;
    }
    wait(timeout_ms - elapsed_ms as u32)
}

/// Alertable waits are passed straight through so APC delivery remains exactly
/// the host API's responsibility.
#[inline]
fn wait_ex_with_spin(
    timeout_ms: u32,
    spin_us: u32,
    alertable: i32,
    mut wait: impl FnMut(u32, i32) -> u32,
) -> u32 {
    if alertable != 0 {
        return wait(timeout_ms, alertable);
    }

    wait_with_spin(timeout_ms, spin_us, |timeout| wait(timeout, alertable))
}

#[inline]
fn object_wait(handle: HANDLE, ms: u32, alertable: i32) -> u32 {
    if alertable == 0 && short_sleep_hires_wait(ms) && short_sleep_hires_enabled()
        && let Some(status) = precise_object_wait(handle, ms)
    {
        return status;
    }
    unsafe { host_wait_for_single_object_ex(handle, ms, alertable) }
}

/// The title's WaitForSingleObject, with the optional poll-before-block path.
extern "system" fn WaitForSingleObject(handle: HANDLE, timeout_ms: u32) -> u32 {
    wait_with_spin(timeout_ms, wait_spin_us(), |ms| object_wait(handle, ms, 0))
}

/// The title's WaitForSingleObjectEx; alertable waits are never polled.
extern "system" fn WaitForSingleObjectEx(handle: HANDLE, timeout_ms: u32, alertable: i32) -> u32 {
    wait_ex_with_spin(timeout_ms, wait_spin_us(), alertable, |ms, alert| object_wait(handle, ms, alert))
}

pub(crate) fn module() -> HleModule {
    // Registry construction runs once before the first host import lookup.
    spin_floor::configure();
    // Resolve environment settings before guest threads compete on first Sleep.
    audio_pacer_hires_enabled();
    load_poll_us();
    hand_over_events();
    let precise = short_sleep_hires_enabled();
    let mut export = hle_export!(Sleep);
    if workers::timing_enabled() {
        export.address = timed_Sleep as *const () as usize;
    }
    let mut exports = vec![export];
    if wait_spin_us() != 0 || precise {
        exports.push(hle_export!(WaitForSingleObject));
        exports.push(hle_export!(WaitForSingleObjectEx));
    }

    HleModule {
        name: "waits",
        dlls: &["kernel32.dll", "kernelbase.dll", "api-ms-win-core-synch-*"],
        exports,
    }
}

#[cfg(test)]
mod tests;
