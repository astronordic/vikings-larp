//! Diagnostic and fallback detour for the title's spatial audio endpoint
//! initializer (`larp_game::hooks::SpatialAudioInit`, `0x1E7_F580` on 1.0.2.1).
//!
//! On setups where the default playback device is a virtual audio router (such
//! as SteelSeries GG Sonar, #2451) or rejects `ISpatialAudioClient` (#3044),
//! the title's initializer returns 0, leaving `manager+0x52C == 0` and running
//! completely silent.
//!
//! Try the original initializer first. On failure, check which endpoints can
//! enumerate spatial formats and let the title select the actual format.
//! Retry the selected endpoint in stereo, then try other active outputs in
//! form-factor order. A failed stereo retry restores the original flag.
//!
//! The title calls the initializer again every 100 ms for as long as no
//! output starts (a playback device being removed, such as a controller's
//! headset jack). A pass that recovers nothing is not repeated for
//! [`RECOVERY_BACKOFF`], and the initializer is called again only on a
//! manager its cleanup left empty (see [`may_reenter`]). Both ported from
//! Vodka Continued (7fc23cf9, by skuzadev), GPL-3.0-or-later.
//!
//! Adapted from larpcity/larp v1.3.0 (#3179 and #3794).

use std::cmp::Reverse;
use std::ffi::c_void;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::time::{Duration, Instant};

/// Signature of the title's spatial audio initializer (`0x1E7_F580` on 1.0.2.1).
///
/// Register layout verified from disassembly:
/// - `rcx`: `this`
/// - `rdx`: `IMMDevice*`
/// - `r8d`: `headphones` flag (`0` or `1`)
/// - `r9d`: `device_changed` flag (`0` or `1`)
/// - `[rsp+0x28]`: `config` pointer
/// - `eax`: `1` on success, `0` on failure
type SpatialInitFn =
    unsafe extern "system" fn(*mut c_void, *mut c_void, u32, u32, *const c_void) -> u32;

static ORIGINAL: AtomicUsize = AtomicUsize::new(0);
static FORCE_STEREO_ADDR: AtomicUsize = AtomicUsize::new(0);

/// Installs the detour for [`larp_game::hooks::SpatialAudioInit`] before any
/// title thread runs.
///
/// # Safety
/// `base` is the mapped title image matching `spec`, and no title thread is
/// running yet.
pub unsafe fn install(
    base: usize,
    spec: &larp_game::hooks::SpatialAudioInit,
) -> Result<(), larp_loader::DetourError> {
    FORCE_STEREO_ADDR.store(base + spec.force_stereo_rva, Ordering::Release);
    // SAFETY: caller guarantees `base` matches `spec` and no title code runs yet.
    unsafe {
        larp_loader::detour(
            base + spec.init.rva,
            spec.init.entry,
            spec.init.rip_relative,
            hook_spatial_init as *const () as usize,
            &ORIGINAL,
        )
    }
}

/// Summary of an active render endpoint used by the pure candidate selector.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CandidateInfo {
    /// Index in the list of successfully retrieved devices.
    index: usize,
    /// Endpoint ID (`IMMDevice::GetId`), if readable.
    id: Option<String>,
    /// Friendly name (`PKEY_Device_FriendlyName`), if readable.
    friendly_name: Option<String>,
    /// `EndpointFormFactor` (`PKEY_AudioEndpoint_FormFactor`), if readable.
    form_factor: Option<u32>,
    /// Whether `Activate(ISpatialAudioClient)` and format enumeration succeeded.
    spatial_ok: bool,
    /// Number of formats returned by `IAudioFormatEnumerator::GetCount`.
    format_count: u32,
}

/// Priority tier for Windows `EndpointFormFactor` values.
///
/// Lower values are preferred:
/// - `0`: `Headphones` (3), `Headset` (5)
/// - `1`: `Speakers` (1)
/// - `2`: Other known physical outputs (`LineLevel` 2, `Handset` 6,
///   `UnknownDigitalPassthrough` 7, `SPDIF` 8, `DigitalAudioDisplayDevice` 9)
/// - `3`: `RemoteNetworkDevice` (0), `UnknownFormFactor` (10), unreadable, or
///   virtual endpoints
fn form_factor_rank(form_factor: Option<u32>) -> u8 {
    match form_factor {
        Some(3 | 5) => 0,
        Some(1) => 1,
        Some(2 | 6 | 7 | 8 | 9) => 2,
        _ => 3,
    }
}

/// Maps `EndpointFormFactor` to the title's `headphones` argument (`r8d`),
/// preserving `original_headphones` when the form factor is unknown/unreadable.
fn headphones_flag_for_form_factor(form_factor: Option<u32>, original_headphones: u32) -> u32 {
    match form_factor {
        Some(3 | 5) => 1,
        Some(1 | 2 | 7 | 8 | 9) => 0,
        _ => original_headphones,
    }
}

/// Filters and orders active render endpoint candidates for spatial fallback.
///
/// Skips:
/// - the already-failed selected endpoint ID (if known)
/// - any endpoint that failed `ISpatialAudioClient` activation or reported 0
///   supported audio object formats
///
/// Orders viable endpoints by:
/// 1. Physical form factor tier (`Headphones`/`Headset` -> `Speakers` ->
///    other physical outputs -> `UnknownFormFactor`/virtual)
/// 2. Higher supported spatial format count first
/// 3. Original enumeration index as a deterministic tie-breaker
fn rank_fallback_candidates(candidates: &[CandidateInfo], failed_id: Option<&str>) -> Vec<usize> {
    let mut viable: Vec<&CandidateInfo> = candidates
        .iter()
        .filter(|c| c.spatial_ok && c.format_count > 0)
        .filter(|c| match (failed_id, c.id.as_deref()) {
            (Some(bad), Some(id)) => !id.eq_ignore_ascii_case(bad),
            _ => true,
        })
        .collect();
    viable.sort_by_key(|c| {
        (
            form_factor_rank(c.form_factor),
            Reverse(c.format_count),
            c.index,
        )
    });
    viable.into_iter().map(|c| c.index).collect()
}

/// Temporarily sets `*force_stereo_ptr = 1` when it is currently `0`, runs
/// `call`, and restores the previous byte if `call` fails (`ret & 0xFF == 0`).
///
/// Returns `0` without calling `call` if `force_stereo_ptr` is null or already
/// non-zero.
///
/// # Safety
/// If non-null, `force_stereo_ptr` must point to a valid, writable `u8`.
unsafe fn retry_with_force_stereo<F>(force_stereo_ptr: *mut u8, call: F) -> u32
where
    F: FnOnce() -> u32,
{
    if force_stereo_ptr.is_null() {
        return 0;
    }
    // SAFETY: caller guarantees `force_stereo_ptr` is valid and writable.
    let prev = unsafe { force_stereo_ptr.read_volatile() };
    if prev != 0 {
        return 0;
    }
    // SAFETY: as above.
    unsafe { force_stereo_ptr.write_volatile(1) };
    let ret = call();
    if ret & 0xFF == 0 {
        // SAFETY: as above.
        unsafe { force_stereo_ptr.write_volatile(prev) };
    }
    ret
}

// Only the low byte of each flag is meaningful to diagnostics. Leave the
// full register values untouched when forwarding calls to the title.
fn logged_flag(raw: u32) -> u8 {
    raw as u8
}

/// The manager's count of spatial streams, and of audio rings.
const STREAM_COUNT: usize = 0x4FC;
const RING_COUNT: usize = 0x52C;

/// The manager's stream and ring counts, or `None` for a null manager.
///
/// # Safety
/// A non-null `this` is the title's audio manager (readable through
/// `RING_COUNT + 4`), as the initializer is given it.
unsafe fn manager_counts(this: *const c_void) -> Option<(u32, u32)> {
    if this.is_null() {
        return None;
    }
    let at = |offset: usize| {
        // SAFETY: inside the manager, per the caller; the counts are 4-byte
        // fields, read unaligned so no alignment is assumed of `this`.
        unsafe { this.cast::<u8>().add(offset).cast::<u32>().read_unaligned() }
    };
    Some((at(STREAM_COUNT), at(RING_COUNT)))
}

/// Whether the initializer may be called again on `this`. Every failure exit
/// of the title's initializer runs its cleanup, which zeroes both counts. A
/// manager entered with rings left over runs into the title's ring teardown,
/// which frees the same buffer again and again: so the fallback calls it only
/// on a manager its cleanup left empty, and says why when it does not.
///
/// # Safety
/// As [`manager_counts`].
unsafe fn may_reenter(this: *const c_void) -> bool {
    // SAFETY: forwarded from the caller.
    match unsafe { manager_counts(this) } {
        Some((0, 0)) => true,
        Some((streams, rings)) => {
            tracing::warn!(
                streams,
                rings,
                "audio: spatial fallback stopped: the failed init left audio state behind, so the title is not called again"
            );
            false
        }
        None => {
            tracing::warn!("audio: spatial fallback stopped: no audio manager");
            false
        }
    }
}

/// How long the fallback leaves a failing initializer to the title alone
/// after a pass that recovered nothing.
const RECOVERY_BACKOFF: Duration = Duration::from_secs(2);

/// When the last recovery pass that recovered nothing ended, and whether a
/// pass is running now.
#[derive(Default)]
struct Backoff {
    failed_at: Option<Instant>,
    /// Set while a pass runs, so a second caller (another thread, or the
    /// title re-entering) neither enumerates endpoints nor calls the title's
    /// initializer alongside it.
    in_progress: bool,
}

impl Backoff {
    fn waiting(&self, now: Instant) -> bool {
        self.failed_at
            .is_some_and(|at| now.saturating_duration_since(at) < RECOVERY_BACKOFF)
    }
}

static BACKOFF: Mutex<Backoff> = Mutex::new(Backoff { failed_at: None, in_progress: false });

/// Clears [`Backoff::in_progress`] when the pass that set it ends, by return
/// or by panic.
struct PassRunning<'a>(&'a Mutex<Backoff>);

impl Drop for PassRunning<'_> {
    fn drop(&mut self) {
        self.0.lock().unwrap_or_else(PoisonError::into_inner).in_progress = false;
    }
}

/// Runs a recovery `pass`, unless one is already running or one that
/// recovered nothing ended less than [`RECOVERY_BACKOFF`] before; then
/// returns `failure`, the title's own result. `clock` is read before and
/// after the pass.
fn with_backoff(
    backoff: &Mutex<Backoff>,
    clock: impl Fn() -> Instant,
    failure: u32,
    pass: impl FnOnce() -> u32,
) -> u32 {
    let state = || backoff.lock().unwrap_or_else(PoisonError::into_inner);
    let running = {
        let mut state = state();
        if state.in_progress || state.waiting(clock()) {
            return failure;
        }
        state.in_progress = true;
        PassRunning(backoff)
    };
    let ret = pass();
    let recovered = ret & 0xFF != 0;
    state().failed_at = (!recovered).then(&clock);
    drop(running);
    if !recovered {
        tracing::info!(
            "audio: spatial fallback found no working output; the next attempt is in {} s",
            RECOVERY_BACKOFF.as_secs()
        );
    }
    ret
}

unsafe extern "system" fn hook_spatial_init(
    this: *mut c_void,
    device: *mut c_void,
    headphones: u32,
    device_changed: u32,
    config: *const c_void,
) -> u32 {
    let orig_addr = ORIGINAL.load(Ordering::Acquire);
    if orig_addr == 0 {
        return 0;
    }
    // SAFETY: `ORIGINAL` holds the trampoline created by `larp_loader::detour`
    // for `SpatialInitFn`.
    let orig: SpatialInitFn = unsafe { std::mem::transmute(orig_addr) };

    if logged_flag(device_changed) != 0 {
        // Said before the title opens the new endpoint, so a fault inside
        // that call still names the device it was given.
        // SAFETY: the title's `IMMDevice*` (or null), live for this call.
        let id = unsafe { endpoint_id(device) };
        tracing::info!(
            endpoint_id = id.as_deref().unwrap_or("<unknown>"),
            headphones = logged_flag(headphones),
            "audio: the title is moving its spatial output to a changed playback device"
        );
    }
    let started = Instant::now();
    // SAFETY: forwarding the title's exact arguments to the original function.
    let ret = unsafe { orig(this, device, headphones, device_changed, config) };
    if ret & 0xFF != 0 {
        BACKOFF.lock().unwrap_or_else(PoisonError::into_inner).failed_at = None;
        // Said each time (the start, and each change of playback device): a
        // report of missing sounds otherwise cannot tell this path from the
        // fallback below (#3794).
        tracing::info!(
            headphones = logged_flag(headphones),
            device_changed = logged_flag(device_changed),
            init_us = started.elapsed().as_micros() as u64,
            "audio: the title set up its spatial output on the selected endpoint (no fallback)"
        );
        return ret;
    }

    // Failure path: guard against any panic unwinding across the FFI boundary.
    with_backoff(&BACKOFF, Instant::now, ret, || {
        match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            // SAFETY: inside the title's audio init call with valid arguments.
            unsafe {
                recover_spatial_init(orig, this, device, headphones, device_changed, config, started)
            }
        })) {
            Ok(recovered) => recovered,
            Err(_) => {
                tracing::warn!("audio: panic during spatial audio fallback recovery");
                0
            }
        }
    })
}

/// Outcome of the read-only `ISpatialAudioClient` diagnostic probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SpatialStep {
    ActivateFailed(u32),
    EnumeratorFailed(u32),
    GetCountFailed(u32),
    EmptyFormats,
    FormatsAvailable { format_count: u32 },
}

impl SpatialStep {
    /// Returns `(failing_step, optional_hresult, spatial_format_count)`.
    /// A successful probe cannot identify which later step failed in the title.
    fn summary(&self) -> (&'static str, Option<u32>, u32) {
        match *self {
            Self::ActivateFailed(hr) => ("Activate(ISpatialAudioClient)", Some(hr), 0),
            Self::EnumeratorFailed(hr) => ("GetSupportedAudioObjectFormatEnumerator", Some(hr), 0),
            Self::GetCountFailed(hr) => ("IAudioFormatEnumerator::GetCount", Some(hr), 0),
            Self::EmptyFormats => ("IAudioFormatEnumerator::GetCount(0)", None, 0),
            Self::FormatsAvailable { format_count } => (
                "spatial formats available (exact initialization failure unavailable)",
                None,
                format_count,
            ),
        }
    }

    fn ready(&self) -> bool {
        matches!(self, Self::FormatsAvailable { format_count } if *format_count > 0)
    }

    fn format_count(&self) -> u32 {
        match *self {
            Self::FormatsAvailable { format_count } => format_count,
            _ => 0,
        }
    }
}

mod win_probe;

use win_probe::{endpoint_id, recover_spatial_init};

#[cfg(test)]
mod tests;
