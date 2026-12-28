//! The swap chain: its buffers, flags and pace.

use super::*;

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(super) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

pub(super) const BUFFERS: u32 = 3;
pub(super) const MIN_BUFFERS: u32 = 2;

pub(super) static PACED_WAITS: AtomicU64 = AtomicU64::new(0);

pub(super) fn plain_buffers(raw: Option<&str>) -> u32 {
    raw.and_then(|v| v.trim().parse::<i64>().ok()).unwrap_or(BUFFERS.into()).clamp(MIN_BUFFERS as i64, 4) as u32
}

pub(super) fn buffers() -> u32 {
    if crate::streamline::owns_swap_chain() {
        crate::streamline::buffers()
    } else {
        static COUNT: OnceLock<u32> = OnceLock::new();
        *COUNT.get_or_init(|| plain_buffers(std::env::var("LARP_SWAP_BUFFERS").ok().as_deref()))
    }
}

pub(super) fn paced_in_flight_with(
    streamline: bool,
    fg_off: bool,
    reflex_frame: u64,
    ask: impl FnOnce() -> u32,
) -> Option<usize> {
    if streamline || !fg_off || reflex_frame != 0 {
        return None;
    }
    let asked = ask();
    (asked > MIN_BUFFERS).then(|| (asked - MIN_BUFFERS) as usize)
}

pub(super) fn paced_in_flight(streamline: bool) -> Option<usize> {
    let fg_off = crate::dlssfg::generated_each() == 0;
    paced_in_flight_with(streamline, fg_off, crate::reflex::presenting_frame(), buffers)
}

pub(super) fn excess_flight(
    flights: &mut std::collections::VecDeque<u64>,
    finished: u64,
    most: usize,
) -> Option<u64> {
    while flights.front().is_some_and(|&f| f <= finished) {
        flights.pop_front();
    }
    if most == 0 || flights.len() < most {
        return None;
    }
    flights.pop_front()
}

pub(super) fn pace_presents(flights: &mut std::collections::VecDeque<u64>, most: usize) {
    while let Some(oldest) = excess_flight(flights, FINISHED.load(Ordering::Acquire), most) {
        PACED_WAITS.fetch_add(1, Ordering::Relaxed);
        relay_wait(WHY_SYNC, |_| FINISHED.load(Ordering::Acquire) >= oldest);
    }
}

/// Whether the swap chain was made to present without waiting for the
/// screen's refresh and with tearing allowed (the system says it can:
/// `DXGI_FEATURE_PRESENT_ALLOW_TEARING`). A present that names it goes to the
/// screen when it is made, which a screen of variable refresh follows
/// (G-SYNC, FreeSync); one that does not is held to the fixed refresh, in a
/// window as on the whole screen. Set where the swap chain is made.
pub(super) static TEARING: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// The swap chain's flags, at its making and at every resize (which must
/// name them again).
pub(super) fn swap_chain_flags() -> DXGI_SWAP_CHAIN_FLAG {
    if TEARING.load(Ordering::Relaxed) { DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING } else { DXGI_SWAP_CHAIN_FLAG(0) }
}

/// The flags of a present at interval 0 ([`TEARING`]).
pub(crate) fn present_flags() -> DXGI_PRESENT {
    if TEARING.load(Ordering::Relaxed) { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) }
}

/// Whether explicit VSync (`LARP_VSYNC=1`) was requested.
pub(crate) fn vsync_requested() -> bool {
    static VSYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VSYNC.get_or_init(|| {
        std::env::var("LARP_VSYNC")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

/// Resolved `(sync_interval, flags)` for `IDXGISwapChain::Present`.
/// When `LARP_VSYNC=1`, uses `Present(1, 0)` on plain paths and on
/// Streamline DLSS-G when `is_vsync_support_available` is supported (falling
/// back to `Present(0, 0)` if Streamline explicitly reports VSync unsupported).
pub(crate) fn present_params() -> (u32, DXGI_PRESENT) {
    if vsync_requested() {
        if crate::streamline::active()
            && crate::dlssfg::dlss_wanted()
            && crate::streamline::dlssg_vsync_supported() == Some(false)
        {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    "VSync: Streamline reports DLSS-G VSync unavailable on this driver/display \
                     (is_vsync_support_available=false); falling back to sync_interval=0 without tearing"
                );
            }
            return (0, DXGI_PRESENT(0));
        }
        return (1, DXGI_PRESENT(0));
    }
    (0, present_flags())
}

/// Bumped on display/DPI/window-position changes so the cached monitor refresh
/// rate for whole-refresh VSync (`vblanks`) re-queries once.
pub(super) static DISPLAY_REVISION: AtomicU64 = AtomicU64::new(0);

pub(crate) fn display_revision() -> u64 {
    DISPLAY_REVISION.load(Ordering::Relaxed)
}

pub(super) fn bump_display_revision() {
    DISPLAY_REVISION.fetch_add(1, Ordering::Relaxed);
}

/// Rational refresh rate of the monitor hosting `hwnd`, cached per
/// `(hwnd, DISPLAY_REVISION)`. Prefers `QueryDisplayConfig` via
/// `crate::pacing::outputrate::exact_refresh`, falling back to
/// `EnumDisplaySettingsW` + `IDXGIOutput::GetDisplayModeList`.
pub(super) fn monitor_refresh(hwnd: HWND, swap_chain: &IDXGISwapChain3) -> Option<crate::pacing::Refresh> {
    if let Some(exact) = crate::pacing::outputrate::exact_refresh(hwnd.0 as usize) {
        return Some(exact);
    }
    static CACHE: Mutex<Option<((usize, u64), Option<crate::pacing::Refresh>)>> = Mutex::new(None);
    let key = (hwnd.0 as usize, DISPLAY_REVISION.load(Ordering::Relaxed));
    let mut cache = CACHE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((seen, refresh)) = *cache
        && seen == key
    {
        return refresh;
    }
    let refresh = query_monitor_refresh(hwnd, swap_chain);
    *cache = Some((key, refresh));
    refresh
}

pub(super) fn query_monitor_refresh(hwnd: HWND, swap_chain: &IDXGISwapChain3) -> Option<crate::pacing::Refresh> {
    use windows::Win32::Graphics::Gdi::{
        DEVMODEW, ENUM_CURRENT_SETTINGS, EnumDisplaySettingsW, GetMonitorInfoW,
        MONITOR_DEFAULTTONEAREST, MONITORINFO, MONITORINFOEXW, MonitorFromWindow,
    };
    let mut info = MONITORINFOEXW::default();
    info.monitorInfo.cbSize = size_of::<MONITORINFOEXW>() as u32;
    // SAFETY: plain GDI monitor query on a live window handle.
    let ok = unsafe {
        GetMonitorInfoW(
            MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST),
            std::ptr::from_mut(&mut info).cast::<MONITORINFO>(),
        )
    };
    if !ok.as_bool() {
        return None;
    }
    let mut mode = DEVMODEW {
        dmSize: size_of::<DEVMODEW>() as u16,
        ..Default::default()
    };
    // SAFETY: `info.szDevice` is null-terminated by `GetMonitorInfoW`.
    if !unsafe { EnumDisplaySettingsW(PCWSTR(info.szDevice.as_ptr()), ENUM_CURRENT_SETTINGS, &mut mode) }.as_bool() {
        return None;
    }
    let freq = mode.dmDisplayFrequency;
    if freq <= 1 {
        return None;
    }
    // Resolve exact rational refresh rate (e.g. 60000/1001 for 59.94 Hz where
    // GDI reports 59) from the swap chain's containing DXGI output.
    // SAFETY: live swap chain; standard DXGI two-call mode list query.
    if let Ok(output) = unsafe { swap_chain.GetContainingOutput() } {
        let mut count = 0u32;
        if unsafe { output.GetDisplayModeList(DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_ENUM_MODES(0), &mut count, None) }.is_ok()
            && count > 0
        {
            let mut modes = vec![DXGI_MODE_DESC::default(); count as usize];
            if unsafe {
                output.GetDisplayModeList(
                    DXGI_FORMAT_R8G8B8A8_UNORM,
                    DXGI_ENUM_MODES(0),
                    &mut count,
                    Some(modes.as_mut_ptr()),
                )
            }
            .is_ok()
            {
                modes.truncate(count as usize);
                if let Some(exact) = pick_exact_refresh(
                    mode.dmPelsWidth,
                    mode.dmPelsHeight,
                    freq,
                    modes.iter().map(|m| (m.Width, m.Height, m.RefreshRate.Numerator, m.RefreshRate.Denominator)),
                ) {
                    return Some(exact);
                }
            }
        }
    }
    Some(crate::pacing::Refresh::hz(freq))
}

/// Picks the best rational refresh rate matching `(width, height)` and GDI's
/// integer frequency `freq` (where e.g. `60000/1001` truncates to `59`).
pub(super) fn pick_exact_refresh(
    width: u32,
    height: u32,
    freq: u32,
    modes: impl Iterator<Item = (u32, u32, u32, u32)>,
) -> Option<crate::pacing::Refresh> {
    let mut best: Option<crate::pacing::Refresh> = None;
    for (w, h, num, den) in modes {
        if w != width || h != height || den == 0 || num / den != freq {
            continue;
        }
        let candidate = crate::pacing::Refresh { num, den };
        // Keep the highest rational rate whose truncation is GDI's `freq`
        // (cross-multiplied, so no float): 60000/1001 over 59/1 for 59, and
        // an exact `freq/1` only when no faster mode truncates to it.
        if best.is_none_or(|b| u64::from(candidate.num) * u64::from(b.den) > u64::from(b.num) * u64::from(candidate.den)) {
            best = Some(candidate);
        }
    }
    best
}

/// Computes whole-refresh VSync hold count (`2..=4` for 30@60, 40@120, 60@120,
/// etc., or `1` otherwise) and updates `crate::frame::hold_to_vblanks`.
/// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
pub(super) fn present_vblanks(hwnd: HWND, swap_chain: &IDXGISwapChain3, flags: DXGI_PRESENT, generating: bool) -> u32 {
    let presenting = vblanks::Presenting {
        vsync: vsync_requested(),
        tearing: (flags.0 & DXGI_PRESENT_ALLOW_TEARING.0) != 0,
        generating: generating || crate::dlssfg::generated_each() != 0,
        warping: crate::framewarp::active(),
        cap_pacing: true,
    };
    let (count, period) = vblanks::for_present(
        presenting,
        || monitor_refresh(hwnd, swap_chain),
        crate::frame::paced_interval,
    );
    crate::frame::hold_to_vblanks(period);
    count
}

pub(super) struct Presenter {
    pub(super) swap_chain: IDXGISwapChain3,
    pub(super) width: u32,
    pub(super) height: u32,
    pub(super) format: DXGI_FORMAT,
    pub(super) copy: HostList,
    /// With presents sent ahead ([`late`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    pub(super) ahead: Vec<(HostList, u64)>,
    /// In-flight presents tracked while host pacing is active (Reflex and
    /// frame generation off).
    pub(super) paced: std::collections::VecDeque<u64>,
    pub(super) hwnd: HWND,
    pub(super) meter: Meter,
    /// Another one takes its place at once: the meter's reports go on.
    pub(super) replaced: bool,
}

impl Drop for Presenter {
    fn drop(&mut self) {
        if !self.replaced {
            METER_REPORTS.finish(METER_REPORT_FLUSH);
        }
    }
}

/// The profiler's plots (`larp_tracy`), at each present: the frame's
/// time and its share of counters, some of which the lines below take
/// every second (`Second`) or every five (`Lines`, diagnostics builds).
/// Each is read at every present and the difference plotted; a counter
/// taken by a line counts from 0 again.
pub(super) struct Plots {
    pub(super) at: Option<std::time::Instant>,
    pub(super) last: [u64; PLOTTED],
}

/// [`Plots::read`]'s figures, and those of them the one-second lines take.
pub(super) const PLOTTED: usize = 17;
pub(super) const TAKEN_EACH_SECOND: [usize; 7] = [2, 4, 5, 6, 7, 8, 9];
#[cfg(feature = "diagnostics")]
pub(super) const TAKEN_BY_LINES: [usize; 7] = [10, 11, 12, 13, 14, 15, 16];
