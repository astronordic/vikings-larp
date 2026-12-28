//! The game's window: finding it, its messages, borderless and full screen.

use super::*;

/// For the procedure of a window (the title's, through `larp-hle`, or
/// ours), after [`alt_enter`]: what the input side made of `message`.
pub fn window_input(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> Option<isize> {
    WINDOW_INPUT.get().and_then(|f| f(hwnd, message, wparam, lparam))
}

/// A window of the given client size, owned by its own message thread.
pub(super) fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("larp-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

pub(super) extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if closes_game_window(hwnd.0, message, wparam.0)
        && let Some(end) = ON_WINDOW_GONE.get()
    {
        end();
        return LRESULT(0);
    }
    if alt_enter(hwnd.0, message, wparam.0, lparam.0) {
        return LRESULT(0);
    }
    if let Some(handled) = window_input(hwnd.0, message, wparam.0, lparam.0) {
        return LRESULT(handled);
    }
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

/// Private window message posted to the shown window to switch display mode
/// safely on its own Win32 message-loop thread.
pub(super) const WM_APP_BORDERLESS: u32 = WM_APP + 0x4C;

/// Display mode requested by settings (`ask_display_mode`): 0 none yet,
/// 1 windowed, 2 borderless fullscreen.
pub(super) static DISPLAY_ASKED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
pub(super) const ASKED_WINDOWED: u8 = 1;
pub(super) const ASKED_BORDERLESS: u8 = 2;

/// Whether the window should start in borderless fullscreen given any setting
/// (`DISPLAY_ASKED`) and `LARP_DISPLAY_MODE` environment variable. Defaults to
/// borderless fullscreen unless windowed is explicitly requested.
pub(super) fn startup_borderless(asked: u8, env_mode: Option<&str>) -> bool {
    match asked {
        ASKED_WINDOWED => false,
        ASKED_BORDERLESS => true,
        _ => match env_mode.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
            Some("windowed" | "window" | "0") => false,
            _ => true,
        },
    }
}

/// Applies the requested display mode (`true` for borderless fullscreen over
/// the monitor, `false` for a framed window). Before the presentation window
/// exists it is remembered for startup; after, it switches live on the
/// window's own thread.
pub fn ask_display_mode(borderless: bool) {
    let asked = if borderless { ASKED_BORDERLESS } else { ASKED_WINDOWED };
    DISPLAY_ASKED.store(asked, Ordering::Release);
    let hwnd = SHOWN_IN.load(Ordering::Acquire);
    if hwnd != 0 {
        // SAFETY: posts to our presentation window; handled on its own thread (`alt_enter`).
        let _ = unsafe {
            PostMessageW(
                Some(HWND(hwnd as *mut std::ffi::c_void)),
                WM_APP_BORDERLESS,
                WPARAM(usize::from(asked)),
                LPARAM(0),
            )
        };
    }
}

/// Current live window mode string for the in-game settings menu.
pub fn display_mode_status() -> String {
    if SHOWN_IN.load(Ordering::Acquire) == 0 {
        return String::new();
    }
    if WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        "now: borderless fullscreen".to_owned()
    } else {
        "now: windowed".to_owned()
    }
}

/// Detaches the input method editor (Chinese, Japanese, Korean) from
/// `hwnd`. A window starts with its thread's default input context, so game
/// keys opened the composition window over the picture. No window of the
/// title takes text. Call it on the thread that made the window.
/// Ported from Vodka Continued (9c233531, by rodziggy), GPL-3.0-or-later.
pub fn disable_ime(hwnd: *mut std::ffi::c_void) {
    #[link(name = "imm32")]
    unsafe extern "system" {
        fn ImmAssociateContext(hwnd: *mut std::ffi::c_void, context: *mut std::ffi::c_void) -> *mut std::ffi::c_void;
    }
    if hwnd.is_null() {
        return;
    }
    // SAFETY: a window of the calling thread. The thread keeps and frees its
    // default context, which is all this takes off the window.
    unsafe { ImmAssociateContext(hwnd, std::ptr::null_mut()) };
}

/// For the procedure of a window (the title's, through `larp-hle`, or
/// ours), before anything else sees `message`: handles our display-mode
/// message, topmost Z-order maintenance on `WM_ACTIVATE`, and Alt+Enter in
/// the window the picture is shown in. Returns `true` when `message` was
/// consumed and should go no further. The swap chain is not touched: its
/// buffers keep the title's size and stretch to the window, as they do to
/// a window of any size, so neither the copy into them nor frame
/// generation (made for the picture's size) is told anything.
pub fn alt_enter(hwnd: *mut std::ffi::c_void, message: u32, wparam: usize, lparam: isize) -> bool {
    let shown = SHOWN_IN.load(Ordering::Acquire);
    if shown != 0 && hwnd as usize == shown {
        match message {
            WM_ACTIVATE => {
                CHECK_FULLSCREEN.store(true, Ordering::Relaxed);
                let active = (wparam & 0xFFFF) != WA_INACTIVE as usize;
                let minimized = ((wparam >> 16) & 0xFFFF) != 0;
                crate::frame::set_window_focused(active && !minimized);
            }
            WM_ACTIVATEAPP => {
                crate::frame::set_window_focused(wparam != 0);
            }
            WM_SIZE => {
                CHECK_FULLSCREEN.store(true, Ordering::Relaxed);
            }
            WM_DISPLAYCHANGE | WM_DPICHANGED | WM_WINDOWPOSCHANGED => {
                bump_display_revision();
            }
            _ => {}
        }
    }
    if message == WM_APP_BORDERLESS && hwnd as usize == shown {
        if wparam == REFIT {
            refit_borderless(HWND(hwnd));
            return true;
        }
        let is_borderless = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).is_some();
        let want_windowed = wparam == usize::from(ASKED_WINDOWED);
        if is_borderless == want_windowed {
            switch_borderless(HWND(hwnd));
        }
        return true;
    }
    let watched = matches!(
        message,
        WM_ACTIVATE | WM_SIZE | WM_DISPLAYCHANGE | WM_DPICHANGED | WM_WINDOWPOSCHANGED
    );
    let borderless = if watched && hwnd as usize == shown {
        WINDOWED
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .filter(|w| w.hwnd == hwnd as usize)
            .map(|w| (w.topmost, w.letterboxed, w.monitor))
    } else {
        None
    };
    if let Some((topmost, letterboxed, monitor)) = borderless {
        let window = HWND(hwnd);
        let z_only = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE | SWP_NOOWNERZORDER;
        // SAFETY: the shown window and the backdrop, on the shown window's
        // thread; Z-order, visibility and plain queries only.
        unsafe {
            match message {
                WM_ACTIVATE => {
                    let active = (wparam & 0xFFFF) != WA_INACTIVE as usize;
                    let minimized = (wparam >> 16) & 0xFFFF != 0;
                    if active {
                        if topmost {
                            let _ = SetWindowPos(window, Some(HWND_TOPMOST), 0, 0, 0, 0, z_only);
                        }
                        if letterboxed
                            && !minimized
                            && !IsIconic(window).as_bool()
                            && let Some(backdrop) = backdrop()
                        {
                            let _ = SetWindowPos(
                                backdrop,
                                Some(window),
                                0,
                                0,
                                0,
                                0,
                                z_only | SWP_SHOWWINDOW,
                            );
                        }
                    } else {
                        if topmost {
                            if let Some(backdrop) = backdrop() {
                                let _ = SetWindowPos(
                                    backdrop,
                                    Some(HWND_NOTOPMOST),
                                    0,
                                    0,
                                    0,
                                    0,
                                    z_only,
                                );
                            }
                            let _ = SetWindowPos(window, Some(HWND_NOTOPMOST), 0, 0, 0, 0, z_only);
                        }
                        if minimized {
                            hide_backdrop();
                        }
                    }
                }
                // A minimized game leaves no black monitor behind.
                WM_SIZE if wparam == SIZE_MINIMIZED as usize => hide_backdrop(),
                // Back from minimized: the activation came while still iconic,
                // so show the backdrop here. Not a refit: that would size the
                // window again and loop through WM_SIZE.
                WM_SIZE if letterboxed => {
                    if let Some(backdrop) = backdrop() {
                        let _ = SetWindowPos(
                            backdrop,
                            Some(window),
                            0,
                            0,
                            0,
                            0,
                            z_only | SWP_SHOWWINDOW,
                        );
                    }
                }
                // The title's own procedure may still move the window for these:
                // fit again once it has.
                WM_DISPLAYCHANGE | WM_DPICHANGED => post_refit(window),
                WM_WINDOWPOSCHANGED => {
                    use windows::Win32::Graphics::Gdi::{
                        MONITOR_DEFAULTTONEAREST, MonitorFromWindow,
                    };
                    if !IsIconic(window).as_bool()
                        && MonitorFromWindow(window, MONITOR_DEFAULTTONEAREST).0 as isize != monitor
                    {
                        post_refit(window);
                    }
                }
                _ => {}
            }
        }
        return false;
    }
    // Alt held: bit 29 of the key's flags.
    const ALT: isize = 1 << 29;
    // The key was already down: a repeat.
    const REPEAT: isize = 1 << 30;
    const VK_RETURN: usize = 0x0D;
    let enter = match message {
        WM_SYSKEYDOWN => wparam == VK_RETURN,
        // The character the key makes, which the default procedure would
        // turn into the window menu's key.
        WM_SYSCHAR => wparam == usize::from(b'\r'),
        _ => false,
    };
    if !enter || lparam & ALT == 0 || hwnd as usize != shown {
        return false;
    }
    if message == WM_SYSKEYDOWN && lparam & REPEAT == 0 {
        switch_borderless(HWND(hwnd));
    }
    true
}

/// How a window was before [`switch_borderless`] made it cover its monitor.
pub(super) struct Windowed {
    pub(super) hwnd: usize,
    pub(super) style: isize,
    pub(super) ex_style: isize,
    pub(super) placement: WINDOWPLACEMENT,
    /// Promoted to `HWND_TOPMOST` while active (composed flip or letterboxed).
    pub(super) topmost: bool,
    /// Fitted inside its monitor with the black backdrop behind it.
    pub(super) letterboxed: bool,
    /// The monitor it was fitted to (`HMONITOR` as a number).
    pub(super) monitor: isize,
}

// SAFETY: a window's handle as a number and plain values.
unsafe impl Send for Windowed {}

pub(super) static WINDOWED: Mutex<Option<Windowed>> = Mutex::new(None);
/// Packed swapchain dimensions `(width << 32) | height` for borderless aspect fitting.
pub(super) static SWAPCHAIN_SIZE: AtomicU64 = AtomicU64::new(0);
/// Full-monitor black backdrop window behind a letterboxed borderless game window.
pub(super) static BACKDROP: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// `WM_APP_BORDERLESS` parameter: fit an already borderless window again
/// ([`refit_borderless`]).
pub(super) const REFIT: usize = 3;

/// Fits `(sw, sh)` inside `(mw, mh)` preserving aspect ratio; returns `(ox, oy, w, h)`.
/// Bars of at most 1% of the monitor's side are not kept: stretching that
/// little does not show, and a 1-3 px sliver (16:9 on a 1360x768 panel)
/// would only cost the window covering its monitor.
pub(super) fn fit_aspect(mw: i32, mh: i32, sw: u32, sh: u32) -> (i32, i32, i32, i32) {
    if mw <= 0 || mh <= 0 || sw == 0 || sh == 0 {
        return (0, 0, mw, mh);
    }
    let (mw64, mh64, sw64, sh64) = (i64::from(mw), i64::from(mh), i64::from(sw), i64::from(sh));
    let lhs = mw64 * sh64;
    let rhs = mh64 * sw64;
    if lhs < rhs {
        let fit_h = ((lhs + sw64 / 2) / sw64) as i32;
        if (mh - fit_h) * 100 > mh {
            return (0, (mh - fit_h) / 2, mw, fit_h);
        }
    } else if lhs > rhs {
        let fit_w = ((rhs + sh64 / 2) / sh64) as i32;
        if (mw - fit_w) * 100 > mw {
            return ((mw - fit_w) / 2, 0, fit_w, mh);
        }
    }
    (0, 0, mw, mh)
}

/// The backdrop window, once made.
pub(super) fn backdrop() -> Option<HWND> {
    let backdrop = BACKDROP.load(Ordering::Acquire);
    (backdrop != 0).then_some(HWND(backdrop as *mut std::ffi::c_void))
}

pub(super) fn hide_backdrop() {
    if let Some(backdrop) = backdrop() {
        // SAFETY: our own backdrop window; on the thread that made it.
        let _ = unsafe { ShowWindow(backdrop, SW_HIDE) };
    }
}

/// Asks the shown window's thread to fit the borderless window again.
pub(super) fn post_refit(hwnd: HWND) {
    // SAFETY: posts to our presentation window; handled on its own thread (`alt_enter`).
    let _ = unsafe { PostMessageW(Some(hwnd), WM_APP_BORDERLESS, WPARAM(REFIT), LPARAM(0)) };
}

pub(super) extern "system" fn backdrop_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    if message == WM_MOUSEACTIVATE {
        let shown = SHOWN_IN.load(Ordering::Acquire);
        if shown != 0 {
            // SAFETY: activates our own presentation window without activating the backdrop.
            let _ = unsafe { SetForegroundWindow(HWND(shown as *mut std::ffi::c_void)) };
        }
        return LRESULT(MA_NOACTIVATE as isize);
    }
    // SAFETY: default handling for the backdrop window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

pub(super) fn ensure_backdrop() -> Option<HWND> {
    let existing = BACKDROP.load(Ordering::Acquire);
    if existing != 0 {
        return Some(HWND(existing as *mut std::ffi::c_void));
    }
    use windows::Win32::Graphics::Gdi::{BLACK_BRUSH, GetStockObject, HBRUSH};
    const CLASS: PCWSTR = w!("larp-backdrop");
    // SAFETY: creates a plain black non-activating popup window on the window's thread.
    unsafe {
        let instance = GetModuleHandleW(None).ok()?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(backdrop_proc),
            hInstance: instance.into(),
            hbrBackground: HBRUSH(GetStockObject(BLACK_BRUSH).0),
            hCursor: LoadCursorW(None, IDC_ARROW).unwrap_or_default(),
            lpszClassName: CLASS,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let hwnd = CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            CLASS,
            w!(""),
            WS_POPUP,
            0,
            0,
            0,
            0,
            None,
            None,
            Some(instance.into()),
            None,
        )
        .ok()?;
        BACKDROP.store(hwnd.0 as usize, Ordering::Release);
        Some(hwnd)
    }
}

/// What decides whether a borderless window stays a pixel short of its
/// monitor ([`Borderless::stays_short`]).
#[derive(Clone, Copy)]
pub(super) struct Borderless {
    /// `LARP_BORDERLESS_EXACT`: always cover the whole monitor.
    pub(super) exact: bool,
    /// `LARP_BORDERLESS_COMPOSED`: only on request. A window a pixel short
    /// shows the taskbar along the bottom row and squeezes the frame one row,
    /// so neither `LARP_NO_TEARING` (flip presents without `ALLOW_TEARING`
    /// never tear, Independent Flip included) nor a swap chain bigger than
    /// the monitor (DWM composes it anyway when it cannot scale it in
    /// hardware) turns it on.
    pub(super) composed: bool,
}

impl Borderless {
    /// Whether the window stays a pixel short of its monitor (and topmost)
    /// so that DWM keeps it in Composed Flip.
    pub(super) fn stays_short(self) -> bool {
        !self.exact && self.composed
    }
}

/// Temporarily overrides the calling thread's DPI awareness to Per-Monitor v2
/// while querying monitor bounds and placing a borderless window so Windows
/// display scaling (125%/150%/200%) uses exact physical monitor pixels.
pub(super) struct PerMonitorDpiAwareness(pub(super) isize);

impl PerMonitorDpiAwareness {
    pub(super) fn enter() -> Self {
        #[link(name = "user32")]
        unsafe extern "system" {
            fn SetThreadDpiAwarenessContext(context: isize) -> isize;
        }
        const PER_MONITOR_AWARE_V2: isize = -4;
        // SAFETY: changes only the current thread's DPI awareness; Drop restores it.
        Self(unsafe { SetThreadDpiAwarenessContext(PER_MONITOR_AWARE_V2) })
    }
}

impl Drop for PerMonitorDpiAwareness {
    fn drop(&mut self) {
        if self.0 != 0 {
            #[link(name = "user32")]
            unsafe extern "system" {
                fn SetThreadDpiAwarenessContext(context: isize) -> isize;
            }
            // SAFETY: self.0 is the previous context returned by enter().
            unsafe { SetThreadDpiAwarenessContext(self.0) };
        }
    }
}

/// Makes `hwnd` a borderless window over the monitor it is on, or, if it
/// is one, puts back its frame, place and size. On the window's thread.
pub(super) fn switch_borderless(hwnd: HWND) {
    let _dpi = PerMonitorDpiAwareness::enter();
    use windows::Win32::Graphics::Gdi::{GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow};
    // Not held while the window is moved: that sends it messages.
    let was = WINDOWED.lock().unwrap_or_else(|e| e.into_inner()).take();
    // SAFETY: our caller's window, on its own thread; plain calls on it.
    unsafe {
        if let Some(was) = was.filter(|w| w.hwnd == hwnd.0 as usize) {
            hide_backdrop();
            SetWindowLongPtrW(hwnd, GWL_STYLE, was.style);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, was.ex_style);
            let _ = SetWindowPlacement(hwnd, &was.placement);
            // The frame put back is drawn; clear HWND_TOPMOST if composed flip set it.
            let (z_after, flags) = if was.topmost {
                (Some(HWND_NOTOPMOST), SWP_NOMOVE | SWP_NOSIZE | SWP_NOOWNERZORDER | SWP_FRAMECHANGED)
            } else {
                (None, SWP_NOMOVE | SWP_NOSIZE | SWP_NOZORDER | SWP_NOOWNERZORDER | SWP_FRAMECHANGED)
            };
            let _ = SetWindowPos(hwnd, z_after, 0, 0, 0, 0, flags);
            tracing::info!("display mode: window restored to windowed");
            return;
        }
        let mut placement = WINDOWPLACEMENT { length: size_of::<WINDOWPLACEMENT>() as u32, ..Default::default() };
        let mut monitor = MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
        if GetWindowPlacement(hwnd, &mut placement).is_err()
            || !GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor).as_bool()
        {
            tracing::warn!("display mode: the window's place or its monitor is not known; staying windowed");
            return;
        }
        let style = GetWindowLongPtrW(hwnd, GWL_STYLE);
        let ex_style = GetWindowLongPtrW(hwnd, GWL_EXSTYLE);
        let frame = WS_OVERLAPPEDWINDOW.0 as isize;
        let edges = (WS_EX_DLGMODALFRAME | WS_EX_WINDOWEDGE | WS_EX_CLIENTEDGE | WS_EX_STATICEDGE).0 as isize;
        SetWindowLongPtrW(hwnd, GWL_STYLE, style & !frame);
        SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style & !edges);
        let Some(fit) = fit_borderless(hwnd) else {
            SetWindowLongPtrW(hwnd, GWL_STYLE, style);
            SetWindowLongPtrW(hwnd, GWL_EXSTYLE, ex_style);
            tracing::warn!("display mode: the window's monitor is not known; staying windowed");
            return;
        };
        *WINDOWED.lock().unwrap_or_else(|e| e.into_inner()) = Some(Windowed {
            hwnd: hwnd.0 as usize,
            style,
            ex_style,
            placement,
            topmost: fit.topmost,
            letterboxed: fit.letterboxed,
            monitor: fit.monitor,
        });
    }
}

/// Fits an already borderless `hwnd` again: after the swap chain changes
/// aspect, the display or its scaling changes, or the window lands on
/// another monitor. On the window's thread.
pub(super) fn refit_borderless(hwnd: HWND) {
    let ours = WINDOWED
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .is_some_and(|w| w.hwnd == hwnd.0 as usize);
    // SAFETY: a plain query of our caller's window.
    if !ours || unsafe { IsIconic(hwnd) }.as_bool() {
        return;
    }
    if let Some(fit) = fit_borderless(hwnd) {
        let mut windowed = WINDOWED.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(w) = windowed.as_mut().filter(|w| w.hwnd == hwnd.0 as usize) {
            w.topmost = fit.topmost;
            w.letterboxed = fit.letterboxed;
            w.monitor = fit.monitor;
        }
    }
}

/// What [`fit_borderless`] did.
pub(super) struct Fit {
    pub(super) topmost: bool,
    pub(super) letterboxed: bool,
    pub(super) monitor: isize,
}

/// Sizes the frameless `hwnd` to the swap chain's aspect inside the monitor
/// it is on, with the black backdrop over the rest of the monitor when that
/// leaves bars; `None` if the monitor is not known. On the window's thread.
pub(super) fn fit_borderless(hwnd: HWND) -> Option<Fit> {
    let _dpi = PerMonitorDpiAwareness::enter();
    use windows::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
    };
    // SAFETY: our caller's window and our backdrop, on the window's thread.
    unsafe {
        let handle = MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST);
        let mut monitor = MONITORINFO {
            cbSize: size_of::<MONITORINFO>() as u32,
            ..Default::default()
        };
        if !GetMonitorInfoW(handle, &mut monitor).as_bool() {
            return None;
        }
        let env_on = |name: &str| {
            std::env::var(name)
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
        };
        let composed = env_on("LARP_BORDERLESS_COMPOSED");
        let short = Borderless {
            exact: env_on("LARP_BORDERLESS_EXACT"),
            composed,
        }
        .stays_short();
        let m = monitor.rcMonitor;
        let mw = m.right - m.left;
        let mh = m.bottom - m.top;
        let packed = SWAPCHAIN_SIZE.load(Ordering::Acquire);
        let (sw, sh) = ((packed >> 32) as u32, packed as u32);
        let (ox, oy, fit_w, fit_h) = if env_on("LARP_BORDERLESS_STRETCH") {
            (0, 0, mw, mh)
        } else {
            fit_aspect(mw, mh, sw, sh)
        };
        let letterboxed = fit_w < mw || fit_h < mh;
        let borderless_h = if !letterboxed && short {
            fit_h.saturating_sub(1)
        } else {
            fit_h
        };
        // When `borderless_h` is 1 px shorter than the monitor to stay in DWM Composed Flip,
        // or when letterboxed smaller than the monitor over a full-screen black backdrop,
        // Windows Shell leaves the taskbar on top unless promoted to HWND_TOPMOST while active
        // (cleared on WM_ACTIVATE WA_INACTIVE for Alt+Tab).
        let topmost = short || letterboxed;
        // Topmost only while the game is the foreground window: placed from
        // the background (startup after the user switched away, or a settings
        // change), a topmost game and backdrop would cover the app in use and
        // no WA_INACTIVE would come to clear it. WM_ACTIVATE promotes it once
        // the game is activated. HWND_NOTOPMOST is HWND_TOP for a window that
        // is not topmost, and clears it for one a refit no longer wants topmost.
        let foreground = GetForegroundWindow() == hwnd;
        let (z_after, z_flags) = match (foreground, topmost) {
            (false, _) => (None, SWP_NOZORDER),
            (true, true) => (Some(HWND_TOPMOST), SET_WINDOW_POS_FLAGS(0)),
            (true, false) => (Some(HWND_NOTOPMOST), SET_WINDOW_POS_FLAGS(0)),
        };
        let _ = SetWindowPos(
            hwnd,
            z_after,
            m.left + ox,
            m.top + oy,
            fit_w,
            borderless_h,
            SWP_NOOWNERZORDER | SWP_FRAMECHANGED | z_flags,
        );
        if letterboxed {
            // Made inside the Per-Monitor v2 scope above, so it measures
            // the monitor in the same pixels as the game window.
            if let Some(backdrop) = ensure_backdrop() {
                let _ = SetWindowPos(
                    backdrop,
                    Some(hwnd),
                    m.left,
                    m.top,
                    mw,
                    mh,
                    SWP_NOACTIVATE | SWP_SHOWWINDOW | SWP_NOOWNERZORDER,
                );
            }
        } else {
            hide_backdrop();
        }
        tracing::info!(
            left = m.left + ox,
            top = m.top + oy,
            width = fit_w,
            height = borderless_h,
            letterboxed,
            topmost,
            foreground,
            "display mode: borderless fullscreen active"
        );
        Some(Fit {
            topmost,
            letterboxed,
            monitor: handle.0 as isize,
        })
    }
}

pub(super) fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("larp");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        let hwnd = CreateWindowExW(
            WINDOW_EX_STYLE(0),
            CLASS,
            w!("vikings-larp"),
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )?;
        disable_ime(hwnd.0);
        Ok(hwnd)
    }
}
