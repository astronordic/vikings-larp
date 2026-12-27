//! Asks a program to close, as its close button does.

use windows::{
    Win32::{
        Foundation::{HWND, LPARAM, WPARAM},
        UI::WindowsAndMessaging::{EnumWindows, GetWindowThreadProcessId, IsWindowVisible, PostMessageW, WM_CLOSE},
    },
    core::BOOL,
};

/// Posts a close to every visible top-level window of process `pid`. The game ends on the one of
/// its picture, after its suspend routines and saves; asking again changes nothing.
pub(crate) fn ask(pid: u32) {
    unsafe extern "system" fn each(window: HWND, pid: LPARAM) -> BOOL {
        let mut owner = 0;
        // SAFETY: plain calls on a window the system just named; one that is gone meanwhile fails them.
        unsafe {
            GetWindowThreadProcessId(window, Some(&mut owner));
            if owner == pid.0 as u32 && IsWindowVisible(window).as_bool() {
                let _ = PostMessageW(Some(window), WM_CLOSE, WPARAM(0), LPARAM(0));
            }
        }
        true.into()
    }
    // SAFETY: the callback is called only during this call.
    let _ = unsafe { EnumWindows(Some(each), LPARAM(pid as isize)) };
}
