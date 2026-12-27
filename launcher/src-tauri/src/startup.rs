//! What the launcher does when its own window does not open.
//!
//! Adapted from Vodka Continued v1.2.x (GPL-3.0-or-later): a299fba4 and 60eeedae (second profile),
//! 2d96fd1a and ad61e457 (message). See ATTRIBUTION.md.

use std::{
    fmt::Display,
    fs::{self, OpenOptions},
    io::Write,
    path::{Path, PathBuf},
};

/// Adds a line to `launcher.log`, if it can: nothing else tells why there was no window.
pub fn log(base: &Path, text: &str) {
    let logs = base.join("logs");
    let _ = fs::create_dir_all(&logs);
    if let Ok(mut file) = OpenOptions::new().create(true).append(true).open(logs.join("launcher.log")) {
        let _ = writeln!(file, "[launcher] {text}");
    }
}

/// Opens the window with `open`, which gets the folder of the WebView2 profile. A profile that
/// WebView2 cannot open (damaged, or held by another program) is left as it is, and a second one is
/// tried once. The first comes first at every start. `may_retry` says whether another profile can
/// help.
pub fn with_profile<T, E: Display>(
    base: &Path,
    open: impl Fn(PathBuf) -> Result<T, E>,
    may_retry: impl FnOnce() -> bool,
) -> Result<T, E> {
    let error = match open(base.join("webview")) {
        Err(error) if error.to_string().to_ascii_lowercase().contains("failed to create webview") => error,
        result => return result,
    };
    let second = base.join("webview-recovery");
    if !may_retry() || fs::create_dir_all(&second).is_err() {
        return Err(error);
    }
    match open(second) {
        Ok(window) => {
            log(base, &format!("The WebView2 profile in the folder webview could not be opened ({error}). The launcher uses the one in webview-recovery until it works again."));
            Ok(window)
        }
        Err(_) => Err(error),
    }
}

fn message(error: &str, webview: bool) -> String {
    let mut text = format!("The vikings-larp launcher could not start.\n\n{error}");
    if !webview {
        text.push_str("\n\nMicrosoft Edge WebView2, which shows the launcher's window, was not found. Install or repair the \"Evergreen WebView2 Runtime\" from Microsoft and start the launcher again.");
    }
    text
}

/// Says why the launcher ends. There is no window to show it in, and a program without a console
/// would end in silence.
#[cfg(windows)]
pub fn show_error(error: &str) {
    use windows::{
        Win32::UI::WindowsAndMessaging::{MB_ICONERROR, MB_OK, MB_SETFOREGROUND, MB_TOPMOST, MessageBoxW},
        core::{HSTRING, w},
    };
    let text = HSTRING::from(message(error, tauri::webview_version().is_ok()));
    // SAFETY: both texts are null-terminated and live for the call. Without a parent the box could
    // open behind other windows.
    unsafe {
        MessageBoxW(None, &text, w!("vikings-larp"), MB_OK | MB_ICONERROR | MB_SETFOREGROUND | MB_TOPMOST);
    }
}

#[cfg(not(windows))]
pub fn show_error(error: &str) {
    eprintln!("{}", message(error, tauri::webview_version().is_ok()));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_profile_that_does_not_open_is_replaced_once_and_kept() {
        let temp = tempfile::tempdir().unwrap();
        let base = temp.path();
        fs::create_dir(base.join("webview")).unwrap();
        fs::write(base.join("webview").join("Preferences"), "mine").unwrap();
        let failed = "failed to create webview: WebView2 error: 0x8007139F";
        let first_fails = |path: PathBuf| if path.ends_with("webview") { Err(failed) } else { Ok(path) };

        assert_eq!(with_profile(base, first_fails, || true), Ok(base.join("webview-recovery")));
        assert!(base.join("webview-recovery").is_dir());
        assert_eq!(fs::read_to_string(base.join("webview").join("Preferences")).unwrap(), "mine");
        let log = fs::read_to_string(base.join("logs").join("launcher.log")).unwrap();
        assert!(log.contains("webview-recovery") && log.contains("0x8007139F"), "{log}");
        assert_eq!(log.lines().count(), 1);

        // It works again: the second profile is not used.
        assert_eq!(with_profile(base, Ok::<_, &str>, || panic!()), Ok(base.join("webview")));
        // Both fail: the first reason is the one to tell.
        let both = |path: PathBuf| Err::<(), _>(if path.ends_with("webview") { failed } else { "second" });
        assert_eq!(with_profile(base, both, || true), Err(failed));
        assert_eq!(with_profile(base, both, || false), Err(failed));
        // Another error is not about the profile.
        assert_eq!(with_profile(base, |_| Err::<(), _>("access denied"), || panic!()), Err("access denied"));
    }

    #[test]
    fn webview2_is_named_only_when_it_is_missing() {
        let text = message("window creation failed", false);
        assert!(text.contains("window creation failed") && text.contains("Evergreen WebView2 Runtime"));
        let text = message("access denied", true);
        assert!(text.contains("access denied") && !text.contains("WebView2"));
    }
}
