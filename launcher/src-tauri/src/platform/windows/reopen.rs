//! Lets a new start bring back a launcher whose window is hidden while its game runs. A second
//! launcher would not know of that game: it could start another or replace its saves.

use std::{
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    path::Path,
};

use windows::{
    Win32::{
        Foundation::HANDLE,
        System::Threading::{CreateEventW, EVENT_MODIFY_STATE, INFINITE, OpenEventW, SetEvent, WaitForSingleObject},
    },
    core::HSTRING,
};

/// The event of the launcher with this profile folder (`\\` is not allowed in its name).
fn name(base: &Path) -> HSTRING {
    let base = base.to_string_lossy().replace('\\', "/").to_lowercase();
    HSTRING::from(format!("Local\\vikings-larp-launcher:{base}"))
}

fn owned(event: HANDLE) -> OwnedHandle {
    // SAFETY: a handle just made for the caller, closed only by its owner.
    unsafe { OwnedHandle::from_raw_handle(event.0) }
}

/// Exists only while the window is hidden: a new start opens as usual otherwise.
pub(crate) struct Reopen(OwnedHandle);

impl Reopen {
    pub(crate) fn listen(base: &Path) -> Option<Self> {
        // SAFETY: the name lives through the call.
        unsafe { CreateEventW(None, false, false, &name(base)) }.ok().map(|event| Self(owned(event)))
    }

    /// Returns once another start asked for the window.
    pub(crate) fn wait(self) {
        // SAFETY: the event is open until `self` goes.
        unsafe { WaitForSingleObject(HANDLE(self.0.as_raw_handle()), INFINITE) };
    }
}

/// Asks a hidden launcher with this profile folder for its window; `false` if there is none.
pub(crate) fn ask(base: &Path) -> bool {
    // SAFETY: the name lives through the call.
    unsafe { OpenEventW(EVENT_MODIFY_STATE, false, &name(base)) }.is_ok_and(|event| {
        let event = owned(event);
        // SAFETY: an open event.
        unsafe { SetEvent(HANDLE(event.as_raw_handle())) }.is_ok()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_new_start_wakes_the_hidden_launcher_of_its_folder_only() {
        let (own, other) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        assert!(!ask(own.path()), "no launcher is hidden");
        let hidden = Reopen::listen(own.path()).unwrap();
        assert!(!ask(other.path()), "a launcher with another folder");
        let woken = std::thread::spawn(move || hidden.wait());
        assert!(ask(own.path()));
        woken.join().unwrap();
        assert!(!ask(own.path()), "its window is back");
    }
}
