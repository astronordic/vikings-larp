//! The game after it has restarted itself: a process the launcher did not start, so there is no
//! [`std::process::Child`] for it.

use std::{
    io,
    os::windows::{
        io::{AsRawHandle, FromRawHandle, OwnedHandle},
        process::ExitStatusExt,
    },
    path::Path,
    process::ExitStatus,
};

use windows::{
    Win32::{
        Foundation::{HANDLE, WAIT_OBJECT_0, WAIT_TIMEOUT},
        System::Threading::{
            GetExitCodeProcess, OpenProcess, PROCESS_NAME_WIN32, PROCESS_QUERY_LIMITED_INFORMATION,
            PROCESS_SYNCHRONIZE, PROCESS_TERMINATE, QueryFullProcessImageNameW, TerminateProcess,
            WaitForSingleObject,
        },
    },
    core::PWSTR,
};

pub(crate) struct Restarted {
    process: OwnedHandle,
    pid: u32,
}

impl Restarted {
    /// Process `pid`, if it runs the program `exe`.
    pub(crate) fn open(pid: u32, exe: &Path) -> Option<Self> {
        let access = PROCESS_QUERY_LIMITED_INFORMATION | PROCESS_SYNCHRONIZE | PROCESS_TERMINATE;
        // SAFETY: a handle just made for the caller, closed only by its owner.
        let process = unsafe { OwnedHandle::from_raw_handle(OpenProcess(access, false, pid).ok()?.0) };
        let game = Self { process, pid };
        let mut path = [0; 1024];
        let mut len = path.len() as u32;
        // SAFETY: an open process, and room for `len` characters.
        unsafe { QueryFullProcessImageNameW(game.handle(), PROCESS_NAME_WIN32, PWSTR(path.as_mut_ptr()), &mut len) }.ok()?;
        let path = String::from_utf16(&path[..len as usize]).ok()?;
        same_file::is_same_file(path, exe).ok()?.then_some(game)
    }

    fn handle(&self) -> HANDLE {
        HANDLE(self.process.as_raw_handle())
    }

    pub(crate) fn id(&self) -> u32 {
        self.pid
    }

    pub(crate) fn try_wait(&self) -> io::Result<Option<ExitStatus>> {
        // SAFETY: an open process.
        match unsafe { WaitForSingleObject(self.handle(), 0) } {
            WAIT_TIMEOUT => Ok(None),
            WAIT_OBJECT_0 => {
                let mut code = 0;
                // SAFETY: an open process.
                unsafe { GetExitCodeProcess(self.handle(), &mut code) }?;
                Ok(Some(ExitStatus::from_raw(code)))
            }
            _ => Err(io::Error::last_os_error()),
        }
    }

    pub(crate) fn kill(&self) -> io::Result<()> {
        // SAFETY: an open process.
        let killed = unsafe { TerminateProcess(self.handle(), 1) };
        // (refused for one that has ended)
        if self.try_wait()?.is_some() { Ok(()) } else { Ok(killed?) }
    }
}
