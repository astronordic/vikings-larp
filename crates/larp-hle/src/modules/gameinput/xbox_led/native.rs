use super::*;
use std::{
    io,
    os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle},
    ptr::{null, null_mut},
};
use windows_sys::Win32::{
    Devices::{DeviceAndDriverInstallation::*, HumanInterfaceDevice::HidD_GetHidGuid},
    Foundation::{
        ERROR_ACCESS_DENIED, ERROR_IO_PENDING, ERROR_SHARING_VIOLATION, GENERIC_READ,
        GENERIC_WRITE, GetLastError, HANDLE, INVALID_HANDLE_VALUE,
    },
    Storage::FileSystem::{
        CreateFileW, FILE_FLAG_OVERLAPPED, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_EXISTING,
        ReadFile, WriteFile,
    },
    System::{
        IO::{
            CancelIoEx, DeviceIoControl, GetOverlappedResult, GetOverlappedResultEx, OVERLAPPED,
        },
        Threading::CreateEventW,
    },
};

unsafe extern "system" fn changed(
    _: HCMNOTIFICATION,
    _: *const core::ffi::c_void,
    _: CM_NOTIFY_ACTION,
    _: *const CM_NOTIFY_EVENT_DATA,
    _: u32,
) -> u32 {
    HOTPLUG.store(true, Relaxed);
    HID_CHANGES.fetch_add(1, Relaxed);
    wake();
    super::super::padlights::wake();
    0
}

struct Driver {
    file: OwnedHandle,
    event: OwnedHandle,
}
impl Driver {
    fn open() -> io::Result<Self> {
        // SAFETY: terminated device name and shared, non-exclusive handles.
        unsafe {
            let file = CreateFileW(
                windows_sys::w!(r"\\.\XboxGIP"),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ | FILE_SHARE_WRITE,
                null(),
                OPEN_EXISTING,
                FILE_FLAG_OVERLAPPED,
                null_mut(),
            );
            if file == INVALID_HANDLE_VALUE {
                return Err(io::Error::last_os_error());
            }
            let file = OwnedHandle::from_raw_handle(file);
            let event = CreateEventW(null(), 1, 0, null());
            if event.is_null() {
                return Err(io::Error::last_os_error());
            }
            Ok(Self {
                file,
                event: OwnedHandle::from_raw_handle(event),
            })
        }
    }

    // Only one request in flight. Cancel and drain before reusing the
    // event or returning the caller's buffer. Shutdown itself is bounded.
    fn request(&self, start: impl FnOnce(HANDLE, *mut OVERLAPPED) -> i32) -> Option<usize> {
        let file = self.file.as_raw_handle();
        let mut ov = OVERLAPPED {
            hEvent: self.event.as_raw_handle(),
            ..Default::default()
        };
        let mut count = 0;
        // SAFETY: both handles, the OVERLAPPED and the borrowed buffers
        // live until the operation completes, including cancellation.
        unsafe {
            if start(file, &mut ov) == 0 && GetLastError() != ERROR_IO_PENDING {
                return None;
            }
            if GetOverlappedResultEx(file, &ov, &mut count, 40, 0) == 0 {
                CancelIoEx(file, &ov);
                GetOverlappedResult(file, &ov, &mut count, 1);
                return None;
            }
        }
        Some(count as usize)
    }

    fn discover(&self) -> Vec<([u8; 8], Guide)> {
        let mut devices = Vec::new();
        // SAFETY: ask for current GIP announcements, no payload.
        self.request(|file, ov| unsafe {
            DeviceIoControl(file, 0x40001cd0, null(), 0, null_mut(), 0, null_mut(), ov)
        });
        let mut buf = [0; 4096];
        for _ in 0..64 {
            if STOP.load(Relaxed) {
                break;
            }
            // SAFETY: request waits for the read before releasing buf.
            let Some(n) = self.request(|file, ov| unsafe {
                ReadFile(file, buf.as_mut_ptr(), buf.len() as u32, null_mut(), ov)
            }) else {
                break;
            };
            if let Some(device) = announcement(&buf[..n])
                && !devices.contains(&device)
            {
                devices.push(device);
            }
        }
        devices
    }

    fn write(&self, id: [u8; 8], kind: Guide, color: Rgb) -> bool {
        let Some(bytes) = packet(id, kind, color) else {
            return false;
        };
        // SAFETY: request drains the write while bytes is still live.
        self.request(|file, ov| unsafe {
            WriteFile(file, bytes.as_ptr(), bytes.len() as u32, null_mut(), ov)
        }) == Some(bytes.len())
    }
}

fn microsoft_paths() -> Vec<Vec<u16>> {
    // Windows may expose an XInput compatibility PID instead of the
    // physical USB PID. Use HID paths only to detect topology changes.
    // The GIP announcement is authoritative for writes.
    let mut found = super::super::playstation::hid_paths();
    found.retain(|path| {
        let path = String::from_utf16_lossy(path).to_ascii_lowercase();
        path.contains("vid_045e") || path.contains("vid&0002045e")
    });
    found.sort();
    found
}

pub(super) fn run() {
    let mut notification = null_mut();
    let mut filter = CM_NOTIFY_FILTER {
        cbSize: size_of::<CM_NOTIFY_FILTER>() as u32,
        FilterType: CM_NOTIFY_FILTER_TYPE_DEVICEINTERFACE,
        ..Default::default()
    };
    // SAFETY: the callback uses only static state, no borrowed context.
    let registered = unsafe {
        HidD_GetHidGuid(&mut filter.u.DeviceInterface.ClassGuid);
        CM_Register_Notification(&filter, null(), Some(changed), &mut notification)
            == CR_SUCCESS
    };
    HID_TOLD.store(registered, Relaxed);
    let mut previous: Option<Vec<Vec<u16>>> = None;
    let mut driver = None;
    let mut devices = Vec::new();
    let mut last = None;
    let mut sent_at = Instant::now() - PERIOD;
    let mut focus_resync = FocusResync::new();
    while !STOP.load(Relaxed) {
        if focus_resync.take_due(focus_resync_gen(), Instant::now()) {
            last = None;
        }
        if HOTPLUG.swap(false, Relaxed) {
            let paths = microsoft_paths();
            if previous.as_ref() != Some(&paths) {
                for path in &paths {
                    if previous.as_ref().is_some_and(|old| old.contains(path)) {
                        continue;
                    }
                    let name = String::from_utf16_lossy(path).to_ascii_lowercase();
                    if ["pid_0b05", "pid_0b22", "pid&0b05", "pid&0b22"]
                        .iter()
                        .any(|pid| name.contains(pid))
                    {
                        tracing::debug!(
                            "Elite Series 2 Bluetooth detected. Use USB or an RGB-capable SDL backend for Guide lighting."
                        );
                    }
                }
                previous = Some(paths);
                driver = match Driver::open() {
                    Ok(handle) => Some(handle),
                    Err(error) => {
                        let code = error.raw_os_error().map(|v| v as u32);
                        if matches!(code, Some(ERROR_ACCESS_DENIED | ERROR_SHARING_VIOLATION)) {
                            tracing::debug!(%error, "Xbox Guide LED owned by another driver. Try SDL3 with a supported Elite Series 2.");
                        }
                        None
                    }
                };
                devices = driver.as_ref().map(Driver::discover).unwrap_or_default();
                LISTENING.store(!devices.is_empty(), Relaxed);
                last = None;
            }
        }
        if let Some(driver) = &driver
            && !devices.is_empty()
            && let Some(current) = desired_color(false)
            && last != Some(current)
        {
            if let Some(wait) = PERIOD.checked_sub(sent_at.elapsed()) {
                thread::park_timeout(wait);
                continue;
            }
            devices.retain(|&(id, kind)| {
                // Equally bright red and blue frames are identical on white-only pads.
                if kind == Guide::Mono
                    && last.is_some_and(|old: Rgb| {
                        old.into_iter().max() == current.into_iter().max()
                    })
                {
                    return true;
                }
                let ok = driver.write(id, kind, current);
                if !ok {
                    tracing::debug!(?kind, "Guide LED unavailable, skipping until reconnect");
                }
                ok
            });
            LISTENING.store(!devices.is_empty(), Relaxed);
            last = Some(current);
            sent_at = Instant::now();
            continue;
        }
        if registered {
            if let Some(deadline) = focus_resync.next_deadline() {
                thread::park_timeout(deadline.saturating_duration_since(Instant::now()));
            } else {
                thread::park();
            }
        } else {
            thread::park_timeout(Duration::from_secs(5));
            HOTPLUG.store(true, Relaxed);
        }
    }
    LISTENING.store(false, Relaxed);
    if let Some(driver) = &driver {
        for (id, kind) in devices {
            driver.write(id, kind, if kind == Guide::Mono { [128; 3] } else { WHITE });
        }
    }
    if registered {
        // SAFETY: unregister our own successfully created subscription.
        unsafe {
            CM_Unregister_Notification(notification);
        }
    }
}
