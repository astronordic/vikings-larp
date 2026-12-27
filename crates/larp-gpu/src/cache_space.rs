//! Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later
//! The free space of a disk.
use std::path::Path;

/// The free bytes on `path`'s disk.
pub(crate) fn space(path: &Path) -> Option<u64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetDiskFreeSpaceExW(
            path: *const u16,
            free: *mut u64,
            total: *mut u64,
            disk_free: *mut u64,
        ) -> i32;
    }
    let dir: Vec<_> = path.as_os_str().encode_wide().chain([0]).collect();
    let mut free = 0;
    // SAFETY: live zero-terminated path and an output for this user's quota.
    let ok = unsafe {
        GetDiskFreeSpaceExW(
            dir.as_ptr(),
            &mut free,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
        )
    };
    (ok != 0).then_some(free)
}
