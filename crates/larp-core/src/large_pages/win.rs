use super::*;
use std::ffi::c_void;
use std::ptr::{null, null_mut};

type Handle = *mut c_void;
#[repr(C)]
#[derive(Default)]
struct Luid {
    low: u32,
    high: i32,
}
// TOKEN_PRIVILEGES with exactly one LUID_AND_ATTRIBUTES entry.
#[repr(C)]
struct TokenPrivileges {
    count: u32,
    luid: Luid,
    attributes: u32,
}
const _: () = assert!(size_of::<TokenPrivileges>() == 16);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> Handle;
    fn GetLastError() -> u32;
    fn SetLastError(error: u32);
    fn CloseHandle(handle: Handle) -> i32;
    fn GetLargePageMinimum() -> usize;
    fn VirtualAlloc(
        address: *mut c_void,
        size: usize,
        flags: u32,
        protection: u32,
    ) -> *mut c_void;
    fn VirtualFree(address: *mut c_void, size: usize, flags: u32) -> i32;
}

#[link(name = "advapi32")]
unsafe extern "system" {
    fn OpenProcessToken(process: Handle, access: u32, token: *mut Handle) -> i32;
    fn LookupPrivilegeValueW(system: *const u16, name: *const u16, luid: *mut Luid) -> i32;
    fn AdjustTokenPrivileges(
        token: Handle,
        disable_all: i32,
        new: *const TokenPrivileges,
        len: u32,
        previous: *mut TokenPrivileges,
        written: *mut u32,
    ) -> i32;
}

struct OwnedToken(Handle);
impl Drop for OwnedToken {
    fn drop(&mut self) {
        // SAFETY: only constructed from a successful OpenProcessToken.
        unsafe {
            CloseHandle(self.0);
        }
    }
}

pub(super) fn enable_lock_memory_privilege() -> PrivilegeProbe {
    static PROBE: OnceLock<PrivilegeProbe> = OnceLock::new();
    *PROBE.get_or_init(probe_privilege)
}

fn probe_privilege() -> PrivilegeProbe {
    const TOKEN_ADJUST_PRIVILEGES: u32 = 0x20;
    const SE_PRIVILEGE_ENABLED: u32 = 2;
    // SAFETY: no arguments. Reject unsupported page sizes before opening the token.
    let page = unsafe { GetLargePageMinimum() };
    if page != DEFAULT_LARGE_PAGE_BYTES {
        return classify_privilege_outcome(false, 0, page);
    }
    let mut raw = null_mut();
    // SAFETY: current process pseudo-handle, writable output handle.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES, &mut raw) } == 0
        || raw.is_null()
    {
        // SAFETY: capture the error before the token is closed.
        return classify_privilege_outcome(false, unsafe { GetLastError() }, page);
    }
    let token = OwnedToken(raw);
    let name: Vec<u16> = "SeLockMemoryPrivilege\0".encode_utf16().collect();
    let mut luid = Luid::default();
    // SAFETY: terminated local privilege name, writable LUID.
    if unsafe { LookupPrivilegeValueW(null(), name.as_ptr(), &mut luid) } == 0 {
        // SAFETY: capture the error before the token is closed.
        return classify_privilege_outcome(false, unsafe { GetLastError() }, page);
    }
    let tp = TokenPrivileges {
        count: 1,
        luid,
        attributes: SE_PRIVILEGE_ENABLED,
    };
    // SAFETY: one initialized privilege. No previous-state buffer requested.
    // Check last error immediately, including TRUE with ERROR_NOT_ALL_ASSIGNED.
    unsafe {
        SetLastError(0);
        let ok = AdjustTokenPrivileges(token.0, 0, &tp, 0, null_mut(), null_mut());
        classify_privilege_outcome(ok != 0, GetLastError(), page)
    }
}

const MEM_RELEASE: u32 = 0x8000;

pub(super) fn reserve_large(size: usize) -> Result<std::ptr::NonNull<u8>, u32> {
    const MEM_COMMIT: u32 = 0x1000;
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_LARGE_PAGES: u32 = 0x2000_0000;
    const PAGE_READWRITE: u32 = 4;
    const ERROR_GEN_FAILURE: u32 = 31;
    // SAFETY: one anonymous, zero-filled reservation and commit. No partial decommit.
    let ptr = unsafe {
        VirtualAlloc(
            null_mut(),
            size,
            MEM_RESERVE | MEM_COMMIT | MEM_LARGE_PAGES,
            PAGE_READWRITE,
        )
    };
    std::ptr::NonNull::new(ptr.cast()).ok_or_else(|| {
        // SAFETY: read the thread-local error immediately on failure.
        match unsafe { GetLastError() } {
            0 => ERROR_GEN_FAILURE,
            error => error,
        }
    })
}

pub(super) unsafe fn release(ptr: std::ptr::NonNull<u8>) {
    // SAFETY: the caller owns the entire reservation.
    unsafe { VirtualFree(ptr.as_ptr().cast(), 0, MEM_RELEASE) };
}

pub(super) fn register_arena(
    register: unsafe extern "C" fn(*mut c_void, usize, bool, bool, bool, i32) -> bool,
) -> bool {
    // A bounded multiple of mimalloc v3's 32 MiB arena granularity.
    const SIZE: usize = 128 << 20;
    if !enable_lock_memory_privilege().privilege_granted {
        return false;
    }
    let Ok(ptr) = reserve_large(SIZE) else {
        return false;
    };
    // SAFETY: fresh 2 MiB-aligned memory, committed, pinned, zero, any NUMA node.
    // On success the allocator uses this memory until process teardown.
    if unsafe { register(ptr.as_ptr().cast(), SIZE, true, true, true, -1) } {
        tracing::info!(
            arena_mb = SIZE >> 20,
            "large pages: registered 2 MiB mimalloc arena"
        );
        true
    } else {
        // SAFETY: registration declined ownership of the entire reservation.
        unsafe { release(ptr) };
        false
    }
}
