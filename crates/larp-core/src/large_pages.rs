//! Host large pages adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Independent host and guest policies default to Auto. Only the fully
//! committed mimalloc arena and whole-release guest slabs are eligible.
//! Guest support adapted from larp-more-better v0.8.0 (GPL-3.0-or-later).
//! Guest write-watch, placeholder and partial-decommit mappings stay untouched.
//! Unavailable privileges or fragmented physical memory leave the allocator
//! on its normal pages, without failing startup.

use std::ffi::OsStr;
use std::sync::OnceLock;

pub const ENV: &str = "LARP_LARGE_PAGES";
pub const GUEST_ENV: &str = "LARP_GUEST_LARGE_PAGES";
pub const DEFAULT_LARGE_PAGE_BYTES: usize = 2 << 20;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LargePageMode {
    Off,
    #[default]
    Auto,
    On,
}

pub fn parse_mode(value: Option<&OsStr>) -> LargePageMode {
    parse_policy(ENV, value)
}

fn parse_policy(name: &str, value: Option<&OsStr>) -> LargePageMode {
    if value.is_none() {
        return LargePageMode::default();
    }
    const WORDS: [&str; 9] = ["0", "off", "false", "no", "auto", "1", "on", "true", "yes"];
    match crate::switch::word_in(name, value, &WORDS) {
        Some("auto") => LargePageMode::Auto,
        Some("1" | "on" | "true" | "yes") => LargePageMode::On,
        _ => LargePageMode::Off,
    }
}

/// Result of probing `GetLargePageMinimum()` and enabling `SeLockMemoryPrivilege`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrivilegeProbe {
    pub large_page_min_bytes: usize,
    pub privilege_granted: bool,
    pub last_error: u32,
}

/// Classifies the raw outcome of `AdjustTokenPrivileges` + `GetLastError()` + `GetLargePageMinimum()`.
///
/// `AdjustTokenPrivileges` returns `TRUE` even when `SeLockMemoryPrivilege` is missing from the
/// token, setting `last_err = ERROR_NOT_ALL_ASSIGNED` (`1300`), which must be treated as ungranted.
#[inline]
pub const fn classify_privilege_outcome(
    adjust_ok: bool,
    last_err: u32,
    large_page_min_bytes: usize,
) -> PrivilegeProbe {
    let valid_page_size = large_page_min_bytes == DEFAULT_LARGE_PAGE_BYTES;
    let privilege_granted = adjust_ok && last_err == 0 && valid_page_size;
    PrivilegeProbe {
        large_page_min_bytes,
        privilege_granted,
        last_error: last_err,
    }
}

/// Try once per process. The allocator must take ownership only on success.
///
/// # Safety
/// Pass mimalloc v3's mi_manage_os_memory. A false return must leave the
/// entire allocation free for release, with no retained references.
pub unsafe fn init(
    register: unsafe extern "C" fn(*mut std::ffi::c_void, usize, bool, bool, bool, i32) -> bool,
) -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        if parse_mode(std::env::var_os(ENV).as_deref()) == LargePageMode::Off {
            return false;
        }
        win::register_arena(register)
    })
}

mod win;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GuestPageFallback {
    Disabled,
    IneligibleSize,
    UnsupportedPageSize,
    PrivilegeUnavailable(u32),
    AllocationFailed(u32),
}

fn guest_enabled() -> bool {
    static MODE: OnceLock<LargePageMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_policy(GUEST_ENV, std::env::var_os(GUEST_ENV).as_deref())) != LargePageMode::Off
}

fn guest_slab_size(bytes: usize) -> Option<usize> {
    if bytes < DEFAULT_LARGE_PAGE_BYTES {
        return None;
    }
    bytes.checked_next_multiple_of(DEFAULT_LARGE_PAGE_BYTES)
}

/// Attempts a whole-release guest RAM slab. The caller must own the entire
/// allocation and must never subcommit, decommit, protect, or write-watch it.
pub fn try_guest_slab(bytes: usize) -> Result<(std::ptr::NonNull<u8>, usize), GuestPageFallback> {
    use std::sync::atomic::{AtomicU32, Ordering};

    if !guest_enabled() {
        return Err(GuestPageFallback::Disabled);
    }
    let size = guest_slab_size(bytes).ok_or(GuestPageFallback::IneligibleSize)?;
    // A fragmented machine can be slow to reject a locked-page request.
    // Once Windows refuses one, keep subsequent guest allocations on the fast fallback.
    static ALLOCATION_ERROR: AtomicU32 = AtomicU32::new(0);
    let error = ALLOCATION_ERROR.load(Ordering::Relaxed);
    if error != 0 {
        return Err(GuestPageFallback::AllocationFailed(error));
    }
    let probe = win::enable_lock_memory_privilege();
    if probe.large_page_min_bytes != DEFAULT_LARGE_PAGE_BYTES {
        return Err(GuestPageFallback::UnsupportedPageSize);
    }
    if !probe.privilege_granted {
        return Err(GuestPageFallback::PrivilegeUnavailable(probe.last_error));
    }
    match win::reserve_large(size) {
        Ok(ptr) => Ok((ptr, size)),
        Err(error) => {
            ALLOCATION_ERROR.store(error, Ordering::Relaxed);
            Err(GuestPageFallback::AllocationFailed(error))
        }
    }
}

/// Releases an entire guest slab.
///
/// # Safety
/// The pointer must be a live base returned by [try_guest_slab] and owned by the caller.
pub unsafe fn free_virtual_alloc_large(ptr: std::ptr::NonNull<u8>) {
    // SAFETY: the caller owns the entire live reservation.
    unsafe { win::release(ptr) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auto_by_default_with_explicit_overrides_and_invalid_values_off() {
        assert_eq!(LargePageMode::default(), LargePageMode::Auto);
        assert_eq!(parse_mode(None), LargePageMode::Auto);
        for value in ["", "0", " OFF ", "no", "false", "unknown"] {
            assert_eq!(parse_mode(Some(OsStr::new(value))), LargePageMode::Off);
        }
        assert_eq!(parse_mode(Some(OsStr::new(" Auto "))), LargePageMode::Auto);
        for value in ["1", "on", "true", "YES"] {
            assert_eq!(parse_mode(Some(OsStr::new(value))), LargePageMode::On);
        }
    }

    #[test]
    fn guest_mode_defaults_to_auto_and_accepts_explicit_overrides() {
        assert_eq!(parse_policy(GUEST_ENV, None), LargePageMode::Auto);
        assert_eq!(parse_policy(GUEST_ENV, Some(OsStr::new(" Auto "))), LargePageMode::Auto);
        assert_eq!(parse_policy(GUEST_ENV, Some(OsStr::new("1"))), LargePageMode::On);
        for off in ["0", "off", "false", "no", "invalid", ""] {
            assert_eq!(parse_policy(GUEST_ENV, Some(OsStr::new(off))), LargePageMode::Off);
        }
    }

    #[test]
    fn guest_slabs_round_only_eligible_sizes_without_overflow() {
        let page = DEFAULT_LARGE_PAGE_BYTES;
        assert_eq!(guest_slab_size(page - 1), None);
        assert_eq!(guest_slab_size(page), Some(page));
        assert_eq!(guest_slab_size(page + 1), Some(2 * page));
        assert_eq!(guest_slab_size(usize::MAX), None);
    }

    #[test]
    fn privilege_classifier_rejects_not_all_assigned_and_bad_page_sizes() {
        // Win32 AdjustTokenPrivileges returns TRUE with ERROR_NOT_ALL_ASSIGNED (1300) when unprivileged!
        let unpriv = classify_privilege_outcome(true, 1300, DEFAULT_LARGE_PAGE_BYTES);
        assert!(!unpriv.privilege_granted);
        assert_eq!(unpriv.last_error, 1300);

        let zero_page = classify_privilege_outcome(true, 0, 0);
        assert!(!zero_page.privilege_granted);

        let small_page = classify_privilege_outcome(true, 0, 4096);
        assert!(!small_page.privilege_granted);

        let non_pow2 = classify_privilege_outcome(true, 0, 3 << 20);
        assert!(!non_pow2.privilege_granted);

        assert!(!classify_privilege_outcome(false, 0, DEFAULT_LARGE_PAGE_BYTES).privilege_granted);
        assert!(!classify_privilege_outcome(true, 0, 4 << 20).privilege_granted);
        let granted = classify_privilege_outcome(true, 0, DEFAULT_LARGE_PAGE_BYTES);
        assert!(granted.privilege_granted);
        assert_eq!(granted.large_page_min_bytes, DEFAULT_LARGE_PAGE_BYTES);
    }
}
