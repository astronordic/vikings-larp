//! Offline pipeline checks enter the driver during discovery, without the
//! gameplay driver-cache worker. Discovery itself uses buffered file reads
//! and owns no mapped views that we could safely unmap here.
//!
//! Ported from Vodka Continued (`ClemEsBot1/vodka-continued`, skuzadev
//! 820c5027, GPL-3.0-or-later). `LARP_PREPARE_TRIM=0` turns it off.

use super::MemoryLimit;
use std::ffi::c_void;

// psapi.h: PROCESS_MEMORY_COUNTERS_EX. PrivateUsage is private commit,
// an upper bound on resident private bytes, not the size of a cache. The
// fields after it are those of the third form, unread here: `main.rs` has
// the same layout, so that the two declarations of the call agree.
#[repr(C)]
#[derive(Default)]
struct Counters {
    size: u32,
    faults: u32,
    /// The second one is the working set.
    sizes: [usize; 6],
    pagefile: usize,
    peak_pagefile: usize,
    private: usize,
    private_working_set: usize,
    shared_commit: u64,
}

/// The size of PROCESS_MEMORY_COUNTERS_EX.
const EXTENDED: usize = std::mem::offset_of!(Counters, private_working_set);

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentProcess() -> *mut c_void;
    fn K32GetProcessMemoryInfo(process: *mut c_void, counters: *mut Counters, size: u32) -> i32;
    fn K32EmptyWorkingSet(process: *mut c_void) -> i32;
}

fn sample() -> Option<Counters> {
    let size = EXTENDED as u32;
    let mut counters = Counters {
        size,
        ..Default::default()
    };
    // SAFETY: the current-process pseudo-handle needs no close. The buffer
    // starts with the extended structure and lives through the synchronous call.
    let ok = unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut counters, size) };
    (ok != 0).then_some(counters)
}

#[derive(Default)]
pub(super) struct Recovery {
    attempted: bool,
}

impl Recovery {
    /// One that never trims where `LARP_PREPARE_TRIM=0` asks for that.
    pub(super) fn from_env() -> Self {
        Self { attempted: std::env::var("LARP_PREPARE_TRIM").is_ok_and(|v| v.trim() == "0") }
    }

    pub(super) fn try_trim(&mut self, limit: impl FnOnce() -> Option<MemoryLimit>) -> bool {
        self.recover(limit, sample, || {
            // SAFETY: targets only this offline process. Windows retains
            // ownership of the mappings and the contents of private pages.
            unsafe { K32EmptyWorkingSet(GetCurrentProcess()) != 0 }
        })
    }

    fn recover(
        &mut self,
        limit: impl FnOnce() -> Option<MemoryLimit>,
        sample: impl FnOnce() -> Option<Counters>,
        trim: impl FnOnce() -> bool,
    ) -> bool {
        if self.attempted || limit() != Some(MemoryLimit::Ram) {
            return false;
        }
        let Some(c) = sample() else { return false };
        // The OS can evict hot private pages too. Require at least 2 GiB
        // of non-private residency and at least a 3:1 advantage over private
        // commit. Never repeat the trim if pages fault back in or it fails.
        let resident = c.sizes[1];
        if c.private == 0 || c.private > resident / 4 || resident.saturating_sub(c.private) < 2 << 30 {
            return false;
        }
        self.attempted = true;
        trim()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counters(resident_mib: usize, private_mib: usize) -> Option<Counters> {
        Some(Counters {
            sizes: [0, resident_mib << 20, 0, 0, 0, 0],
            private: private_mib << 20,
            ..Default::default()
        })
    }

    #[test]
    fn reads_extended_process_counters() {
        let c = sample().unwrap();
        assert!(c.sizes[1] > 0 && c.private > 0);
        assert_eq!(EXTENDED, 80);
    }

    #[test]
    fn skips_stale_limits_missing_samples_and_private_pressure() {
        let mut recovery = Recovery::default();
        for limit in [None, Some(MemoryLimit::Commit)] {
            assert!(!recovery.recover(|| limit, || unreachable!(), || unreachable!()));
        }
        let ram = || Some(MemoryLimit::Ram);
        for sample in [
            None,
            counters(4096, 0),
            counters(512, 1024),
            counters(2559, 512),
            counters(4096, 1025),
        ] {
            assert!(!recovery.recover(ram, || sample, || unreachable!()));
        }
        assert!(recovery.recover(ram, || counters(2560, 512), || true));
    }

    #[test]
    fn large_shared_working_set_is_trimmed_only_once_even_on_failure() {
        for success in [false, true] {
            let mut recovery = Recovery::default();
            let ram = || Some(MemoryLimit::Ram);
            assert_eq!(
                recovery.recover(ram, || counters(15514, 723), || success),
                success
            );
            assert!(!recovery.recover(ram, || unreachable!(), || unreachable!()));
        }
    }
}
