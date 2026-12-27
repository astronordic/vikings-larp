//! Render-phase tracking and the stream pool's mip-job clamp handshake,
//! ported from larp-more-better v0.6.3 (GPL-3.0-or-later).
//!
//! **Render-phase tracking** ([`in_run_phases`]): while any thread is inside
//! the title's `frame_run_render_phases` (the render half: `apps/larp`
//! `subrender.rs` calls [`run_phases_enter`] / [`run_phases_exit`] around
//! it), [`in_run_phases`] is true. The SysDependency futex wait spins 128
//! iterations before sleeping in the update half and none in the render
//! half (`LARP_PHASE_AWARE_SPIN`, `apps/larp` `thread_policy.rs`). Tracking
//! costs nothing until [`enable_run_phases_tracking`] is called, and a
//! thread that dies inside the render half gives its count back.
//!
//! **The stream pool's mip-job clamp** ([`mip_clamp_installed`]): `apps/larp`
//! publishes here whether its `0x20CF700` `0x7FFF` free-page clamp is in
//! place. The clamp stays a pure pass-through until
//! [`set_stream_pool_unlock_applied`] says that the stream pool was unlocked
//! above 2 GiB free (`LARP_STREAM_POOL_12G`).

use std::cell::Cell;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

static TRACK_RUN_PHASES: AtomicBool = AtomicBool::new(false);
static RUN_PHASES_DEPTH: AtomicU32 = AtomicU32::new(0);
struct LocalPhaseDepth(Cell<u32>);
impl Drop for LocalPhaseDepth {
    fn drop(&mut self) {
        if self.0.get() > 0 {
            self.0.set(0);
            let _ = RUN_PHASES_DEPTH.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |d| {
                Some(d.saturating_sub(1))
            });
        }
    }
}
thread_local! {
    static LOCAL_RUN_PHASES_DEPTH: LocalPhaseDepth = const { LocalPhaseDepth(Cell::new(0)) };
}

/// Enable process-wide render phase tracking before the title starts.
pub fn enable_run_phases_tracking() {
    TRACK_RUN_PHASES.store(true, Ordering::Relaxed);
}

/// Returns `true` while any thread is inside `run_phases` (the render half),
/// when tracking has been enabled.
#[inline]
pub fn in_run_phases() -> bool {
    RUN_PHASES_DEPTH.load(Ordering::Acquire) != 0
}

pub fn run_phases_enter() {
    let became_active = TRACK_RUN_PHASES.load(Ordering::Relaxed)
        && LOCAL_RUN_PHASES_DEPTH.with(|d| {
            let cur = d.0.get();
            if let Some(next) = cur.checked_add(1) {
                d.0.set(next);
                cur == 0
            } else {
                false
            }
        });
    if became_active {
        RUN_PHASES_DEPTH.fetch_add(1, Ordering::Release);
    }
}

pub fn run_phases_exit() {
    let became_inactive = TRACK_RUN_PHASES.load(Ordering::Relaxed)
        && LOCAL_RUN_PHASES_DEPTH.with(|d| {
            let cur = d.0.get();
            if cur > 0 {
                let next = cur - 1;
                d.0.set(next);
                next == 0
            } else {
                false
            }
        });
    if became_inactive {
        let _ = RUN_PHASES_DEPTH.fetch_update(Ordering::AcqRel, Ordering::Relaxed, |d| {
            Some(d.saturating_sub(1))
        });
    }
}

// ============================================================================
// Stream pool mip-job clamp handshake (`0x20CF700`, `LARP_STREAM_POOL_12G`)
// ============================================================================

/// The most free 64 KiB pages `0x20CF700` may store at `[job + 0x24]`:
/// `0x43C513D` turns them back into bytes with `shl eax, 0x10; movsxd rcx,
/// eax`, which goes negative from `0x8000` on.
pub const MIP_JOB_FREE_PAGES_MAX: u32 = 0x7FFF;

static MIP_CLAMP_INSTALLED: AtomicBool = AtomicBool::new(false);
static STREAM_POOL_UNLOCK_APPLIED: AtomicBool = AtomicBool::new(false);

/// `apps/larp` placed (or failed to place) the `0x20CF700` clamp detour.
pub fn set_mip_clamp_installed(installed: bool) {
    MIP_CLAMP_INSTALLED.store(installed, Ordering::Release);
}

/// Whether the `0x20CF700` `0x7FFF` free-page clamp is in place. A stream
/// pool whose free bytes can pass 2 GiB (`LARP_STREAM_POOL_12G`) must not be
/// unlocked unless it is.
#[inline]
pub fn mip_clamp_installed() -> bool {
    MIP_CLAMP_INSTALLED.load(Ordering::Acquire)
}

/// The stream pager raised the title's pool budget above the title's own
/// (only after checking [`mip_clamp_installed`]); from then on the clamp
/// clamps.
pub fn set_stream_pool_unlock_applied(applied: bool) {
    STREAM_POOL_UNLOCK_APPLIED.store(applied, Ordering::Release);
}

/// Whether the pager unlocked the stream pool; until then the clamp passes
/// the title's argument through untouched.
#[inline]
pub fn stream_pool_unlock_applied() -> bool {
    STREAM_POOL_UNLOCK_APPLIED.load(Ordering::Acquire)
}

/// `free_bytes` as `0x20CF700` may take it: at most [`MIP_JOB_FREE_PAGES_MAX`]
/// whole 64 KiB pages; zero and negative values pass as they are.
#[inline]
pub fn clamp_mip_job_free_bytes(free_bytes: i64) -> u64 {
    if free_bytes <= 0 {
        free_bytes as u64
    } else {
        (((free_bytes as u64) >> 16).min(u64::from(MIP_JOB_FREE_PAGES_MAX))) << 16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mip_job_clamp_keeps_the_page_count_positive_as_an_i32_byte_count() {
        assert_eq!(clamp_mip_job_free_bytes(0), 0);
        assert_eq!(clamp_mip_job_free_bytes(-5), (-5i64) as u64);
        assert_eq!(clamp_mip_job_free_bytes(0x1_0000), 0x1_0000);
        assert_eq!(clamp_mip_job_free_bytes(0x1_FFFF), 0x1_0000, "whole pages only");
        assert_eq!(clamp_mip_job_free_bytes(0x7FFF_0000), 0x7FFF_0000);
        for free in [0x8000_0000i64, 6 << 30, 12 << 30, i64::MAX] {
            let clamped = clamp_mip_job_free_bytes(free);
            let pages = (clamped >> 16) as u32;
            assert_eq!(pages, MIP_JOB_FREE_PAGES_MAX, "{free:#x}");
            // What 0x43C513D does with the stored page count.
            assert!(((pages << 16) as i32) > 0, "{free:#x}");
        }
    }

    #[test]
    fn mip_clamp_handshake_starts_closed() {
        // Nothing in this test binary places the detour or unlocks the pool.
        assert!(!stream_pool_unlock_applied());
        set_mip_clamp_installed(true);
        assert!(mip_clamp_installed());
        set_mip_clamp_installed(false);
        assert!(!mip_clamp_installed());
    }

    #[test]
    fn run_phases_is_untracked_until_enabled_in_a_fresh_process() {
        // Child process: tracking is process-global and the other test enables it.
        const CHILD: &str = "LARP_TEST_PHASE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", std::thread::current().name().unwrap(), "--test-threads=1"])
                .env(CHILD, "1")
                .output()
                .unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(output.status.success() && stdout.contains("1 passed"), "{stdout}");
            return;
        }
        run_phases_enter();
        assert!(!in_run_phases(), "untracked: the render half costs nothing and reads false");
        run_phases_exit();
        enable_run_phases_tracking();
        run_phases_enter();
        assert!(in_run_phases());
        run_phases_exit();
        assert!(!in_run_phases());
    }

    #[test]
    fn in_run_phases_tracks_nesting_cross_thread_isolation_and_thread_exit_cleanup() {
        enable_run_phases_tracking();
        assert!(!in_run_phases());
        run_phases_exit();
        assert!(!in_run_phases());

        run_phases_enter();
        assert!(in_run_phases());
        std::thread::spawn(|| {
            run_phases_exit();
        })
        .join()
        .expect("join helper");
        assert!(in_run_phases());

        run_phases_enter();
        assert!(in_run_phases());
        run_phases_exit();
        assert!(in_run_phases());
        run_phases_exit();
        assert!(!in_run_phases());

        std::thread::spawn(|| {
            run_phases_enter();
            assert!(in_run_phases());
        })
        .join()
        .expect("join abandoned-enter thread");
        assert!(!in_run_phases());
    }
}
