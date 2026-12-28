//! Render-phase tracking, ported from larp-more-better v0.6.3
//! (GPL-3.0-or-later).
//!
//! **Render-phase tracking** ([`in_run_phases`]): while any thread is inside
//! the title's `frame_run_render_phases` (the render half: `apps/larp`
//! `subrender.rs` calls [`run_phases_enter`] / [`run_phases_exit`] around
//! it), [`in_run_phases`] is true. The SysDependency futex wait spins 128
//! iterations before sleeping in the update half and none in the render
//! half (`LARP_PHASE_AWARE_SPIN`, `apps/larp` `thread_policy.rs`). Tracking
//! costs nothing until [`enable_run_phases_tracking`] is called, and a
//! thread that dies inside the render half gives its count back.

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

#[cfg(test)]
mod tests {
    use super::*;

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
