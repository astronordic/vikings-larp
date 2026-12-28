//! A lost device: what is written about it before the program ends.

use super::*;

/// Called first by each of the layer's frame threads: the relay, its
/// helper and the lander, the memory value watcher, the shadow refresh
/// workers, the texture thread, the frame pacer. The layer's other
/// threads (pipeline compiles, writers, watchers, the window) do not call
/// it.
pub(crate) fn frame_thread() {
    if let Some(start) = ON_FRAME_THREAD.get() {
        start();
    }
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`LARP_D3D12_DEBUG=1` names
/// the command, on a D3D12 that has the layer).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    fail_runs(what, &[])
}

/// A stalled driver may hold a process-wide lock. Even a device status
/// query or reading debug messages could block the failure report.
#[cold]
pub(crate) fn fail_without_device(what: &str) -> ! {
    report_failure(None, what.to_owned(), false)
}

/// [`fail`] for a removal at a submission of `runs`: on a removed device,
/// device-removed data (DRED) is collected once for the whole process
/// ([`DredGate`]), naming `runs` (empty when no submission is pinned:
/// relay fence, frame generation and NR failures go through [`fail`]).
pub(super) fn fail_runs(what: std::fmt::Arguments, runs: &[&HostList]) -> ! {
    let text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            static DRED: DredGate = DredGate::new();
            return DRED.report(DRED_WAIT, || host.removal_data(runs), |data| {
                let mut text = text;
                text.push_str(&data);
                text.push_str(&last_notes(runs));
                // Preserve the original HRESULT even on a localized driver or
                // when the process exits with a different wrapper status.
                text.push_str(&format!("; device removed: {e}; dxgi_removal_reason={:#010x}", e.code().0 as u32));
                log_removal_context();
                report_failure(Some(host), text, true)
            });
        }
    }
    let mut text = text;
    text.push_str(&last_notes(runs));
    report_failure(host(), text, false)
}

/// One process-wide host, so one DRED walk: the first failing thread
/// collects it and keeps ownership through the crash report, which ends the
/// process without returning; others wait a bounded time (a failing thread
/// may hold a lock the driver's query needs) rather than query the driver
/// again or exit before the report is out. Unwinding releases them.
/// Adapted from VODKA v0.8.0 #3716, GPL-3.0-or-later.
pub(super) struct DredGate {
    pub(super) owner: AtomicU32,
    pub(super) finished: AtomicBool,
}

pub(super) const DRED_WAIT: std::time::Duration = std::time::Duration::from_millis(2500);

impl DredGate {
    pub(super) const fn new() -> Self {
        Self { owner: AtomicU32::new(0), finished: AtomicBool::new(false) }
    }

    pub(super) fn report<T>(
        &self,
        timeout: std::time::Duration,
        collect: impl FnOnce() -> String,
        finish: impl FnOnce(String) -> T,
    ) -> T {
        let thread = thread_id();
        // Claimed with one atomic operation: no lock on the failure path.
        let Err(owner) = self.owner.compare_exchange(0, thread, Ordering::Relaxed, Ordering::Relaxed) else {
            struct Writer<'a>(&'a AtomicBool);
            impl Drop for Writer<'_> {
                fn drop(&mut self) {
                    self.0.store(true, Ordering::Release);
                }
            }
            let _writer = Writer(&self.finished);
            let data = collect();
            // Published before other diagnostics or a driver dump wait.
            tracing::error!("device removal: DRED{data}");
            return finish(data);
        };
        let start = std::time::Instant::now();
        while !self.finished.load(Ordering::Acquire) {
            if owner == thread {
                return finish("; DRED already in progress on this thread".into());
            }
            if start.elapsed() >= timeout {
                return finish("; timed out waiting for DRED on another thread".into());
            }
            std::thread::sleep(std::time::Duration::from_millis(5));
        }
        finish("; another thread handled DRED".into())
    }
}

#[cfg(test)]
pub(super) mod dred_gate_tests {
    use super::{DRED_WAIT, DredGate};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::{Duration, Instant};

    #[test]
    fn dred_is_collected_once_for_winner_and_loser() {
        let gate = DredGate::new();
        let winner = gate.report(DRED_WAIT, || "; breadcrumbs".into(), |data| data);
        assert_eq!(winner, "; breadcrumbs");
        let loser = std::thread::scope(|scope| {
            scope.spawn(|| gate.report(DRED_WAIT, || panic!("collected twice"), |note| note)).join().unwrap()
        });
        assert!(loser.contains("another thread"));
    }

    #[test]
    fn dred_loser_waits_through_crash_log_write() {
        let gate = DredGate::new();
        let written = AtomicBool::new(false);
        let (started, entering) = mpsc::sync_channel(0);
        let (exit, exiting) = mpsc::channel();
        std::thread::scope(|scope| {
            gate.report(DRED_WAIT, || "; breadcrumbs".into(), |data| {
                assert_eq!(data, "; breadcrumbs");
                scope.spawn(|| {
                    started.send(()).unwrap();
                    gate.report(DRED_WAIT, || panic!("collected twice"), |note| {
                        exit.send((written.load(Ordering::Relaxed), note)).unwrap();
                    });
                });
                entering.recv().unwrap();
                // The DRED walk is over, but the crash report is still writing.
                assert_eq!(exiting.recv_timeout(Duration::from_millis(50)), Err(mpsc::RecvTimeoutError::Timeout));
                written.store(true, Ordering::Relaxed);
            });
            let (logged, note) = exiting.recv_timeout(DRED_WAIT).unwrap();
            assert!(logged);
            assert!(note.contains("another thread"));
        });
    }

    #[test]
    fn dred_loser_can_exit_while_the_driver_is_stalled() {
        let gate = DredGate::new();
        let (exit, exiting) = mpsc::channel();
        std::thread::scope(|scope| {
            gate.report(
                DRED_WAIT,
                || {
                    scope.spawn(|| {
                        let timeout = Duration::from_millis(50);
                        let start = Instant::now();
                        gate.report(timeout, || panic!("collected twice"), |note| {
                            assert!(start.elapsed() >= timeout);
                            exit.send(note).unwrap();
                        });
                    });
                    // A driver call waiting on a lock the loser holds.
                    assert!(exiting.recv_timeout(Duration::from_secs(2)).unwrap().contains("timed out"));
                    "; breadcrumbs".into()
                },
                |_| {},
            );
        });
    }

    #[test]
    fn dred_recursive_report_never_waits_on_itself() {
        let gate = DredGate::new();
        gate.report(
            DRED_WAIT,
            || {
                let start = Instant::now();
                let note = gate.report(DRED_WAIT, || panic!("collected twice"), |note| note);
                assert!(note.contains("this thread"));
                assert!(start.elapsed() < DRED_WAIT);
                "; breadcrumbs".into()
            },
            |_| {},
        );
    }

    #[test]
    fn dred_unwind_releases_other_reporters() {
        let gate = DredGate::new();
        let result = std::panic::catch_unwind(|| {
            gate.report(DRED_WAIT, String::new, |_| panic!("crash report failed"));
        });
        assert!(result.is_err());
        std::thread::scope(|scope| {
            let note = scope.spawn(|| gate.report(Duration::ZERO, || panic!("collected twice"), |note| note));
            assert!(note.join().unwrap().contains("another thread"));
        });
    }
}

/// The end of a failure report: the debug layer's first error, the
/// driver's fault dump given time, then the report.
#[cfg_attr(not(feature = "aftermath"), allow(unused_variables))]
pub(super) fn report_failure(host: Option<&Host>, mut text: String, removed: bool) -> ! {
    if let Some(host) = host {
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; no debug layer messages (LARP_D3D12_DEBUG=1, where the D3D12 has the layer)",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // The card driver's dump of the fault, if Aftermath is on: written by
    // a thread of the driver's, which the end of the process would cut off.
    #[cfg(feature = "aftermath")]
    if removed {
        crate::aftermath::wait_dump();
    }
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        // (No front end set it: a test, whose log nobody reads.)
        None => {
            eprintln!("{text}");
            std::process::abort()
        }
    }
}
