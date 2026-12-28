use super::*;
use std::sync::atomic::{AtomicI32, AtomicU8};
use std::sync::{Arc, Condvar};

const QUEUED: u8 = 0;
const RUNNING: u8 = 1;
const DONE: u8 = 2;
const CAP: usize = 128;
const UNEXPECTED: i32 = 0x8000ffffu32 as i32;

/// Where a host list's native recording stands.
pub(super) enum State<T = ID3D12GraphicsCommandList> {
    /// Recording.
    Open,
    /// Logically closed by the title's worker, natively open for the
    /// submitter's maintenance ([`HostList::close_title`]).
    Parked,
    /// Its native close is queued or running on the close worker.
    Closing(Arc<Ticket<T>>),
    /// Natively closed.
    Closed,
}

impl<T> State<T> {
    /// Preparation may itself record commands, so whether to park is
    /// decided only after the recording is flushed. Submission only
    /// finishes parked work. Adapted from VODKA v0.8.0 #3579,
    /// GPL-3.0-or-later.
    pub(super) fn recorded(prepare: impl FnOnce(), park: impl FnOnce() -> bool, close: impl FnOnce()) -> Self {
        prepare();
        if park() {
            Self::Parked
        } else {
            close();
            Self::Closed
        }
    }

    /// Completes a parked or closing list once: `parked` closes it here,
    /// `join` waits for the worker's close; then `retired` accounts for
    /// it. The caller holds the list's state lock across all of it.
    pub(super) fn finish(&mut self, parked: impl FnOnce(), join: impl FnOnce(&Ticket<T>), retired: impl FnOnce()) {
        match self {
            Self::Open | Self::Closed => return,
            Self::Parked => parked(),
            Self::Closing(ticket) => join(ticket),
        }
        retired();
        *self = Self::Closed;
    }
}

pub(super) struct Ticket<T> {
    state: AtomicU8,
    hr: AtomicI32,
    list: T,
}

struct Closer<T> {
    queue: Mutex<std::collections::VecDeque<Arc<Ticket<T>>>>,
    work: Condvar,
    done_lock: Mutex<()>,
    done: Condvar,
    alive: AtomicBool,
    #[cfg(test)]
    waiting: AtomicBool,
}

#[derive(Debug, PartialEq, Eq)]
enum Joined {
    Ready,
    Stolen,
    Waited,
}

impl<T> Closer<T> {
    fn new() -> Self {
        Self {
            queue: Mutex::new(std::collections::VecDeque::with_capacity(CAP)),
            work: Condvar::new(),
            done_lock: Mutex::new(()),
            done: Condvar::new(),
            alive: AtomicBool::new(true),
            #[cfg(test)]
            waiting: AtomicBool::new(false),
        }
    }

    fn enqueue(&self, list: &T) -> Option<Arc<Ticket<T>>>
    where
        T: Clone,
    {
        let mut queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
        if !self.alive.load(Ordering::Acquire) || queue.len() >= CAP {
            return None;
        }
        let ticket = Arc::new(Ticket { state: AtomicU8::new(QUEUED), hr: AtomicI32::new(UNEXPECTED), list: list.clone() });
        queue.push_back(ticket.clone());
        drop(queue);
        self.work.notify_one();
        Some(ticket)
    }

    fn run(&self, ticket: &Ticket<T>, close: impl FnOnce(&T) -> i32) -> bool {
        if ticket.state.compare_exchange(QUEUED, RUNNING, Ordering::AcqRel, Ordering::Acquire).is_err() {
            return false;
        }
        // Publish before dropping even a panic payload with a custom destructor.
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| close(&ticket.list)));
        ticket.hr.store(result.as_ref().copied().unwrap_or(UNEXPECTED), Ordering::Relaxed);
        {
            let _lock = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            ticket.state.store(DONE, Ordering::Release);
        }
        self.done.notify_all();
        true
    }

    fn join(&self, ticket: &Ticket<T>, close: impl FnOnce(&T) -> i32) -> (Joined, i32) {
        let path = if ticket.state.load(Ordering::Acquire) == DONE {
            Joined::Ready
        } else if self.run(ticket, close) {
            Joined::Stolen
        } else {
            let lock = self.done_lock.lock().unwrap_or_else(|e| e.into_inner());
            #[cfg(test)]
            self.waiting.store(true, Ordering::Release);
            drop(
                self.done
                    .wait_while(lock, |_| ticket.state.load(Ordering::Acquire) != DONE)
                    .unwrap_or_else(|e| e.into_inner()),
            );
            Joined::Waited
        };
        (path, ticket.hr.load(Ordering::Relaxed))
    }

    fn worker(&self, close: impl Fn(&T) -> i32) {
        struct Exit<'a>(&'a AtomicBool);
        impl Drop for Exit<'_> {
            fn drop(&mut self) {
                self.0.store(false, Ordering::Release);
            }
        }
        let _exit = Exit(&self.alive);
        loop {
            let ticket = {
                let queue = self.queue.lock().unwrap_or_else(|e| e.into_inner());
                let mut queue = self
                    .work
                    .wait_while(queue, |q| q.is_empty() && self.alive.load(Ordering::Acquire))
                    .unwrap_or_else(|e| e.into_inner());
                let Some(ticket) = queue.pop_front() else { return };
                ticket
            };
            self.run(&ticket, &close);
        }
    }
}

fn native(list: &ID3D12GraphicsCommandList) -> i32 {
    // SAFETY: the CAS winner exclusively owns native recording until DONE.
    // The joiner retains the recording lease and cannot reset or send before then.
    unsafe { list.Close() }.err().map_or(0, |e| e.code().0)
}

/// Whether a value of `LARP_ASYNC_CLOSE` leaves the worker on: unset or
/// anything but `0`, `off`, `false` or `no` (default on).
fn switched_on(value: Option<&str>) -> bool {
    crate::perf_flags::flag_on_default_on(value)
}

fn closer() -> Option<&'static Closer<ID3D12GraphicsCommandList>> {
    static CLOSER: OnceLock<Option<Arc<Closer<ID3D12GraphicsCommandList>>>> = OnceLock::new();
    CLOSER
        .get_or_init(|| {
            // Default on since the measured `steady-turbo` / `drive-turbo`
            // routes (1% low 26.3 -> 32.1 FPS, fewer stutters).
            let on = switched_on(std::env::var("LARP_ASYNC_CLOSE").ok().as_deref());
            tracing::info!(on, "perf: async command-list close worker (LARP_ASYNC_CLOSE, default on)");
            if !on {
                return None;
            }
            let closer = Arc::new(Closer::new());
            let worker = closer.clone();
            std::thread::Builder::new().name("larp-close".into()).spawn(move || worker.worker(native)).ok()?;
            Some(closer)
        })
        .as_deref()
}

static STATS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The native close of `list` queued for the worker; `None` with the
/// worker off or its queue full (the caller closes it itself).
pub(super) fn enqueue(list: &ID3D12GraphicsCommandList) -> Option<Arc<Ticket<ID3D12GraphicsCommandList>>> {
    closer()?.enqueue(list)
}

pub(super) fn join(ticket: &Ticket<ID3D12GraphicsCommandList>) {
    let started = std::time::Instant::now();
    let Some(closer) = closer() else {
        // Unreachable: a ticket only comes from the worker.
        return;
    };
    let (path, hr) = closer.join(ticket, native);
    STATS[0].fetch_add(1, Ordering::Relaxed);
    if path != Joined::Ready {
        STATS[if path == Joined::Stolen { 1 } else { 2 }].fetch_add(1, Ordering::Relaxed);
    }
    STATS[3].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    if hr < 0 {
        let e = windows::core::HRESULT(hr);
        fail(format_args!("a host command list did not close ({e:?}): a command recorded into it was invalid"));
    }
}

/// The frame line's closes, per frame.
pub(super) fn line(frames: f64) {
    let [count, stolen, waited, ns] = STATS.each_ref().map(|v| v.swap(0, Ordering::Relaxed) as f64 / frames);
    if count > 0.0 {
        tracing::info!("closes a frame: async {count:.2}, stolen {stolen:.2}, waited {waited:.2}, join {:.1} us", ns / 1000.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shutdown<T>(closer: &Closer<T>) {
        let _lock = closer.queue.lock().unwrap();
        closer.alive.store(false, Ordering::Release);
        closer.work.notify_all();
    }

    #[test]
    fn the_worker_is_on_by_default() {
        for on in [None, Some(""), Some("1"), Some(" 1 "), Some("on"), Some("true"), Some("2")] {
            assert!(switched_on(on), "{on:?}");
        }
        for off in ["0", " 0 ", "off", "OFF", "false", "no", "No"] {
            assert!(!switched_on(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn pipelined_close_done_steal_and_wait() {
        let c = Closer::new();
        let ticket = c.enqueue(&()).unwrap();
        assert_eq!(c.join(&ticket, |_| 0), (Joined::Stolen, 0));
        assert!(!c.run(&ticket, |_| unreachable!()));
        assert_eq!(c.join(&ticket, |_| unreachable!()), (Joined::Ready, 0));
        let pending = c.enqueue(&()).unwrap();
        let gate = std::sync::Barrier::new(2);
        std::thread::scope(|s| {
            s.spawn(|| {
                c.run(&pending, |_| {
                    gate.wait();
                    while !c.waiting.load(Ordering::Acquire) {
                        std::thread::yield_now();
                    }
                    0
                })
            });
            gate.wait();
            assert_eq!(c.join(&pending, |_| unreachable!()), (Joined::Waited, 0));
        });
    }

    #[test]
    fn close_ticket_panic_marks_done_and_thread_survives() {
        let c = Closer::new();
        let first = c.enqueue(&1).unwrap();
        let second = c.enqueue(&2).unwrap();
        shutdown(&c);
        std::thread::scope(|s| {
            s.spawn(|| {
                c.worker(|&n| {
                    if n == 1 {
                        panic!("test close panic");
                    }
                    0
                })
            });
        });
        assert_eq!(c.join(&first, |_| unreachable!()), (Joined::Ready, UNEXPECTED));
        assert_eq!(c.join(&second, |_| unreachable!()), (Joined::Ready, 0));
        assert!(c.enqueue(&3).is_none());
    }

    #[test]
    fn close_failure_reported_by_joiner() {
        let c = Closer::new();
        let t = c.enqueue(&()).unwrap();
        std::thread::scope(|s| {
            s.spawn(|| c.run(&t, |_| -42));
        });
        assert_eq!(c.join(&t, |_| unreachable!()), (Joined::Ready, -42));
    }

    #[test]
    fn close_join_runs_bookkeeping_once() {
        let c = Closer::new();
        for mut state in [State::Parked, State::Closing(c.enqueue(&()).unwrap())] {
            let closed = std::cell::Cell::new(0);
            let mut retired = 0;
            for _ in 0..4 {
                state.finish(
                    || closed.set(closed.get() + 1),
                    |t| {
                        assert_eq!(c.join(t, |_| 0).1, 0);
                        closed.set(closed.get() + 1);
                    },
                    || retired += 1,
                );
            }
            assert_eq!((closed.get(), retired), (1, 1));
            assert!(matches!(state, State::Closed));
        }
        // Open and closed lists have nothing to finish.
        for mut state in [State::<()>::Open, State::Closed] {
            state.finish(|| unreachable!(), |_| unreachable!(), || unreachable!());
        }
    }

    #[test]
    fn bounded_queue_and_concurrent_steals_run_each_close_once() {
        let c = Closer::new();
        let counts = (0..10_000).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
        for i in 0..CAP {
            c.enqueue(&i).unwrap();
        }
        assert!(c.enqueue(&CAP).is_none());
        let close = |&i: &usize| {
            counts[i].fetch_add(1, Ordering::Relaxed);
            0
        };
        std::thread::scope(|s| {
            let worker = s.spawn(|| c.worker(close));
            std::thread::scope(|submitters| {
                for lane in 0..8 {
                    let c = &c;
                    submitters.spawn(move || {
                        let mut seed = lane + 1usize;
                        for i in (CAP + lane..10_000).step_by(8) {
                            let Some(t) = c.enqueue(&i) else {
                                close(&i);
                                continue;
                            };
                            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                            if seed & 4 != 0 {
                                std::thread::yield_now();
                            }
                            assert_eq!(c.join(&t, close).1, 0);
                        }
                    });
                }
            });
            shutdown(&c);
            worker.join().unwrap();
        });
        assert!(counts.iter().all(|v| v.load(Ordering::Relaxed) == 1));
    }
}
