use super::*;
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

const WORKERS: usize = 8;
const ROUNDS: usize = 150;
const HOLD: Duration = Duration::from_micros(40);
const STRANDED: Duration = Duration::from_secs(5);

struct Event {
    set: Mutex<bool>,
    cv: Condvar,
}

impl Event {
    fn signal(&self) {
        *self.set.lock().unwrap() = true;
        self.cv.notify_one();
    }

    fn wait(&self) -> bool {
        let guard = self.set.lock().unwrap();
        let (mut guard, timeout) = self.cv.wait_timeout_while(guard, STRANDED, |set| !*set).unwrap();
        *guard = false;
        !timeout.timed_out()
    }
}

struct Shared {
    queue: Mutex<Vec<usize>>,
    producer_holds: AtomicBool,
    events: Vec<Event>,
    popped: AtomicUsize,
    convoys: AtomicUsize,
    stranded: AtomicUsize,
}

struct Outcome {
    convoys: usize,
    stranded: usize,
    elapsed: Duration,
}

fn spin_for(d: Duration) {
    let end = Instant::now() + d;
    while Instant::now() < end {
        std::hint::spin_loop();
    }
}

fn run(placement: WakeAfterUnlock, count: usize) -> Outcome {
    let shared = Arc::new(Shared {
        queue: Mutex::new(Vec::new()),
        producer_holds: AtomicBool::new(false),
        events: (0..count).map(|_| Event { set: Mutex::new(false), cv: Condvar::new() }).collect(),
        popped: AtomicUsize::new(0),
        convoys: AtomicUsize::new(0),
        stranded: AtomicUsize::new(0),
    });
    let workers: Vec<_> = (0..count)
        .map(|i| {
            let shared = Arc::clone(&shared);
            std::thread::spawn(move || {
                for _ in 0..ROUNDS {
                    if !shared.events[i].wait() {
                        shared.stranded.fetch_add(1, Ordering::SeqCst);
                        return;
                    }
                    let mut queue = match shared.queue.try_lock() {
                        Ok(queue) => queue,
                        Err(_) => {
                            if shared.producer_holds.load(Ordering::SeqCst) {
                                shared.convoys.fetch_add(1, Ordering::SeqCst);
                            }
                            shared.queue.lock().unwrap()
                        }
                    };
                    queue.pop();
                    drop(queue);
                    shared.popped.fetch_add(1, Ordering::SeqCst);
                }
            })
        })
        .collect();

    let start = Instant::now();
    let pending = Mutex::new(Vec::<usize>::new());
    let flush = || {
        for i in pending.lock().unwrap().drain(..) {
            shared.events[i].signal();
        }
    };
    for round in 0..ROUNDS {
        pending.lock().unwrap().extend(0..count);
        let mut queue = shared.queue.lock().unwrap();
        shared.producer_holds.store(true, Ordering::SeqCst);
        queue.extend(0..count);
        placement.at_lock(flush);
        spin_for(HOLD);
        release_then_flush(
            || {
                shared.producer_holds.store(false, Ordering::SeqCst);
                drop(queue);
            },
            flush,
        );
        let deadline = Instant::now() + STRANDED;
        while shared.popped.load(Ordering::SeqCst) < (round + 1) * count {
            if Instant::now() > deadline || shared.stranded.load(Ordering::SeqCst) != 0 {
                break;
            }
            std::thread::yield_now();
        }
        if shared.popped.load(Ordering::SeqCst) < (round + 1) * count {
            break;
        }
    }
    let elapsed = start.elapsed();
    for event in &shared.events {
        event.signal();
    }
    for worker in workers {
        worker.join().unwrap();
    }
    Outcome {
        convoys: shared.convoys.load(Ordering::SeqCst),
        stranded: shared.stranded.load(Ordering::SeqCst) + ROUNDS * count - shared.popped.load(Ordering::SeqCst).min(ROUNDS * count),
        elapsed,
    }
}

#[test]
fn wakes_after_unlock_never_strand_a_worker_or_convoy_on_the_held_queue_lock() {
    let under = run(WakeAfterUnlock(false), WORKERS);
    let after = run(WakeAfterUnlock(true), WORKERS);
    println!(
        "queue-lock convoys under producer hold: under_lock={} after_unlock={} ({} wakes each); elapsed under_lock={:?} after_unlock={:?}",
        under.convoys,
        after.convoys,
        ROUNDS * WORKERS,
        under.elapsed,
        after.elapsed,
    );
    assert_eq!(under.stranded, 0, "legacy placement stranded a wake");
    assert_eq!(after.stranded, 0, "after-unlock placement stranded a wake");
    assert_eq!(after.convoys, 0, "a woken worker found the producer still holding the queue lock");
}

#[test]
fn a_single_recorder_drains_repeated_queue_waves() {
    for unlock_first in [false, true] {
        let outcome = run(WakeAfterUnlock(unlock_first), 1);
        assert_eq!(outcome.stranded, 0);
    }
}

#[test]
fn exactly_one_placement_flushes_each_pending_wake() {
    for ready in [false, true] {
        let flushes = std::cell::Cell::new(0);
        let released = std::cell::Cell::new(false);
        let flushed_after_release = std::cell::Cell::new(false);
        let flush = || {
            flushes.set(flushes.get() + 1);
            flushed_after_release.set(released.get());
        };
        WakeAfterUnlock(ready).at_lock(flush);
        if !ready {
            assert_eq!(flushes.get(), 1);
            assert!(!flushed_after_release.get());
        }
        flushes.set(0);
        release_then_flush(|| released.set(true), flush);
        assert_eq!(flushes.get(), 1, "unlock hook must always drain");
        assert!(flushed_after_release.get(), "unlock hook drained before release");
    }
}

#[test]
fn unlock_sites_call_the_queue_unlock_and_lock_site_the_lock() {
    let target = |site: &CallSitePatch| {
        assert_eq!(site.expected[0], 0xE8, "{}: call rel32", site.name);
        let rel = i32::from_le_bytes(site.expected[1..].try_into().unwrap());
        (site.rva as i64 + 5 + i64::from(rel)) as usize
    };
    assert_eq!(target(&SITE_UNLOCK), QUEUE_UNLOCK_RVA);
    assert_eq!(target(&SITE_UNLOCK_FULL), QUEUE_UNLOCK_RVA);
    assert_eq!(target(&SITE_LOCK), QUEUE_LOCK_RVA);
    assert_eq!(target(&SITE_POP_LOCK), QUEUE_LOCK_RVA);
    // Both unlocks follow the flush loop's lock, inside `run_phases`.
    const { assert!(SITE_LOCK.rva < SITE_UNLOCK.rva && SITE_UNLOCK.rva < SITE_UNLOCK_FULL.rva) };
    const { assert!(SITE_UNLOCK_FULL.rva < SITE_WAKE.rva) };
}

#[test]
fn unlock_wake_is_default_on_with_the_usual_opt_outs() {
    for raw in [None, Some(""), Some("1"), Some("on"), Some("typo")] {
        assert!(default_on_flag(raw), "{raw:?}");
    }
    for raw in ["0", " off ", "FALSE", "no"] {
        assert!(!default_on_flag(Some(raw)), "{raw}");
    }
}

#[test]
fn unlock_wake_is_off_until_its_sites_are_placed() {
    // No test places the title's sites: the lock keeps draining.
    assert!(!UNLOCK_WAKE_READY.load(Ordering::Acquire));
    let flushed = std::cell::Cell::new(false);
    WakeAfterUnlock::current().at_lock(|| flushed.set(true));
    assert!(flushed.get());
}
