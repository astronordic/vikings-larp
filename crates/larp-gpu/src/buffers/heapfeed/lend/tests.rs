use super::super::direct::wait_counted;
use super::super::{SHARD_WRITING, WRITER_WAITERS, shards_made, wait_all_writers};
use super::*;
use std::sync::Mutex;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::SeqCst;
use std::time::Instant;
use windows_sys::Win32::System::Threading::{
    GetCurrentProcess, GetProcessAffinityMask, SetThreadAffinityMask, THREAD_PRIORITY_HIGHEST,
};

fn priority() -> i32 {
    // SAFETY: a query of the calling thread.
    unsafe { GetThreadPriority(GetCurrentThread()) }
}

fn set_priority(level: i32) {
    // SAFETY: only the calling test thread is changed.
    assert_ne!(unsafe { SetThreadPriority(GetCurrentThread(), level) }, 0);
}

/// The calling thread runs on the process's last processor only, or on
/// the one before it.
fn on_last_processor(but: u32) {
    let (mut ours, mut all) = (0usize, 0usize);
    // SAFETY: two live masks, and the calling test thread's affinity.
    unsafe {
        assert_ne!(GetProcessAffinityMask(GetCurrentProcess(), &mut ours, &mut all), 0);
        for _ in 0..but {
            let less = ours & !(1 << ours.ilog2());
            ours = if less == 0 { ours } else { less };
        }
        assert_ne!(SetThreadAffinityMask(GetCurrentThread(), 1 << ours.ilog2()), 0);
    }
}

fn until(done: impl Fn() -> bool) {
    let began = Instant::now();
    while !done() {
        assert!(began.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    }
}

/// How long the busier threads of [`held_off`] keep their processors.
const BUSY: Duration = Duration::from_millis(500);

/// A writer at normal priority is taken off its processor by a thread
/// two levels above it, as a job worker is by a recording thread, and
/// another such thread is ready for the submission's. `enter` and `leave`
/// count the write in and out, `wait` waits for it. How long that takes
/// the submission, and the writer's priority right after its write.
fn held_off(enter: impl Fn() + Sync, leave: impl Fn() + Sync, wait: impl Fn() + Sync) -> (Duration, i32) {
    let [entered, woke] = [const { AtomicBool::new(false) }; 2];
    let taken = [const { AtomicBool::new(false) }; 2];
    let busy = |but: u32| {
        set_priority(THREAD_PRIORITY_HIGHEST);
        on_last_processor(but);
        taken[but as usize].store(true, SeqCst);
        let began = Instant::now();
        while began.elapsed() < BUSY && !woke.load(SeqCst) {
            std::hint::spin_loop();
        }
    };
    std::thread::scope(|s| {
        let writer = s.spawn(|| {
            on_last_processor(0);
            enter();
            entered.store(true, SeqCst);
            while !taken[0].load(SeqCst) {
                std::hint::spin_loop();
            }
            leave();
            priority()
        });
        until(|| entered.load(SeqCst));
        let submission = s.spawn(|| {
            on_last_processor(1);
            set_priority(THREAD_PRIORITY_HIGHEST);
            s.spawn(|| busy(1));
            s.spawn(|| busy(0));
            until(|| taken.iter().all(|t| t.load(SeqCst)));
            let began = Instant::now();
            wait();
            let waited = began.elapsed();
            woke.store(true, SeqCst);
            waited
        });
        (submission.join().unwrap(), writer.join().unwrap())
    })
}

/// Neither the thread that keeps the writer off its processor nor the one
/// ready for the submission's holds the submission up: a single yield to
/// that one costs a time slice, some 30 ms.
pub(crate) fn assert_not_held_off(enter: impl Fn() + Sync, leave: impl Fn() + Sync, wait: impl Fn() + Sync) {
    // The best of a few: other processes take their share.
    let tries: [_; 5] = std::array::from_fn(|_| held_off(&enter, &leave, &wait));
    let best = tries.iter().map(|t| t.0).min().unwrap();
    assert!(best < Duration::from_millis(10), "lent, the writer runs at once: {tries:?}");
    assert!(tries.iter().all(|t| t.1 == 0), "the writer has its own priority again: {tries:?}");
}

#[test]
fn a_submission_does_not_wait_for_the_threads_that_keep_its_writer_off() {
    let writing = AtomicUsize::new(0);
    let enter = || {
        begin(&writing);
        writing.fetch_add(1, SeqCst);
    };
    let leave = || WRITER_WAITERS.finish(&writing, crate::fence::wake_address);
    let timed = Mutex::new(Duration::ZERO);
    let (waited, _) = held_off(enter, leave, || {
        let since = wait_counted(&writing, false);
        *timed.lock().unwrap() = since.expect("a write is counted").elapsed();
    });
    // Windows lifts a thread that starves this long, sooner on a busy PC (130 ms).
    assert!(waited > BUSY / 10, "nothing lent, the writer waits for the busier thread: {waited:?}");
    // The meter must not leave out what the submission yielded.
    let timed = timed.into_inner().unwrap();
    assert!(timed > waited / 2, "{timed:?} of {waited:?}");
    assert_not_held_off(enter, leave, || {
        wait_counted(&writing, true);
    });
    assert!(wait_counted(&writing, true).is_none(), "nothing is written: no wait");
}

#[test]
fn the_drain_that_looks_at_every_shard_lends_before_it_yields() {
    // A shard and a generation no other test's drain waits for.
    let writing = &SHARD_WRITING[shards_made() - 1].0[1];
    let enter = || {
        begin(writing);
        writing.fetch_add(1, SeqCst);
    };
    let leave = || WRITER_WAITERS.finish(writing, crate::fence::wake_address);
    assert_not_held_off(enter, leave, || {
        wait_all_writers(1);
    });
}

#[test]
fn a_writer_gives_the_priority_back_as_its_write_ends() {
    let counter = AtomicUsize::new(0);
    std::thread::spawn(move || {
        begin(&counter);
        counter.fetch_add(1, SeqCst);
        let mut lent = Lent::default();
        lent.lend(&counter);
        assert_eq!(priority(), THREAD_PRIORITY_TIME_CRITICAL);
        // The submission is still asleep: it cannot run on this
        // processor before the thread is below it again.
        WRITER_WAITERS.finish(&counter, |_| ());
        assert_eq!(priority(), 0);
        // Nothing left to give back.
        set_priority(THREAD_PRIORITY_TIME_CRITICAL);
        drop(lent);
        assert_eq!(priority(), THREAD_PRIORITY_TIME_CRITICAL);
    })
    .join()
    .unwrap();
}

#[test]
fn a_submission_on_the_writers_processor_runs_as_the_write_ends() {
    let writing = AtomicUsize::new(0);
    let [entered, woke] = [const { AtomicBool::new(false) }; 2];
    std::thread::scope(|s| {
        let writer = s.spawn(|| {
            on_last_processor(0);
            begin(&writing);
            writing.fetch_add(1, SeqCst);
            entered.store(true, SeqCst);
            until(|| priority() != 0);
            WRITER_WAITERS.finish(&writing, crate::fence::wake_address);
            // The rest of the title's job.
            let (ended, after) = (Instant::now(), priority());
            while ended.elapsed() < BUSY && !woke.load(SeqCst) {
                std::hint::spin_loop();
            }
            (ended.elapsed(), after)
        });
        until(|| entered.load(SeqCst));
        s.spawn(|| {
            set_priority(THREAD_PRIORITY_HIGHEST);
            on_last_processor(0);
            WRITER_WAITERS.sleep(&writing, true);
            woke.store(true, SeqCst);
        });
        let (late, after) = writer.join().unwrap();
        assert_eq!(after, 0, "the writer has its own priority again");
        assert!(late < BUSY / 4, "the submission waited for the rest of the job: {late:?}");
    });
}

#[test]
fn a_write_that_ends_as_its_thread_is_raised_leaves_nothing_lent() {
    let counter = AtomicUsize::new(0);
    std::thread::spawn(move || {
        begin(&counter);
        let slot = MINE.with(|m| m.0).expect("a free slot");
        // The submission saw the thread in its slot, then the write ended.
        end();
        let mut lent = Lent::default();
        lent.raise(slot, counter.as_ptr() as usize);
        assert_eq!(priority(), 0, "with the submission still asleep");
        assert_eq!(slot.had.load(SeqCst), NONE);
    })
    .join()
    .unwrap();
}

#[test]
fn only_threads_writing_under_the_counter_are_lent_a_priority() {
    let counters = [const { AtomicUsize::new(0) }; 2];
    let [ready, look, done] = [const { AtomicUsize::new(0) }; 3];
    std::thread::scope(|s| {
        // Under the awaited counter, under another, and done writing.
        let seen: Vec<_> = [Some(0), Some(1), None]
            .into_iter()
            .map(|at| {
                let (counters, ready, look, done) = (&counters, &ready, &look, &done);
                s.spawn(move || {
                    begin(&counters[at.unwrap_or(0)]);
                    if at.is_none() {
                        end();
                    }
                    ready.fetch_add(1, SeqCst);
                    until(|| look.load(SeqCst) == 1);
                    let lent = priority();
                    done.fetch_add(1, SeqCst);
                    until(|| look.load(SeqCst) == 2);
                    (lent, priority())
                })
            })
            .collect();
        until(|| ready.load(SeqCst) == 3);
        let mut lent = Lent::default();
        lent.lend(&counters[0]);
        look.store(1, SeqCst);
        until(|| done.load(SeqCst) == 3);
        drop(lent);
        look.store(2, SeqCst);
        let seen: Vec<_> = seen.into_iter().map(|t| t.join().unwrap()).collect();
        assert_eq!(seen, [(THREAD_PRIORITY_TIME_CRITICAL, 0), (0, 0), (0, 0)]);
    });
}

#[test]
fn a_priority_set_while_one_is_lent_stays() {
    let counter = AtomicUsize::new(0);
    std::thread::spawn(move || {
        begin(&counter);
        let mut lent = Lent::default();
        lent.lend(&counter);
        assert_eq!(priority(), THREAD_PRIORITY_TIME_CRITICAL);
        // Asked again, nothing more is lent.
        lent.lend(&counter);
        assert_eq!(lent.0.len(), 1);
        // The title gives the thread another one meanwhile.
        set_priority(1);
        drop(lent);
        assert_eq!(priority(), 1);
        // A thread that has the highest already is left alone.
        set_priority(THREAD_PRIORITY_TIME_CRITICAL);
        let mut lent = Lent::default();
        lent.lend(&counter);
        drop(lent);
        assert_eq!(priority(), THREAD_PRIORITY_TIME_CRITICAL);
    })
    .join()
    .unwrap();
}

#[test]
fn a_thread_gives_its_slot_back() {
    let (at, id) = std::thread::spawn(|| {
        begin(&AtomicUsize::new(0));
        // SAFETY: a plain query of the calling thread.
        let id = unsafe { GetCurrentThreadId() };
        (SLOT.iter().position(|s| s.thread.load(SeqCst) == id), id)
    })
    .join()
    .unwrap();
    let slot = &SLOT[at.expect("a free slot")];
    assert_ne!(slot.thread.load(SeqCst), id, "free, or another thread's by now");
}
