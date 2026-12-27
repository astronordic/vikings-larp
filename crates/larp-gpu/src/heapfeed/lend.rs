//! `LARP_CUT_LEND` (on by default, `0` turns it off): a submission that
//! waits for title threads to finish their writes lends each of them the
//! highest priority there is in the process, until its write ends.
//!
//! A submission past its cut waits for every write in place decided before
//! it ([`super::cut`]), and its drains for the copies still being taken
//! ([`super::writers_done`], `crate::shadow::owned_sends`): some ten
//! microseconds, while the writer runs. But the title's job workers write at
//! normal priority and its recording threads run two levels above it, on a
//! processor with no core to spare: a writer taken off its core half way
//! stands ready until a recording thread sleeps, and the submission, above
//! it, waits with it. The logs of an 8 core processor hold drains that waited
//! far longer than a copy takes. Each says its first of 2 ms or more: up to
//! 6.6 ms for the heap's copies, up to 4.2 ms for buffer objects' closes. That
//! a lost core is the reason, and that the cut waits as the drains do, is
//! assumed: no log says how long a cut waited ([`line`] does).
//!
//! So each writer notes the counter it is counted in ([`begin`]), in a slot
//! of its own. A submission about to sleep on a counter raises the threads
//! noted with it ([`Lent::lend`]), and each puts back what it had as its
//! write ends ([`end`]): the submission, below it by then, may need the
//! processor it runs on. Only the order in which threads run changes: what
//! is waited for stays the same.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::Duration;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{
    GetCurrentThread, GetCurrentThreadId, GetThreadPriority, OpenThread, SetThreadPriority,
    THREAD_PRIORITY_TIME_CRITICAL, THREAD_QUERY_LIMITED_INFORMATION, THREAD_SET_LIMITED_INFORMATION,
};

/// Threads with a slot at most. The writes of any other are waited for with
/// nothing lent.
const SLOTS: usize = 128;

/// A cache line of its own: at each write, only its thread uses it.
#[repr(align(64))]
struct Slot {
    /// The thread's id (0: free).
    thread: AtomicU32,
    /// The address of the counter the thread's write is counted in (0: it
    /// writes nothing).
    counter: AtomicUsize,
    /// The priority the thread had before it was lent one ([`NONE`]: none is
    /// lent).
    had: AtomicI32,
}

/// What a failed query of a priority answers too: no thread has it.
const NONE: i32 = i32::MAX;

static SLOT: [Slot; SLOTS] = [const {
    Slot { thread: AtomicU32::new(0), counter: AtomicUsize::new(0), had: AtomicI32::new(NONE) }
}; SLOTS];
/// Slots ever used: the first so many.
static USED: AtomicUsize = AtomicUsize::new(0);

impl Slot {
    /// The slot's thread (`thread`) gives back the priority it was lent, if
    /// it has not yet. Noted until that is done: the thread and the
    /// submission may both be here, and neither goes on before it is.
    fn give_back(&self, thread: HANDLE) {
        let had = self.had.load(Ordering::SeqCst);
        if had != NONE {
            restore(thread, had);
            self.had.store(NONE, Ordering::SeqCst);
        }
    }
}

/// `thread` has the priority `had` again, if it still has the lent one: one
/// given to it meanwhile stays.
fn restore(thread: HANDLE, had: i32) {
    // SAFETY: a live handle to the thread.
    unsafe {
        if GetThreadPriority(thread) == LEVEL {
            SetThreadPriority(thread, had);
        }
    }
}

/// The calling thread's slot, until the thread ends.
struct Mine(Option<&'static Slot>);

impl Mine {
    fn claim() -> Self {
        // SAFETY: a plain query of the calling thread.
        let id = unsafe { GetCurrentThreadId() };
        let at = SLOT.iter().position(|s| s.thread.compare_exchange(0, id, Ordering::AcqRel, Ordering::Relaxed).is_ok());
        if let Some(at) = at {
            USED.fetch_max(at + 1, Ordering::Release);
        }
        Mine(at.map(|at| &SLOT[at]))
    }

    fn begin(&self, counter: usize) {
        if let Some(slot) = self.0 {
            slot.counter.store(counter, Ordering::Release);
        }
    }

    fn end(&self) {
        if let Some(slot) = self.0 {
            // In one order with [`Lent::raise`], which notes `had` and then
            // looks at the counter: one of the two sees the other's.
            slot.counter.store(0, Ordering::SeqCst);
            // SAFETY: the calling thread's own handle.
            slot.give_back(unsafe { GetCurrentThread() });
        }
    }
}

impl Drop for Mine {
    fn drop(&mut self) {
        self.end();
        if let Some(slot) = self.0 {
            slot.thread.store(0, Ordering::Release);
        }
    }
}

thread_local! {
    static MINE: Mine = Mine::claim();
}

/// The calling thread is about to count a write in `counter`. Noted ahead of
/// the count, so whoever sees the count finds the thread.
pub(crate) fn begin(counter: &AtomicUsize) {
    let _ = MINE.try_with(|m| m.begin(counter.as_ptr() as usize));
}

/// The calling thread's write is no longer counted: a priority it was lent
/// goes back. After the count, or the thread could lose its processor again
/// with its write still waited for.
pub(crate) fn end() {
    let _ = MINE.try_with(Mine::end);
}

/// The level lent: above every thread of the title and of ours. What is left
/// of a write is the copy of a range or of a buffer object.
const LEVEL: i32 = THREAD_PRIORITY_TIME_CRITICAL;

/// Threads lent a priority. Those whose write has not ended lose it when this
/// is dropped.
#[derive(Default)]
pub(crate) struct Lent(smallvec::SmallVec<[(HANDLE, &'static Slot); 4]>);

impl Lent {
    /// Lends the threads whose writes are counted in `counter` a priority that
    /// puts them on a processor now ([`LEVEL`]). Those that have it are left
    /// alone, so it can be asked again for the ones counted since.
    pub(crate) fn lend(&mut self, counter: &AtomicUsize) {
        let counter = counter.as_ptr() as usize;
        for slot in &SLOT[..USED.load(Ordering::Acquire)] {
            if slot.counter.load(Ordering::Acquire) == counter {
                self.raise(slot, counter);
            }
        }
    }

    fn raise(&mut self, slot: &'static Slot, counter: usize) {
        let id = slot.thread.load(Ordering::Acquire);
        // SAFETY: a handle of our own to a thread of this process that is
        // writing or just was, closed here or when dropped.
        unsafe {
            let thread = OpenThread(THREAD_SET_LIMITED_INFORMATION | THREAD_QUERY_LIMITED_INFORMATION, 0, id);
            if thread.is_null() {
                return;
            }
            // (A failed query is the greatest integer: left alone too.)
            let had = GetThreadPriority(thread);
            if had >= LEVEL {
                CloseHandle(thread);
                return;
            }
            // Noted ahead of the raise: on this processor, the thread runs
            // before this one does again, and may end its write.
            slot.had.store(had, Ordering::SeqCst);
            if SetThreadPriority(thread, LEVEL) != 0 {
                LENT.fetch_add(1, Ordering::Relaxed);
            }
            // The write ended before the raise, so the thread, which then
            // found nothing noted or nothing to lower, does not give it back.
            if slot.counter.load(Ordering::SeqCst) != counter || slot.had.load(Ordering::SeqCst) == NONE {
                slot.had.store(NONE, Ordering::SeqCst);
                restore(thread, had);
            }
            self.0.push((thread, slot));
        }
    }
}

impl Drop for Lent {
    fn drop(&mut self) {
        for &(thread, slot) in &self.0 {
            slot.give_back(thread);
            // SAFETY: a handle [`Lent::raise`] opened, closed once.
            unsafe { CloseHandle(thread) };
        }
    }
}

/// `LARP_CUT_LEND`, read once (`LARP_AB` may name it).
pub(crate) fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::abtest::pick("LARP_CUT_LEND", *ON.get_or_init(|| crate::optimization("LARP_CUT_LEND")))
}

/// Since the last line: a submission's waits for writers (the cut's as one,
/// each drain's as one), microseconds of them, and the longest.
static WAITED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Since the last line: threads lent a priority.
static LENT: AtomicU64 = AtomicU64::new(0);

/// A submission waited `time` for writers: from the first it found, or after a
/// spin of below a microsecond, whether it then spun, yielded or slept.
pub(crate) fn waited(time: Duration) {
    let us = time.as_micros() as u64;
    WAITED[0].fetch_add(1, Ordering::Relaxed);
    WAITED[1].fetch_add(us, Ordering::Relaxed);
    WAITED[2].fetch_max(us, Ordering::Relaxed);
}

/// The meter's line (`super::line`), when a submission waited.
pub(super) fn line(frames: f64) {
    let [times, us, most] = WAITED.each_ref().map(|c| c.swap(0, Ordering::Relaxed) as f64);
    let lent = LENT.swap(0, Ordering::Relaxed) as f64;
    if times == 0.0 {
        return;
    }
    tracing::info!(
        lends = on(),
        "submissions' waits for title threads still writing (LARP_CUT_LEND) per frame: {:.2}, {:.3} ms, {:.2} ms the \
         longest; {:.2} threads lent a priority",
        times / frames,
        us / 1e3 / frames,
        most / 1e3,
        lent / frames,
    );
}

#[cfg(test)]
pub(crate) mod tests {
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
}
