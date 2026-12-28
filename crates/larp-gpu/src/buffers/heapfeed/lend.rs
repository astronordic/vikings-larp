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
pub(crate) mod tests;
