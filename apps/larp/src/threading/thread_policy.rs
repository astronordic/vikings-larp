//! SysDependency job-system policy (ported from larp-more-better v0.6.3,
//! GPL-3.0-or-later), for the user-space futex that replaces the title's
//! worker events (`crate::hooks` `install_sysdep_futex`, `LARP_JOB_FUTEX`):
//!
//! - `LARP_PHASE_AWARE_SPIN` (default on): a sleeping worker spins 128
//!   iterations before `WaitOnAddress` in the update half and none while the
//!   render half runs (`larp_core::phase::in_run_phases`), where its core is
//!   wanted by the recording threads.
//! - `LARP_SYSDEP_EXACT_WAKE` (default on): a wake claims exactly the
//!   sleepers it needs (`ask` minus those awake), behind a Dekker fence
//!   that pairs with the sleeper's own store, so no queued job is left with
//!   every worker asleep.
//! - `LARP_SYSDEP_LINKED_RECHECK` (default on): before it sleeps, a worker
//!   looks once more at the pool its pool is linked to, so a job pushed
//!   there is not stranded until the next wake.
//! - `LARP_SYSDEP_RENDER_PARK` (opt-in): no spin in the render half even
//!   with the phase-aware spin off.

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering, fence};

const SYSDEP_SPIN_ITERS: u32 = 16;
const UPDATE_SPIN_ITERS: u32 = 128;
const MAX_EXACT_SLOTS: usize = 64;
const SLOT_POOL: usize = 0x08;
const POOL_QUEUES: usize = 0x08;
const POOL_TOP_PRIORITY: usize = 0x18;
const POOL_LINKED: usize = 0x30;
const QUEUE_STRIDE: usize = 0x6008;
const QUEUE_DEQUEUE: usize = 0x04;
const QUEUE_SEQS: usize = 0x08;
const QUEUE_MASK: u32 = 0x7FF;

fn parse_render_park(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| {
        let value = value.trim();
        value == "1" || value.eq_ignore_ascii_case("on")
    })
}

pub(crate) fn parse_default_on(raw: Option<&str>) -> bool {
    !raw.is_some_and(|value| matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

fn render_park_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED
        .get_or_init(|| parse_render_park(std::env::var("LARP_SYSDEP_RENDER_PARK").ok().as_deref()))
}

fn phase_aware_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_PHASE_AWARE_SPIN").ok().as_deref()))
}

pub(crate) fn exact_wake_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_SYSDEP_EXACT_WAKE").ok().as_deref()))
}

pub(crate) fn linked_recheck_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| parse_default_on(std::env::var("LARP_SYSDEP_LINKED_RECHECK").ok().as_deref()))
}

unsafe fn queue_head_published(queue: usize) -> bool {
    let dequeue = unsafe { &*((queue + QUEUE_DEQUEUE) as *const AtomicU32) }.load(Ordering::Acquire);
    let seq = unsafe { &*((queue + QUEUE_SEQS + 4 * (dequeue & QUEUE_MASK) as usize) as *const AtomicU32) };
    seq.load(Ordering::Acquire) == dequeue.wrapping_add(1)
}

pub(crate) unsafe fn pool_has_published_job(pool: usize) -> bool {
    if pool == 0 {
        return false;
    }
    let top = unsafe { ((pool + POOL_TOP_PRIORITY) as *const i32).read_volatile() };
    let queues = unsafe { ((pool + POOL_QUEUES) as *const usize).read_volatile() };
    if top < 0 || queues == 0 {
        return false;
    }
    (0..=top as usize)
        .rev()
        .any(|priority| unsafe { queue_head_published(queues + priority * QUEUE_STRIDE) })
}

pub(crate) unsafe fn linked_job_waiting(slot: usize) -> bool {
    fence(Ordering::SeqCst);
    let pool = unsafe { ((slot + SLOT_POOL) as *const usize).read_volatile() };
    if pool == 0 {
        return false;
    }
    let linked = unsafe { &*((pool + POOL_LINKED) as *const AtomicUsize) }.load(Ordering::Acquire);
    unsafe { pool_has_published_job(linked) }
}

pub(crate) fn note_linked_recheck_hit() -> u64 {
    static HITS: AtomicU64 = AtomicU64::new(0);
    let hits = HITS.fetch_add(1, Ordering::Relaxed) + 1;
    if hits.is_power_of_two() {
        tracing::info!(hits, "SysDependency linked-pool recheck kept a worker awake for a queued linked-pool job");
    }
    hits
}

fn spin_iters(phase_aware: bool, render_park: bool, in_run_phases: bool) -> u32 {
    match (phase_aware, in_run_phases) {
        (true, true) => 0,
        (true, false) => UPDATE_SPIN_ITERS,
        (false, true) if render_park => 0,
        _ => SYSDEP_SPIN_ITERS,
    }
}

#[inline]
pub(crate) fn sysdep_spin_iters() -> u32 {
    let phase_aware = phase_aware_enabled();
    let render_park = render_park_enabled();
    spin_iters(
        phase_aware,
        render_park,
        (phase_aware || render_park) && larp_core::phase::in_run_phases(),
    )
}

pub(crate) fn wake_exact<'a>(
    n: usize,
    ask: i32,
    slot: impl Fn(usize) -> &'a AtomicU32,
    mut wake: impl FnMut(usize),
) -> Option<u32> {
    if n > MAX_EXACT_SLOTS {
        return None;
    }
    fence(Ordering::SeqCst);
    let mut need = i64::from(ask).min(n as i64);
    let mut asleep = [0u8; MAX_EXACT_SLOTS];
    let mut sleepers = 0;
    for i in 0..n {
        if slot(i).load(Ordering::SeqCst) != 0 {
            need -= 1;
        } else {
            asleep[sleepers] = i as u8;
            sleepers += 1;
        }
    }
    let mut woken = 0;
    for &i in &asleep[..sleepers] {
        if need <= 0 {
            break;
        }
        let i = usize::from(i);
        if slot(i).compare_exchange(0, 1, Ordering::SeqCst, Ordering::Relaxed).is_ok() {
            wake(i);
            woken += 1;
        }
        need -= 1;
    }
    Some(woken)
}

/// Logs the policy and turns on render-phase tracking when the spin needs
/// it. Call once before the title runs (after `larp_core::thread_policy::init`).
pub(crate) fn start() {
    let phase_aware = phase_aware_enabled();
    let render_park = render_park_enabled();
    if phase_aware || render_park {
        larp_core::phase::enable_run_phases_tracking();
    }
    if phase_aware {
        tracing::info!(
            update = UPDATE_SPIN_ITERS,
            render = 0,
            "LARP_PHASE_AWARE_SPIN=1: SysDependency spin before futex wait depends on run_phases"
        );
    } else if render_park {
        tracing::info!("LARP_SYSDEP_RENDER_PARK requested for SysDependency futex waits");
    }
    tracing::info!(enabled = linked_recheck_enabled(), "LARP_SYSDEP_LINKED_RECHECK: SysDependency workers recheck the linked pool before sleeping");
}

#[cfg(test)]
pub(crate) mod sysdep_fake {
    use std::cell::UnsafeCell;

    const SLOT_POOL: usize = 0x08;
    const SLOT_AWAKE: usize = 0x10;
    const POOL_QUEUES: usize = 0x08;
    const POOL_TOP_PRIORITY: usize = 0x18;
    const POOL_LINKED: usize = 0x30;
    const QUEUE_STRIDE: usize = 0x6008;
    const QUEUE_DEQUEUE: usize = 0x04;
    const QUEUE_SEQS: usize = 0x08;
    const QUEUE_ITEMS: usize = 0x2008;
    pub(crate) const QUEUE_SLOTS: u32 = 2048;

    struct Words(Box<[UnsafeCell<u64>]>);

    impl Words {
        fn new(count: usize) -> Self {
            Self((0..count).map(|_| UnsafeCell::new(0)).collect())
        }

        fn at(&self) -> usize {
            UnsafeCell::raw_get(self.0.as_ptr()) as usize
        }
    }

    fn read_u32(at: usize) -> u32 {
        unsafe { (at as *const u32).read_volatile() }
    }

    fn write_u32(at: usize, value: u32) {
        unsafe { (at as *mut u32).write_volatile(value) }
    }

    fn write_u64(at: usize, value: u64) {
        unsafe { (at as *mut u64).write_volatile(value) }
    }

    fn seq_at(queue: usize, pos: u32) -> usize {
        queue + QUEUE_SEQS + 4 * (pos % QUEUE_SLOTS) as usize
    }

    fn item_at(queue: usize, pos: u32) -> usize {
        queue + QUEUE_ITEMS + 8 * (pos % QUEUE_SLOTS) as usize
    }

    pub(crate) struct Pool {
        words: Words,
        queues: Words,
    }

    impl Pool {
        pub(crate) fn new(top: i32) -> Self {
            let count = usize::try_from(top + 1).unwrap_or(0).max(1);
            let pool = Self { words: Words::new(8), queues: Words::new(count * QUEUE_STRIDE / 8) };
            for queue in 0..count {
                for i in 0..QUEUE_SLOTS {
                    write_u32(seq_at(pool.queue(queue), i), i);
                }
            }
            write_u64(pool.at() + POOL_QUEUES, pool.queues.at() as u64);
            pool.set_top(top);
            pool
        }

        pub(crate) fn at(&self) -> usize {
            self.words.at()
        }

        fn queue(&self, priority: usize) -> usize {
            self.queues.at() + priority * QUEUE_STRIDE
        }

        pub(crate) fn set_top(&self, top: i32) {
            write_u32(self.at() + POOL_TOP_PRIORITY, top as u32);
        }

        pub(crate) fn clear_queues(&self) {
            write_u64(self.at() + POOL_QUEUES, 0);
        }

        pub(crate) fn link_to(&self, other: Option<&Pool>) {
            write_u64(self.at() + POOL_LINKED, other.map_or(0, |p| p.at() as u64));
        }

        pub(crate) fn reserve(&self, priority: usize) -> u32 {
            let queue = self.queue(priority);
            let pos = read_u32(queue);
            assert_eq!(read_u32(seq_at(queue, pos)), pos);
            write_u32(queue, pos.wrapping_add(1));
            pos
        }

        pub(crate) fn publish(&self, priority: usize, pos: u32, job: u64) {
            let queue = self.queue(priority);
            write_u64(item_at(queue, pos), job);
            write_u32(seq_at(queue, pos), pos.wrapping_add(1));
        }

        pub(crate) fn push(&self, priority: usize, job: u64) {
            let pos = self.reserve(priority);
            self.publish(priority, pos, job);
        }

        pub(crate) fn pop(&self, priority: usize) -> Option<u64> {
            let queue = self.queue(priority);
            let pos = read_u32(queue + QUEUE_DEQUEUE);
            if read_u32(seq_at(queue, pos)) != pos.wrapping_add(1) {
                return None;
            }
            write_u32(queue + QUEUE_DEQUEUE, pos.wrapping_add(1));
            let job = unsafe { (item_at(queue, pos) as *const u64).read_volatile() };
            write_u32(seq_at(queue, pos), pos.wrapping_add(QUEUE_SLOTS));
            Some(job)
        }
    }

    pub(crate) struct Worker {
        words: Words,
    }

    impl Worker {
        pub(crate) fn of(pool: Option<&Pool>) -> Self {
            let worker = Self { words: Words::new(8) };
            write_u64(worker.at() + SLOT_POOL, pool.map_or(0, |p| p.at() as u64));
            worker
        }

        pub(crate) fn at(&self) -> usize {
            self.words.at()
        }

        pub(crate) fn awake(&self) -> u32 {
            read_u32(self.at() + SLOT_AWAKE)
        }

        pub(crate) fn set_awake(&self, value: u32) {
            write_u32(self.at() + SLOT_AWAKE, value);
        }
    }
}

#[cfg(test)]
mod tests;
