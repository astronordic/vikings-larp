//! Bounded upload heap growth, adapted from otormund's vodka #677 (a25f70de7d).
//! Keep the existing arena coordinator separate: making an arena can enter this one.
//! Waiters woken by memory given back are adapted from Vodka Continued
//! 975d9130 (Ibn-batutta), GPL-3.0-or-later.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex};
use std::thread::{self, ThreadId};
use std::time::{Duration, Instant};

struct Gate {
    owner: Option<ThreadId>,
    revision: u64,
}

pub(crate) struct Refill {
    gate: Mutex<Gate>,
    // Minimum requested size since the last wake. Updated under gate,
    // read without locking on the common return path.
    smallest: AtomicU64,
    done: Condvar,
}

impl Refill {
    pub(crate) const fn new() -> Self {
        Self {
            gate: Mutex::new(Gate {
                owner: None,
                revision: 0,
            }),
            smallest: AtomicU64::new(u64::MAX),
            done: Condvar::new(),
        }
    }

    /// Only an outer None means a miss. Drop the pool lock before returning
    /// from `take`, and publish the new heap and first reservation in `grow`.
    pub(crate) fn get_or_grow<T>(
        &self,
        limit: Duration,
        len: u64,
        mut take: impl FnMut() -> Option<Option<T>>,
        grow: impl FnOnce() -> Option<T>,
    ) -> Option<T> {
        if let Some(result) = take() {
            return result;
        }
        let me = thread::current().id();
        let start = Instant::now();
        let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        while let Some(owner) = gate.owner {
            if owner == me || start.elapsed() >= limit {
                // Driver reentry and timeout still get one last pool check.
                drop(gate);
                return take().flatten();
            }
            let revision = gate.revision;
            self.smallest.fetch_min(len, Relaxed);
            drop(gate);

            // Register before rechecking under the pool lock. Earlier returns
            // are visible there, later ones change the revision before sleep.
            if let Some(result) = take() {
                return result;
            }
            let lock = self.gate.lock().unwrap_or_else(|e| e.into_inner());
            (gate, _) = self
                .done
                .wait_timeout_while(lock, limit.saturating_sub(start.elapsed()), |g| {
                    g.revision == revision && g.owner.is_some()
                })
                .unwrap_or_else(|e| e.into_inner());
        }
        gate.owner = Some(me);
        drop(gate);
        let _owner = Permit(self);
        take().unwrap_or_else(grow)
    }

    /// After unlocking the pool, skip fragments too small for any waiter.
    /// A matching return can satisfy several requests of different sizes.
    pub(crate) fn returned(&self, span: u64) {
        if span < self.smallest.load(Relaxed) {
            return;
        }
        let mut gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if span >= self.smallest.load(Relaxed) {
            self.smallest.store(u64::MAX, Relaxed);
            gate.revision = gate.revision.wrapping_add(1);
            self.done.notify_all();
        }
    }

    pub(crate) fn begin(&self, limit: Duration) -> Option<Permit<'_>> {
        let me = thread::current().id();
        let gate = self.gate.lock().unwrap_or_else(|e| e.into_inner());
        if gate.owner == Some(me) {
            return None;
        }
        let (mut gate, _) = self
            .done
            .wait_timeout_while(gate, limit, |g| g.owner.is_some())
            .unwrap_or_else(|e| e.into_inner());
        if gate.owner.is_some() {
            return None;
        }
        gate.owner = Some(me);
        Some(Permit(self))
    }
}

pub(crate) struct Permit<'a>(&'a Refill);

impl Drop for Permit<'_> {
    fn drop(&mut self) {
        let mut gate = self.0.gate.lock().unwrap_or_else(|e| e.into_inner());
        gate.owner = None;
        gate.revision = gate.revision.wrapping_add(1);
        self.0.smallest.store(u64::MAX, Relaxed);
        self.0.done.notify_all();
    }
}

#[cfg(test)]
mod tests;
