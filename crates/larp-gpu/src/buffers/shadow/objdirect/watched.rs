//! `LARP_OBJECT_WATCH` (off by default: `1` turns it on, `check` also reads
//! the object whole and says what the watch did not name): a list uses a
//! buffer object under an open write lock, and at each submission of such
//! lists the object goes up as it is then
//! ([`crate::shadow::object_written`]). The title keeps its rings locked, so
//! that was megabytes of title memory read and compared a frame, to find the
//! few pages written since. The write watch knows them
//! ([`crate::watch::written_since`]): only they are read and compared.
//!
//! The asking comes before the reading: what the title writes in between is
//! named by the next asking as well. The object is still read whole at its
//! lock's close, whatever the watch says, at the first capture and after a
//! cancelled send, where half of it or more was written, and in memory the
//! watch does not keep.
//!
//! After larp-more-better v0.8.0 (b72e757, GPL-3.0-or-later), whose uploads
//! of buffer objects ask the watch (`LARP_BUFOBJ_DIRTY_UPLOAD`).

use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use super::{Snapshots, Staged};
use crate::bufobj::{Object, Sent};

/// The unit compared, as in [`Snapshots::advance`].
const PAGE: usize = 4096;

/// [`Staged::asked`] of an object in memory the watch does not keep.
const UNWATCHED: u64 = u64::MAX;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Off,
    On,
    Check,
}

fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = match std::env::var("LARP_OBJECT_WATCH").ok().as_deref().map(str::trim) {
            Some("1" | "on" | "true" | "yes") => Mode::On,
            Some("check") => Mode::Check,
            _ => Mode::Off,
        };
        tracing::info!(?mode, "locked buffer objects read by the write watch (LARP_OBJECT_WATCH, default off)");
        mode
    })
}

/// Since the last line: captures by the watch, the bytes of their objects
/// and those read for them; captures under an open lock read whole all the
/// same; pages written that the watch did not name (`check`).
static COUNTS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

impl Staged {
    /// [`Self::capture`], under an open write lock from the written pages
    /// alone.
    pub(super) fn capture_watched(&mut self, object: &Object, why: Sent) -> usize {
        if mode() == Mode::Off {
            return self.capture(object, why);
        }
        // Only where every byte can always be read: the zeros that stand for
        // memory that cannot would never be looked at again.
        if !crate::regions::in_committed_heap(object.start, object.len) {
            COUNTS[3].fetch_add(u64::from(object.lock_open()), Relaxed);
            return self.capture(object, why);
        }
        self.capture_written(object, why, mode() == Mode::Check)
    }

    fn capture_written(&mut self, object: &Object, why: Sent, check: bool) -> usize {
        if object.lock_open() {
            if self.asked != UNWATCHED && let Some(end) = self.written(object, check) {
                crate::bufobj::sent(object, why, &self.snapshots.as_ref().unwrap().previous);
                if end < object.len {
                    self.misses = 0;
                } else {
                    self.misses += 1;
                }
                return end;
            }
            COUNTS[3].fetch_add(1, Relaxed);
        }
        if self.asked != UNWATCHED {
            // Before the reading: a write after it is noted with a higher
            // number, whoever asks first.
            self.asked = crate::watch::asking();
        }
        self.capture(object, why)
    }

    /// Brings the snapshot up to title memory where it was written since the
    /// last capture, and returns the end of what differed. `None`: the object
    /// has to be read whole.
    fn written(&mut self, object: &Object, check: bool) -> Option<usize> {
        thread_local! {
            static WRITTEN: std::cell::Cell<Vec<(usize, usize)>> = const { std::cell::Cell::new(Vec::new()) };
        }
        let cache = self.snapshots.as_mut().filter(|cache| cache.valid)?;
        let (start, end) = (object.start, object.start + object.len);
        let mut written = WRITTEN.take();
        let now = crate::watch::written_since(start, end, self.asked, &mut written);
        let bytes: usize = written.iter().map(|w| w.1 - w.0).sum();
        let read = |at: usize, into: &mut [u8]| crate::host::read_title((start + at) as *const u8, into);
        let changed = match now {
            None => {
                self.asked = UNWATCHED;
                None
            }
            Some(_) if bytes >= object.len / 2 => None,
            Some(now) => {
                self.asked = now;
                let mut changed = cache.patch(&written, read);
                if check && changed.is_some() {
                    let missed = cache.differing(read);
                    // What was written since the asking, the next one names.
                    if !missed.is_empty() && crate::watch::written_since(start, end, now, &mut written).is_some() {
                        let named = |at: usize| written.iter().any(|w| w.0 < at + PAGE && at < w.1);
                        let missed: Vec<_> = missed.into_iter().filter(|&at| !named(at)).collect();
                        if let Some(first) = missed.first() {
                            COUNTS[4].fetch_add(missed.len() as u64, Relaxed);
                            tracing::error!(
                                "LARP_OBJECT_WATCH: {} pages of the buffer object at {start:#x} (+{:#x}) were written \
                                 and the write watch did not name them, the first at +{first:#x}",
                                missed.len(),
                                object.len
                            );
                            changed = None;
                        }
                    }
                }
                if changed.is_none() {
                    // Some pages of the snapshot are new and were not sent.
                    cache.valid = false;
                }
                changed
            }
        };
        WRITTEN.set(written);
        if changed.is_some() {
            for (count, n) in COUNTS.iter().zip([1, object.len, bytes]) {
                count.fetch_add(n as u64, Relaxed);
            }
        }
        changed
    }
}

impl Snapshots {
    /// Title memory in `written` into `previous`; the end of the last page
    /// that differed. `None` if one cannot be read.
    fn patch(
        &mut self, written: &[(usize, usize)], mut read: impl FnMut(usize, &mut [u8]) -> bool,
    ) -> Option<usize> {
        let mut page = [0; PAGE];
        let mut end = 0;
        for &(from, to) in written {
            for at in (from..to).step_by(PAGE) {
                let to = to.min(at + PAGE);
                let now = &mut page[..to - at];
                if !read(at, now) {
                    return None;
                }
                let before = &mut self.previous[at..to];
                if *before != *now {
                    before.copy_from_slice(now);
                    end = to;
                }
            }
        }
        Some(end)
    }

    /// Where title memory differs from `previous`, by [`PAGE`].
    fn differing(&self, mut read: impl FnMut(usize, &mut [u8]) -> bool) -> Vec<usize> {
        let mut page = [0; PAGE];
        let len = self.previous.len();
        let differs = |&at: &usize| {
            let to = len.min(at + PAGE);
            let now = &mut page[..to - at];
            read(at, now) && self.previous[at..to] != *now
        };
        (0..len).step_by(PAGE).filter(differs).collect()
    }
}

/// The line, since the last one.
pub(super) fn line(frames: f64) {
    let [n, all, read, whole, missed] = COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64);
    if n + whole > 0.0 {
        tracing::info!(
            "buffer objects under an open write lock read by the write watch (LARP_OBJECT_WATCH) per frame: {:.1} \
             ({:.2} MB), of which written and read {:.3} MB; read whole all the same {:.1}; written pages the watch did \
             not name {missed} in all{}",
            n / frames,
            all / 1e6 / frames,
            read / 1e6 / frames,
            whole / frames,
            if mode() == Mode::Check { "" } else { " (not checked)" },
        );
    }
}

#[cfg(test)]
mod tests;
