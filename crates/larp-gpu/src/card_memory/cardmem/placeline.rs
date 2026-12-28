//! Revisit large read-only shadows that fell back to system memory
//! under the VRAM placement line or the shadow pools' caps.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use crate::askwhy::Who;
use crate::shadow::Shadow;

const PER_FRAME: u64 = 64 << 20;
const UNTRACKED: u64 = 0;
const SPILLED: u64 = 1;
const INELIGIBLE: u64 = u64::MAX;

pub(crate) fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::enabled_by_default("LARP_PLACE_MOVE"))
}

pub(crate) struct Mark(AtomicU64);

impl Mark {
    pub(crate) const fn new() -> Self {
        Self(AtomicU64::new(UNTRACKED))
    }

    pub(crate) fn spilled(&mut self) {
        if enabled() {
            *self.0.get_mut() = SPILLED;
        }
    }

    pub(crate) fn asked(&self, who: Who) {
        let state = self.0.load(Relaxed);
        if state == UNTRACKED || state == INELIGIBLE
            || matches!(who, Who::CopySource | Who::CopyDest | Who::Fill | Who::RtRange)
        {
            return;
        }
        let now = crate::frame::current() + 2;
        if state < now {
            // A recording thread may declare a write while another is
            // recording a read. INELIGIBLE must remain terminal.
            self.0.fetch_max(now, Relaxed);
        }
    }

    pub(crate) fn wrote(&self) {
        if self.0.load(Relaxed) != UNTRACKED {
            self.0.store(INELIGIBLE, Relaxed);
        }
    }

    pub(crate) fn promoted(&self) {
        self.0.store(INELIGIBLE, Relaxed);
    }

    fn eligible(&self) -> bool {
        !matches!(self.0.load(Relaxed), UNTRACKED | INELIGIBLE)
    }

    pub(crate) fn recent(&self, frame: u64) -> bool {
        let state = self.0.load(Relaxed);
        state > SPILLED && state != INELIGIBLE && state >= frame + 1
    }
}

static SPILLS: Mutex<Vec<Weak<Shadow>>> = Mutex::new(Vec::new());

/// No promotion before this frame: set [`HOLD_OFF_FRAMES`] past each frame
/// whose card sample says copies would be demoted again ([`hold_off`]).
static COOLDOWN_UNTIL: AtomicU64 = AtomicU64::new(0);
/// Frames promotion waits after the card was last over its budget, or over
/// its target two frames in a row.
const HOLD_OFF_FRAMES: u64 = 600;
/// Consecutive calm frames (no streaming pressure, room for copies, past
/// the hold-off) before promotion resumes.
const CALM_FRAMES: u64 = 60;

/// Holds promotion off for [`HOLD_OFF_FRAMES`] after `frame`, so copies
/// moved to the PC's memory under pressure are not promoted back and
/// demoted again in turn (VODKA v0.8.0 `note_demotion`, GPL-3.0-or-later).
pub(super) fn hold_off(frame: u64) {
    COOLDOWN_UNTIL.fetch_max(frame.saturating_add(HOLD_OFF_FRAMES), Relaxed);
}

/// The calm streak promotion waits for (VODKA v0.8.0 `cardmem/placeline.rs`,
/// GPL-3.0-or-later): the room once [`CALM_FRAMES`] consecutive frames had
/// no streaming pressure and room for copies, past the hold-off; none before.
#[derive(Default)]
struct Calm {
    last: u64,
    streak: u64,
}

impl Calm {
    fn room(&mut self, frame: u64, until: u64, pressure: u32, room: u64) -> u64 {
        if frame < until || pressure != 0 || room == 0 {
            self.streak = 0;
        } else if self.last != frame {
            self.streak = if self.last.checked_add(1) == Some(frame) && self.last >= until {
                self.streak.saturating_add(1)
            } else {
                1
            };
        }
        self.last = frame;
        if self.streak >= CALM_FRAMES { room } else { 0 }
    }
}

/// Called after a shadow is stored, with neither shadow table locked.
pub(crate) fn note(copy: &Arc<Shadow>) {
    // A recording thread may already have bound the copy after the table
    // was unlocked. Its frame stamp still identifies an eligible spill.
    if copy.place.eligible() {
        SPILLS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(copy));
    }
}

/// Called under the submission lock before planning any new flight.
pub(crate) fn mover() {
    if !enabled() {
        return;
    }
    static LAST: AtomicU64 = AtomicU64::new(u64::MAX);
    let frame = crate::frame::current();
    if LAST.swap(frame, Relaxed) == frame {
        return;
    }

    // Sample even without candidates, once per frame. Still prune expired
    // spills during pressure and the hold-off so their weak references drain.
    static CALM: Mutex<Calm> = Mutex::new(Calm { last: 0, streak: 0 });
    let until = COOLDOWN_UNTIL.load(Relaxed);
    let available = if frame < until { 0 } else { super::placement_room() };
    let headroom =
        CALM.lock().unwrap_or_else(|e| e.into_inner()).room(frame, until, super::pressure_level(), available);

    let candidates: Vec<_> = {
        let mut spills = SPILLS.lock().unwrap_or_else(|e| e.into_inner());
        let mut candidates = Vec::new();
        spills.retain(|weak| {
            let Some(copy) = weak.upgrade() else { return false };
            if copy.place.recent(frame) {
                candidates.push(copy);
                true
            } else {
                copy.place.eligible()
            }
        });
        candidates
    };
    #[cfg(feature = "diagnostics")]
    let mut pass = pressure_log::window().and_then(|window| window.begin(candidates.len()));
    if candidates.is_empty() {
        return;
    }

    let mut room = headroom.min(PER_FRAME);
    let mut moved = 0;
    for copy in candidates {
        if room == 0 {
            break;
        }
        let (start, len) = copy.span();
        let bytes = len.next_multiple_of(1 << 16);
        if bytes > room {
            #[cfg(feature = "diagnostics")]
            if let Some(p) = &mut pass {
                p.too_large(bytes, headroom, moved);
            }
            continue;
        }
        if crate::host::flights_write(start as usize, (start + len) as usize) || copy.writes_pending() {
            #[cfg(feature = "diagnostics")]
            if let Some(p) = &mut pass {
                p.skipped_pending_write += 1;
            }
            continue;
        }
        let placed = crate::shadow::place_move(&copy, bytes, frame);
        #[cfg(feature = "diagnostics")]
        if let Some(p) = &mut pass {
            p.attempted(placed);
        }
        if placed {
            room -= bytes;
            moved += bytes;
        }
    }
    #[cfg(feature = "diagnostics")]
    if let Some(p) = pass {
        p.finish(headroom, moved);
    }
    if moved != 0 {
        tracing::debug!(frame, mib = (moved as f64) / ((1 << 20) as f64), "card memory: promoted read-only shadows");
    }
}

#[cfg(feature = "diagnostics")]
pub(super) mod pressure_log;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_recent_read_only_bindings_are_candidates() {
        let frame = crate::frame::current();
        let mark = Mark(AtomicU64::new(SPILLED));
        mark.asked(Who::CopySource);
        assert!(!mark.recent(frame));
        mark.asked(Who::Vertex);
        assert!(mark.eligible());
        assert!(mark.recent(frame));
        assert!(mark.recent(frame + 1));
        assert!(!mark.recent(frame + 2));
        mark.wrote();
        mark.asked(Who::Index);
        assert!(!mark.recent(frame));
        assert!(!mark.eligible());
    }

    #[test]
    fn promotion_requires_cooldown_then_consecutive_calm_frames() {
        let mut calm = Calm::default();
        for frame in 1..60 {
            assert_eq!(calm.room(frame, 0, 0, 50), 0);
            assert_eq!(calm.room(frame, 0, 0, 50), 0);
        }
        assert_eq!(calm.room(60, 0, 0, 50), 50);
        for frame in 61..661 {
            assert_eq!(calm.room(frame, 661, 0, 50), 0);
        }
        for frame in 661..720 {
            assert_eq!(calm.room(frame, 661, 0, 50), 0);
        }
        assert_eq!(calm.room(720, 661, 0, 50), 50);
        assert_eq!(calm.room(721, 661, 1, 50), 0);
        assert_eq!(calm.room(722, 661, 0, 50), 0);
        assert_eq!(calm.room(723, 661, 0, 0), 0);
        assert_eq!(calm.streak, 0);
        for frame in 724..783 {
            assert_eq!(calm.room(frame, 661, 0, 50), 0);
        }
        assert_eq!(calm.room(784, 661, 0, 50), 0);
        assert_eq!(calm.streak, 1);
    }
}
