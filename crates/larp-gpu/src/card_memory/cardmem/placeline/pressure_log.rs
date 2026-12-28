use super::{AtomicU64, OnceLock, PER_FRAME, Relaxed};

// Only latest_candidates is a gauge. Interval counts include repeated
// decisions about the same shadow. Only recent candidates reach these
// checks. A pending write counts only when the mover's write guard fires.
// Attempts count calls to place_move, whatever the reason for failure.
#[derive(Debug, Default, PartialEq, Eq)]
pub(super) struct Counts<T> {
    latest_candidates: T,
    passes: T,
    empty_passes: T,
    over_headroom: T,
    over_frame_only: T,
    unvisited_zero_headroom: T,
    unvisited_frame_cap: T,
    skipped_pending_write: T,
    attempts: T,
    failed_place: T,
    promoted_bytes: T,
}

pub(super) fn window() -> Option<&'static Counts<AtomicU64>> {
    static WINDOW: OnceLock<Option<Counts<AtomicU64>>> = OnceLock::new();
    WINDOW
        .get_or_init(|| std::env::var_os("LARP_LOG_STREAM_PRESSURE").is_some_and(|v| v == "1").then(Counts::default))
        .as_ref()
}

pub(super) struct Pass<'a> {
    window: &'a Counts<AtomicU64>,
    candidates: u64,
    over_headroom: u64,
    over_frame_only: u64,
    pub(super) skipped_pending_write: u64,
    attempts: u64,
    failed_place: u64,
}

impl Pass<'_> {
    pub(super) fn too_large(&mut self, bytes: u64, headroom: u64, moved: u64) {
        debug_assert!(bytes > headroom.min(PER_FRAME) - moved);
        // Count a request exceeding both limits against headroom. Only
        // the second group would fit if the frame cap were lifted.
        if bytes > headroom - moved {
            self.over_headroom += 1;
        } else {
            self.over_frame_only += 1;
        }
    }

    pub(super) fn attempted(&mut self, placed: bool) {
        self.attempts += 1;
        self.failed_place += u64::from(!placed);
    }

    pub(super) fn finish(self, headroom: u64, moved: u64) {
        // The loop stops at zero room, before reading the next span.
        // Report the stop condition without guessing which spans fit.
        // placement_room also returns zero when figures are unavailable.
        let checked =
            self.over_headroom + self.over_frame_only + self.skipped_pending_write + self.attempts;
        let unvisited = self.candidates - checked;
        if unvisited != 0 {
            if moved == headroom {
                self.window.unvisited_zero_headroom.fetch_add(unvisited, Relaxed);
            } else {
                debug_assert_eq!(moved, PER_FRAME);
                self.window.unvisited_frame_cap.fetch_add(unvisited, Relaxed);
            }
        }
        self.window.latest_candidates.store(self.candidates, Relaxed);
        self.window.passes.fetch_add(1, Relaxed);
        self.window.over_headroom.fetch_add(self.over_headroom, Relaxed);
        self.window.over_frame_only.fetch_add(self.over_frame_only, Relaxed);
        self.window.skipped_pending_write.fetch_add(self.skipped_pending_write, Relaxed);
        self.window.attempts.fetch_add(self.attempts, Relaxed);
        self.window.failed_place.fetch_add(self.failed_place, Relaxed);
        self.window.promoted_bytes.fetch_add(moved, Relaxed);
    }
}

impl Counts<AtomicU64> {
    pub(super) fn begin(&self, count: usize) -> Option<Pass<'_>> {
        if count == 0 {
            self.latest_candidates.store(0, Relaxed);
            self.passes.fetch_add(1, Relaxed);
            self.empty_passes.fetch_add(1, Relaxed);
            return None;
        }
        Some(Pass {
            window: self,
            candidates: count as u64,
            over_headroom: 0,
            over_frame_only: 0,
            skipped_pending_write: 0,
            attempts: 0,
            failed_place: 0,
        })
    }

    // A submission racing the report can straddle the interval boundary.
    // Drain each counter even when this interval ended with no candidates.
    fn take(&self) -> Counts<u64> {
        Counts {
            latest_candidates: self.latest_candidates.swap(0, Relaxed),
            passes: self.passes.swap(0, Relaxed),
            empty_passes: self.empty_passes.swap(0, Relaxed),
            over_headroom: self.over_headroom.swap(0, Relaxed),
            over_frame_only: self.over_frame_only.swap(0, Relaxed),
            unvisited_zero_headroom: self.unvisited_zero_headroom.swap(0, Relaxed),
            unvisited_frame_cap: self.unvisited_frame_cap.swap(0, Relaxed),
            skipped_pending_write: self.skipped_pending_write.swap(0, Relaxed),
            attempts: self.attempts.swap(0, Relaxed),
            failed_place: self.failed_place.swap(0, Relaxed),
            promoted_bytes: self.promoted_bytes.swap(0, Relaxed),
        }
    }
}

pub(in crate::card_memory::cardmem) fn summary() {
    let Some(window) = window() else { return };
    let counts = window.take();
    tracing::info!(
        latest_candidates = counts.latest_candidates,
        passes = counts.passes,
        empty_passes = counts.empty_passes,
        over_headroom = counts.over_headroom,
        over_frame_only = counts.over_frame_only,
        unvisited_zero_headroom = counts.unvisited_zero_headroom,
        unvisited_frame_cap = counts.unvisited_frame_cap,
        skipped_pending_write = counts.skipped_pending_write,
        attempts = counts.attempts,
        failed_place = counts.failed_place,
        promoted_bytes = counts.promoted_bytes,
        "card memory: shadow placement interval (repeat candidates included)"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn placement_distinguishes_zero_headroom_from_a_frame_only_skip() {
        let window = Counts::<AtomicU64>::default();
        window.begin(1).unwrap().finish(0, 0);
        assert_eq!(
            window.take(),
            Counts { latest_candidates: 1, passes: 1, unvisited_zero_headroom: 1, ..Counts::default() }
        );

        let headroom = 128 << 20;
        let mut pass = window.begin(1).unwrap();
        pass.too_large(65 << 20, headroom, 0);
        pass.finish(headroom, 0);
        assert_eq!(
            window.take(),
            Counts { latest_candidates: 1, passes: 1, over_frame_only: 1, ..Counts::default() }
        );
    }

    #[test]
    fn placement_counts_the_unvisited_tail_and_repeated_candidates() {
        let window = Counts::<AtomicU64>::default();
        let mut pass = window.begin(5).unwrap();
        pass.attempted(true);
        pass.too_large(64 << 20, 96 << 20, 32 << 20); // Fits remaining headroom exactly.
        pass.too_large(65 << 20, 96 << 20, 32 << 20); // Exceeds both remaining limits.
        pass.attempted(true);
        pass.finish(96 << 20, PER_FRAME); // One span never checked.

        let mut pass = window.begin(6).unwrap();
        pass.skipped_pending_write += 1;
        pass.attempted(false);
        pass.too_large(32 << 20, 16 << 20, 0);
        pass.attempted(true);
        pass.finish(16 << 20, 16 << 20); // Headroom exhausted first.
        assert_eq!(
            window.take(),
            Counts {
                latest_candidates: 6,
                passes: 2,
                over_headroom: 2,
                over_frame_only: 1,
                unvisited_zero_headroom: 2,
                unvisited_frame_cap: 1,
                skipped_pending_write: 1,
                attempts: 4,
                failed_place: 1,
                promoted_bytes: PER_FRAME + (16 << 20),
                ..Counts::default()
            }
        );
        assert_eq!(window.take(), Counts::default());
    }

    #[test]
    fn quiet_pass_clears_only_the_gauge_until_the_report() {
        let window = Counts::<AtomicU64>::default();
        window.begin(2).unwrap().finish(0, 0);
        assert!(window.begin(0).is_none());
        assert_eq!(
            window.take(),
            Counts { passes: 2, empty_passes: 1, unvisited_zero_headroom: 2, ..Counts::default() }
        );
        assert!(window.begin(0).is_none());
        assert_eq!(window.take(), Counts { passes: 1, empty_passes: 1, ..Counts::default() });
        assert_eq!(window.take(), Counts::default());
    }
}
