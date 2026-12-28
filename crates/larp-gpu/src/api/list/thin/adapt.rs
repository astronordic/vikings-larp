//! `LARP_DEFER_LISTS=auto`: whether threads of ours translate the lists
//! written down, chosen by trying both while the title runs.
//!
//! Why: testers' A/Bs of the deferral (larpcity/larp#2837) split by machine.
//! Where cores sit idle (an 18-core Xeon, 12- and 16-core Ryzens,
//! X3D parts) our threads take the translation off the title's
//! render workers and frames are 12-24% shorter. Where the title already
//! keeps the cores busy (a 5700G, a 5900X with an RTX 4090),
//! our threads compete with the title's, the submission waits for a list a
//! descheduled thread of ours holds, and frames come long and short in turn.
//! Neither core counts nor cache sizes told the two apart beforehand; the
//! frames themselves do.
//!
//! How: the lists are always written down (`thin`); what changes is who
//! translates a chunk handed over. Deferring, threads of ours do; not, the
//! title's thread that recorded it does, at once, as before the deferral
//! (`Front::hand_over`). The switch takes effect at the next chunk, keeps
//! the chunks of a list in order (a list already with a thread of ours
//! stays with it) and needs no other change to a list.
//!
//! [`Adapt`] tries each way for a [`WINDOW`] in turn, [`PAIRS`] times, then
//! keeps the faster for [`HOLD`] and tries again ([`RETRY`] after a trial
//! that could compare too few pairs). A window is scored by its
//! mean frame time, plus half the mean change from one frame to the next
//! (uneven frames count against a way even when the mean is shorter), plus a
//! quarter of how far its longest frame lies above the mean (a way that
//! hitches loses though its mean is shorter: the window's longest of ~30-60
//! frames is its p97-p98). Only
//! neighbouring windows of a like load are compared (draws a frame within
//! [`LIKE_DRAWS`]), as the title's load moves with the camera. Deferring is
//! kept only if it wins by [`MARGIN`] in most pairs; a tie keeps the title's
//! threads, which costs less processor time.

use std::time::{Duration, Instant};

/// How long each way is tried at a time.
pub(super) const WINDOW: Duration = Duration::from_millis(1000);
/// What of a window is not counted: lists recorded before the switch are
/// still being submitted.
const SETTLE: Duration = Duration::from_millis(200);
/// Windows of each way per trial.
pub(super) const PAIRS: usize = 6;
/// How long the better way is kept before the next trial.
pub(super) const HOLD: Duration = Duration::from_secs(60);
/// After a trial that could compare too few pairs (menus, a loading screen),
/// how long until the next: not [`HOLD`], which kept the title's threads for
/// the first ~33 s in the world after every start (JokieDev on #3863, -12%).
pub(super) const RETRY: Duration = Duration::from_secs(5);
/// Minimum time a valid verdict is held before a large scene-load shift
/// (e.g., entering Downtown VC from an interior) may trigger an early re-trial.
pub(super) const MIN_HOLD: Duration = Duration::from_secs(10);
/// Relative draw-count factor that counts as a major scene shift during [`Keeping`].
const SHIFT_FACTOR: f64 = 2.0;
/// Consecutive 1 s windows shifted past [`SHIFT_FACTOR`] before re-trying early.
const SHIFT_WINDOWS: u32 = 2;
/// Neighbouring windows are compared only if their draws a frame are within
/// this share of each other.
const LIKE_DRAWS: f64 = 0.20;
/// Below this many draws a frame (menus, loading screens) a window says
/// nothing about the world and is not counted.
const FEW_DRAWS: f64 = 500.0;
/// The share by which deferring must score better in a pair to count as a
/// win.
const MARGIN: f64 = 0.03;
/// The weight of the frame-to-frame change in a window's score.
const UNEVEN: f64 = 0.5;
/// The weight of the longest frame's distance above the mean.
const TAIL: f64 = 0.25;

/// A window's frames.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Window {
    frames: u32,
    /// Sum of the frame times, ms.
    ms: f64,
    /// Sum of the changes from one frame time to the next, ms.
    steps: f64,
    steps_n: u32,
    draws: f64,
    /// The longest frame, ms.
    worst: f64,
}

impl Window {
    fn add(&mut self, ms: f64, step: Option<f64>, draws: f64) {
        self.frames += 1;
        self.ms += ms;
        self.worst = self.worst.max(ms);
        self.draws += draws;
        if let Some(step) = step {
            self.steps += step;
            self.steps_n += 1;
        }
    }

    fn draws(&self) -> f64 {
        self.draws / f64::from(self.frames.max(1))
    }

    /// Mean frame time, plus [`UNEVEN`] times the mean change from one frame
    /// to the next, plus [`TAIL`] times the longest frame's distance above the
    /// mean, ms; `None` if the window says nothing.
    fn score(&self) -> Option<f64> {
        if self.frames < 3 || self.draws() < FEW_DRAWS {
            return None;
        }
        let mean = self.ms / f64::from(self.frames);
        let uneven = if self.steps_n > 0 { self.steps / f64::from(self.steps_n) } else { 0.0 };
        Some(mean + UNEVEN * uneven + TAIL * (self.worst - mean).max(0.0))
    }
}

/// What a trial found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Verdict {
    pub(super) defer: bool,
    /// Pairs compared, and of them those deferring won.
    pub(super) pairs: usize,
    pub(super) wins: usize,
    /// Median over the pairs of the score with our threads over the score
    /// without (below 1: deferring better).
    pub(super) ratio: f64,
}

/// Decides from pairs of (deferring, not) windows.
#[cfg(test)]
pub(super) fn verdict(pairs: &[(Window, Window)]) -> Verdict {
    verdict_with_draws(pairs).0
}

fn verdict_with_draws(pairs: &[(Window, Window)]) -> (Verdict, Option<f64>) {
    let mut ratios = smallvec::SmallVec::<[f64; PAIRS]>::new();
    let mut wins = 0;
    let mut draw_sum = 0.0;
    for (on, off) in pairs {
        let (Some(a), Some(b)) = (on.score(), off.score()) else {
            continue;
        };
        let (da, db) = (on.draws(), off.draws());
        if (da - db).abs() <= LIKE_DRAWS * da.max(db) {
            let ratio = a / b;
            wins += usize::from(ratio < 1.0 - MARGIN);
            ratios.push(ratio);
            draw_sum += 0.5 * (da + db);
        }
    }
    ratios.sort_unstable_by(f64::total_cmp);
    let n = ratios.len();
    let ratio = if n == 0 { 1.0 } else if n % 2 == 1 { ratios[n / 2] } else { (ratios[n / 2 - 1] + ratios[n / 2]) / 2.0 };
    // Most pairs, and at least half the trial's (a trial of few usable
    // pairs keeps the title's threads).
    let defer = n * 2 >= PAIRS && wins * 2 > n && ratio < 1.0 - MARGIN;
    let mean_draws = (n * 2 >= PAIRS).then(|| draw_sum / n as f64);
    (Verdict { defer, pairs: n, wins, ratio }, mean_draws)
}

#[derive(Debug)]
enum Phase {
    /// Trying: the window under way, deferring or not, and the windows so
    /// far (deferring's waits for its pair).
    Trying { since: Instant, defer: bool, window: Window, waiting: Option<Window>, pairs: Vec<(Window, Window)> },
    /// Keeping a way until `until`, re-trying early if scene load shifts past
    /// [`SHIFT_FACTOR`] for [`SHIFT_WINDOWS`] consecutive windows after [`MIN_HOLD`].
    Keeping {
        started: Instant,
        until: Instant,
        baseline_draws: Option<f64>,
        sample_since: Instant,
        sample_draws: f64,
        sample_frames: u32,
        shifted_windows: u32,
    },
}

/// The controller: told of each presented frame, says which way to
/// translate.
#[derive(Debug)]
pub(super) struct Adapt {
    defer: bool,
    phase: Phase,
    last: Option<Instant>,
    last_ms: Option<f64>,
    drawn: Option<u64>,
}

impl Adapt {
    /// Starts trying at `now`, deferring first.
    pub(super) fn new(now: Instant) -> Self {
        Adapt {
            defer: true,
            phase: Phase::Trying { since: now, defer: true, window: Window::default(), waiting: None, pairs: Vec::new() },
            last: None,
            last_ms: None,
            drawn: None,
        }
    }

    /// Whether threads of ours translate now.
    pub(super) fn defer(&self) -> bool {
        self.defer
    }

    /// A frame presented at `now`, with `drawn` draws counted so far. A
    /// verdict when a trial ends.
    pub(super) fn frame(&mut self, now: Instant, drawn: u64) -> Option<Verdict> {
        let ms = self.last.map(|l| now.saturating_duration_since(l).as_secs_f64() * 1000.0);
        let draws = self.drawn.map(|d| drawn.saturating_sub(d) as f64);
        let step = match (ms, self.last_ms) {
            (Some(a), Some(b)) => Some((a - b).abs()),
            _ => None,
        };
        self.last = Some(now);
        self.last_ms = ms;
        self.drawn = Some(drawn);
        match &mut self.phase {
            Phase::Keeping {
                started,
                until,
                baseline_draws,
                sample_since,
                sample_draws,
                sample_frames,
                shifted_windows,
            } => {
                let mut retry = now >= *until;
                if !retry
                    && let Some(base) = *baseline_draws
                    && now.saturating_duration_since(*started) >= MIN_HOLD
                {
                    if let Some(d) = draws {
                        *sample_draws += d;
                        *sample_frames += 1;
                    }
                    if now.saturating_duration_since(*sample_since) >= WINDOW {
                        if *sample_frames >= 3 {
                            let cur = *sample_draws / f64::from(*sample_frames);
                            let shifted = cur >= FEW_DRAWS
                                && (cur >= base * SHIFT_FACTOR || base >= cur * SHIFT_FACTOR);
                            if shifted {
                                *shifted_windows += 1;
                                retry = *shifted_windows >= SHIFT_WINDOWS;
                            } else {
                                *shifted_windows = 0;
                            }
                        }
                        *sample_since = now;
                        *sample_draws = 0.0;
                        *sample_frames = 0;
                    }
                }
                if retry {
                    self.defer = true;
                    self.last_ms = None;
                    self.phase = Phase::Trying {
                        since: now,
                        defer: true,
                        window: Window::default(),
                        waiting: None,
                        pairs: Vec::new(),
                    };
                }
                None
            }
            Phase::Trying { since, defer, window, waiting, pairs } => {
                let into = now.saturating_duration_since(*since);
                if let (Some(ms), Some(draws)) = (ms, draws)
                    && into >= SETTLE
                {
                    window.add(ms, step, draws);
                }
                if into < WINDOW {
                    return None;
                }
                let done = std::mem::take(window);
                if *defer {
                    *waiting = Some(done);
                } else if let Some(on) = waiting.take() {
                    pairs.push((on, done));
                }
                *defer = !*defer;
                *since = now;
                self.defer = *defer;
                // Do not compare the first counted frame after switching against a
                // pre-switch frame if a hitch spanned the SETTLE period.
                self.last_ms = None;
                if pairs.len() < PAIRS {
                    return None;
                }
                let (v, baseline_draws) = verdict_with_draws(pairs);
                self.defer = v.defer;
                let next = if v.pairs * 2 < PAIRS { RETRY } else { HOLD };
                self.phase = Phase::Keeping {
                    started: now,
                    until: now + next,
                    baseline_draws,
                    sample_since: now,
                    sample_draws: 0.0,
                    sample_frames: 0,
                    shifted_windows: 0,
                };
                Some(v)
            }
        }
    }
}

#[cfg(test)]
mod tests;
