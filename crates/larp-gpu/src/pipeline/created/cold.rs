use crate::host::FastMap;
use std::sync::OnceLock;

use super::Key;

/// Seconds without a draw before a pipeline may be let go. The title's
/// day lasts 48 minutes: short of memory, but within the budget, most of
/// a night's are kept through the day.
pub(crate) const COLD_AFTER_S: u64 = 1200;
/// [`COLD_AFTER_S`] while the card is past its budget, where the system
/// moves the title's own memory out instead. Far past a scene that comes
/// back every minute or two: each one drawn again costs a first bind.
pub(crate) const OVER_COLD_AFTER_S: u64 = 300;
/// The least `LARP_COLD_PSO_AFTER_S` honoured: below it a pipeline a
/// scene draws every few minutes would be made again each time.
pub(crate) const LEAST_AFTER_S: u64 = 30;
/// The most a sweep lets go. The next one waits until these are gone and
/// made again, half a minute and more.
pub(crate) const SWEEP_MOST: usize = 512;
/// The least time between two sweeps that look, in microseconds.
pub(crate) const SWEEP_EVERY_US: u64 = 1_000_000;

/// When cold pipelines are let go (`LARP_COLD_PSO_EVICT`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum When {
    Never,
    /// While the card's memory is short.
    Short,
    /// At every sweep, all there are: what the driver gives back can be
    /// read off a card with room.
    Always,
}

/// `LARP_COLD_PSO_EVICT` as `setting`: [`When::Never`] without one and for
/// `0`/`off`/`false`/`no`, [`When::Always`] for `always`, else
/// [`When::Short`].
///
/// Nothing is let go by itself on any card: it gives no memory back and
/// costs stutters. A drive of 1.5 km with a card held to 8 GB, and those
/// not drawn for a minute let go: 723 pipelines gone and as much of the
/// card in use as without (the driver keeps what it has), and 46 of them
/// wanted by a draw before they were made again: 9 frames above 45 ms and
/// up to 101, against 2 and 53.
pub(crate) fn when_from(setting: Option<&str>) -> When {
    match setting.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "0" | "off" | "false" | "no") => When::Never,
        Some("always") => When::Always,
        _ => When::Short,
    }
}

/// [`when_from`] with the run's `LARP_COLD_PSO_EVICT`.
pub(crate) fn when() -> When {
    // The unit tests follow what is let go, whatever the default.
    if cfg!(test) {
        return When::Short;
    }
    static WHEN: OnceLock<When> = OnceLock::new();
    *WHEN.get_or_init(|| {
        let asked = std::env::var("LARP_COLD_PSO_EVICT").ok();
        let when = when_from(asked.as_deref());
        tracing::info!(
            ?when,
            after_s = after_us(false) / 1_000_000,
            past_the_budget_after_s = after_us(true) / 1_000_000,
            "pipelines: those not drawn for minutes are let go while the card's memory is short, and made again \
             in the background (LARP_COLD_PSO_EVICT, LARP_COLD_PSO_AFTER_S)"
        );
        when
    })
}

/// Whether cold pipelines may be let go at all.
pub(crate) fn enabled() -> bool {
    when() != When::Never
}

/// The microseconds without a draw after which a pipeline may be let
/// go, by `LARP_COLD_PSO_AFTER_S` as `setting` (whole seconds, at least
/// [`LEAST_AFTER_S`]) or the default, with the card past its budget
/// (`over`) or not.
pub(crate) fn after_us_from(setting: Option<&str>, over: bool) -> u64 {
    let default = if over { OVER_COLD_AFTER_S } else { COLD_AFTER_S };
    let seconds = setting.and_then(|v| v.trim().parse::<u64>().ok()).map_or(default, |s| s.max(LEAST_AFTER_S));
    seconds.saturating_mul(1_000_000)
}

/// [`after_us_from`] with the run's `LARP_COLD_PSO_AFTER_S`.
pub(crate) fn after_us(over: bool) -> u64 {
    static SETTING: OnceLock<Option<String>> = OnceLock::new();
    after_us_from(SETTING.get_or_init(|| std::env::var("LARP_COLD_PSO_AFTER_S").ok()).as_deref(), over)
}

/// The tracked pipelines by key (module comment): the handle and its
/// last draw.
pub(crate) struct Cold<H> {
    entries: FastMap<Key, (H, u64)>,
    candidates: Vec<(u64, Key)>,
    swept_us: Option<u64>,
}

impl<H> Default for Cold<H> {
    fn default() -> Self {
        Self { entries: FastMap::default(), candidates: Vec::new(), swept_us: None }
    }
}

impl<H> Cold<H> {
    /// The pipeline `key` was made (or bound first) at `now_us`, which
    /// counts as a draw. A make again replaces the old.
    pub(crate) fn made(&mut self, key: &str, handle: H, now_us: u64) -> Option<H> {
        self.entries.insert(Key::of(key), (handle, now_us)).map(|(h, _)| h)
    }

    /// A draw bound `key` at `now_us`.
    pub(crate) fn drawn(&mut self, key: &str, now_us: u64) {
        if let Some((_, last)) = self.entries.get_mut(&Key::of(key)) {
            *last = (*last).max(now_us);
        }
    }

    /// How many pipelines are tracked.
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    /// One sweep at `now_us` (module comment): with `wanted` false (no
    /// memory pressure) nothing is looked at; else those not drawn for
    /// more than `after_us` go, oldest first, `most` of them at most.
    /// Each pipeline let go goes to `retire`, which must hold it until
    /// the card is done with it.
    pub(crate) fn sweep(
        &mut self, now_us: u64, after_us: u64, most: usize, wanted: bool, mut retire: impl FnMut(H),
    ) -> usize {
        if !wanted || self.swept_us.is_some_and(|at| now_us.saturating_sub(at) < SWEEP_EVERY_US) {
            return 0;
        }
        self.swept_us = Some(now_us);
        // Keep at most two batches of scratch even if an entire scene
        // goes cold together. Reuse it on subsequent pressure ticks.
        let cold = &mut self.candidates;
        cold.clear();
        for (&key, &(_, last)) in &self.entries {
            if now_us.saturating_sub(last) > after_us {
                cold.push((last, key));
                if cold.len() == 2 * SWEEP_MOST {
                    cold.select_nth_unstable_by_key(SWEEP_MOST, |&(last_us, _)| last_us);
                    cold.truncate(SWEEP_MOST);
                }
            }
        }
        // The oldest first: only their last draws order them.
        if cold.len() > most {
            cold.select_nth_unstable_by_key(most, |&(last_us, _)| last_us);
            cold.truncate(most);
        }
        for &(_, key) in cold.iter() {
            if let Some((handle, _)) = self.entries.remove(&key) {
                retire(handle);
            }
        }
        cold.len()
    }
}
