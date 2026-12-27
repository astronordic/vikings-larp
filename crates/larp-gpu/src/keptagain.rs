//! SLRU/2Q kept-mip protection for cards under 10 GiB (`LARP_KEPT_AGAIN`),
//! ported from larp-more-better v0.6.3 (GPL-3.0-or-later).
//!
//! The kept store of streamed mips (`crate::mips`) drops its oldest first.
//! On a small card a drive loop larger than the store (a 6-7 hour night
//! session circling the same districts) misses every ask of the cycle: each
//! texture is dropped just before it comes round again. A texture asked for
//! again within [`AGAIN_MS`] of its drop is protected (a second, "protected"
//! segment as in SLRU/2Q) while it is used at least every [`PROTECT_MS`], at
//! most [`PROTECTED_SHARE`] of the store: when it comes up to be dropped it
//! is kept as if new and the next one goes.
//!
//! Only cards with less than 10 GiB of dedicated memory need it; on larger
//! cards (a 16 GB RTX 4080) [`on`] is false and the guard costs nothing.
//! `LARP_KEPT_AGAIN=0` turns it off.
use std::collections::HashMap;

pub(crate) type Key = (u32, u32, u32);

const AGAIN_MS: u64 = 60_000;
const PROTECT_MS: u64 = 300_000;
pub(crate) const PROTECTED_SHARE: (usize, usize) = (3, 4);
const MOST_NAMES: usize = 65_536;

/// Cards with less dedicated memory than this compact their textures and
/// may thrash the kept store.
const PROTECT_UNDER: u64 = 10 << 30;

/// The card's dedicated memory, once the host device exists.
fn card_vram() -> Option<u64> {
    crate::host::host().map(|h| h.adapter_memory()).filter(|&m| m != 0)
}

/// Whether a card of `dedicated` bytes is small enough to need the guard.
fn small_card(dedicated: u64) -> bool {
    dedicated != 0 && dedicated < PROTECT_UNDER
}

/// Whether the guard is on: a card under 10 GiB and `LARP_KEPT_AGAIN` not
/// `0`. Decided once the card is known (false before).
pub(crate) fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if let Some(&on) = ON.get() {
        return on;
    }
    let Some(dedicated) = card_vram() else { return false };
    *ON.get_or_init(|| {
        let on = wanted(std::env::var("LARP_KEPT_AGAIN").ok().as_deref(), dedicated);
        if on {
            tracing::info!(
                "LARP_KEPT_AGAIN=1: a kept texture asked for again within {} s of its drop is protected while it is used \
                 at least every {} s (at most {} of {} of the kept textures): when it comes up to be dropped it is kept \
                 as if new and the next one goes",
                AGAIN_MS / 1000,
                PROTECT_MS / 1000,
                PROTECTED_SHARE.0,
                PROTECTED_SHARE.1
            );
        } else if small_card(dedicated) {
            tracing::info!("LARP_KEPT_AGAIN=0: SLRU/2Q kept-mip protection disabled (FIFO/LRU)");
        }
        on
    })
}

fn wanted(var: Option<&str>, dedicated: u64) -> bool {
    small_card(dedicated) && !var.is_some_and(|v| matches!(v.trim(), "0" | "off" | "OFF" | "false"))
}

pub(crate) fn now_ms() -> u64 {
    static T0: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    T0.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

#[derive(Default)]
pub(crate) struct Guard {
    dropped: HashMap<Key, u64>,
    protected: HashMap<Key, u64>,
    forced: Option<bool>,
}

impl Guard {
    #[cfg(test)]
    pub(crate) fn forced(on: bool) -> Self {
        Self { forced: Some(on), ..Self::default() }
    }

    pub(crate) fn active(&self) -> bool {
        self.forced.unwrap_or_else(on)
    }

    pub(crate) fn dropped(&mut self, name: Key, now: u64) {
        self.protected.remove(&name);
        if self.dropped.len() >= MOST_NAMES {
            prune(&mut self.dropped, |&at| at);
        }
        self.dropped.insert(name, now);
    }

    pub(crate) fn asked(&mut self, name: Key, now: u64, limit: usize) {
        let Some(at) = self.dropped.remove(&name) else { return };
        if now.saturating_sub(at) > AGAIN_MS {
            return;
        }
        if self.protected.len() >= limit {
            self.protected.retain(|_, &mut last| now.saturating_sub(last) <= PROTECT_MS);
        }
        if self.protected.len() < limit.min(MOST_NAMES) {
            self.protected.insert(name, now);
        }
    }

    pub(crate) fn found(&mut self, name: Key, now: u64) {
        if let Some(last) = self.protected.get_mut(&name) {
            *last = now;
        }
    }

    pub(crate) fn pass_over(&mut self, name: Key, now: u64) -> bool {
        let Some(&last) = self.protected.get(&name) else { return false };
        if now.saturating_sub(last) > PROTECT_MS {
            self.protected.remove(&name);
            return false;
        }
        true
    }

    #[cfg(test)]
    pub(crate) fn holding(&self) -> usize {
        self.protected.len()
    }
}

pub(crate) fn limit(kept: usize) -> usize {
    kept * PROTECTED_SHARE.0 / PROTECTED_SHARE.1
}

fn prune<V>(map: &mut HashMap<Key, V>, at: impl Fn(&V) -> u64) {
    let mut times: Vec<u64> = map.values().map(&at).collect();
    let mid = times.len() / 2;
    let (_, &mut cut, _) = times.select_nth_unstable(mid);
    let before = map.len();
    map.retain(|_, v| at(v) >= cut);
    if map.len() == before {
        map.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: Key = (1, 2, 0);
    const B: Key = (3, 4, 1);

    #[test]
    fn a_texture_asked_again_soon_is_protected_while_used() {
        let mut g = Guard::default();
        g.dropped(A, 1_000);
        g.asked(A, 5_000, 10);
        assert_eq!(g.holding(), 1);
        assert!(g.pass_over(A, 6_000));
        assert!(g.pass_over(A, 7_000), "protected, not a one-time chance");
        g.found(A, 100_000);
        assert!(g.pass_over(A, 100_000 + PROTECT_MS));
        assert!(!g.pass_over(A, 100_001 + PROTECT_MS));
        assert_eq!(g.holding(), 0);
    }

    #[test]
    fn a_late_re_ask_or_one_never_dropped_earns_nothing() {
        let mut g = Guard::default();
        g.dropped(A, 0);
        g.asked(A, AGAIN_MS + 1, 10);
        assert!(!g.pass_over(A, AGAIN_MS + 2));
        g.asked(B, 10, 10);
        assert!(!g.pass_over(B, 11));
    }

    #[test]
    fn the_protected_names_are_bounded_and_a_drop_ends_protection() {
        let mut g = Guard::default();
        for i in 0..5u32 {
            g.dropped((i, 0, 0), 0);
            g.asked((i, 0, 0), 10, 3);
        }
        assert_eq!(g.holding(), 3);
        assert!(!g.pass_over((4, 0, 0), 20), "past the limit: not protected");
        g.dropped((0, 0, 0), 30);
        assert_eq!(g.holding(), 2);
        assert_eq!(limit(4), 3);
        assert_eq!(limit(1), 0);
    }

    #[test]
    fn a_cycle_larger_than_the_cache_keeps_its_protected_part() {
        fn run(protect: bool) -> (u64, u64) {
            let mut g = Guard::default();
            let mut kept: std::collections::VecDeque<Key> = std::collections::VecDeque::new();
            let (mut misses, mut asks) = (0u64, 0u64);
            let mut now = 0;
            for _round in 0..50 {
                for i in 0..6u32 {
                    now += 100;
                    let k = (i, 0, 0);
                    asks += 1;
                    if let Some(p) = kept.iter().position(|&x| x == k) {
                        kept.remove(p);
                        g.found(k, now);
                    } else {
                        misses += 1;
                        g.asked(k, now, limit(4));
                    }
                    kept.push_back(k);
                    let mut passes = 0;
                    while kept.len() > 4 {
                        let oldest = kept.pop_front().unwrap();
                        if protect && passes < kept.len() + 1 && g.pass_over(oldest, now) {
                            kept.push_back(oldest);
                            passes += 1;
                            continue;
                        }
                        g.dropped(oldest, now);
                    }
                }
            }
            (misses, asks)
        }
        let (lru, asks) = run(false);
        let (guarded, _) = run(true);
        assert_eq!(lru, asks, "oldest first misses every ask of a cycle past the cache");
        assert!(guarded * 10 < lru * 6, "protection keeps part of the cycle: {guarded} of {asks} missed");
    }

    #[test]
    fn only_a_card_under_ten_gib_protects_and_zero_turns_it_off() {
        assert!(!wanted(None, 32 << 30));
        assert!(!wanted(None, 10 << 30));
        assert!(!wanted(Some("1"), 24 << 30));
        assert!(!wanted(None, 0));
        assert!(wanted(None, (10 << 30) - 1));
        assert!(wanted(Some("1"), 6 << 30));
        assert!(!wanted(Some("0"), 6 << 30));
        assert!(!wanted(Some(" 0 "), 8 << 30));
        assert!(!wanted(Some("off"), 8 << 30));
        assert!(wanted(None, 8 << 30), "an 8 GB card protects by default");
        assert!(!wanted(None, 16 << 30), "zero cost on a 16 GB card");
    }

    #[test]
    fn the_table_is_pruned_to_its_newer_half() {
        let mut m: HashMap<Key, u64> = (0..10u32).map(|i| ((i, 0, 0), u64::from(i))).collect();
        prune(&mut m, |&at| at);
        assert_eq!(m.len(), 5);
        assert!(m.values().all(|&at| at > 4));
    }
}
