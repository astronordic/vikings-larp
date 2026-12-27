//! CPU and draw levers, each a runtime switch read once.
//!
//! Ported from larp-more-better v0.6.3 `crates/larp-gpu/src/w4.rs`
//! (GPL-3.0-or-later; Copyright (C) the larp-more-better contributors).
//!
//! - `LARP_W4_STAGE_ELIDE` (default on): a view table whose list still
//!   stands at a bind is not walked again (`crate::draw`, the standing
//!   check ahead of `State::stand`).
//! - `LARP_W4_PLACED_SRV_CACHE` (default on): a view of per-frame memory a
//!   recording thread creates again in its set keeps its staging slot
//!   (`crate::descriptor::stage`, `Mine::kept`).
//!
//! A lever is off only for `0`, `off`, `false` or `no`.

use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

const UNREAD: u8 = 0;
const OFF: u8 = 1;
const ON: u8 = 2;

struct Gate {
    var: &'static str,
    state: AtomicU8,
}

/// A default-on switch's value: off only when explicitly disabled.
fn flag_on_default_on(value: Option<&str>) -> bool {
    value.is_none_or(|value| !matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"))
}

impl Gate {
    const fn new(var: &'static str) -> Self {
        Self { var, state: AtomicU8::new(UNREAD) }
    }

    #[inline(always)]
    fn on(&self) -> bool {
        match self.state.load(Relaxed) {
            OFF => false,
            ON => true,
            _ => self.read(),
        }
    }

    #[cold]
    #[inline(never)]
    fn read(&self) -> bool {
        let on = flag_on_default_on(std::env::var(self.var).ok().as_deref());
        self.state.store(if on { ON } else { OFF }, Relaxed);
        if !on {
            tracing::info!(on, "perf: wave 4 lever ({})", self.var);
        }
        on
    }

    #[cfg(test)]
    fn set(&self, on: bool) -> bool {
        let was = self.on();
        self.state.store(if on { ON } else { OFF }, Relaxed);
        was
    }
}

static STAGE_ELIDE_GATE: Gate = Gate::new("LARP_W4_STAGE_ELIDE");
static PLACED_SRV_CACHE_GATE: Gate = Gate::new("LARP_W4_PLACED_SRV_CACHE");

#[inline(always)]
pub(crate) fn stage_elide() -> bool {
    STAGE_ELIDE_GATE.on()
}

#[cfg(test)]
pub(crate) fn set_stage_elide(on: bool) -> bool {
    STAGE_ELIDE_GATE.set(on)
}

#[inline(always)]
pub(crate) fn placed_srv_cache() -> bool {
    PLACED_SRV_CACHE_GATE.on()
}

#[cfg(test)]
pub(crate) fn set_placed_srv_cache(on: bool) -> bool {
    PLACED_SRV_CACHE_GATE.set(on)
}

/// Held by tests that flip the levers, so they do not race each other.
#[cfg(test)]
pub(crate) static TEST_GATE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_lever_is_on_unless_explicitly_disabled() {
        assert!(flag_on_default_on(None));
        for value in ["0", " FaLsE ", "\tOFF\n", "no"] {
            assert!(!flag_on_default_on(Some(value)), "{value:?}");
        }
        for value in ["1", "true", "on", "yes", "", "maybe"] {
            assert!(flag_on_default_on(Some(value)), "{value:?}");
        }
    }

    #[test]
    fn gates_read_their_registered_switches() {
        let names = [&STAGE_ELIDE_GATE, &PLACED_SRV_CACHE_GATE].map(|g| g.var);
        assert_eq!(
            names,
            ["LARP_W4_STAGE_ELIDE", "LARP_W4_PLACED_SRV_CACHE"]
        );
    }

    #[test]
    fn set_overrides_and_returns_the_previous_value() {
        let _guard = TEST_GATE_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let was = set_stage_elide(false);
        assert!(!stage_elide());
        assert!(!set_stage_elide(true));
        assert!(stage_elide());
        set_stage_elide(was);
    }
}
