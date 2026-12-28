//! Whole-refresh VSync and bounded DXGI flip draining.
//! Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use std::time::Duration;

use windows::Win32::Graphics::Dxgi::{DXGI_FRAME_STATISTICS, IDXGISwapChain3};

use crate::pacing::Refresh;

const NS_PER_S: u128 = 1_000_000_000;
const MOST_VBLANKS: u128 = 4;
const TOLERANCE_ONE_IN: u128 = 200;
const HOLD_LEAD_PER_MILLE: u128 = 1;
const MOST_AHEAD: u32 = 1;
const MOST_QUEUED: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Presenting {
    pub vsync: bool,
    pub tearing: bool,
    pub generating: bool,
    pub warping: bool,
    pub cap_pacing: bool,
}

impl Presenting {
    fn engaged(self) -> bool {
        self.vsync && !self.tearing && !self.generating && !self.warping && self.cap_pacing
    }
}

fn per_frame(refresh: Refresh, interval: Duration) -> u32 {
    if refresh.den == 0 || refresh.num <= refresh.den {
        return 1;
    }
    let frame = u128::from(refresh.num) * interval.as_nanos();
    let vblank = u128::from(refresh.den) * NS_PER_S;
    let vblanks = (frame + vblank / 2) / vblank;
    if !(2..=MOST_VBLANKS).contains(&vblanks)
        || frame.abs_diff(vblanks * vblank) * TOLERANCE_ONE_IN > vblanks * vblank
    {
        return 1;
    }
    vblanks as u32
}

pub(super) fn hold_period(refresh: Refresh, vblanks: u32) -> Duration {
    let ns =
        u128::from(vblanks) * u128::from(refresh.den) * NS_PER_S * (1000 - HOLD_LEAD_PER_MILLE)
            / (u128::from(refresh.num.max(1)) * 1000);
    Duration::from_nanos(u64::try_from(ns).unwrap_or(u64::MAX))
}

pub(super) fn held(
    presenting: Presenting,
    refresh: impl FnOnce() -> Option<Refresh>,
    interval: impl FnOnce() -> Duration,
) -> Option<(u32, Refresh)> {
    if !presenting.engaged() {
        return None;
    }
    let refresh = refresh()?;
    let vblanks = per_frame(refresh, interval());
    (vblanks > 1).then_some((vblanks, refresh))
}

pub(super) fn effective_sync(base: u32, vblanks: u32) -> u32 {
    base.saturating_mul(vblanks).min(MOST_VBLANKS as u32)
}

/// Compute both sides of a hold together. A None clock period releases
/// any previous override, including on the first generated frame.
pub(super) fn for_present(
    presenting: Presenting,
    refresh: impl FnOnce() -> Option<Refresh>,
    interval: impl FnOnce() -> Duration,
) -> (u32, Option<Duration>) {
    let mut cap = Duration::ZERO;
    let hold = held(presenting, refresh, || {
        cap = interval();
        cap
    });
    let count = hold.map_or(1, |(k, _)| k);
    say(count, hold.map(|(_, r)| r), cap);
    (count, hold.map(|(k, r)| hold_period(r, k)))
}

/// After Present, let the previous flip reach the screen. Disjoint or
/// unavailable statistics must never force a wait.
pub(super) fn drain_swap_chain(chain: &IDXGISwapChain3, vblanks: u32) -> u32 {
    let mut output = None;
    // SAFETY: the chain and its output stay alive through the synchronous
    // queries. DXGI writes into a local statistics structure.
    unsafe {
        drain_flips(
            vblanks,
            || {
                let presents = chain.GetLastPresentCount().ok()?;
                let mut stats = DXGI_FRAME_STATISTICS::default();
                chain.GetFrameStatistics(&mut stats).ok()?;
                Some(presents.wrapping_sub(stats.PresentCount))
            },
            || {
                output
                    .get_or_insert_with(|| chain.GetContainingOutput().ok())
                    .as_ref()
                    .is_some_and(|out| out.WaitForVBlank().is_ok())
            },
        )
    }
}

pub(super) fn drain_flips(
    vblanks: u32,
    mut queued: impl FnMut() -> Option<u32>,
    mut wait_vblank: impl FnMut() -> bool,
) -> u32 {
    let mut waited = 0;
    while (2..=MOST_VBLANKS as u32).contains(&vblanks)
        && waited < vblanks
        && queued().is_some_and(|flips| (MOST_AHEAD + 1..=MOST_QUEUED).contains(&flips))
        && wait_vblank()
    {
        waited += 1;
    }
    waited
}

pub(super) fn say(vblanks: u32, refresh: Option<Refresh>, interval: Duration) {
    static SAID: AtomicU32 = AtomicU32::new(1);
    if SAID.swap(vblanks, Relaxed) != vblanks {
        tracing::info!(
            sync_interval = vblanks,
            refresh_num = refresh.map_or(0, |r| r.num),
            refresh_den = refresh.map_or(0, |r| r.den),
            frame_interval_us = interval.as_micros() as u64,
            "presents: vsync holds each frame for {vblanks} refreshes"
        );
    }
}

#[cfg(test)]
mod tests;
