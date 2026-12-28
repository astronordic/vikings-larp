use super::*;

const NTSC_60: Refresh = Refresh {
    num: 60_000,
    den: 1001,
};

fn fps(fps: u64) -> Duration {
    Duration::from_micros((1_000_000 + fps / 2) / fps)
}

fn on() -> Presenting {
    Presenting {
        vsync: true,
        tearing: false,
        generating: false,
        warping: false,
        cap_pacing: true,
    }
}

fn vblanks(presenting: Presenting, refresh: Option<Refresh>, interval: Duration) -> u32 {
    held(presenting, || refresh, || interval).map_or(1, |(k, _)| k)
}

#[test]
fn a_cap_that_divides_the_refresh_is_held_for_that_many_vblanks() {
    assert_eq!(vblanks(on(), Some(Refresh::hz(60)), fps(30)), 2);
    assert_eq!(vblanks(on(), Some(NTSC_60), fps(30)), 2);
    assert_eq!(vblanks(on(), Some(Refresh::hz(120)), fps(60)), 2);
    assert_eq!(vblanks(on(), Some(Refresh::hz(120)), fps(40)), 3);
    assert_eq!(vblanks(on(), Some(Refresh::hz(120)), fps(30)), 4);
    assert_eq!(
        vblanks(
            on(),
            Some(Refresh {
                num: 120_000,
                den: 1001
            }),
            fps(40)
        ),
        3
    );
}

#[test]
fn a_cap_that_does_not_divide_the_refresh_keeps_one_vblank() {
    assert_eq!(vblanks(on(), Some(Refresh::hz(144)), fps(30)), 1);
    assert_eq!(vblanks(on(), Some(Refresh::hz(60)), fps(45)), 1);
    assert_eq!(vblanks(on(), Some(Refresh::hz(60)), fps(60)), 1);
    assert_eq!(vblanks(on(), Some(Refresh::hz(240)), fps(30)), 1);
    assert_eq!(vblanks(on(), Some(Refresh::hz(165)), fps(40)), 1);
    assert_eq!(
        vblanks(on(), Some(Refresh::hz(60)), Duration::from_micros(34_000)),
        1
    );
    assert_eq!(vblanks(on(), Some(Refresh::hz(60)), fps(1000)), 1);
    assert_eq!(vblanks(on(), None, fps(30)), 1);
    assert_eq!(vblanks(on(), Some(Refresh { num: 60, den: 0 }), fps(30)), 1);
}

#[test]
fn vsync_off_tearing_generation_warp_and_dynamic_pacing_keep_one_vblank_and_never_read_the_display()
 {
    let off = [
        Presenting {
            vsync: false,
            ..on()
        },
        Presenting {
            tearing: true,
            ..on()
        },
        Presenting {
            generating: true,
            ..on()
        },
        Presenting {
            warping: true,
            ..on()
        },
        Presenting {
            cap_pacing: false,
            ..on()
        },
    ];
    for presenting in off {
        let read = held(
            presenting,
            || panic!("display read while {presenting:?}"),
            || panic!("clock read while {presenting:?}"),
        );
        assert_eq!(read, None, "{presenting:?}");
    }
}

#[test]
fn the_hold_leads_the_vblanks_by_a_thousandth() {
    assert_eq!(
        hold_period(Refresh::hz(60), 2),
        Duration::from_nanos(33_300_000)
    );
    assert_eq!(
        hold_period(Refresh::hz(120), 3),
        Duration::from_nanos(24_975_000)
    );
    let ntsc = hold_period(NTSC_60, 2).as_nanos();
    assert!(ntsc < 33_366_667 && ntsc > 33_300_000, "{ntsc}");
}

struct Display {
    refresh: Refresh,
}

impl Display {
    fn at(&self, vblank: u128) -> u128 {
        (vblank * u128::from(self.refresh.den) * NS_PER_S)
            .div_ceil(u128::from(self.refresh.num))
    }

    fn first_at_or_after(&self, ns: u128) -> u128 {
        (ns * u128::from(self.refresh.num)).div_ceil(u128::from(self.refresh.den) * NS_PER_S)
    }
}

const DXGI_DEFAULT_LATENCY: usize = 3;
const UNDRAINED: Option<u128> = None;
const PROMPT: Option<u128> = Some(0);
const LAGGING: Option<u128> = Some(1);
const STATISTICS: [Option<u128>; 3] = [UNDRAINED, PROMPT, LAGGING];
const LIGHT_NS: u128 = 9_000_000;
const HEAVY_NS: u128 = 32_000_000;

struct Flip {
    vblanks: u128,
    latency_ns: u128,
}

fn flips(
    refresh: Refresh,
    clock_ns: u128,
    sync_interval: u128,
    render_ns: u128,
    statistics_lag: Option<u128>,
) -> Vec<Flip> {
    const FRAMES: usize = 40_000;
    let display = Display { refresh };
    let vblanks = u32::try_from(sync_interval).expect("a few vblanks");
    let mut last_tick = 0u128;
    let mut free = 0u128;
    let mut shown: Vec<u128> = Vec::with_capacity(FRAMES);
    let mut out = Vec::with_capacity(FRAMES);
    for _ in 0..FRAMES {
        let due = (free / clock_ns + 1).max(last_tick + 1);
        let start = if due > last_tick + 1 {
            last_tick = due - 1;
            free
        } else {
            last_tick = due;
            due * clock_ns
        };
        let presented = start + render_ns;
        let earliest = display.first_at_or_after(presented + 1);
        let vblank = shown
            .last()
            .map_or(earliest, |&s| earliest.max(s + sync_interval));
        if let Some(&s) = shown.last() {
            out.push(Flip {
                vblanks: vblank - s,
                latency_ns: display.at(vblank) - start,
            });
        }
        shown.push(vblank);
        let now = std::cell::Cell::new(presented);
        if let Some(lag) = statistics_lag {
            drain_flips(
                vblanks,
                || {
                    u32::try_from(
                        shown
                            .iter()
                            .rev()
                            .take_while(|&&v| display.at(v + lag) > now.get())
                            .count(),
                    )
                    .ok()
                },
                || {
                    now.set(display.at(display.first_at_or_after(now.get() + 1)));
                    true
                },
            );
        }
        free = shown
            .len()
            .checked_sub(DXGI_DEFAULT_LATENCY + 1)
            .map_or(now.get(), |i| now.get().max(display.at(shown[i])));
    }
    out
}

fn shown_vblanks(
    refresh: Refresh,
    clock_ns: u128,
    sync_interval: u128,
    render_ns: u128,
    statistics_lag: Option<u128>,
) -> Vec<u128> {
    flips(refresh, clock_ns, sync_interval, render_ns, statistics_lag)
        .iter()
        .map(|f| f.vblanks)
        .collect()
}

fn clock_held(refresh: Refresh, cap: Duration) -> (u128, u128) {
    let (k, refresh) =
        held(on(), || Some(refresh), || cap).expect("the cap divides the refresh");
    (cap.min(hold_period(refresh, k)).as_nanos(), u128::from(k))
}

#[test]
fn a_held_cap_shows_every_frame_for_exactly_its_vblanks_whichever_clock_runs_faster() {
    let ppm = |hz: u32, shift: i64| Refresh {
        num: (i64::from(hz) * 1_000_000 + i64::from(hz) * shift) as u32,
        den: 1_000_000,
    };
    for statistics in STATISTICS {
        for refresh in [
            Refresh::hz(60),
            NTSC_60,
            ppm(60, 17),
            ppm(60, -17),
            ppm(60, 300),
            ppm(60, -300),
        ] {
            for render in [LIGHT_NS, HEAVY_NS] {
                let (clock, k) = clock_held(refresh, fps(30));
                let shown = shown_vblanks(refresh, clock, k, render, statistics);
                let off: Vec<_> = shown
                    .iter()
                    .enumerate()
                    .skip(8)
                    .filter(|&(_, &v)| v != k)
                    .take(4)
                    .collect();
                assert!(
                    off.is_empty(),
                    "{refresh:?} clock={clock} k={k} render={render} statistics={statistics:?}: {off:?}"
                );
            }
        }
        for (refresh, cap) in [
            (Refresh::hz(120), fps(40)),
            (Refresh::hz(120), fps(30)),
            (ppm(120, 50), fps(60)),
        ] {
            let (clock, k) = clock_held(refresh, cap);
            let shown = shown_vblanks(refresh, clock, k, LIGHT_NS, statistics);
            assert!(
                shown.iter().skip(8).all(|&v| v == k),
                "{refresh:?} cap={cap:?} statistics={statistics:?}"
            );
        }
    }
}

#[test]
fn an_unheld_cap_slower_than_the_vblanks_slips_a_frame() {
    let fast_display = Refresh {
        num: 60_018_000,
        den: 1_000_000,
    };
    let (_, k) = clock_held(fast_display, fps(30));
    let shown = shown_vblanks(fast_display, fps(30).as_nanos(), k, LIGHT_NS, PROMPT);
    assert!(shown.iter().skip(8).any(|&v| v > k));
}

#[test]
fn draining_keeps_a_held_frame_within_two_holds_of_its_start_where_the_default_queue_piles_up()
{
    for refresh in [Refresh::hz(60), NTSC_60] {
        let (clock, k) = clock_held(refresh, fps(30));
        let held_ns = Display { refresh }.at(k);
        for render in [LIGHT_NS, HEAVY_NS] {
            let latest = |statistics| {
                flips(refresh, clock, k, render, statistics)
                    .iter()
                    .skip(30_000)
                    .map(|f| f.latency_ns)
                    .max()
                    .expect("frames were shown")
            };
            for statistics in [PROMPT, LAGGING] {
                let drained = latest(statistics);
                assert!(
                    drained <= 2 * held_ns + 1,
                    "{refresh:?} render={render} {statistics:?}: drained {drained} ns"
                );
            }
            let piled = latest(UNDRAINED);
            assert!(
                piled >= 3 * held_ns,
                "{refresh:?} render={render}: the default queue only reached {piled} ns"
            );
        }
    }
}

fn drained(vblanks: u32, counts: &[Option<u32>]) -> u32 {
    let mut counts = counts.iter().copied().chain(std::iter::repeat(Some(2)));
    drain_flips(vblanks, || counts.next().flatten(), || true)
}

#[test]
fn draining_waits_a_vblank_at_a_time_while_an_older_present_is_unshown_and_never_past_its_hold()
{
    assert_eq!(drained(2, &[Some(2), Some(2), Some(1)]), 2);
    assert_eq!(drained(4, &[Some(3), Some(2), Some(1)]), 2);
    assert_eq!(drained(2, &[Some(1)]), 0);
    assert_eq!(drained(2, &[Some(0)]), 0);
    assert_eq!(drained(2, &[]), 2);
    assert_eq!(drained(3, &[]), 3);
    assert_eq!(drained(5, &[]), 0);
    assert_eq!(drained(2, &[None]), 0);
    assert_eq!(drained(2, &[Some(MOST_QUEUED + 1)]), 0);
    assert_eq!(drained(2, &[Some(u32::MAX)]), 0);
    assert_eq!(drain_flips(2, || Some(2), || false), 0);
    assert_eq!(
        drain_flips(
            1,
            || panic!("statistics read for one vblank"),
            || panic!("waited for one vblank")
        ),
        0
    );
}

#[test]
fn the_present_interval_is_the_policys_times_the_held_vblanks() {
    assert_eq!(effective_sync(1, 2), 2);
    assert_eq!(effective_sync(1, 3), 3);
    assert_eq!(effective_sync(1, 4), 4);
    assert_eq!(effective_sync(1, 1), 1);
    assert_eq!(effective_sync(0, 2), 0);
}

#[test]
fn a_generator_presenting_the_frame_releases_the_vblank_hold() {
    let display = || Some(Refresh::hz(120));
    let cap = || fps(40);
    let before = for_present(on(), display, cap);
    assert_eq!(before, (3, Some(Duration::from_nanos(24_975_000))));
    let generating = Presenting {
        generating: true,
        ..on()
    };
    assert_eq!(for_present(generating, display, cap), (1, None));
}
