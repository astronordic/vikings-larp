//! `LARP_AB=<switch>[+<switch>...][,<seconds>]`: turns switches on and off,
//! over and over, while the title runs (2 seconds each way unless said), so
//! that both ways are measured in one scene.
//!
//! Two runs of one save differ by more than most changes are worth: what
//! drives and walks past changes the draws of a frame, and 1,000 draws are
//! 1.7 ms (RTX 4080, DLSS Quality, standing in one street, 2026-12-21).
//!
//! Several switches (8 at most) go by patterns of their own ([`on_in`]): in
//! every 16 stretches each is on in 8, and any two are both on in 4, both
//! off in 4 and one of them on in 8, so each switch's part can be told from
//! the others' and is measured over the whole run.
//!
//! While the camera flies the benchmark's route a stretch is a place of the
//! lap, not a time by the clock ([`at`]), and in every second lap each switch
//! goes the other way than in the lap before. `scripts/bench_ab.py` compares
//! each place with itself, so that a street with twice the draws of the last
//! one says nothing about a switch. On five pairs of flights of one build
//! (RTX 4060, 2026-12-26) that read 0.39% for switches that did not exist,
//! against 0.82% by the clock and 4.4% between whole flights.
//!
//! Each stretch's frames are logged at its end with their draws and the
//! time their submissions took to prepare:
//! `ab|<switches>|<1 or 0 for each>|<unix ms>|<lap>:<stretch>|<us>:<draws>:<prep us> ...`,
//! with lap 0 off the route. The first frames of a stretch still have work
//! of the one before in them; whoever reads the lines leaves them out.
//!
//! Only for switches that ask here: the flags of `crate::perf_flags` and
//! those that call [`pick`]. A switch must be one that can change between
//! two uses.

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

/// Switches at most: those [`on_in`] has a pattern for.
const MOST: usize = 8;

/// Whether `LARP_AB` names a switch; false until [`frame`] first ran.
static ACTIVE: AtomicBool = AtomicBool::new(false);
/// How many stretches there were before this one.
static STRETCH: AtomicU32 = AtomicU32::new(0);
/// The switches that are on now, a bit each.
static WAYS: AtomicU32 = AtomicU32::new(0);
/// Where the benchmark's flight is ([`at`]); 0 without one.
static PLACE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, PartialEq)]
struct Asked {
    switches: Vec<String>,
    lasts: Duration,
}

fn asked() -> Option<&'static Asked> {
    static ASKED: OnceLock<Option<Asked>> = OnceLock::new();
    ASKED.get_or_init(|| parse(&std::env::var("LARP_AB").ok()?)).as_ref()
}

fn parse(value: &str) -> Option<Asked> {
    let (names, seconds) = value.split_once(',').unwrap_or((value, "2"));
    let seconds: f64 = seconds.trim().parse().ok().filter(|s| (0.2..=600.0).contains(s))?;
    let switches: Vec<_> = names.split('+').map(|n| n.trim().to_owned()).collect();
    (switches.len() <= MOST && switches.iter().all(|n| n.starts_with("LARP_")))
        .then(|| Asked { switches, lasts: Duration::from_secs_f64(seconds) })
}

/// Whether switch number `switch` is on in stretch `stretch`: Walsh
/// functions, of those the ones that also change at every even stretch's
/// end, so that none is as slow as the scene.
fn on_in(switch: usize, stretch: u32) -> bool {
    (stretch & (2 * switch as u32 + 1)).count_ones() % 2 == 1
}

/// A stretch: the lap of the benchmark's flight, 0 without one, and the
/// stretch's number, on the route within its lap.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Stretch {
    lap: u32,
    number: u32,
}

impl Stretch {
    fn ways(self, switches: usize) -> u32 {
        (0..switches).fold(0, |ways, i| ways | u32::from(on_in(i, self.number) != (self.lap % 2 == 1)) << i)
    }

    /// The stretch to be in, `lasted` after this one began.
    fn next(self, place: u64, lasted: Duration, lasts: Duration) -> Stretch {
        match ((place >> 32) as u32, place as u32) {
            (0, _) if self.lap == 0 && lasted < lasts => self,
            (0, _) => Stretch { lap: 0, number: self.number.wrapping_add(1) },
            (lap, ms) => Stretch { lap, number: ms / lasts.as_millis() as u32 },
        }
    }
}

/// The benchmark's flight is `into` its lap `lap` (from 1): from now on the
/// stretches follow it.
pub fn at(lap: u32, into: Duration) {
    PLACE.store(u64::from(lap) << 32 | into.as_millis() as u64 & 0xffff_ffff, Relaxed);
}

/// Whether `LARP_AB` names `switch`: for what is made once, ahead of the
/// first present, and must be able to go both ways then.
#[cold]
pub fn names(switch: &str) -> bool {
    asked().is_some_and(|a| a.switches.iter().any(|name| name == switch))
}

/// The switch's value now: `normal` unless `LARP_AB` names it.
#[inline]
pub fn pick(switch: &str, normal: bool) -> bool {
    if ACTIVE.load(Relaxed) { flipped(switch).unwrap_or(normal) } else { normal }
}

/// Which way `switch` is, if it is one `LARP_AB` names.
#[cold]
fn flipped(switch: &str) -> Option<bool> {
    let at = asked()?.switches.iter().position(|name| name == switch)?;
    Some(WAYS.load(Relaxed) >> at & 1 == 1)
}

/// The stretch it is and each switch with the way it goes now, for counters
/// that must not add up two ways; `None` unless `LARP_AB` names a switch.
pub fn now() -> Option<(u32, String)> {
    ACTIVE.load(Relaxed).then(|| {
        let (number, on) = (STRETCH.load(Relaxed), WAYS.load(Relaxed));
        let ways = asked().into_iter().flat_map(|a| a.switches.iter().enumerate());
        let ways: Vec<_> = ways.map(|(i, name)| format!("{name}={}", on >> i & 1)).collect();
        (number, ways.join(" "))
    })
}

struct Measured {
    is: Stretch,
    since: Instant,
    frames: Vec<[u32; 3]>,
}

/// Once per present: the time since the one before, the draws, and what the
/// submissions took to prepare.
pub(crate) fn frame(us: u32, draws: u64, prep_us: u64) {
    static NOW: Mutex<Option<Measured>> = Mutex::new(None);
    let Some(Asked { switches, lasts }) = asked() else { return };
    let now = Instant::now();
    let mut measured = NOW.lock().unwrap_or_else(|e| e.into_inner());
    let measured = measured.get_or_insert_with(|| {
        tracing::info!(?switches, seconds = lasts.as_secs_f64(), "LARP_AB: the switches go on and off");
        let is = Stretch { lap: 0, number: 0 };
        WAYS.store(is.ways(switches.len()), Relaxed);
        ACTIVE.store(true, Relaxed);
        Measured { is, since: now, frames: Vec::new() }
    });
    measured.frames.push([us, u32::try_from(draws).unwrap_or(u32::MAX), u32::try_from(prep_us).unwrap_or(u32::MAX)]);
    let next = measured.is.next(PLACE.load(Relaxed), now - measured.since, *lasts);
    if next == measured.is {
        return;
    }
    let Stretch { lap, number } = measured.is;
    let unix = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_millis());
    let on = measured.is.ways(switches.len());
    let ways: String = (0..switches.len()).map(|i| if on >> i & 1 == 1 { '1' } else { '0' }).collect();
    let mut line = format!("ab|{}|{ways}|{unix}|{lap}:{number}|", switches.join("+"));
    for [us, draws, prep] in measured.frames.drain(..) {
        use std::fmt::Write;
        let _ = write!(line, "{us}:{draws}:{prep} ");
    }
    tracing::info!("{line}");
    (measured.is, measured.since) = (next, now);
    WAYS.store(next.ways(switches.len()), Relaxed);
    STRETCH.fetch_add(1, Relaxed);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switches_and_their_seconds_are_read() {
        let asked = |names: &[&str], ms| {
            Some(Asked { switches: names.iter().map(|&n| n.to_owned()).collect(), lasts: Duration::from_millis(ms) })
        };
        assert_eq!(parse("LARP_X"), asked(&["LARP_X"], 2000));
        assert_eq!(parse(" LARP_X + LARP_Y , 0.5 "), asked(&["LARP_X", "LARP_Y"], 500));
        for wrong in ["", "X", "LARP_X,", "LARP_X,0", "LARP_X,no", "LARP_X,-1", "LARP_X+", "LARP_X+Y"] {
            assert_eq!(parse(wrong), None, "{wrong}");
        }
        assert!(parse(&["LARP_X"; MOST].join("+")).is_some() && parse(&["LARP_X"; MOST + 1].join("+")).is_none());
    }

    #[test]
    fn nothing_flips_unless_asked() {
        assert!(pick("LARP_ANY", true) && !pick("LARP_ANY", false) && !names("LARP_ANY"));
        assert_eq!(flipped("LARP_ANY"), None);
        assert_eq!(now(), None);
    }

    #[test]
    fn a_stretch_ends_by_the_clock_or_with_its_place_of_the_lap() {
        let lasts = Duration::from_secs(2);
        let place = |lap: u64, ms: u64| lap << 32 | ms;
        let by_clock = Stretch { lap: 0, number: 7 };
        assert_eq!(by_clock.next(0, Duration::from_millis(1999), lasts), by_clock);
        assert_eq!(by_clock.next(0, lasts, lasts), Stretch { lap: 0, number: 8 });
        // The flight takes over at once, whatever the clock says.
        let first = by_clock.next(place(1, 0), Duration::ZERO, lasts);
        assert_eq!(first, Stretch { lap: 1, number: 0 });
        let far = Stretch { lap: 2, number: 119 };
        assert_eq!(far.next(place(2, 239_999), Duration::from_secs(9), lasts), far);
        assert_eq!(far.next(place(3, 0), Duration::ZERO, lasts), Stretch { lap: 3, number: 0 });
    }

    #[test]
    fn every_switch_goes_the_other_way_at_the_same_place_of_the_next_lap() {
        for number in 0..40 {
            let ways = |lap| Stretch { lap, number }.ways(MOST);
            assert_eq!(ways(0), (0..MOST).fold(0, |all, i| all | u32::from(on_in(i, number)) << i));
            assert_eq!((ways(2), ways(3)), (ways(0), ways(0) ^ 0xff));
            assert_eq!(ways(4), ways(2));
        }
    }

    #[test]
    fn every_two_switches_go_their_own_ways() {
        for from in [0, 16, 160] {
            for a in 0..MOST {
                assert_eq!((from..from + 16).filter(|&s| on_in(a, s)).count(), 8, "{a}");
                for b in 0..a {
                    assert_eq!((from..from + 16).filter(|&s| on_in(a, s) && on_in(b, s)).count(), 4, "{a} {b}");
                }
            }
        }
    }
}
