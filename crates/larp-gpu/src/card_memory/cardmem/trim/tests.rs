use super::*;

struct Fake {
    ms: u64,
    releases: u32,
    gives: u64,
    sweeps: u32,
}

impl Sources for Fake {
    fn now_ms(&self) -> u64 {
        self.ms
    }
    fn release_empty_heaps(&mut self, _: Tier) -> u64 {
        self.releases += 1;
        self.gives
    }
    fn sweep(&mut self) {
        self.sweeps += 1;
    }
}

const GIB: u64 = 1 << 30;

fn fake() -> Fake {
    Fake { ms: 0, releases: 0, gives: 0, sweeps: 0 }
}

#[test]
fn refusal_wakes_cannot_starve_or_multiply_cold_passes() {
    let start = Instant::now();
    let mut next = start + Duration::from_millis(rules::TICK_MS);
    let due: Vec<_> = (1u64..=20)
        .filter(|&i| periodic_due(&mut next, start + Duration::from_millis(i * 50)))
        .collect();
    assert_eq!(due, [5, 10, 15, 20]);
    let late = start + Duration::from_secs(10);
    assert!(periodic_due(&mut next, late));
    assert!(!periodic_due(&mut next, late));
}

#[test]
fn critical_dxgi_cut_on_a_large_card_keeps_cold_relief() {
    let f = super::super::Figures { budget: 9 * GIB, system: 9 * GIB, used: 8 * GIB + (512 << 20) };
    let tier = rules::tier(&Load { used: f.used, budget: f.budget }, Tier::Calm);
    assert_eq!(tier, Tier::Critical);
    assert!(cold_mips_due(f, tier, || 12 * GIB));
    assert!(cold_mips_due(f, tier, || 16 * GIB));
    for dedicated in [0, 8 * GIB, 10 * GIB] {
        assert!(!cold_mips_due(f, tier, || dedicated));
    }
    assert!(!cold_mips_due(f, Tier::Warm, || 16 * GIB));
    assert!(!cold_mips_due(super::super::Figures { system: 15 * GIB, ..f }, tier, || 16 * GIB));
    assert!(!cold_mips_due(super::super::Figures { budget: 0, system: 0, ..f }, tier, || 16 * GIB));
    let mid = super::super::Figures { budget: 11 * GIB, system: 11 * GIB, used: 9 * GIB };
    assert!(cold_mips_due(mid, Tier::Warm, || panic!("12 GB card above 80% is already eligible")));
    // A 16 GB card past four fifths and what its textures' heaps may hold free.
    let large = super::super::Figures { budget: 15 * GIB, system: 15 * GIB, used: 13 * GIB };
    assert!(cold_mips_due(large, Tier::Warm, || panic!("already eligible")));
    assert!(!cold_mips_due(super::super::Figures { used: 12 * GIB, ..large }, Tier::Warm, || 16 * GIB));
}

#[test]
fn trim_switch_defaults_on() {
    assert!(parse_trim_enabled(None));
    assert!(parse_trim_enabled(Some("1")));
    assert!(!parse_trim_enabled(Some("0")));
    assert!(!parse_trim_enabled(Some(" OFF ")));
}

#[test]
fn under_critical_nothing_is_released_but_the_slabs_are_swept() {
    let mut state = State::new();
    let mut fake = fake();
    let load = Load { used: 13 * GIB, budget: 16 * GIB };
    for _ in 0..100 {
        let tick = step(&mut state, Some(load), &mut fake, true);
        assert!(!tick.released);
    }
    assert_eq!(fake.releases, 0);
    assert_eq!(fake.sweeps, 100 / SWEEP_TICKS as u32);
}

#[test]
fn off_sweeps_and_never_releases() {
    let mut state = State::new();
    let mut fake = fake();
    let load = Load { used: 17 * GIB, budget: 16 * GIB };
    for _ in 0..40 {
        assert_eq!(step(&mut state, Some(load), &mut fake, false).tier, Some(Tier::Calm));
    }
    assert_eq!((fake.releases, fake.sweeps), (0, 10));
}

#[test]
fn fruitless_releases_back_off_under_pressure() {
    let mut state = State::new();
    let mut fake = fake();
    let load = Load { used: 15 * GIB, budget: 16 * GIB };
    // 40 ticks of 250 ms (10 s) at 94%, nothing to give back.
    for _ in 0..40 {
        step(&mut state, Some(load), &mut fake, true);
        fake.ms += 250;
    }
    // 1 s, 2 s, 4 s spacing: at 0, 1, 3, 7 s; never every tick.
    assert_eq!(fake.releases, 4);
    assert_eq!(state.heaps_cooldown_ms, 8_000);
    // Entering Over releases at once, cooldown or not.
    let over = Load { used: 16 * GIB, budget: 16 * GIB };
    assert!(step(&mut state, Some(over), &mut fake, true).released);
    assert!(!step(&mut state, Some(over), &mut fake, true).released);
    // A release that gives something back resets the spacing.
    fake.gives = 64 << 20;
    fake.ms = state.heaps_after_ms;
    let tick = step(&mut state, Some(over), &mut fake, true);
    assert!(tick.released);
    assert_eq!(tick.released_bytes, 64 << 20);
    assert_eq!(state.heaps_cooldown_ms, HEAP_COOLDOWN_LEAST_MS);
}

#[test]
fn entering_over_sweeps_the_copy_heaps_at_once() {
    let mut state = State::new();
    let mut fake = fake();
    let warm = Load { used: 15 * GIB, budget: 16 * GIB };
    step(&mut state, Some(warm), &mut fake, true);
    assert_eq!(fake.sweeps, 0);
    let over = Load { used: 16 * GIB, budget: 16 * GIB };
    let tick = step(&mut state, Some(over), &mut fake, true);
    assert!(tick.released);
    assert_eq!(fake.sweeps, 1, "the copies' empty heaps go the tick the budget is crossed");
    // Held over: back to once a second.
    step(&mut state, Some(over), &mut fake, true);
    assert_eq!(fake.sweeps, 1);
    step(&mut state, Some(over), &mut fake, true);
    assert_eq!(fake.sweeps, 2);
}

#[test]
fn the_cooldown_is_capped() {
    let mut state = State::new();
    let mut fake = fake();
    let load = Load { used: 15 * GIB, budget: 16 * GIB };
    for _ in 0..2_000 {
        step(&mut state, Some(load), &mut fake, true);
        fake.ms += 250;
    }
    assert_eq!(state.heaps_cooldown_ms, HEAP_COOLDOWN_MOST_MS);
    assert!(fake.releases < 30, "{}", fake.releases);
}
