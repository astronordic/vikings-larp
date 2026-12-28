use super::*;

#[test]
fn repeated_figure_reads_cannot_extend_a_frame_or_load_sample() {
    let at = Instant::now();
    assert!(!sample_current(7, None, 7, at));
    assert!(sample_current(7, Some(at), 7, at + HELD / 2));
    assert!(!sample_current(7, Some(at), 8, at));
    assert!(!sample_current(7, Some(at), 7, at + HELD));
}

#[test]
fn skipping_large_card_upscaler_checks_preserves_placement_and_compaction() {
    for budget in [SHARE_UNDER, 12 * GIB, 16 * GIB, 24 * GIB] {
        let f = Figures { budget, system: budget, used: budget / 2 };
        for reserve in [None, Some(0), Some(512 << 20)] {
            assert_eq!(placement_room_since(f, 123, true, 0, reserve), placement_room_since(f, 123, false, 0, reserve));
        }
        assert_eq!(compaction_threshold_for(f, true), compaction_threshold_for(f, false));
    }
}

const GIB: u64 = 1 << 30;
/// A Series S-like budget: what the system gives an 8 GB card.
const EIGHT_GB_BUDGET: u64 = 71 * GIB / 10;

#[test]
fn zero_budget_skips_pressure_sampling_but_keeps_refusals() {
    let invalid = Figures { budget: 0, system: 0, used: 4 * GIB };
    let sample = pressure_figures(Some(invalid));
    assert!(sample.is_none());
    assert_eq!(shortage(7, 2, GIB, sample.map(|f| f.target())), 7);
    let valid = Figures { budget: 3 * GIB, system: 3 * GIB, ..invalid };
    assert!(pressure_figures(Some(valid)).is_some_and(|f| f.used > f.target()));
}

#[test]
fn growth_counts_copies_since_sample() {
    assert!(fits_growth(100, 70, 10, || 15, 0, 5));
    assert!(!fits_growth(100, 70, 10, || 15, 0, 6));
    assert!(fits_growth(100, 70, 0, || 15, 0, 6));
    assert!(!fits_growth(100, 70, 0, || 15, 1, 15));
    assert!(!fits_growth(u64::MAX, u64::MAX, 1, || 0, 0, 1));
}

/// A look past the first load (no first-load headroom).
fn settled(figures: Option<Figures>) -> Look {
    Look { figures, first_load: FirstLoad { near_at: None, done: true }, ..Look::default() }
}

#[test]
fn impossible_growth_and_missing_figures_skip_allocator_queries() {
    let f = Figures { budget: 15 * GIB, system: 15 * GIB, used: 14 * GIB };
    let room = f.target() - f.used;
    assert!(!may_grow_after(settled(Some(f)), || unreachable!(), 1, room));
    assert!(may_grow_after(settled(None), || unreachable!(), 0, GIB));
    assert!(!may_grow_after(settled(Some(f)), || Some(1), 0, room));
    assert!(may_grow_after(settled(Some(f)), || Some(0), 0, room));
}

#[test]
fn heap_growth_check_counts_copies_admitted_since_the_look() {
    let f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 6 * GIB };
    let room = f.target() - f.used;
    // 64 MiB of heap growth since the look, and copies admitted since.
    let grown = 64 << 20;
    let at_look = GIB;
    let heaps = Some(at_look + grown);
    let mut l = Look { heaps: at_look, ..settled(Some(f)) };
    assert!(may_grow_after(l, || heaps, 0, room - grown));
    l.placed = 1;
    assert!(!may_grow_after(l, || heaps, 0, room - grown));
    assert!(may_grow_after(l, || heaps, 0, room - grown - 1));
    // No figures: the system reports none, so growth is allowed.
    assert!(may_grow_after(settled(None), || heaps, u64::MAX, u64::MAX));
}

#[test]
fn slab_growth_and_in_flight_capacity_are_priced_once() {
    let slab = 16 << 20;
    let mut f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
    f.used = f.target() - slab - 3;
    let l = Look { slabs: GIB, heaps: GIB, placed: 1, ..settled(Some(f)) };
    assert!(may_grow_after(l, || Some(GIB + 2), GIB, slab));
    assert!(!may_grow_after(l, || Some(GIB + 2), GIB + slab, slab));
    assert!(may_grow_after(l, || Some(GIB + 2), GIB + slab, 0));
    assert!(!may_grow_after(l, || Some(GIB + 2), GIB + slab, 1));
    // Slabs let go since the look are no room of their own.
    assert!(may_grow_after(l, || Some(GIB + 2), 0, slab));
}

#[test]
fn copies_count_copy_heaps_reserved_since_the_look() {
    let f = Figures { budget: 16 * GIB, system: 16 * GIB, used: 4 * GIB };
    let l = Look { slabs: GIB, ..settled(Some(f)) };
    let room = l.room(f, GIB);
    assert_eq!(l.room(f, GIB + (64 << 20)), room - (64 << 20));
    assert_eq!(l.room(f, 0), room);
    assert_eq!(l.room(f, u64::MAX), 0);
}

#[test]
fn demotion_needs_consecutive_samples_or_the_budget() {
    let mut l = Look::default();
    let mut f = Figures { budget: 6 * GIB, system: 6 * GIB, used: 0 };
    f.used = f.target() + 1;
    for frame in [1, 1, 2, 4, 5] {
        l.record(frame, Some(f));
        assert!(!l.demote_due());
    }
    l.record(6, Some(f));
    assert!(l.demote_due());
    l.record(7, None);
    assert!(!l.demote_due());
    l.record(8, Some(Figures { used: f.budget + 1, ..f }));
    assert!(l.demote_due(), "over the budget at once");
    l.record(9, Some(Figures { budget: 0, ..f }));
    assert!(!l.demote_due(), "no usable budget");
    // Any card: a 12 GB card over its target for two frames too.
    let twelve = Figures { budget: 11 * GIB, system: 11 * GIB, used: 11 * GIB - 1 };
    for frame in 10..13 {
        l.record(frame, Some(twelve));
    }
    assert!(l.demote_due());
}

#[test]
fn the_first_load_keeps_a_headroom_until_it_settles() {
    let twelve = Figures { budget: 11 * GIB, system: 11 * GIB, used: 3 * GIB };
    let mut w = FirstLoad::NEW;
    assert_eq!(w.headroom(twelve.budget, None), FIRST_LOAD_HEADROOM);
    assert_eq!(w.headroom(16 * GIB, None), 0, "a 16 GB card never pays for it");
    assert_eq!(w.headroom(0, None), 0);
    assert_eq!(w.headroom(24 * GIB, Some(256 << 20)), 256 << 20, "an explicit headroom applies to any card");
    // Far from the target: the window stays open however long it takes.
    for frame in 0..10_000 {
        w.step(frame, twelve, None);
    }
    assert_eq!(w, FirstLoad::NEW);
    // The world loads: the use comes within the headroom of the target.
    let near = Figures { used: twelve.target() - FIRST_LOAD_HEADROOM, ..twelve };
    w.step(10_000, near, None);
    assert_eq!(w.near_at, Some(10_000));
    for frame in 10_001..10_000 + FIRST_LOAD_FRAMES {
        w.step(frame, twelve, None);
        assert_eq!(w.headroom(twelve.budget, None), FIRST_LOAD_HEADROOM);
    }
    w.step(10_000 + FIRST_LOAD_FRAMES, twelve, None);
    assert!(w.done);
    assert_eq!(w.headroom(twelve.budget, None), 0);
    // Turned off, or a card past it: done at the first sample.
    let mut off = FirstLoad::NEW;
    off.step(0, twelve, Some(0));
    assert!(off.done);
    let mut roomy = FirstLoad::NEW;
    roomy.step(0, Figures { budget: 16 * GIB, system: 16 * GIB, used: 15 * GIB }, None);
    assert!(roomy.done);
}

#[test]
fn eight_to_twelve_gb_cards_keep_the_first_load_headroom() {
    let w = FirstLoad::NEW;
    for budget in [7064 << 20, 8 * GIB, SHARE_UNDER, 12 * GIB, 15 * GIB] {
        assert_eq!(w.headroom(budget, None), FIRST_LOAD_HEADROOM, "budget {}", budget >> 20);
    }
    for budget in [0, FIRST_LOAD_UNDER, 24 * GIB] {
        assert_eq!(w.headroom(budget, None), 0, "budget {}", budget >> 20);
    }
}

#[test]
fn the_first_load_headroom_lowers_growth_and_copy_room() {
    let mut f = Figures { budget: 11 * GIB, system: 11 * GIB, used: 0 };
    f.used = f.target() - FIRST_LOAD_HEADROOM;
    let loading = Look { figures: Some(f), ..Look::default() };
    let after = settled(Some(f));
    assert!(!may_grow_after(loading, || None, 0, 1));
    assert!(may_grow_after(after, || None, 0, FIRST_LOAD_HEADROOM));
    let f = Figures { used: 4 * GIB, ..f };
    let (loading, after) = (Look { figures: Some(f), ..loading }, settled(Some(f)));
    assert_eq!(loading.room(f, 0), after.room(f, 0) - FIRST_LOAD_HEADROOM);
}

#[test]
fn summary_samples_process_and_system_memory() {
    let [ram, committed, ram_free, commit_free] = host_memory_mb();
    assert!(ram.is_some_and(|mb| mb > 0));
    assert!(committed.is_some());
    assert!(ram_free.is_some());
    assert!(commit_free.is_some());
}

#[test]
fn budget_window_pairs_each_use_with_its_effective_budget_and_resets_after_reporting() {
    let mut window = BudgetWindow::EMPTY;
    let f = Figures { budget: 7 * GIB, system: 8 * GIB, used: 7 * GIB - (16 << 20) };
    assert!(window.observe(1, Some(f), 2).is_none());
    assert_eq!(window.min_headroom_mb, Some(16));
    let capped = Figures { budget: 5 * GIB, used: 5 * GIB, ..f };
    assert!(window.observe(2, Some(capped), 0).is_none());
    assert_eq!(window.min_headroom_mb, Some(0));
    assert!(window.observe(3, Some(Figures { used: capped.used + 1, ..capped }), 4).is_none());
    let recovered = Figures { used: f.target(), ..f };
    let (last, report) = window.observe(SUMMARY_FRAMES, Some(recovered), 1).unwrap();
    assert_eq!(last.used, f.target());
    assert_eq!(report.min_headroom_mb, Some(-1));
    assert_eq!((report.samples, report.over_target, report.at_budget, report.refused), (4, 3, 2, 7));
    assert_eq!(report.peak_used, 7 * GIB - (16 << 20));
    assert_eq!(window, BudgetWindow::EMPTY);
    let (_, next) = window.observe(2 * SUMMARY_FRAMES, Some(f), 0).unwrap();
    assert_eq!((next.samples, next.min_headroom_mb, next.refused, next.peak_used), (1, Some(16), 0, f.used));
}

#[test]
fn budget_window_retains_refusals_and_prior_samples_until_a_valid_summary() {
    let mut window = BudgetWindow::EMPTY;
    let f = Figures { budget: 7 * GIB, system: 8 * GIB, used: 7 * GIB + 1 };
    assert!(window.observe(1, Some(f), 0).is_none());
    assert!(window.observe(SUMMARY_FRAMES, None, 12).is_none());
    assert!(window.observe(2 * SUMMARY_FRAMES, Some(Figures { budget: 0, ..f }), 3).is_none());
    let (_, report) = window.observe(3 * SUMMARY_FRAMES, Some(Figures { used: 0, ..f }), 0).unwrap();
    assert_eq!((report.samples, report.over_target, report.at_budget, report.refused), (2, 1, 1, 15));
    assert_eq!(report.peak_used, 7 * GIB + 1, "a skipped sample does not reset the peak");
    assert_eq!(report.min_headroom_mb, Some(-1));
}

#[test]
fn nr_and_warp_each_reserve_small_card_headroom() {
    let budget = 7 << 30;
    assert!(!extra_upscaler(0, false));
    for active in [extra_upscaler(1, false), extra_upscaler(0, true)] {
        assert_eq!(placement_cap(budget, active) + UPSCALER_ROOM, placement_cap(budget, false));
    }
}

#[test]
fn an_eight_gb_card_keeps_room_for_the_upscaler_and_frame_generation() {
    let plain = placement_cap(EIGHT_GB_BUDGET, false);
    let upscaled = placement_cap(EIGHT_GB_BUDGET, true);
    assert_eq!(plain, EIGHT_GB_BUDGET / 10 * 8, "with neither on, as before");
    assert_eq!(plain - upscaled, UPSCALER_ROOM);
    // LARP_COPY_ADMIT_RESERVE_MB=0: the legacy cap, as before.
    let legacy = Some(0);
    let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 4 * GIB };
    assert_eq!(placement_room_since(f, 0, true, 0, legacy), upscaled - 4 * GIB);
    assert_eq!(placement_room_since(f, 0, false, 0, legacy), plain - 4 * GIB);
    // A placement that fits under four fifths but eats the upscaler's room is refused.
    let f = Figures { used: upscaled, ..f };
    assert_eq!(placement_room_since(f, 0, true, 0, legacy), 0);
    assert!(placement_room_since(f, 0, false, 0, legacy) >= UPSCALER_ROOM);
    // The default (VODKA v0.7.7) leaves 256 MiB more with frame generation on.
    assert_eq!(placement_room_since(f, 0, true, 0, None), 0);
    let f = Figures { used: 4 * GIB, ..f };
    assert_eq!(placement_room_since(f, 0, true, 0, None), upscaled - 4 * GIB - (256 << 20));
    assert_eq!(placement_room_since(f, 0, false, 0, None), plain - 4 * GIB - (512 << 20));
}

// Ported from VODKA v0.7.7 (GPL-3.0-or-later), with our legacy cap's
// upscaler room kept for the compaction threshold.
#[test]
fn eight_gb_copy_floor_survives_loading_before_rr_or_fg_initializes() {
    let base = EIGHT_GB_BUDGET / 10 * 8;
    let idle = feature_reserve_bytes(false, false, 0, false);
    assert_eq!(copy_placement_cap(EIGHT_GB_BUDGET, true, idle, None), base - (768 << 20));
    assert_eq!(copy_placement_cap(EIGHT_GB_BUDGET, false, idle, None), base - (512 << 20));
}

#[test]
fn feature_reserve_scales_across_stacked_ngx_and_fg_features() {
    assert_eq!(feature_reserve_bytes(false, false, 0, false), 0);
    assert_eq!(feature_reserve_bytes(true, false, 0, false), 512 << 20);
    assert_eq!(feature_reserve_bytes(false, true, 0, false), 768 << 20);
    assert_eq!(feature_reserve_bytes(false, false, 1, false), 512 << 20);
    assert_eq!(feature_reserve_bytes(false, false, 2, false), 640 << 20);
    assert_eq!(feature_reserve_bytes(false, false, 3, false), 768 << 20);
    assert_eq!(feature_reserve_bytes(false, false, 0, true), 256 << 20);
    // Stacked RR + NR + 4x MFG + Frame Warp reserves 2,304 MiB.
    assert_eq!(feature_reserve_bytes(true, true, 3, true), 2304 << 20);
}

#[test]
fn feature_reserve_applies_to_12gb_and_16gb_cards_and_respects_floor_and_env() {
    let stacked = feature_reserve_bytes(true, true, 3, true);
    for budget in [11 * GIB, 15 * GIB, 16 * GIB, 24 * GIB] {
        let base = budget / 10 * 8;
        assert_eq!(copy_placement_cap(budget, false, 0, None), base);
        assert_eq!(copy_placement_cap(budget, true, stacked, None), base - stacked);
        // Explicit LARP_COPY_ADMIT_RESERVE_MB=0 restores stock placement_cap.
        assert_eq!(copy_placement_cap(budget, true, stacked, Some(0)), base);
        assert_eq!(
            copy_placement_cap(budget, true, stacked, Some(1024 << 20)),
            base - (1024 << 20)
        );
    }
    // Tight cards keep at least the 512 / 768 MiB floor and clamp at budget / 2.
    let small = 6 * GIB;
    assert_eq!(copy_placement_cap(small, false, 256 << 20, None), small / 10 * 8 - (512 << 20));
    assert_eq!(copy_placement_cap(small, true, stacked, None), small / 2);
}

#[test]
fn tight_copy_reserve_does_not_move_pressure_or_compaction() {
    for budget in [5226 << 20, 7064 << 20, SHARE_UNDER, 11500 << 20] {
        let f = Figures { budget, system: budget, used: 0 };
        let base = budget / 10 * 8;
        for upscaler in [false, true] {
            let tight = budget < SHARE_UNDER;
            let reserve = if !tight { 0 } else if upscaler { 768 << 20 } else { 512 << 20 };
            let legacy = base - if tight && upscaler { UPSCALER_ROOM } else { 0 };
            assert_eq!(copy_placement_cap(budget, upscaler, 0, None), base - reserve);
            assert_eq!(copy_placement_cap(budget, upscaler, 0, Some(0)), legacy);
            assert_eq!(copy_placement_cap(budget, upscaler, 0, Some(u64::MAX)), budget / 2);
            assert_eq!(copy_placement_cap(budget, upscaler, 0, Some(1 << 20)), base - (1 << 20));
            assert_eq!(compaction_threshold_for(f, upscaler), (f.target() - (256 << 20)).min(legacy));
            assert_eq!(f.target(), budget - (budget / 32).max(MARGIN_LEAST));
        }
    }
    assert_eq!(copy_placement_cap(GIB, true, 0, None), GIB / 2);
}

/// A 7.0 GB budget (an RTX 4060 with 3x frame generation).
const SPILL_BUDGET: u64 = 7 * GIB;

fn spill_card(used: u64) -> Option<Figures> {
    Some(Figures { budget: SPILL_BUDGET, system: SPILL_BUDGET, used })
}

#[test]
fn the_spill_guard_trims_once_a_spill_lasts_then_cools_down() {
    let card = 16 * GIB;
    let over = Figures { budget: 15 * GIB, system: 15 * GIB, used: 15 * GIB + 1 };
    let under = Figures { used: 14 * GIB, ..over };
    let mut g = WddmSpillGuard::new();
    // Not eligible: 6 GB or 24 GB cards are left to the budget and never spill here.
    for dedicated in [6 * GIB, 24 * GIB] {
        for _ in 0..100 {
            assert_eq!(g.observe(dedicated, over), WddmSpillAction::default());
        }
    }
    // A brief spike does nothing.
    for _ in 1..SPILL_SUSTAINED_LOOKS {
        assert!(!g.observe(card, over).trim);
    }
    assert_eq!(g.observe(card, under).sustained, 0);
    for _ in 1..SPILL_SUSTAINED_LOOKS {
        assert!(!g.observe(card, over).trim);
    }
    let first = g.observe(card, over);
    assert_eq!(first, WddmSpillAction { warn: true, trim: true, sustained: SPILL_SUSTAINED_LOOKS });
    // Cooling down: no trim for the cooldown, and the warning is said once.
    for _ in 0..SPILL_TRIM_COOLDOWN_LOOKS {
        let a = g.observe(card, over);
        assert!(!a.trim && !a.warn);
    }
    assert!(g.observe(card, over).trim, "the spill lasts: trim again after the cooldown");
    // The texheap spares follow the spill: given back while it lasts, kept once it ends.
    assert!(g.observe(card, over).spares());
    assert!(!g.observe(card, under).spares());
    let mut g = WddmSpillGuard::new();
    for _ in 1..SPILL_SUSTAINED_LOOKS {
        assert!(!g.observe(card, over).spares(), "a brief spike keeps the spares");
    }
    assert!(g.observe(card, over).spares());
    for dedicated in [6 * GIB, 24 * GIB] {
        assert!(!g.observe(dedicated, over).spares());
    }
    // A zero system budget is no signal.
    let mut g = WddmSpillGuard::new();
    for _ in 0..100 {
        assert!(!g.observe(card, Figures { budget: 0, system: 0, used: u64::MAX }).trim);
    }
}

#[test]
fn the_spill_trim_runs_off_thread_one_at_a_time() {
    static GATE: Mutex<()> = Mutex::new(());
    static RAN: AtomicU64 = AtomicU64::new(0);
    fn slow() {
        let _held = GATE.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        RAN.fetch_add(1, Relaxed);
    }
    let held = GATE.lock().unwrap();
    assert_eq!(trim_spill_with(slow), SpillTrim::Started);
    assert_eq!(trim_spill_with(slow), SpillTrim::StillRunning, "never two trims at once");
    drop(held);
    let t0 = Instant::now();
    while SPILL_TRIM_RUNNING.load(std::sync::atomic::Ordering::Acquire) {
        assert!(t0.elapsed() < Duration::from_secs(10));
        std::thread::yield_now();
    }
    assert_eq!(RAN.load(Relaxed), 1);
    assert_eq!(trim_spill_with(|| {}), SpillTrim::Started);
    while SPILL_TRIM_RUNNING.load(std::sync::atomic::Ordering::Acquire) {
        std::thread::yield_now();
    }
}

#[test]
fn a_card_that_never_crosses_its_budget_never_recovers() {
    // A 16 GB card at steady state: level 0 and zero overhead.
    let mut r = Recovery::NEW;
    let roomy = Figures { budget: 15 * GIB, system: 15 * GIB, used: 12 * GIB };
    for used in [0, roomy.target(), roomy.budget] {
        for _ in 0..10_000 {
            assert_eq!(r.step(Some(Figures { used, ..roomy })), None);
        }
    }
    assert!(!r.active());
    // No figures, or no usable budget: no signal either way.
    assert_eq!(r.step(None), None);
    assert_eq!(r.step(Some(Figures { budget: 0, system: 0, used: u64::MAX })), None);
    assert!(!r.active());
    assert_eq!(elastic_target(roomy, false), roomy.target());
}

#[test]
fn a_spill_recovers_until_the_use_stays_under_the_floor() {
    let mut r = Recovery::NEW;
    let f = spill_card(0).unwrap();
    let floor = Recovery::floor(f);
    assert_eq!(floor, f.target() - f.reserve());
    assert!(floor < f.target() && f.target() < f.budget);
    // Down the car elevator: past the budget.
    assert_eq!(r.step(spill_card(SPILL_BUDGET + 1)), Some(true));
    assert!(r.active());
    assert_eq!(r.step(spill_card(SPILL_BUDGET + (512 << 20))), None, "entered once");
    // Back outside, under the target but over the floor: still recovering,
    // and the elastic pool aims at the floor rather than the target.
    for _ in 0..RECOVER_CALM * 4 {
        assert_eq!(r.step(spill_card(f.target() - 1)), None);
    }
    assert!(r.active());
    assert_eq!(elastic_target(f, r.active()), floor);
    assert_eq!(elastic_target(f, false), f.target());
    // Under the floor, but not for long enough: a bounce restarts the count.
    for _ in 0..RECOVER_CALM - 1 {
        assert_eq!(r.step(spill_card(floor)), None);
    }
    assert_eq!(r.step(spill_card(floor + 1)), None);
    for _ in 0..RECOVER_CALM - 1 {
        assert_eq!(r.step(spill_card(floor - (64 << 20))), None);
    }
    assert_eq!(r.step(spill_card(floor)), Some(false));
    assert!(!r.active());
    // A sample over the budget re-enters.
    assert_eq!(r.step(spill_card(SPILL_BUDGET + 1)), Some(true));
}

#[test]
fn a_recovery_that_cannot_reach_its_floor_ends_after_the_most_frames() {
    let mut r = Recovery::NEW;
    let f = spill_card(0).unwrap();
    assert_eq!(r.step(spill_card(SPILL_BUDGET + 1)), Some(true));
    for _ in 0..RECOVER_MOST - 1 {
        assert_eq!(r.step(spill_card(f.target())), None);
    }
    // A sample over the budget meanwhile restarts the window.
    assert_eq!(r.step(spill_card(SPILL_BUDGET + 1)), None);
    for _ in 0..RECOVER_MOST - 1 {
        assert_eq!(r.step(spill_card(f.target())), None);
    }
    assert!(r.active());
    // Frames with no figures hold the state and do not count.
    assert_eq!(r.step(None), None);
    assert_eq!(r.step(spill_card(f.target())), Some(false));
    assert!(!r.active());
}

#[test]
fn cold_pipelines_go_only_under_pressure_or_with_no_pool_past_its_share_on_small_cards() {
    let small = Figures { budget: SPILL_BUDGET, system: SPILL_BUDGET, used: 6 * GIB };
    let roomy = Figures { budget: 15 * GIB, system: 15 * GIB, used: 12 * GIB };
    let share = |f: Figures| f.budget / 1000 * COLD_PIPELINES_NO_POOL_MILLI;
    // Level 0, no recovery, what no pool names under its share: never.
    assert!(!cold_pipelines_wanted_for(0, false, small, small.used - share(small) + (1 << 20)));
    assert!(!cold_pipelines_wanted_for(0, false, small, small.used));
    // A 16 GB card at level 0 keeps them whatever no pool names
    // (3,000+ MB of headroom there, as measured on an RTX 4080).
    assert!(!cold_pipelines_wanted_for(0, false, roomy, 0));
    // Pressure or a recovery: any card.
    for f in [small, roomy] {
        assert!(cold_pipelines_wanted_for(1, false, f, f.used));
        assert!(cold_pipelines_wanted_for(MOST_PRESSURE, false, f, f.used));
        assert!(cold_pipelines_wanted_for(0, true, f, f.used));
    }
    // What no pool names past 30% of a small card's budget (3.4 GB of 7).
    assert!(cold_pipelines_wanted_for(0, false, small, small.used - share(small) - (1 << 20)));
    let twelve = Figures { budget: COLD_PIPELINES_CARD, system: COLD_PIPELINES_CARD, used: 11 * GIB };
    assert!(cold_pipelines_wanted_for(0, false, twelve, twelve.used - share(twelve) - (1 << 20)));
    let over = Figures { budget: COLD_PIPELINES_CARD + 1, ..twelve };
    assert!(!cold_pipelines_wanted_for(0, false, over, 0));
    // No usable budget: never.
    assert!(!cold_pipelines_wanted_for(4, true, Figures { budget: 0, system: 0, used: GIB }, 0));
}

#[test]
fn cards_with_room_place_as_before_with_the_upscaler_on() {
    for budget in [SHARE_UNDER, 15 * GIB, 16 * GIB, 22 * GIB, 24 * GIB] {
        assert_eq!(placement_cap(budget, true), budget / 10 * 8, "budget {} MB", budget >> 20);
        assert_eq!(placement_cap(budget, false), budget / 10 * 8);
    }
}

#[test]
fn alias_sharing_requires_a_small_card_and_budget_even_when_requested() {
    let small = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 0 };
    assert!(alias_allowed(small, 8 * GIB, None, false));
    assert!(!alias_allowed(small, 8 * GIB, Some(false), false));
    assert!(!alias_allowed(small, SHARE_UNDER, Some(true), false));
    assert!(!alias_allowed(small, 16 * GIB, None, false));
    assert!(!alias_allowed(Figures { system: SHARE_UNDER, ..small }, 0, Some(true), false));
    assert!(!alias_allowed(Figures { budget: 0, ..small }, 0, None, false));
    // Beer RR does not start beside a shared pool: it goes first, unless the
    // pool was asked for by name.
    assert!(!alias_allowed(small, 8 * GIB, None, true) && alias_allowed(small, 8 * GIB, Some(true), true));
    // Not on a card that is refused Beer RR for its size: it shares.
    assert!(alias_allowed(small, 8 * GIB, None, beer_may_run(true, true)));
    assert!(!alias_allowed(small, 8 * GIB, None, beer_may_run(true, false)));
    assert!(!beer_may_run(false, false));
    for unset in [None, Some(""), Some("maybe")] {
        assert_eq!(share_asked(unset), None, "{unset:?}");
    }
    for on in ["1", "on", "ON", " true ", "yes"] {
        assert_eq!(share_asked(Some(on)), Some(true), "{on:?}");
    }
    for off in ["0", "off", "OFF", " false ", "no"] {
        assert_eq!(share_asked(Some(off)), Some(false), "{off:?}");
    }
    for budget in [EIGHT_GB_BUDGET, 7064 << 20, 9 * GIB, SHARE_UNDER - 1] {
        assert!(share_by_budget(budget), "budget {} MB shares", budget >> 20);
    }
    for budget in [SHARE_UNDER, 11500 << 20, 16 * GIB, 24 * GIB] {
        assert!(!share_by_budget(budget), "budget {} MB keeps its own copies", budget >> 20);
    }
}

#[test]
fn the_target_is_unchanged_by_the_upscaler_room() {
    // (LarpCity PR #5691: the margin is a thirty-second now.)
    let f = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 0 };
    assert_eq!(f.target(), EIGHT_GB_BUDGET - EIGHT_GB_BUDGET / 32);
}

#[test]
fn compaction_threshold_aligns_with_placement_cap() {
    let card = |budget| Figures { budget, system: budget, used: 0 };
    let f = card(EIGHT_GB_BUDGET);
    let plain = compaction_threshold_for(f, false);
    assert_eq!(plain, placement_cap(f.budget, false));
    assert!(plain < f.target() - (256 << 20));
    assert_eq!(compaction_threshold_for(f, true), plain - UPSCALER_ROOM);
    for budget in [SHARE_UNDER, 16 * GIB] {
        assert_eq!(compaction_threshold_for(card(budget), true), placement_cap(budget, false));
    }
    // On a small budget the existing target margin can be tighter.
    let tiny = card(2 * GIB);
    assert_eq!(compaction_threshold_for(tiny, false), tiny.target() - (256 << 20));
    assert_eq!(compaction_threshold_for(card(256 << 20), false), 0);
}

// LarpCity PR #5691: the streaming pressure.
const PRESSED: Sample =
    Sample { refused: 1000, ram_held: false, pool_milli: 1000, card_floor: Some(0), only_fg_room: false };
const CALM: Sample =
    Sample { refused: 0, ram_held: false, pool_milli: 700, card_floor: Some(0), only_fg_room: false };
const OVER_TARGET: Sample = Sample { card_floor: Some(CARD_OVER), ..CALM };

fn first_floor(f: Figures) -> Option<u32> {
    let mut look = Look::default();
    look.record(1, Some(f));
    look.pressure_floor()
}

fn run(p: &mut Pressure, s: Sample, frames: u32) -> Vec<u32> {
    (0..frames).filter_map(|_| p.step(s)).collect()
}

#[test]
fn far_bands_are_thinned_first_and_the_nearest_last() {
    for level in 0..=MOST_PRESSURE {
        for band in 0..3 {
            assert!(adaptive_drop(level, band) >= adaptive_drop(level, band + 1), "level {level} band {band}");
        }
        if level < MOST_PRESSURE {
            for band in 0..=3 {
                assert!(adaptive_drop(level, band) <= adaptive_drop(level + 1, band));
            }
        }
    }
    assert_eq!((0..=3).map(|b| adaptive_drop(0, b)).collect::<Vec<_>>(), [0, 0, 0, 0]);
    assert_eq!((0..=3).map(|b| adaptive_drop(1, b)).collect::<Vec<_>>(), [1, 1, 0, 0]);
    assert_eq!((0..=3).map(|b| adaptive_drop(2, b)).collect::<Vec<_>>(), [1, 1, 1, 0]);
    assert_eq!((0..=3).map(|b| adaptive_drop(3, b)).collect::<Vec<_>>(), [2, 2, 1, 1]);
    assert_eq!((0..=3).map(|b| adaptive_drop(MOST_PRESSURE, b)).collect::<Vec<_>>(), [2, 2, 2, 2]);
}

#[test]
fn a_card_with_room_is_never_thinned() {
    let mut p = Pressure::default();
    assert!(run(&mut p, CALM, 10_000).is_empty());
    assert!(run(&mut p, Sample { pool_milli: 950, ..CALM }, 10_000).is_empty());
    assert_eq!(p.level, 0);
}

#[test]
fn budget_growth_prevents_thinning_until_the_pool_stops_growing() {
    let mut p = Pressure::default();
    let mut budget = 3977 << 20;
    for _ in 0..RAISE_FRAMES * MOST_PRESSURE {
        let next = budget + (32 << 20);
        let refused = shortage(102, 0, budget, Some(next));
        assert_eq!(p.step(Sample { refused, ..PRESSED }), None);
        budget = next;
    }
    assert_eq!(p.level, 0);
    let refused = shortage(102, 0, budget, None);
    assert_eq!(run(&mut p, Sample { refused, ..PRESSED }, RAISE_FRAMES), [1]);
    assert_eq!(shortage(102, 0, budget, Some(budget)), 102);
    assert_eq!(shortage(102, 0, budget, Some(budget - 1)), 102);
}

#[test]
fn a_space_refusal_is_counted_once_across_growing_and_steady_frames() {
    for grows_first in [true, false] {
        let mut seen = Refusals::default();
        for delayed in [false, true] {
            let mut charges = 0;
            for i in 0..2 {
                let grows = grows_first == (i == 0);
                let budget = seen.budget + u64::from(grows);
                let space = seen.space + u64::from(delayed == (i == 1));
                let d = seen.sample(budget, space);
                let next = (d.budget > 0).then_some(2);
                charges += shortage(d.budget + d.space, d.space, 1, next);
            }
            assert_eq!(charges, 1);
        }
    }
}

#[test]
fn pool_growth_does_not_hide_arena_or_card_pressure() {
    let mut p = Pressure::default();
    let mixed = shortage(102, 2, 4 * GIB, Some(4 * GIB + (32 << 20)));
    assert_eq!(mixed, 2);
    assert_eq!(run(&mut p, Sample { refused: mixed, ..PRESSED }, RAISE_FRAMES), [1]);
    let covered = shortage(102, 0, 4 * GIB, Some(4 * GIB + (32 << 20)));
    let over = Sample { refused: covered, card_floor: Some(CARD_OVER), ..PRESSED };
    assert_eq!(run(&mut p, over, RAISE_FRAMES * MOST_PRESSURE), [CARD_OVER]);
}

/// The PC short of memory keeps the pool from growing. With room on the
/// card that thins what is far, never what stands in front of the camera.
#[test]
fn refusals_held_by_the_pcs_memory_leave_the_nearest_textures_whole() {
    let held = Sample { ram_held: true, ..PRESSED };
    let mut p = Pressure::default();
    assert_eq!(run(&mut p, held, 10_000), [1, CARD_OVER]);
    assert_eq!(adaptive_drop(p.level, 3), 0);
    // The card's own pressure and refusals nothing would have absorbed still count.
    assert_eq!(run(&mut p, Sample { card_floor: Some(MOST_PRESSURE), ..held }, 1000), [3, 4]);
    let mut p = Pressure::default();
    assert_eq!(run(&mut p, PRESSED, 1000), [1, 2, 3, 4]);
}

#[test]
fn refusals_raise_fast_and_calm_lowers_slowly() {
    let mut p = Pressure::default();
    assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
    // Held at the most.
    assert!(run(&mut p, PRESSED, 1000).is_empty());
    // Without a usable card budget a full pool still holds the level.
    assert!(run(&mut p, Sample { pool_milli: 990, card_floor: None, ..CALM }, 10_000).is_empty());
    // So does one whose card is past its target.
    let held = Sample { pool_milli: 990, card_floor: Some(CARD_OVER), ..CALM };
    assert!(run(&mut p, Sample { refused: 0, ..held }, 10_000).is_empty());
    assert_eq!(run(&mut p, CALM, LOWER_FRAMES - 1), Vec::<u32>::new());
    assert_eq!(run(&mut p, CALM, 1), [3]);
    // The card past its target presses as refusals do.
    let mut q = Pressure::default();
    assert_eq!(run(&mut q, OVER_TARGET, RAISE_FRAMES), [1]);
}

#[test]
fn a_busy_pool_recovers_every_150_calm_frames_at_or_below_target() {
    let card = Figures { budget: EIGHT_GB_BUDGET, system: EIGHT_GB_BUDGET, used: 0 };
    let sample = |used| Sample {
        pool_milli: 920,
        card_floor: first_floor(Figures { used, ..card }),
        ..CALM
    };
    for used in [card.target(), card.target() - 1] {
        let mut p = Pressure::default();
        assert_eq!(run(&mut p, sample(card.budget + 1), RAISE_FRAMES * MOST_PRESSURE), [3, 4]);
        assert!(run(&mut p, sample(card.target() + 1), 600).is_empty());
        for level in [3, 2, 1, 0] {
            assert!(run(&mut p, sample(used), LOWER_FRAMES - 1).is_empty());
            assert_eq!(p.step(sample(used)), Some(level));
        }
    }
}

#[test]
fn fg_headroom_lowers_the_target_only() {
    let budget = 10_837 << 20;
    let plain = target_for(budget, fg_headroom(0));
    assert_eq!(plain, budget - budget / 32);
    assert_eq!(plain >> 20, 10_498);
    for (generated, mib) in [(1, 384), (2, 448), (3, 512)] {
        let headroom = fg_headroom(generated);
        assert_eq!(headroom, mib << 20);
        assert_eq!(target_for(budget, headroom), plain - headroom);
        assert_eq!(target_for(256 << 20, headroom), 0);
    }
    assert_eq!(target_for(budget, fg_headroom(1)) >> 20, 10_114);
    let f = Figures { budget, system: budget, used: budget };
    assert!(!f.over_budget());
    assert!(Figures { used: budget + 1, ..f }.over_budget());
}

/// Steps the look and the pressure by `frames` frames of a full pool with
/// the card at `used`; the levels it changed to.
fn run_look(look: &mut Look, p: &mut Pressure, f: Figures, used: u64, refused: u64, frames: u32) -> Vec<u32> {
    (0..frames)
        .filter_map(|_| {
            look.record(look.frame + 1, Some(Figures { used, ..f }));
            let (card_floor, only_fg_room) = (look.pressure_floor(), look.only_fg_room());
            p.step(Sample { refused, card_floor, only_fg_room, ..FULL })
        })
        .collect()
}

// This test and the next two: adapted from VODKA v0.9.0 (f994df725),
// GPL-3.0-or-later.
#[test]
fn the_room_for_fg_thins_far_textures_and_never_the_near_ones() {
    // A 12 GB card (VODKA #4928), and a 16 GB one of a played session:
    // 13,662 MB in use with the targets at 13,534 and 13,918.
    for (budget, seen) in [(10_770 << 20, 10_326 << 20), (14_367 << 20, 13_662 << 20)] {
        with_fg(1, true, || {
            let f = Figures { budget, system: budget, used: 0 };
            let (target, base) = (f.target(), f.base_target());
            assert_eq!(base - target, 384 << 20);
            let (mut look, mut p) = (Look::default(), Pressure::default());
            assert_eq!(run_look(&mut look, &mut p, f, target + 1, 0, 900), [1, 2]);
            for used in [seen, base, target + 1] {
                assert!(run_look(&mut look, &mut p, f, used, 0, 900).is_empty());
                assert!(look.only_fg_room());
                // The placement line still goes by the whole target.
                assert!(look.demote_due());
            }
            assert_eq!(look.over_since, Some(1));
            assert_eq!(adaptive_drop(p.level, 3), 0);
            assert_eq!(run_look(&mut look, &mut p, f, target, 0, LOWER_FRAMES * 2), [1, 0]);
        });
    }
}

#[test]
fn only_time_inside_the_usual_margin_counts_toward_level_3() {
    for budget in [EIGHT_GB_BUDGET, 10_770 << 20, 14_367 << 20] {
        with_fg(1, true, || {
            let f = Figures { budget, system: budget, used: 0 };
            let base = f.base_target();
            let (mut look, mut p) = (Look::default(), Pressure::default());
            assert_eq!(run_look(&mut look, &mut p, f, base, 0, 900), [1, 2]);
            // A frame back at the base target starts the count again.
            let sustained = SUSTAINED_FRAMES as u32;
            for _ in 0..2 {
                assert!(run_look(&mut look, &mut p, f, base + 1, 0, sustained - 1).is_empty());
                assert_eq!(look.pressure_floor(), Some(CARD_OVER));
                assert!(!look.only_fg_room());
                assert!(run_look(&mut look, &mut p, f, base, 0, 1).is_empty());
            }
            assert!(run_look(&mut look, &mut p, f, base + 1, 0, sustained + RAISE_FRAMES - 2).is_empty());
            assert_eq!(run_look(&mut look, &mut p, f, base + 1, 0, 1), [3]);
            // Near detail comes back with only the room for FG in use.
            assert_eq!(run_look(&mut look, &mut p, f, base, 0, LOWER_FRAMES), [2]);
        });
    }
}

#[test]
fn near_detail_waits_for_calm_and_a_free_margin_after_an_emergency() {
    let budget = 10_770 << 20;
    with_fg(1, true, || {
        let f = Figures { budget, system: budget, used: 0 };
        let base = f.base_target();
        for (used, refused) in [(budget + 1, 0), (base, 1)] {
            let (mut look, mut p) = (Look::default(), Pressure::default());
            assert_eq!(run_look(&mut look, &mut p, f, base, 0, RAISE_FRAMES * 2), [1, 2]);
            assert_eq!(run_look(&mut look, &mut p, f, used, refused, RAISE_FRAMES * 2), [3, 4]);
            assert!(run_look(&mut look, &mut p, f, base + 1, 0, 900).is_empty());
            for level in [3, 2] {
                assert!(run_look(&mut look, &mut p, f, base, 0, LOWER_FRAMES - 1).is_empty());
                assert!(run_look(&mut look, &mut p, f, base, 1, 1).is_empty());
                assert!(run_look(&mut look, &mut p, f, base, 0, LOWER_FRAMES - 1).is_empty());
                assert_eq!(run_look(&mut look, &mut p, f, base, 0, 1), [level]);
            }
            assert!(run_look(&mut look, &mut p, f, base, 0, 900).is_empty());
            assert_eq!(adaptive_drop(p.level, 3), 0);
        }
    });
}

#[test]
fn a_spill_recovery_holds_near_textures_to_the_whole_target() {
    // An 8 GB card with 3x generation goes past its budget and back to
    // the base target. Stepped as in `pressure_tick`, with the rule of
    // `near_base_target`.
    let budget = 7_000 << 20;
    let (mut look, mut p, mut r) = (Look::default(), Pressure::default(), Recovery::NEW);
    let mut run = |used: u64, frames: u32| {
        let mut levels = Vec::new();
        for _ in 0..frames {
            with_fg(2, !r.active(), || {
                let f = Figures { budget, system: budget, used };
                look.record(look.frame + 1, Some(f));
                r.step(Some(f));
                let (card_floor, only_fg_room) = (look.pressure_floor(), look.only_fg_room());
                levels.extend(p.step(Sample { card_floor, only_fg_room, ..FULL }));
            });
        }
        levels
    };
    assert_eq!(run(budget + 1, OVER_RAISE_FRAMES * 2), [3, 4]);
    let base = target_for(budget, 0);
    assert!(run(base, RECOVER_MOST + LOWER_FRAMES - 1).is_empty());
    assert_eq!(run(base, LOWER_FRAMES + 1), [3, 2]);
}

#[test]
fn without_the_switch_the_room_for_fg_thins_near_textures_too() {
    let budget = 14_367 << 20;
    with_fg(1, false, || {
        let f = Figures { budget, system: budget, used: 0 };
        assert_eq!(f.base_target(), f.target());
        let (mut look, mut p) = (Look::default(), Pressure::default());
        for (used, levels) in [(f.target() + 1, vec![1, 2, 3]), (13_662 << 20, vec![])] {
            assert_eq!(run_look(&mut look, &mut p, f, used, 0, 900), levels);
            assert!(!look.only_fg_room());
        }
        assert_eq!(adaptive_drop(p.level, 3), 1);
    });
}

#[test]
fn map_step_fits_with_fg() {
    let budget = 10_837 << 20;
    // Level-2 hover, opening the map, then resuming generation.
    let burst = (290 + 176 + 104) << 20;
    assert!(target_for(budget, 0) + burst > budget);
    assert!(target_for(budget, fg_headroom(1)) + burst <= budget);
}

#[test]
fn a_small_cards_target_leaves_a_thirty_second_of_its_budget() {
    let f = |budget: u64| Figures { budget, system: budget, used: 0 };
    // A 6 GB laptop's budget: 5226 MB, the target 163 MB under it.
    assert_eq!(f(5226 << 20).target() >> 20, 5226 - 5226 / 32 - 1);
    // A small budget keeps the least margin.
    assert_eq!(f(4096 << 20).target(), (4096 - 160) << 20);
    // A large one a thirty-second.
    assert_eq!(f(16 << 30).target(), (16 << 30) - (512 << 20));
}

#[test]
fn sustained_over_target_reaches_level_3_without_crossing_budget() {
    let mut look = Look::default();
    let mut p = Pressure::default();
    let budget = 10_837 << 20;
    let mut f = Figures { budget, system: budget, used: 0 };
    f.used = f.target() + 1;
    assert!(!f.over_budget());
    // A skipped frame breaks the streak. Repeated samples do not advance it.
    look.record(1, Some(f));
    for elapsed in 0..(SUSTAINED_FRAMES + 100) {
        let frame = 3 + elapsed;
        look.record(frame, Some(f));
        look.record(frame, Some(f));
        let floor = look.pressure_floor();
        assert_eq!(floor, Some(if elapsed < 299 { 2 } else { 3 }));
        p.step(Sample { card_floor: floor, ..CALM });
        if elapsed == 298 {
            assert_eq!(p.level, 2);
        }
    }
    assert_eq!(p.level, 3);
    look.record(look.frame + 1, Some(Figures { used: f.target(), ..f }));
    assert_eq!(look.pressure_floor(), Some(0));
    look.record(look.frame + 1, Some(f));
    assert_eq!(look.pressure_floor(), Some(2));
}

#[test]
fn sustained_level_3_reraise_damps_instead_of_cycling() {
    // The first emergency sample also counts as the first hot frame.
    let reraise = SUSTAINED_FRAMES as u32 - 1 + RAISE_FRAMES;
    assert_eq!(reraise, 307);
    let mut p = Pressure { level: 3, ..Pressure::default() };
    let mut look = Look::default();
    let mut f = Figures { budget: 8 * GIB, system: 8 * GIB, used: 0 };
    f.used = f.target() + 1;
    assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [2]);
    for bounce in 1..=2 {
        look.record(look.frame + 1, Some(Figures { used: f.target(), ..f }));
        assert_eq!(look.pressure_floor(), Some(0));
        for frame in 1..=reraise {
            look.record(look.frame + 1, Some(f));
            let sample = Sample { card_floor: look.pressure_floor(), ..CALM };
            assert_eq!(p.step(sample), (frame == reraise).then_some(3));
        }
        assert_eq!(p.bounces, bounce);
        assert!(run(&mut p, CALM, (LOWER_FRAMES << bounce) - 1).is_empty());
        assert_eq!(p.step(CALM), Some(2));
    }

    // #3040: a 2 -> 1 lowering held this long loses its previous bounce.
    let mut p = Pressure { level: 2, bounces: 1, ..Pressure::default() };
    assert_eq!(run(&mut p, CALM, LOWER_FRAMES * 2), [1]);
    let hold = Sample { card_floor: None, ..FULL };
    assert!(run(&mut p, hold, reraise - RAISE_FRAMES).is_empty());
    assert_eq!(p.bounces, 1);
    assert_eq!(run(&mut p, OVER_TARGET, RAISE_FRAMES), [2]);
    assert_eq!(p.bounces, 0);
    assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
}

#[test]
fn emergency_levels_hold_inside_the_margin() {
    for level in [3, 4] {
        let mut p = Pressure::default();
        run(&mut p, PRESSED, RAISE_FRAMES * level);
        assert_eq!(p.level, level);
        for card_floor in [Some(2), Some(3), None] {
            assert!(run(&mut p, Sample { card_floor, ..CALM }, LOWER_FRAMES * 2).is_empty());
        }
        assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
        assert_eq!(p.step(CALM), Some(level - 1));
    }
}

#[test]
fn levels_up_to_2_still_decay_as_3040() {
    for level in [1, 2] {
        for (pool_milli, card_floor, recovers) in [
            (899, None, true),
            (900, None, false),
            (950, Some(0), true),
        ] {
            let mut p = Pressure { level, ..Pressure::default() };
            let sample = Sample { pool_milli, card_floor, ..CALM };
            assert!(run(&mut p, sample, LOWER_FRAMES - 1).is_empty());
            assert_eq!(p.step(sample), recovers.then_some(level - 1));
        }
    }
}

#[test]
fn only_usage_past_a_valid_budget_immediately_requests_emergency_pressure() {
    for budget in [EIGHT_GB_BUDGET, 16 * GIB] {
        let f = Figures { budget, system: budget, used: 0 };
        for (used, floor) in [
            (0, 0),
            (f.target(), 0),
            (f.target() + 1, 2),
            (budget, 2),
            (budget + 1, 4),
        ] {
            assert_eq!(first_floor(Figures { used, ..f }), Some(floor));
        }
    }
    assert_eq!(first_floor(Figures { budget: 0, system: 0, used: GIB }), None);
}

#[test]
fn sustained_card_overruns_raise_to_four_then_recover_at_target() {
    // #1905: both the moving DXGI budget and a lower launch cap.
    for (budget, used) in [(6629_u64, 6813_u64), (5800, 6377)] {
        let f = Figures { budget: budget << 20, system: 6629 << 20, used: used << 20 };
        let over = Sample { card_floor: first_floor(f), ..CALM };
        let mut p = Pressure::default();
        // Past the budget: straight to 3, then 4, two frames each.
        for level in [OVER_FIRST_LEVEL, MOST_PRESSURE] {
            assert!(run(&mut p, over, OVER_RAISE_FRAMES - 1).is_empty());
            assert_eq!(p.step(over), Some(level));
        }
        assert!(run(&mut p, over, 10_000).is_empty());
        let margin = Sample { card_floor: first_floor(Figures { used: f.budget, ..f }), ..CALM };
        assert!(run(&mut p, margin, LOWER_FRAMES * 3).is_empty());
        assert_eq!(run(&mut p, CALM, LOWER_FRAMES * 4), [3, 2, 1, 0]);
    }
}

#[test]
fn brief_budget_crossings_reset_the_raise_and_recovery_timers() {
    let mut p = Pressure::default();
    assert_eq!(run(&mut p, OVER_TARGET, RAISE_FRAMES * 2), [1, 2]);
    let over = Sample { card_floor: Some(MOST_PRESSURE), ..CALM };
    for _ in 0..10 {
        assert!(run(&mut p, over, OVER_RAISE_FRAMES - 1).is_empty());
        assert_eq!(p.step(OVER_TARGET), None);
    }
    assert_eq!(run(&mut p, over, OVER_RAISE_FRAMES * 2), [3, 4]);
    assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
    assert_eq!(p.step(OVER_TARGET), None);
    assert!(run(&mut p, CALM, LOWER_FRAMES - 1).is_empty());
    assert_eq!(p.step(CALM), Some(3));
    assert_eq!(run(&mut p, over, OVER_RAISE_FRAMES), [4]);
    assert!(run(&mut p, CALM, LOWER_FRAMES * 2 - 1).is_empty());
    assert_eq!(p.step(CALM), Some(3));
}

#[test]
fn a_lowering_undone_soon_after_asks_for_a_longer_calm() {
    let mut p = Pressure::default();
    run(&mut p, PRESSED, RAISE_FRAMES * 2);
    assert_eq!(p.level, 2);
    assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [1]);
    // Pressed again at once: a bounce.
    assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES), [2]);
    assert_eq!(p.bounces, 1);
    assert!(run(&mut p, CALM, LOWER_FRAMES * 2 - 1).is_empty());
    assert_eq!(run(&mut p, CALM, 1), [1]);
    // Bounces are bounded.
    for _ in 0..10 {
        run(&mut p, PRESSED, RAISE_FRAMES);
        run(&mut p, CALM, LOWER_FRAMES << MOST_BOUNCES);
    }
    assert!(p.bounces <= MOST_BOUNCES);
}

/// At the most pressure with the longest calm asked for: every lowering
/// so far was undone at once.
fn bounced() -> Pressure {
    let mut p = Pressure::default();
    run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE);
    for _ in 0..MOST_BOUNCES {
        while p.step(CALM).is_none() {}
        run(&mut p, PRESSED, RAISE_FRAMES);
    }
    assert_eq!((p.level, p.bounces), (MOST_PRESSURE, MOST_BOUNCES));
    p
}

/// A full pool with nothing refused; `card_floor` says what the card reports.
const FULL: Sample =
    Sample { refused: 0, ram_held: false, pool_milli: 950, card_floor: Some(0), only_fg_room: false };

#[test]
fn a_full_pool_with_confirmed_room_recovers_faster_as_lowerings_hold() {
    let mut p = bounced();
    // Both emergency lowerings need 600 frames to lose a bounce.
    // After leaving level 2 the ordinary 300-frame window applies again.
    for (level, calm) in [(3, 1200), (2, 600), (1, 600), (0, 300)] {
        assert!(run(&mut p, FULL, calm - 1).is_empty());
        assert_eq!(p.step(FULL), Some(level));
    }
    assert_eq!(p.bounces, 0);
}

#[test]
fn a_full_pool_without_telemetry_holds_the_level() {
    let unknown = Sample { card_floor: None, ..FULL };
    let mut p = bounced();
    assert!(run(&mut p, unknown, 10_000).is_empty());
    // No lowering has held, so nothing decays either.
    assert_eq!((p.level, p.bounces), (MOST_PRESSURE, MOST_BOUNCES));
    // Part of the way down, losing the telemetry holds it there.
    assert_eq!(run(&mut p, FULL, LOWER_FRAMES << MOST_BOUNCES), [3]);
    assert!(run(&mut p, unknown, 10_000).is_empty());
    assert_eq!(p.level, 3);
    // Calm counts from when room is confirmed again.
    assert!(run(&mut p, FULL, LOWER_FRAMES - 1).is_empty());
    assert_eq!(p.step(FULL), Some(2));
}

#[test]
fn fresh_refusals_stop_a_full_pools_recovery() {
    let refusing = Sample { refused: 1, ..FULL };
    // Soon after a lowering they undo it: back up, the longest calm again.
    let mut p = bounced();
    assert_eq!(run(&mut p, FULL, LOWER_FRAMES << MOST_BOUNCES), [3]);
    assert_eq!(run(&mut p, refusing, RAISE_FRAMES), [4]);
    assert_eq!(p.bounces, MOST_BOUNCES);
    assert!(run(&mut p, FULL, (LOWER_FRAMES << MOST_BOUNCES) - 1).is_empty());
    assert_eq!(p.step(FULL), Some(3));
    // A raise exactly at the end of the emergency window is no bounce.
    assert!(run(&mut p, FULL, EMERGENCY_BOUNCE_FRAMES - RAISE_FRAMES).is_empty());
    assert_eq!(p.bounces, MOST_BOUNCES);
    assert_eq!(run(&mut p, refusing, RAISE_FRAMES), [4]);
    assert_eq!(p.bounces, MOST_BOUNCES - 1);
}

#[test]
fn one_undone_lowering_is_one_bounce_however_far_it_is_raised() {
    let mut p = Pressure::default();
    run(&mut p, PRESSED, RAISE_FRAMES);
    assert_eq!(run(&mut p, CALM, LOWER_FRAMES), [0]);
    assert_eq!(run(&mut p, PRESSED, RAISE_FRAMES * MOST_PRESSURE), [1, 2, 3, 4]);
    assert_eq!(p.bounces, 1);
    assert!(run(&mut p, PRESSED, 10_000).is_empty());
    assert_eq!(p.bounces, 1);
}

/// Marc Mas' report (RTX 4060 8 GB, budget about 6.4 GB): closing photo
/// mode's field of view brought far objects into the nearest band, which
/// level 2 leaves whole, and the card went from 6.3 to 6.6 GB.
#[test]
fn a_photo_mode_burst_past_the_budget_thins_the_nearest_band_within_two_frames() {
    let card = Figures { budget: 6554 << 20, system: 6554 << 20, used: 6400 << 20 };
    let between = Sample { card_floor: first_floor(card), ..CALM };
    assert_eq!(between.card_floor, Some(CARD_OVER));
    let mut p = Pressure::default();
    assert_eq!(run(&mut p, between, RAISE_FRAMES * 2), [1, 2]);
    assert_eq!(adaptive_drop(p.level, 3), 0, "level 2 keeps the nearest band whole");
    let burst = Sample { card_floor: first_floor(Figures { used: 6600 << 20, ..card }), ..CALM };
    assert_eq!(p.step(burst), None, "one sample past the budget raises nothing");
    assert_eq!(p.step(burst), Some(OVER_FIRST_LEVEL));
    assert_eq!(adaptive_drop(p.level, 3), 1, "the nearest band no longer streams its finest level");
    assert_eq!(run(&mut p, burst, OVER_RAISE_FRAMES), [MOST_PRESSURE]);
    // From a card with room the first raise is to 3 as well.
    let mut q = Pressure::default();
    assert_eq!(run(&mut q, burst, OVER_RAISE_FRAMES), [OVER_FIRST_LEVEL]);
    // Returning to the margin alone cannot restore near mips.
    assert!(run(&mut p, between, LOWER_FRAMES * 8).is_empty());
    assert_eq!(run(&mut p, CALM, LOWER_FRAMES * 4), [3, 2, 1, 0]);
}

#[test]
fn a_level_two_floor_alone_does_not_bounce() {
    let mut p = Pressure::default();
    // Past the target but under the budget: the same 8-frame raise to 2.
    for level in 1..=CARD_OVER {
        assert!(run(&mut p, OVER_TARGET, RAISE_FRAMES - 1).is_empty());
        assert_eq!(p.step(OVER_TARGET), Some(level));
    }
    assert!(run(&mut p, OVER_TARGET, 100_000).is_empty());
    assert_eq!((p.level, p.bounces), (CARD_OVER, 0));
    // Pool refusals with the card under its budget keep the 8-frame raise.
    let refused = Sample { refused: 5, pool_milli: 1000, ..OVER_TARGET };
    assert!(run(&mut p, refused, RAISE_FRAMES - 1).is_empty());
    assert_eq!(p.step(refused), Some(3));
    // Single samples past the budget between ones under it never raise.
    let mut q = Pressure::default();
    let over = Sample { card_floor: Some(MOST_PRESSURE), ..CALM };
    for _ in 0..1_000 {
        assert_eq!(q.step(over), None);
        assert_eq!(q.step(CALM), None);
    }
    assert_eq!((q.level, q.bounces), (0, 0));
}

#[test]
fn the_spill_guard_trims_a_burst_past_the_budget_within_two_looks() {
    let card = 8 * GIB;
    let budget = 6554_u64 << 20;
    let burst = Figures { budget, system: budget, used: 6800 << 20 };
    assert!(spill_burst(budget, burst.used));
    assert!(!spill_burst(budget, budget + (64 << 20)), "a small overrun is not a burst");
    assert!(!spill_burst(16 * GIB, 16 * GIB + (200 << 20)), "a sixty-fourth of a large budget");
    assert!(spill_burst(16 * GIB, 16 * GIB + (256 << 20)));
    let mut g = WddmSpillGuard::new();
    assert!(!g.observe(card, burst).trim, "one look is no burst");
    let a = g.observe(card, burst);
    assert!(a.trim && a.warn);
    // The cooldown and the spares' rule are unchanged.
    for _ in 0..SPILL_TRIM_COOLDOWN_LOOKS {
        assert!(!g.observe(card, burst).trim);
    }
    assert!(g.observe(card, burst).trim);
    let mut g = WddmSpillGuard::new();
    assert!(!g.observe(card, burst).spares() && !g.observe(card, burst).spares());
}

const MIB: u64 = 1 << 20;

/// Steps `r` every 100 ms from `from` through `to` with fixed heaps.
fn hold(r: &mut Rollback, from: u64, to: u64, budget: u64, heaps: u64, taken: u64, block: u64) -> bool {
    let mut on = false;
    for now in (from..=to).step_by(100) {
        on = r.step(now, budget, heaps, taken, block, ROLLBACK_IDLE_MS);
    }
    on
}

#[test]
fn a_warm_rollback_still_waits_for_slack_and_rests_on_growth() {
    let mut r = Rollback::default();
    let (budget, block, taken) = (15 * GIB, 64 * MIB, 3 * GIB);
    let heaps = taken + 640 * MIB;
    assert!(!r.step(0, budget, heaps, taken, block, ROLLBACK_WARM_MS));
    assert!(!r.step(2_999, budget, heaps, taken, block, ROLLBACK_WARM_MS));
    assert!(r.step(3_000, budget, heaps, taken, block, ROLLBACK_WARM_MS));
    assert!(r.step(3_100, budget, heaps, taken, block, ROLLBACK_IDLE_MS));
    assert!(!r.step(3_200, budget, heaps + block, taken, block, ROLLBACK_WARM_MS));
    assert_eq!(r.rest_until, 3_200 + ROLLBACK_REST_MS);
}

#[test]
fn rollback_floors_follow_the_card_and_keep_three_blocks() {
    assert_eq!(rollback_floor(EIGHT_GB_BUDGET, 32 * MIB), 128 * MIB);
    assert_eq!(rollback_floor(SHARE_UNDER - 1, 32 * MIB), 128 * MIB);
    assert_eq!(rollback_floor(SHARE_UNDER, 32 * MIB), 192 * MIB);
    assert_eq!(rollback_floor(11 * GIB, 32 * MIB), 192 * MIB);
    assert_eq!(rollback_floor(12 * GIB, 32 * MIB), 192 * MIB);
    assert_eq!(rollback_floor(15 * GIB, 64 * MIB), 320 * MIB);
    assert_eq!(rollback_floor(16 * GIB, 128 * MIB), 384 * MIB);
    assert_eq!(rollback_floor(22 * GIB, 128 * MIB), 384 * MIB);
    assert_eq!(rollback_floor(EIGHT_GB_BUDGET, 64 * MIB), 192 * MIB);
}

/// Dusk on a 16 GB card: night's lamps stream in, daytime textures leave
/// 640 MiB stranded. Nothing moves until it has stayed for the idle time;
/// the heaps go back at most two blocks a second; the rollback ends at
/// its floor, which stays as the warm reserve.
#[test]
fn a_night_burst_rolls_back_paced_to_the_warm_reserve() {
    let (budget, block) = (15 * GIB, 64 * MIB);
    let taken = 5 * GIB;
    let mut heaps = taken + 640 * MIB;
    let mut r = Rollback::default();
    assert!(!hold(&mut r, 0, ROLLBACK_IDLE_MS - 100, budget, heaps, taken, block));
    assert!(r.step(ROLLBACK_IDLE_MS, budget, heaps, taken, block, ROLLBACK_IDLE_MS));
    assert_eq!(r.starts, 1);
    // Two blocks within one second pause it until the next.
    let mut now = ROLLBACK_IDLE_MS + 100;
    heaps -= block;
    assert!(r.step(now, budget, heaps, taken, block, ROLLBACK_IDLE_MS));
    now += 100;
    heaps -= block;
    assert!(!r.step(now, budget, heaps, taken, block, ROLLBACK_IDLE_MS), "two blocks in a second are the most");
    assert!(!r.step(now + 500, budget, heaps, taken, block, ROLLBACK_IDLE_MS));
    now = ROLLBACK_IDLE_MS + 1_000;
    assert!(r.step(now, budget, heaps, taken, block, ROLLBACK_IDLE_MS), "a new second goes on");
    // Down to the floor: ended, the reserve kept, the bytes counted.
    heaps -= 4 * block;
    assert!(heaps - taken < rollback_floor(budget, block));
    assert!(!r.step(now + 100, budget, heaps, taken, block, ROLLBACK_IDLE_MS));
    assert_eq!(r.released, 6 * block);
    assert!(r.above_since.is_none() && r.second.is_none());
    // Back to steady: the reserve stays, however long.
    assert!(!hold(&mut r, now + 200, now + 60_000, budget, heaps, taken, block));
    assert_eq!(r.starts, 1);
}

/// A 16 GB card with 3 GB unused keeps what a scene left behind for the
/// next one, and gives it back once the card fills.
#[test]
fn a_card_with_room_keeps_its_stranded_space_until_it_fills() {
    let (budget, block, taken) = (15 * GIB, 64 * MIB, 2 * GIB);
    let card = |used| Figures { budget, system: budget, used };
    let target = card(0).target();
    assert_eq!(card(target - 3 * GIB).spare(), SPARE_MOST);
    assert_eq!(card(target - 400 * MIB).spare(), 400 * MIB);
    assert_eq!((card(target + 1).spare(), card(budget + 1).spare()), (0, 0));
    // Smaller cards keep to their floors.
    assert_eq!(Figures { budget: 12 * GIB, system: 12 * GIB, used: GIB }.spare(), 0);
    assert_eq!(Figures { budget: 0, system: 0, used: GIB }.spare(), 0);
    let heaps = taken + 700 * MIB;
    let mut r = Rollback { spare: card(target - 3 * GIB).spare(), ..Rollback::default() };
    assert!(!hold(&mut r, 0, 60_000, budget, heaps, taken, block));
    r.spare = card(target - 400 * MIB).spare();
    assert!(hold(&mut r, 60_100, 60_100 + ROLLBACK_IDLE_MS, budget, heaps, taken, block));
    // Down to what there is room for, and no further.
    assert!(!r.step(70_000, budget, taken + 390 * MIB, taken, block, ROLLBACK_IDLE_MS));
    assert_eq!(r.starts, 1);
}

/// Four fifths of a 16 GB card are in use once the world is there: what
/// streams in after that still goes to the card while it has room.
#[test]
fn copies_go_on_to_a_large_card_under_its_target() {
    let budget = 15 * GIB;
    let features = feature_reserve_bytes(true, true, 1, true);
    let room = |used, reserve| placement_room_since(Figures { budget, system: budget, used }, 0, true, features, reserve);
    let target = Figures { budget, system: budget, used: 0 }.target();
    assert_eq!(room(12 * GIB, None), target - COPIES_LEAVE - 12 * GIB);
    assert_eq!(room(target - COPIES_LEAVE, None), 0);
    // A reserve that was asked for holds, and so does a smaller card's cap.
    assert_eq!(room(12 * GIB, Some(GIB)), 0);
    let small = Figures { budget: 12 * GIB, system: 12 * GIB, used: 10 * GIB };
    assert_eq!(placement_room_since(small, 0, false, 0, None), 0);
}

/// The stranded space must stay past the floor for the whole idle time: a
/// dip under it starts the wait again.
#[test]
fn a_rollback_waits_for_the_stranded_space_to_settle() {
    let (budget, block, taken) = (12 * GIB, 64 * MIB, 4 * GIB);
    let high = taken + GIB;
    let mut r = Rollback::default();
    assert!(!hold(&mut r, 0, 7_000, budget, high, taken, block));
    assert!(!r.step(7_100, budget, taken + 100 * MIB, taken, block, ROLLBACK_IDLE_MS));
    assert!(!hold(&mut r, 7_200, 7_200 + ROLLBACK_IDLE_MS - 100, budget, high, taken, block));
    assert!(r.step(7_200 + ROLLBACK_IDLE_MS, budget, high, taken, block, ROLLBACK_IDLE_MS));
}

/// A heap made while a rollback runs (the title wants the room again) or
/// a run that gives nothing back rests it: no thrash.
#[test]
fn growth_or_futility_rests_the_rollback() {
    let (budget, block, taken) = (16 * GIB, 64 * MIB, 6 * GIB);
    let heaps = taken + GIB;
    let mut r = Rollback::default();
    assert!(hold(&mut r, 0, ROLLBACK_IDLE_MS, budget, heaps, taken, block));
    let now = ROLLBACK_IDLE_MS + 100;
    assert!(!r.step(now, budget, heaps + block, taken, block, ROLLBACK_IDLE_MS));
    assert_eq!(r.rest_until, now + ROLLBACK_REST_MS);
    assert!(!hold(&mut r, now, now + ROLLBACK_REST_MS - 100, budget, heaps, taken, block));
    let back = now + ROLLBACK_REST_MS;
    assert!(!hold(&mut r, back, back + ROLLBACK_IDLE_MS - 100, budget, heaps, taken, block));
    let start = back + ROLLBACK_IDLE_MS;
    assert!(r.step(start, budget, heaps, taken, block, ROLLBACK_IDLE_MS));
    assert_eq!(r.starts, 2);
    // Nothing given back for the futile time: rests.
    assert!(hold(&mut r, start + 100, start + ROLLBACK_FUTILE_MS - 100, budget, heaps, taken, block));
    assert!(!r.step(start + ROLLBACK_FUTILE_MS, budget, heaps, taken, block, ROLLBACK_IDLE_MS));
    assert_eq!(r.rest_until, start + ROLLBACK_FUTILE_MS + ROLLBACK_REST_MS);
}

#[test]
fn no_rollback_without_a_budget_or_an_allocator() {
    let mut r = Rollback::default();
    assert!(!hold(&mut r, 0, 30_000, 0, 8 * GIB, GIB, 64 * MIB));
    assert!(!hold(&mut r, 0, 30_000, 16 * GIB, 8 * GIB, GIB, 0));
    assert_eq!(r.starts, 0);
}

/// A rollback opens the compaction's check under the placement cap only
/// on cards at or over [`SHARE_UNDER`] (10 GiB): a tight card
/// keeps its threshold, which its GPU detile arenas go by.
#[test]
fn a_rollback_lowers_the_compaction_check_only_from_ten_gib() {
    assert_eq!(SHARE_UNDER, 10 << 30);
    for budget in [EIGHT_GB_BUDGET, 9 * GIB, SHARE_UNDER - 1] {
        let f = Figures { budget, system: budget, used: budget / 2 };
        assert_eq!(rollback_threshold(f, true), None);
        assert!(share_by_budget(budget) && rollback_floor(budget, 32 * MIB) == 128 * MIB);
    }
    for budget in [SHARE_UNDER, 12 * GIB, 16 * GIB, 24 * GIB] {
        let f = Figures { budget, system: budget, used: budget / 2 };
        assert_eq!(rollback_threshold(f, true), Some(0));
        assert_eq!(rollback_threshold(f, false), None);
        assert!(!share_by_budget(budget));
    }
}

/// Tequila 0.4.3 invariant: alias pools are shared only under 10 GiB.
#[test]
fn alias_pools_are_shared_only_under_ten_gib() {
    assert_eq!(SHARE_UNDER, 10 << 30);
    for budget in [EIGHT_GB_BUDGET, 9 * GIB, SHARE_UNDER - 1] {
        assert!(share_by_budget(budget), "{budget}");
    }
    for budget in [SHARE_UNDER, 12 * GIB, 16 * GIB, 24 * GIB] {
        assert!(!share_by_budget(budget), "{budget}");
    }
}
