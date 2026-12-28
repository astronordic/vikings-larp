use super::{AtomicU64, CompactionMode, Mips, Relaxed, RwLock, compaction_mode, compaction_pressure, try_trim};
use crate::cardmem::{Figures, compaction_threshold_for};
use super::{COMPACT_HEAPS, GOING_FRAMES, KeptCap, PendingDrops};
use super::maintenance::sparse_heap_rank;

const GIB: u64 = 1 << 30;

fn card(budget: u64, used: u64) -> Option<Figures> {
    Some(Figures {
        budget,
        used,
        system: 32 * GIB,
    })
}

#[test]
fn a_burst_of_drops_shares_one_entry_until_both_deadlines_pass() {
    let mut pending = PendingDrops::default();
    for _ in 0..1024 {
        pending.record(9, 1, 4096);
    }
    assert_eq!(pending.batches.len(), 1);
    pending.record(10, 1, 32);
    pending.record(10, 2, 64);
    pending.expire(9, GOING_FRAMES);
    assert_eq!(pending.bytes, (4 << 20) + 96);
    pending.expire(9, 1 + GOING_FRAMES);
    assert_eq!(pending.bytes, 96);
    pending.expire(10, 1 + GOING_FRAMES);
    assert_eq!(pending.bytes, 64);
    pending.expire(10, 2 + GOING_FRAMES);
    assert_eq!(pending.bytes, 0);
    assert!(pending.batches.is_empty());
}

#[test]
fn sparse_heap_ranks_keep_the_first_match_at_each_size() {
    for len in [0, 1, 15, 16, COMPACT_HEAPS, COMPACT_HEAPS + 1] {
        let mut heaps: Vec<_> = (0..len as u64).rev().map(|h| h * 2).collect();
        if len > 1 {
            heaps[1] = 0;
        }
        let rank = sparse_heap_rank(&heaps, true);
        let linear = sparse_heap_rank(&heaps, false);
        for heap in 0..=len as u64 * 2 {
            assert_eq!(rank(heap), heaps.iter().position(|&h| h == heap));
            assert_eq!(rank(heap), linear(heap));
        }
    }
}

#[test]
fn denser_sources_require_worker_pressure_or_spill_recovery() {
    use super::{sparse_cutoff, SPARSE_MILLI};
    use CompactionMode::{UnderPressure, Worker};
    for budget in [8 * GIB, 12 * GIB] {
        assert_eq!(sparse_cutoff(Worker, budget, true, false, 4), 625);
        assert_eq!(sparse_cutoff(Worker, budget, true, false, 5), SPARSE_MILLI);
        assert_eq!(sparse_cutoff(Worker, budget, false, false, 4), SPARSE_MILLI);
        assert_eq!(sparse_cutoff(UnderPressure, budget, true, false, 4), SPARSE_MILLI);
    }
    assert_eq!(sparse_cutoff(Worker, 16 * GIB, false, true, 4), 625);
    assert_eq!(sparse_cutoff(Worker, 16 * GIB, false, true, 5), SPARSE_MILLI);
    assert_eq!(sparse_cutoff(UnderPressure, 16 * GIB, false, true, 4), SPARSE_MILLI);
    for budget in [0, 12 * GIB + 1, 16 * GIB] {
        assert_eq!(sparse_cutoff(Worker, budget, true, false, 4), SPARSE_MILLI);
    }
}

fn kept_mips(count: usize) -> Mips {
    use super::{Hosted, Name, Stored};
    let mut m = Mips::default();
    for i in 0..count as u64 {
        let name = Name { path: 0, index: i as u32, first: 0 };
        m.store.kept.insert(i, name);
        m.store.by_name.insert(name, Stored {
            hosted: Hosted::for_compaction_test(i),
            key: [0; 14],
            users: 0,
            since: i,
            kept_at: i,
            bytes: 1,
            hashes: None,
        });
    }
    m.store.kept_bytes = count as u64;
    m.store.tick = count as u64;
    m
}

#[test]
fn cold_trim_preserves_active_recent_protected_and_reserved_mips() {
    let mut m = kept_mips(6);
    let store = &mut m.store;
    let name = super::Name { path: 0, index: 1, first: 0 };
    let (active, _) = store.find(name, &[0; 14], 0).unwrap();
    let mut gone = Vec::new();
    store.guard = crate::keptagain::Guard::forced(true);
    assert_eq!(store.take_cold(9, 0, |_| true, &mut gone), 0);
    store.guard = crate::keptagain::Guard::forced(false);
    assert_eq!(store.take_cold(10, 0, |at| at < 3, &mut gone), 2);
    assert_eq!(store.take_cold(10, 0, |_| true, &mut gone), 0);
    assert_eq!(store.take_cold(11, 2, |_| true, &mut gone), 1);
    assert_eq!((store.kept_bytes, store.going.bytes, gone.len()), (2, 3, 3));
    assert_eq!(store.kept.values().map(|n| n.index).collect::<Vec<_>>(), [4, 5]);
    assert_eq!(store.by_name[&name].users, 1);
    assert!(std::sync::Arc::ptr_eq(&active, &store.by_name[&name].hosted));
}

#[test]
fn cold_trim_bounds_count_and_bytes_and_allows_one_large_entry() {
    use super::{COLD_BYTES, COLD_TEXTURES};
    let mut m = kept_mips(COLD_TEXTURES + 3);
    let store = &mut m.store;
    store.guard = crate::keptagain::Guard::forced(false);
    let mut gone = Vec::new();
    assert_eq!(store.take_cold(1, 0, |_| true, &mut gone), COLD_TEXTURES as u64);
    for (name, bytes) in store.kept.values().zip([COLD_BYTES - 1, 2, COLD_BYTES + 1]) {
        store.by_name.get_mut(name).unwrap().bytes = bytes;
    }
    store.kept_bytes = 2 * COLD_BYTES + 2;
    for (frame, expected) in [(2, COLD_BYTES - 1), (3, 2), (4, COLD_BYTES + 1)] {
        assert_eq!(store.take_cold(frame, 0, |_| true, &mut gone), expected);
    }
    assert!(store.kept.is_empty() && store.by_name.is_empty());
    assert_eq!(store.kept_bytes, 0);
}

#[test]
fn sparse_eviction_is_bounded_and_preserves_newer_resident_hits() {
    use super::{Name, SYNC_TRIM_EVICTIONS};
    let mut m = kept_mips(SYNC_TRIM_EVICTIONS + 3);
    let store = &mut m.store;
    let dropped = store.take_where(2, |s| s.hosted.heap() != 0).len() as u64;
    assert_eq!(dropped, SYNC_TRIM_EVICTIONS as u64);
    assert_eq!((store.kept.len(), store.by_name.len(), store.kept_bytes, store.going.bytes), (3, 3, 3, dropped));
    let name = Name { path: 0, index: SYNC_TRIM_EVICTIONS as u32 + 1, first: 0 };
    let (hosted, _) = store.find(name, &[0; 14], 0).unwrap();
    assert_eq!(hosted.heap(), name.index as u64);
    assert_eq!(store.take_where(3, |s| s.hosted.heap() != 0).len(), 1);
    assert_eq!(store.by_name[&name].users, 1);
    assert_eq!(store.kept_bytes, 1);
    assert_eq!(store.kept.first_key_value().unwrap().0, &0);
}

#[test]
fn protected_entries_rotate_once_and_keep_their_store_keys() {
    let mut m = kept_mips(3);
    let store = &mut m.store;
    store.guard = crate::keptagain::Guard::forced(true);
    let now = crate::keptagain::now_ms();
    for i in 0..2 {
        store.guard.dropped((0, i, 0), now);
        store.guard.asked((0, i, 0), now, 2);
    }
    assert_eq!(store.drop_oldest(1), Some(1));
    assert_eq!(store.drop_oldest(1), None);
    assert_eq!(store.kept.values().map(|name| name.index).collect::<Vec<_>>(), [0, 1]);
    for (since, name) in &store.kept {
        assert_eq!(store.by_name[name].since, *since);
    }
}

#[test]
fn large_kept_limit_requires_ram_and_commit_with_hysteresis() {
    use super::kept_ram_hysteresis as healthy;
    let ram = 32 << 30;
    let enter = (8 << 30, 512 << 20);
    let stay = (6 << 30, 256 << 20);
    assert!(!healthy(false, 30 << 30, enter.0, enter.1));
    assert!(!healthy(false, ram, enter.0 - 1, enter.1));
    assert!(!healthy(false, ram, enter.0, enter.1 - 1));
    assert!(healthy(false, ram, enter.0, enter.1));
    assert!(!healthy(false, ram, stay.0, stay.1));
    assert!(healthy(true, ram, stay.0, stay.1));
    assert!(!healthy(true, ram, stay.0 - 1, stay.1));
    assert!(!healthy(true, ram, stay.0, stay.1 - 1));
    let high = card(24 * GIB, 0);
    assert_eq!(KeptCap::Default.gated_limit(high, 0, 0, false), 2 * GIB);
    assert_eq!(KeptCap::Default.gated_limit(high, 0, 0, true), 512 << 20);
    assert_eq!(KeptCap::Manual(GIB).gated_limit(high, 0, 0, true), GIB);
}

#[test]
fn a_long_frame_tracks_the_sample_returned_by_the_read_and_the_ram_gate() {
    let mut m = kept_mips(1);
    let store = &mut m.store;
    let high = card(24 * GIB, 0);
    assert!(store.trim_at(32, 10, 1, false, || (2, high)));
    assert_eq!(store.looked, Some((10, 2, false)));
    assert!(store.trim_at(32, 10, 2, false, || panic!("sample unchanged")));
    assert!(store.trim_at(32, 10, 2, true, || (2, high)));
    assert_eq!(store.looked, Some((10, 2, true)));
    assert!(store.trim_at(32, 10, 3, true, || (3, card(6 * GIB, 0))));
    assert_eq!(store.looked, Some((10, 3, true)));
    assert!(store.trim_at(32, 11, 3, true, || (4, high)));
    assert_eq!(store.looked, Some((11, 4, true)));
}

#[test]
fn lost_budget_evicts_within_a_frame_even_with_a_manual_cap() {
    for lost in [None, card(0, GIB)] {
        for cap in [KeptCap::Default, KeptCap::Manual(GIB), KeptCap::Auto(GIB), KeptCap::Vram] {
            assert_eq!(cap.limit(lost, GIB, GIB), 0);
        }
        let mut m = kept_mips(2);
        let store = &mut m.store;
        store.limit = GIB;
        store.looked = Some((10, 1, false));
        assert!(store.trim_at(1, 10, 1, false, || panic!("sample unchanged")));
        assert!(!store.trim_at(1, 10, 2, false, || (2, lost)));
        assert_eq!(store.limit, 0);
        assert!(store.trim_at(1, 10, 2, false, || (2, lost)));
        assert!(store.kept.is_empty() && store.by_name.is_empty());
        assert_eq!(store.going.bytes, 2);
        assert!(store.trim_at(1, 10, 3, false, || (3, card(16 * GIB, 0))));
        assert_eq!(store.looked, Some((10, 3, false)));
    }
}

#[test]
fn overflowing_mib_overrides_fall_back_without_wrapping() {
    let max = u64::MAX >> 20;
    let parse = |mb: u64| KeptCap::parse(Some(&mb.to_string()), None);
    assert!(matches!(parse(max), KeptCap::Manual(bytes) if bytes == max << 20));
    for mb in [max + 1, max + 2, u64::MAX] {
        assert!(matches!(parse(mb), KeptCap::Default));
        assert!(matches!(KeptCap::parse(Some(&mb.to_string()), Some("2")), KeptCap::Auto(_)));
    }
}

#[test]
fn empty_cache_invalidates_the_previous_scene_budget() {
    let mut m = kept_mips(0);
    m.store.looked = Some((crate::frame::current(), crate::cardmem::sample_id(), false));
    m.store.limit = 256 << 20;
    super::sync_kept_bytes(&mut m);
    assert_eq!((m.store.looked, m.store.limit), (None, 0));
}

#[test]
fn a_bounded_submission_trim_leaves_remaining_evictions_for_the_worker() {
    use super::SYNC_TRIM_EVICTIONS;
    let count = SYNC_TRIM_EVICTIONS + 3;
    let mut m = kept_mips(count);
    let frame = crate::frame::current();
    m.store.looked = Some((frame, crate::cardmem::sample_id(), false));
    let mips = RwLock::new(Some(m));
    let last = AtomicU64::new(u64::MAX);
    assert!(try_trim(&mips, &last, frame));
    assert_ne!(last.load(Relaxed), frame);
    let mut guard = mips.write().unwrap();
    let store = &mut guard.as_mut().unwrap().store;
    assert_eq!(store.kept_bytes, 3);
    assert_eq!(store.kept.first_key_value().unwrap().0, &(SYNC_TRIM_EVICTIONS as u64));
    store.trim();
    assert!(store.kept.is_empty());
    assert_eq!(store.going.bytes, count as u64);
}

#[test]
fn contended_trim_leaves_the_frame_available_for_a_split_submission() {
    let mips = RwLock::new(Some(Mips::default()));
    let last = AtomicU64::new(10);
    let worker = mips.write().unwrap();
    assert!(!try_trim(&mips, &last, 11));
    assert_eq!(last.load(Relaxed), 10);
    drop(worker);
    assert!(try_trim(&mips, &last, 11));
    assert!(!try_trim(&mips, &last, 11));
    assert!(try_trim(&mips, &last, 12));
}

#[test]
fn heap_scans_require_pressure_or_an_explicit_override() {
    assert_eq!(compaction_mode(None), CompactionMode::Worker);
    for value in [" WoRkEr ", "unknown"] {
        assert_eq!(compaction_mode(Some(value)), CompactionMode::Worker);
    }
    for value in ["1", " SyNc "] {
        assert_eq!(compaction_mode(Some(value)), CompactionMode::UnderPressure);
    }
    assert_eq!(compaction_mode(Some("0")), CompactionMode::Off);
    assert_eq!(compaction_mode(Some(" Off ")), CompactionMode::Off);
    assert_eq!(compaction_mode(Some(" Always ")), CompactionMode::Always);
    assert_eq!(compaction_pressure(None, false), None);
    assert_eq!(compaction_pressure(None, true), Some(false));
    let invalid = Figures { budget: 0, system: 0, used: 4 << 30 };
    assert_eq!(compaction_pressure(Some((invalid, 0)), false), None);
    assert_eq!(compaction_pressure(Some((invalid, 0)), true), Some(false));
    let f = Figures { budget: 16 << 30, system: 16 << 30, used: 8 << 30 };
    let threshold = compaction_threshold_for(f, false);
    assert_eq!(compaction_pressure(Some((f, threshold)), false), None);
    assert_eq!(compaction_pressure(Some((f, threshold)), true), Some(false));
    let busy = Figures { used: 13 << 30, ..f };
    assert_eq!(compaction_pressure(Some((busy, threshold)), false), Some(false));
}

#[test]
fn compaction_needs_both_movable_slack_and_compatible_destinations() {
    use super::movable_pools;
    const B: u64 = 32 << 20;
    assert!(!movable_pools(8 * B, 4 * B, B, 0, true, 16 * GIB, 0));
    assert!(!movable_pools(8 * B, 7 * B, B, B, true, 16 * GIB, 0));
    assert!(movable_pools(8 * B, 6 * B, B, B, true, 8 * GIB, 0));
    assert!(!movable_pools(8 * B, 6 * B, B, B, true, 16 * GIB, 0));
    assert!(movable_pools(8 * B, 5 * B, B, B, true, 16 * GIB, 0));
    assert!(!movable_pools(40 * B, 37 * B, B, B, false, 16 * GIB, 0));
    assert!(movable_pools(40 * B, 37 * B, B, B, true, 16 * GIB, 0));
    assert!(movable_pools(8 * B, 4 * B, B, B, false, 16 * GIB, 0));
}

#[test]
fn idle_compaction_reopens_on_mutation_progress_refusal_or_deadline() {
    let mut scan = super::QuietScan::default();
    let mut sparse = super::SparseHeaps {
        ids: vec![1, 2], page: 0, revisions: [0; COMPACT_HEAPS], pressure: Default::default(),
    };
    let mut counts = [0; 4];
    for frame in 1..=3 {
        assert!(!scan.skip(&sparse, frame, counts));
    }
    assert!(scan.skip(&sparse, 4, counts));
    assert!(scan.skip(&sparse, 26, counts));
    assert!(!scan.skip(&sparse, 27, counts));
    sparse.revisions[1] += 1;
    assert!(!scan.skip(&sparse, 28, counts));
    for frame in 29..=36 {
        counts[3] += 4;
        assert!(!scan.skip(&sparse, frame, counts));
    }
    for frame in 37..=38 {
        assert!(!scan.skip(&sparse, frame, counts));
    }
    assert!(scan.skip(&sparse, 39, counts));
    counts[0] += 1;
    assert!(!scan.skip(&sparse, 40, counts));
}

#[test]
fn only_constrained_budgets_get_preventive_worker_scans() {
    use super::scan_threshold;
    for budget in [8 * GIB, 10 * GIB, 10 * GIB + 1, 12 * GIB, 16 * GIB, 24 * GIB] {
        let f = card(budget, 0).unwrap();
        let placement = compaction_threshold_for(f, false);
        let threshold = scan_threshold(CompactionMode::Worker, budget, placement);
        assert_eq!(threshold, if budget <= 12 * GIB { budget * 72 / 100 } else { placement });
        assert_eq!(scan_threshold(CompactionMode::UnderPressure, budget, placement), placement);
        assert_eq!(scan_threshold(CompactionMode::Worker, budget, 0), 0);
        let scan = |used| compaction_pressure(Some((Figures { used, ..f }, threshold)), false);
        assert_eq!(scan(threshold), None);
        assert_eq!(scan(threshold + 1), Some(false));
        assert_eq!(scan(f.target() + 1), Some(true));
    }
    let f = card(15280 << 20, 10172 << 20).unwrap();
    let threshold = scan_threshold(CompactionMode::Worker, f.budget, compaction_threshold_for(f, false));
    assert_eq!(compaction_pressure(Some((f, threshold)), false), None);
}

#[test]
fn compaction_wakes_past_the_placement_cap_but_still_requires_fragmentation() {
    const B: u64 = 32 << 20;
    let budget = 71 * (1 << 30) / 10;
    let f = Figures { budget, system: budget, used: 0 };
    let scan = |used, upscaler| {
        compaction_pressure(Some((Figures { used, ..f }, compaction_threshold_for(f, upscaler))), false)
    };
    for upscaler in [false, true] {
        let cap = compaction_threshold_for(f, upscaler);
        assert_eq!(scan(cap, upscaler), None);
        let over = scan(cap + 1, upscaler).unwrap();
        assert!(!over);
        assert!(!crate::texheap::compaction_wanted(40 * B, 37 * B, B, over, budget, 0));
        assert!(crate::texheap::compaction_wanted(40 * B, 30 * B, B, over, budget, 0));
    }
    assert_eq!(scan(compaction_threshold_for(f, true) + 1, false), None);
    assert_eq!(scan(f.target(), false), Some(false));
    let over = scan(f.target() + 1, false).unwrap();
    assert!(over);
    assert!(crate::texheap::compaction_wanted(40 * B, 37 * B, B, over, budget, 0));
}

#[test]
fn the_mip_ceiling_scales_with_the_target_and_honours_explicit_limits() {
    let default = KeptCap::parse(None, None);
    let high = card(24 * GIB, 8 * GIB);
    assert_eq!(default.limit(card(2 * GIB, 0), 0, 0), 128 << 20);
    assert_eq!(default.limit(card(8 * GIB, 0), 0, 0), (7936 << 20) / 48);
    assert_eq!(default.limit(card(10 * GIB, 0), 0, 0), (9920 << 20) / 48);
    for budget in [10 * GIB + 1, 12 * GIB, 15280 << 20, 24 * GIB] {
        // A card near its target keeps the 512 MiB floor.
        let mut f = card(budget, 0).unwrap();
        f.used = f.target();
        assert_eq!(default.limit(Some(f), 0, 0), 512 << 20);
    }
    // An unknown automatic setting is the default: roomy on this card.
    assert_eq!(KeptCap::parse(None, Some("8")).limit(high, 0, 0), KeptCap::Default.limit(high, 0, 0));
    assert_eq!(KeptCap::Default.limit(high, 0, 0), 2 * GIB);
    assert_eq!(KeptCap::parse(Some("0"), Some("4")).limit(high, 0, 0), 0);
    let manual = KeptCap::parse(Some(" 6144 "), Some("2"));
    assert_eq!(manual.limit(high, 0, 0), 6 * GIB);
}

/// Tequila 0.3.0 feedback: ADS zoom thrashed the 512 MiB cache on 16 GB
/// cards with gigabytes free.
#[test]
fn the_default_limit_grows_with_free_room_and_falls_at_once() {
    use super::{KEPT_ROOMY_MOST, KEPT_ROOMY_STEP, roomy_kept_limit};
    let budget = 15280 << 20;
    let at = |free: u64, kept: u64| {
        let mut f = card(budget, 0).unwrap();
        f.used = (f.target() - free) + kept;
        f
    };
    let reserve = at(0, 0).reserve();
    // 3 GiB free past the reserves: 1.5 GiB; at least 3.5 GiB: 2 GiB.
    assert_eq!(roomy_kept_limit(at(3 * GIB + reserve, 0), 0, 0, 0), 3 * GIB / 2);
    assert_eq!(roomy_kept_limit(at(5 * GIB + reserve, 0), 0, 0, 0), KEPT_ROOMY_MOST);
    // Little room: the 512 MiB floor, as before.
    assert_eq!(roomy_kept_limit(at(GIB, 0), 0, 0, 0), 512 << 20);
    // Filling the cache does not lower its own limit.
    assert_eq!(roomy_kept_limit(at(3 * GIB + reserve, 3 * GIB / 2), 3 * GIB / 2, 3 * GIB / 2, 0), 3 * GIB / 2);
    // The frame generation reserve is kept free too.
    assert_eq!(roomy_kept_limit(at(3 * GIB + reserve, 0), 0, 0, GIB / 2), GIB);
    // A small rise keeps the previous limit; a drop applies at once.
    let previous = 3 * GIB / 2;
    let rise = at(3 * GIB + reserve + KEPT_ROOMY_STEP, 0);
    assert_eq!(roomy_kept_limit(rise, 0, previous, 0), previous);
    let fall = at(3 * GIB + reserve - KEPT_ROOMY_STEP, 0);
    assert_eq!(roomy_kept_limit(fall, 0, previous, 0), previous - KEPT_ROOMY_STEP);
    // Tight and compact (<= 12 GiB) budgets stay at their fixed base limit.
    let small = card(6 * GIB, 0).unwrap();
    assert_eq!(roomy_kept_limit(small, 0, 0, 0), super::kept_limit(small));
    let mid12 = card(11 * GIB, 0).unwrap();
    assert_eq!(roomy_kept_limit(mid12, 0, 0, 0), 512 << 20);
}

// Adapted from VODKA v0.9.0 (efeaa2a53), GPL-3.0-or-later.
#[test]
fn the_room_for_fg_does_not_empty_the_kept_mips() {
    use super::{asked_free, kept_deficit, kept_limit};
    let mb = |budget: u64, used: u64| card(budget << 20, used << 20).unwrap();
    crate::cardmem::with_fg(2, true, || {
        // An 8 GB card with 3x generation, under both targets (#4993).
        let f = mb(7190, 6398);
        assert_eq!((f.target() >> 20, f.base_target() >> 20), (6517, 6965));
        assert_eq!(asked_free(f), 0);
        // Inside the margin and past the budget the store still drains.
        for used in [f.base_target(), f.base_target() + 1, f.budget, f.budget + (64 << 20)] {
            assert_eq!(asked_free(Figures { used, ..f }), f.reserve() + used - f.base_target());
        }
        // The fixed limit of a small card does not follow the rate.
        assert_eq!(kept_limit(f), f.base_target() / 48);
    });
    // A 16 GB card of a played session: heaps with 281 MB of holes.
    let f = mb(14_663, 13_300);
    crate::cardmem::with_fg(1, false, || assert!(kept_deficit(asked_free(f), 0, 281 << 20) > 100 << 20));
    crate::cardmem::with_fg(1, true, || {
        assert_eq!(kept_deficit(asked_free(f), 0, 281 << 20), 0);
        // The store is asked for all it may hold there before the use
        // reaches the room for frame generation.
        let full = Figures { used: f.target(), ..f };
        assert!(kept_deficit(asked_free(full), 0, 0) >= kept_limit(f));
    });
    // Without generation nothing changes.
    crate::cardmem::with_fg(0, true, || {
        let f = mb(14_663, 14_000);
        assert_eq!(f.base_target(), f.target());
        assert_eq!(asked_free(f), f.used + f.reserve() - f.target());
    });
}

#[test]
fn auto_follows_the_effective_budget_and_headroom() {
    let auto = KeptCap::parse(None, Some("4"));
    let high = card(24 * GIB, 8 * GIB);
    assert_eq!(KeptCap::parse(None, Some("2")).limit(high, 0, 0), 2 * GIB);
    assert_eq!(auto.limit(high, 0, 0), 4 * GIB);
    assert_eq!(auto.limit(card(16 * GIB, 4 * GIB), 0, 0), 4 * GIB);
    let reduced = card(16 * GIB - (256 << 20), 4 * GIB);
    assert_eq!(auto.limit(reduced, 0, 4 * GIB), 4 * GIB - (128 << 20));
    let small = card(6 * GIB, 0);
    let base = KeptCap::Default.limit(small, 0, 0);
    assert_eq!(auto.limit(small, 0, 2 * GIB), base);
    assert_eq!(auto.limit(card(24 * GIB, 22 * GIB), 0, 4 * GIB), 512 << 20);
    assert_eq!(auto.limit(card(0, 0), GIB, 4 * GIB), 0);
    assert_eq!(auto.limit(None, GIB, 4 * GIB), 0);
    assert_eq!(KeptCap::Manual(GIB).limit(None, GIB, GIB), 0);
}

#[test]
fn vram_policy_scales_with_budget_and_preserves_headroom() {
    let vram = KeptCap::Vram;
    assert_eq!(vram.limit(card(16 * GIB, 4 * GIB), 0, 0), 3 * GIB);
    assert_eq!(vram.limit(card(24 * GIB, 8 * GIB), 0, 0), 4 * GIB);
    let crowded = card(16 * GIB, 15 * GIB);
    assert_eq!(vram.limit(crowded, 2 * GIB, 2 * GIB), GIB);
    let small = card(8 * GIB, 2 * GIB);
    assert_eq!(vram.limit(small, 0, 0), KeptCap::Default.limit(small, 0, 0));
}

#[test]
fn auto_ignores_small_fluctuations_but_stops_growth_at_the_reserve() {
    let auto = KeptCap::Auto(4 * GIB);
    let mut tight = card(24 * GIB, 0).unwrap();
    tight.used = tight.target() - tight.reserve() - (200 << 20);
    assert_eq!(auto.limit_with_reserve(Some(tight), GIB, 0, 256 << 20), GIB);
    assert_eq!(auto.limit_with_reserve(Some(tight), GIB, 0, 0), GIB + (100 << 20));
    let limit = auto.limit(card(24 * GIB, 16 * GIB), 0, 0);
    assert_eq!(limit, 3200 << 20);
    let drift = card(24 * GIB, 16 * GIB + (128 << 20));
    assert_eq!(auto.limit(drift, 0, limit), limit);
    assert!(auto.limit(card(24 * GIB, 16 * GIB + limit), limit, limit) >= limit);
    assert_eq!(auto.limit(card(24 * GIB, 23 * GIB), GIB, limit), GIB);
    assert_eq!(auto.limit(card(24 * GIB, 25 * GIB), 0, limit), 512 << 20);
}
