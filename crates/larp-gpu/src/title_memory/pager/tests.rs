use super::*;

fn with_map_pool(mut budget: u64, pages: u32, test: impl FnOnce(&Locked, &mut State)) {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    use windows_sys::Win32::System::Memory::{
        MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };

    struct Arena(*mut std::ffi::c_void);
    impl Drop for Arena {
        fn drop(&mut self) {
            // SAFETY: the reservation made below, no longer in use.
            assert_ne!(unsafe { VirtualFree(self.0, 0, MEM_RELEASE) }, 0);
        }
    }
    // SAFETY: reserves a private arena; State commits only its pages.
    let arena = Arena(unsafe {
        VirtualAlloc(std::ptr::null(), pages as usize * PAGE, MEM_RESERVE, PAGE_READWRITE)
    });
    assert!(!arena.0.is_null());
    let (mut used, mut peak, mut starved) = (0u64, 0u64, 0u8);
    extern "system" fn unlock(_: usize) {}
    let title = Title {
        lock: 0,
        lock_fn: 0,
        unlock_fn: unlock as *const () as usize,
        used: (&raw mut used) as usize,
        budget: (&raw mut budget) as usize,
        starved: (&raw mut starved) as usize,
        peak: (&raw mut peak) as usize,
        categories: 0,
    };
    // This isolated pool has no concurrent users and needs no title lock.
    let t = Locked(&title);
    let mut st = State::new(arena.0 as usize, pages);
    test(&t, &mut st);
    assert!(t.used() <= t.budget());
    assert_eq!(t.used(), st.counted);
}

fn resource_map(virtuals: u8, sizes: &[u64]) -> Vec<u64> {
    let mut map = vec![0; 2 + 3 * sizes.len()];
    map[0] = u64::from(virtuals) | ((sizes.len() as u64 - u64::from(virtuals)) << 8);
    for (i, &size) in sizes.iter().enumerate() {
        map[4 + 3 * i] = size;
    }
    map
}

const GIB: u64 = 1 << 30;

#[test]
fn stream_pool_unlock_requires_the_mip_clamp() {
    let own = 6237 << 20; // Series X: 6.09 GiB
    let card = 16376 << 20; // RTX 4080: ~16 GB
    let arena = 16 * GIB;
    // Never without the 0x20CF700 clamp, whatever else is true.
    assert_eq!(resolve_unlocked_stream_budget(0, own, arena, card, false, false), None);
    assert_eq!(resolve_unlocked_stream_budget(12 * GIB, own, arena, card, false, false), None);
    // With LARP_STREAM_POOL_16G_CAP off: min(12 GiB, 60% of the card, 75% of the arena), 64 KiB aligned.
    let got = resolve_unlocked_stream_budget(0, own, arena, card, true, false).unwrap();
    assert_eq!(got, (card * 3 / 5) & !0xFFFF);
    assert!(got > 9 * GIB && got < 10 * GIB, "{}", got >> 20);
    assert_eq!(got % 0x10000, 0);
    // With LARP_STREAM_POOL_16G_CAP on: mid-tier (< 19.5 GiB) cards cap at 8 GiB; 24/32 GB cards are uncapped.
    assert_eq!(resolve_unlocked_stream_budget(0, own, arena, card, true, true), Some(STREAM_POOL_16G_CAP));
    assert_eq!(resolve_unlocked_stream_budget(12 * GIB, own, arena, card, true, true), Some(STREAM_POOL_16G_CAP));
    assert_eq!(resolve_unlocked_stream_budget(0, own, 32 * GIB, 24 * GIB, true, true), Some(12 * GIB));
    // The arena bounds it.
    assert_eq!(resolve_unlocked_stream_budget(0, own, 10 * GIB, 24 * GIB, true, true), Some(10 * GIB * 3 / 4));
    // 24/32 GB cards top out at 12 GiB.
    assert_eq!(resolve_unlocked_stream_budget(0, own, 32 * GIB, 32 * GIB, true, true), Some(12 * GIB));
    // Under 14 GiB of card nothing rises.
    assert_eq!(resolve_unlocked_stream_budget(0, own, arena, 12 * GIB, true, true), None);
    // An explicit target above the title's is honoured up to 16 GiB and 75% of the card.
    assert_eq!(resolve_unlocked_stream_budget(8 * GIB, own, 32 * GIB, 24 * GIB, true, true), Some(8 * GIB));
    assert_eq!(resolve_unlocked_stream_budget(30 * GIB, own, 32 * GIB, 24 * GIB, true, true), Some(16 * GIB));
    // An explicit target under the title's lowers categories instead.
    assert_eq!(resolve_unlocked_stream_budget(4 * GIB, own, arena, card, true, true), None);
    // A cap at or under the title's changes nothing.
    assert_eq!(resolve_unlocked_stream_budget(0, own, 8 * GIB, card, true, false), None);
    assert_eq!(resolve_unlocked_stream_budget(0, 0, arena, card, true, true), None);
}

#[test]
fn mip_clamp_keeps_free_pages_in_i16() {
    assert_eq!(clamp_mip_job_free_bytes(0), 0);
    assert_eq!(clamp_mip_job_free_bytes(-65536), (-65536i64) as u64);
    assert_eq!(clamp_mip_job_free_bytes(0x1234_0000), 0x1234_0000);
    assert_eq!(clamp_mip_job_free_bytes(0x7FFF_FFFF), 0x7FFF_0000);
    assert_eq!(clamp_mip_job_free_bytes(9 << 30) >> 16, MIP_JOB_FREE_PAGES_MAX as u64);
    assert!(parse_stream_pool_12g(None));
    assert!(parse_stream_pool_12g(Some("1")));
    assert!(!parse_stream_pool_12g(Some("0")));
    assert!(!parse_stream_pool_12g(Some(" OFF ")));
}

#[test]
fn unlocked_pool_decays_to_the_unlock_when_calm_and_to_the_title_under_pressure() {
    let (own, unlocked) = (6 * GIB, 9 * GIB);
    let target = 12 * GIB;
    assert_eq!(elastic_floor(unlocked, own, target, target), unlocked);
    assert_eq!(elastic_floor(unlocked, own, target + 1, target), own);
    // Not unlocked: the pressure floor is the base itself.
    assert_eq!(elastic_floor(own, own, target + 1, target), own);
    assert_eq!(elastic_floor(own, 0, target + 1, target), own);
    // Calm frames never take an unlocked budget under the unlock...
    let calm = elastic_next(unlocked, unlocked, 16 * GIB, GIB, 0, ELASTIC_CALM, target, 0, target);
    assert_eq!(calm, unlocked);
    // ...while a card past its target (post-spill recovery floor) steps it down.
    let base = elastic_floor(unlocked, own, target + GIB, target);
    let pressed = elastic_next(unlocked, base, 16 * GIB, GIB, 0, 0, target + GIB, 0, target);
    assert_eq!(pressed, unlocked - ELASTIC_STEP);
}

#[test]
fn elastic_returns_large_surpluses_before_releasing_driving_headroom() {
    let step = ELASTIC_STEP;
    let next = |budget, calm, refused| {
        elastic_next(budget * step, step, 16 * step, step + 1, refused, calm, 0, 0, 16 * step)
    };
    assert_eq!(next(10, ELASTIC_SETTLE - 1, 0), 10 * step);
    assert_eq!(next(10, ELASTIC_SETTLE, 0), 9 * step);
    assert_eq!(next(6, ELASTIC_CALM - 1, 0), 6 * step);
    assert_eq!(next(6, ELASTIC_SETTLE, 1), 7 * step);
    assert_eq!(next(6, ELASTIC_CALM, 0), 5 * step);
}

#[test]
fn elastic_shrink_rechecks_allocations_under_the_title_lock() {
    let base = ELASTIC_STEP;
    let raised = base * 2;
    let step = |used, budget| elastic_next(budget, base, raised, used, 0, ELASTIC_CALM, 0, 0, raised);
    with_map_pool(raised, 1, |t, _| {
        assert_eq!(step(t.used(), t.budget()), base);
        // A hand-out crosses the proposed budget before the updater gets the lock.
        t.set_used(base + PAGE as u64);
        assert_eq!(apply_elastic_step(t, step), None);
        assert_eq!(t.budget(), raised);
        assert!(t.allows(0));
        t.set_used(0);
        assert_eq!(apply_elastic_step(t, step), Some(base));
        assert_eq!(t.budget(), base);
    });
}

/// After a spill `crate::cardmem` steps the elastic budget against
/// its recovery floor (the target less the reserve) instead of the target.
/// Back out of the garage the card sits under the target, where the
/// budget a dense interior raised would otherwise hold for
/// [`ELASTIC_CALM`] frames and regrow on the next refusal: against the
/// floor it steps back to the pool's use at once and does not regrow.
#[test]
fn elastic_shrinks_promptly_to_the_use_against_the_recovery_floor() {
    let step = ELASTIC_STEP;
    let (base, most) = (2 * step, 8 * step);
    let (target, floor) = (20 * step, 18 * step);
    let card = 19 * step;
    let used = 3 * step + 1;
    let next = |budget, refused, calm, target| elastic_next(budget, base, most, used, refused, calm, card, 0, target);
    // Against the target: held while calm is short, and regrown on a refusal.
    assert_eq!(next(6 * step, 0, 0, target), 6 * step);
    assert_eq!(next(6 * step, 0, ELASTIC_CALM - 1, target), 6 * step);
    assert_eq!(next(6 * step, 1, 0, target), 7 * step);
    // Against the floor: a step back every frame, refusals or not, down
    // to the pool's use rounded up to a step, and never under the base.
    assert_eq!(next(6 * step, 0, 0, floor), 5 * step);
    assert_eq!(next(5 * step, 1, 0, floor), 4 * step);
    assert_eq!(next(4 * step, 1, 0, floor), 4 * step);
    assert_eq!(elastic_next(3 * step, base, most, 0, 0, 0, card, 0, floor), base);
    assert_eq!(elastic_next(base, base, most, 0, 1, 0, card, 0, floor), base);
    // Once the card is under the floor, a refusal may grow it again.
    assert_eq!(elastic_next(4 * step, base, most, used, 1, 0, floor - step, 0, floor), 5 * step);
}

#[test]
fn elastic_shrinks_past_target_despite_refusals_and_stops_at_the_floor() {
    let step = ELASTIC_STEP;
    let base = 2 * step;
    let target = 10 * step;
    let next = |budget, used, card, room| elastic_next(budget, base, 6 * step, used, 1, 0, card, room, target);
    let used = base + 1;
    let raised = 5 * step;
    let over = target + 1;
    assert_eq!(next(raised, used, over, 0), 4 * step);
    assert_eq!(next(4 * step, used, over, 0), 3 * step);
    assert_eq!(next(3 * step, used, over, 0), 3 * step);
    assert_eq!(next(base, 0, over, 0), base);
    assert_eq!(next(raised, used, target, 0), raised);
    // Growth still takes precedence when a full step fits in reusable space.
    assert_eq!(next(raised, used, over, step), raised - step);
    let ceiling = next(raised, used, over, step + 1);
    assert_eq!(ceiling, raised + step);
    assert_eq!(next(ceiling, used, over, step + 1), ceiling);
    assert_eq!(next(ceiling, used, over, 0), raised);
}

#[test]
fn the_elastic_budget_rises_for_a_scene_while_the_card_has_room_and_never_drops_under_the_use() {
    // (LarpCity PR #5691: the elastic budget.)
    const MB: u64 = 1 << 20;
    let (base, most) = (2400 * MB, 3968 * MB);
    let target = 4899 * MB;
    // Refused at the budget, the card with room: one step up a frame.
    assert_eq!(elastic_next(base, base, most, base, 500, 0, 2700 * MB, 0, target), base + ELASTIC_STEP);
    // The PC short of memory: none.
    assert_eq!(elastic_next(base, base, 0, base, 500, 0, 2700 * MB, 0, target), base);
    // Not past the title's own.
    assert_eq!(elastic_next(most, base, most, most, 500, 0, 2700 * MB, 0, target), most);
    // The card at its target: refused as before, no rise.
    assert_eq!(elastic_next(base, base, most, base, 500, 0, target, 0, target), base);
    // At its target with room in the texture heaps: that room counts.
    assert_eq!(elastic_next(base, base, most, base, 500, 0, target, 200 * MB, target), base + ELASTIC_STEP);
    // Less room than a step: no rise.
    assert_eq!(elastic_next(base, base, most, base, 500, 0, target, ELASTIC_STEP / 2, target), base);
    // Room never lowers it: calm or past the target it goes down as before.
    assert_eq!(elastic_next(3000 * MB, base, most, 1500 * MB, 0, 1, target + MB, 500 * MB, target), 3000 * MB - ELASTIC_STEP);
    // Calm: a step down a frame, toward the lowered budget.
    let raised = 3000 * MB;
    assert_eq!(elastic_next(raised, base, most, 1500 * MB, 0, ELASTIC_CALM, 4000 * MB, 0, target), raised - ELASTIC_STEP);
    // Never under the pool's use (rounded up to a step).
    assert_eq!(elastic_next(raised, base, most, 2990 * MB, 0, ELASTIC_CALM, 4000 * MB, 0, target), raised);
    // The card past its target lowers it without the calm, still not under the use.
    assert_eq!(elastic_next(raised, base, most, 2500 * MB, 0, 1, 5000 * MB, 0, target), raised - ELASTIC_STEP);
    // Not calm yet and the card with room: it stays.
    assert_eq!(elastic_next(raised, base, most, 1500 * MB, 0, 10, 4000 * MB, 0, target), raised);
    // At the lowered budget nothing goes lower.
    assert_eq!(elastic_next(base, base, most, 100 * MB, 0, ELASTIC_CALM, 6000 * MB, 0, target), base);
}

#[test]
fn category_scaling_preserves_the_native_pool_for_required_loads() {
    const MIB: u64 = 1 << 20;
    with_map_pool(3977 * MIB, 2, |t, _| {
        // Captured from the Series S session that stalled at a 2500 MiB
        // total pool and recovered with only that total restored.
        let mut categories = [1029, 96, 100, 80, 100, 16, 8, 16, 1, 0].map(|mb| mb * MIB);
        let title = Title { categories: (&raw mut categories) as usize, ..*t.0 };
        // SAFETY: isolated live counters and category array, no workers.
        let changed = unsafe { scale_categories(&title, 2500 * MIB) }.unwrap();
        assert_eq!(categories, [
            678232064, 63242240, 65863680, 52690944, 65863680,
            10485760, 5242880, 10485760, 655360, 0,
        ]);
        assert_eq!(changed[0], [1029 * MIB, categories[0]]);
        assert_eq!(t.budget(), 3977 * MIB);
        // The recovered session needed about 3799 MiB despite those
        // reduced category targets. Its required loads must still fit.
        assert!(t.allows(3799 * MIB));
    });
}

#[test]
fn category_scaling_leaves_default_and_nonreducing_targets_alone() {
    const MIB: u64 = 1 << 20;
    for (native, target) in [
        (3977 * MIB, 0),
        (3977 * MIB, 3977 * MIB),
        (3977 * MIB, 6000 * MIB),
        (0, 2500 * MIB),
    ] {
        with_map_pool(native, 1, |t, _| {
            let original = [1029, 96, 100, 80, 100, 16, 8, 16, 1, 0].map(|mb| mb * MIB);
            let mut categories = original;
            let title = Title { categories: (&raw mut categories) as usize, ..*t.0 };
            // SAFETY: isolated live counters and category array.
            assert_eq!(unsafe { scale_categories(&title, target) }, None);
            assert_eq!(categories, original);
            assert_eq!(t.budget(), native);
        });
    }
}

#[test]
fn map_reuses_both_small_page_classes_at_the_budget() {
    with_map_pool(2 * PAGE as u64, 4, |t, st| {
        let cpu = st.slots(t, 1, false, &mut Attempt::default()).unwrap();
        let gpu = st.slots(t, 1, true, &mut Attempt::default()).unwrap();
        assert_eq!(t.used(), t.budget());
        let mut map = resource_map(1, &[SLOT as u64, SLOT as u64]);
        // SAFETY: a live map with two chunks and an isolated pool.
        assert!(unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(map[3] as usize, cpu + SLOT);
        assert_eq!(map[6] as usize, gpu + SLOT);
        assert_eq!(t.used(), 2 * PAGE as u64);
    });
}

#[test]
fn map_reserves_blocks_before_charging_small_pages() {
    with_map_pool(2 * PAGE as u64, 4, |t, st| {
        // One block and separate CPU/GPU small pages need three pages.
        let mut map = resource_map(2, &[PAGE as u64, SLOT as u64, SLOT as u64]);
        // SAFETY: a live map with three chunks and an isolated pool.
        assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(t.used(), 0);
        assert!(st.blocks.is_empty());
        assert!(st.small.is_empty());
    });
    with_map_pool(3 * PAGE as u64, 4, |t, st| {
        let mut map = resource_map(2, &[PAGE as u64, SLOT as u64, SLOT as u64]);
        // SAFETY: the same map fits when all three pages can be charged.
        assert!(unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(t.used(), 3 * PAGE as u64);
        assert_eq!(st.blocks.len(), 1);
        assert_eq!(st.small.len(), 2);
    });
}

#[test]
fn map_signals_pressure_when_separate_small_pages_exhaust_the_budget() {
    with_map_pool(PAGE as u64, 4, |t, st| {
        let mut map = resource_map(1, &[SLOT as u64, SLOT as u64]);
        // SAFETY: a live map with two chunks and an isolated pool.
        assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(t.used(), 0);
        assert!(st.small.is_empty());
        // SAFETY: the fixture's live pressure byte.
        assert_eq!(unsafe { (t.0.starved as *const u8).read() }, 1);
    });
}

#[test]
fn map_does_not_treat_fragmented_slots_as_a_free_page() {
    with_map_pool(PAGE as u64, 4, |t, st| {
        let live = st.slots(t, 15, false, &mut Attempt::default()).unwrap();
        let mut map = resource_map(1, &[2 * SLOT as u64]);
        // SAFETY: a live map with one chunk and an isolated pool.
        assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(t.used(), PAGE as u64);
        assert_eq!(st.small[&st.page_of(live).unwrap()].used, 0x7fff);
    });
}

#[test]
fn map_rollback_preserves_slots_owned_by_an_earlier_map() {
    with_map_pool(PAGE as u64, 4, |t, st| {
        let live = st.slots(t, 1, false, &mut Attempt::default()).unwrap();
        let mut map = resource_map(1, &[SLOT as u64, SLOT as u64]);
        // SAFETY: CPU slots fit, but the GPU chunk needs another page.
        assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(t.used(), PAGE as u64);
        assert_eq!(st.small.len(), 1);
        assert_eq!(st.small[&st.page_of(live).unwrap()].used, 1);
    });
}

#[test]
fn map_returns_reserved_block_budget_after_arena_exhaustion() {
    with_map_pool(4 * PAGE as u64, 2, |t, st| {
        let mut map = resource_map(1, &[PAGE as u64; 3]);
        // SAFETY: a live map with three chunks and an isolated pool.
        assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(t.used(), 0);
        assert!(st.blocks.is_empty());
    });
}

fn assert_overflowing_map_refused_before_allocation(sizes: &[u64]) {
    with_map_pool(u64::MAX, 4, |t, st| {
        let mut map = resource_map(1, sizes);
        let before = map.clone();
        // SAFETY: a live map and isolated pool; rejected sizes must not
        // reach the arena allocator, even with an unrestricted budget.
        assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(t.used(), 0);
        assert!(st.blocks.is_empty());
        assert!(st.small.is_empty());
        // SAFETY: the fixture's live pressure byte.
        assert_eq!(unsafe { (t.0.starved as *const u8).read() }, 1);
        assert_eq!(map, before, "even an earlier valid chunk must stay untouched");
    });
}

#[test]
fn map_refuses_chunk_rounding_overflow_before_allocating() {
    for size in [u64::MAX, u64::MAX - 4095, u64::MAX - 0xFFFE] {
        assert_overflowing_map_refused_before_allocation(&[PAGE as u64, size]);
    }
}

#[test]
fn map_refuses_block_reservation_sum_overflow_before_allocating() {
    // Each chunk can be rounded individually, but their sum cannot.
    assert_overflowing_map_refused_before_allocation(&[1 << 63, 1 << 63]);
    assert_overflowing_map_refused_before_allocation(&[
        PAGE as u64,
        u64::MAX - 0xFFFF,
    ]);
}

#[test]
fn map_accepts_largest_roundable_size_before_checking_arena_capacity() {
    with_map_pool(u64::MAX, 2, |t, st| {
        let mut map = resource_map(1, &[u64::MAX - 0xFFFF]);
        let before = map.clone();
        // SAFETY: the size can be rounded and reserved without overflow;
        // the isolated two-page arena must refuse it for lack of room.
        assert!(!unsafe { alloc_map_locked(t, st, map.as_mut_ptr().cast()) });
        assert_eq!(t.used(), 0);
        assert!(st.blocks.is_empty());
        // SAFETY: the fixture's live pressure byte. This is an arena
        // capacity refusal, not an invalid budget estimate.
        assert_eq!(unsafe { (t.0.starved as *const u8).read() }, 0);
        assert_eq!(map, before);
    });
}

#[test]
fn auto_category_target_only_lowers_small_cards_without_an_asked_budget() {
    const MIB: u64 = 1 << 20;
    assert_eq!(auto_category_target(2000 * MIB, 8 << 30, 8 << 30), 2000 * MIB);
    assert_eq!(auto_category_target(2000 * MIB, 16 << 30, 16 << 30), 2000 * MIB);
    // Under 7 GiB: a third.
    assert_eq!(auto_category_target(0, 6 << 30, 6 << 30), 2 << 30);
    assert_eq!(auto_category_target(0, 4 << 30, 6 << 30), ((4 << 30) / 3) & !0xFFFF);
    assert_eq!(auto_category_target(0, 8 << 30, 16 << 30), 0);
    assert_eq!(auto_category_target(0, 4 << 30, 16 << 30), 0);
    assert_eq!(auto_category_target(0, 10 << 30, 10 << 30), 0);
    assert_eq!(auto_category_target(0, 16 << 30, 16 << 30), 0);
    assert_eq!(auto_category_target(0, 0, 0), 0);
    assert_eq!(auto_category_target(0, 8 << 30, 0), 0);
}

#[test]
fn auto_category_target_lifts_eight_to_ten_gb_cards_above_a_third() {
    const MIB: u64 = 1 << 20;
    const GIB: u64 = 1 << 30;
    // A whole 8 GB budget: 3/5 is past the 4000 MiB most.
    assert_eq!(auto_category_target(0, 8 * GIB, 8 * GIB), 4000 * MIB);
    assert_eq!(auto_category_target(0, 9 * GIB, 9 * GIB), 4000 * MIB);
    assert!(auto_category_target(0, 8 * GIB, 8 * GIB) > ((8 * GIB) / 3) & !0xFFFF);
    // A smaller process budget: 3/5 of it, rounded to 64 KiB.
    assert_eq!(auto_category_target(0, 6 * GIB, 8 * GIB), ((6 * GIB) * 3 / 5) & !0xFFFF);
    assert_eq!(auto_category_target(0, 4 * GIB, 8 * GIB), ((4 * GIB) * 3 / 5) & !0xFFFF);
    // Never under the floor (or half the budget), never over two thirds.
    for budget in [512 * MIB, GIB, 2 * GIB, 3 * GIB, 5 * GIB, 7 * GIB, 8 * GIB] {
        let got = auto_category_target(0, budget, 8 * GIB);
        assert!(got <= budget - budget.div_ceil(3), "{budget}: {got} over two thirds");
        assert!(got <= EIGHT_GB_AUTO_CEIL);
        assert!(got >= AUTO_FLOOR.min(budget / 2) & !0xFFFF, "{budget}: {got} under the floor");
        assert_eq!(got & 0xFFFF, 0);
    }
    // No process budget yet: nothing to scale to.
    assert_eq!(auto_category_target(0, 0, 8 * GIB), 0);
}

static TEST_SERIAL: Mutex<()> = Mutex::new(());
thread_local! {
    pub(super) static LAST_BLOCK_UNMAP: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    /// The ranges of the last [`super::Unmapped::finish`] on this thread,
    /// and whether the allocator's lock was free then.
    pub(super) static LAST_UNMAP_FINISH: std::cell::RefCell<Option<(Vec<(u64, u64)>, bool)>> = const { std::cell::RefCell::new(None) };
}
static TEST_TITLE_LOCK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TEST_READS: Mutex<Vec<(usize, usize)>> = Mutex::new(Vec::new());
static TEST_WRITING: AtomicUsize = AtomicUsize::new(0);
pub(super) static FAIL_DECOMMIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static TEST_USED: AtomicU64 = AtomicU64::new(0);
static TEST_BUDGET: AtomicU64 = AtomicU64::new(0);
static TEST_STARVED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
static TEST_PEAK: AtomicU64 = AtomicU64::new(0);
static TEST_CATEGORIES: [AtomicU64; CATEGORIES] = [const { AtomicU64::new(0) }; CATEGORIES];

extern "system" fn test_lock(addr: usize) {
    let flag = unsafe { &*(addr as *const std::sync::atomic::AtomicBool) };
    while flag.compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed).is_err() {
        std::hint::spin_loop();
    }
}

extern "system" fn test_unlock(addr: usize) {
    let flag = unsafe { &*(addr as *const std::sync::atomic::AtomicBool) };
    flag.store(false, Ordering::Release);
}

fn test_reads() -> std::sync::MutexGuard<'static, Vec<(usize, usize)>> {
    TEST_READS.lock().unwrap_or_else(|e| e.into_inner())
}

/// Ends one read, as the storage queue does whether it succeeded, failed
/// or was dropped by a closed queue.
fn end_read(read: (usize, usize)) {
    let mut reads = test_reads();
    let i = reads.iter().position(|&r| r == read).expect("a pending read");
    reads.remove(i);
}

struct TestArena {
    base: usize,
}

impl TestArena {
    fn open(pages: usize, budget: u64) -> Self {
        Self::open_keeping(true, pages, budget)
    }

    /// With `LARP_STREAM_KEEP_COMMIT` on or off.
    fn open_keeping(keep: bool, pages: usize, budget: u64) -> Self {
        use windows_sys::Win32::System::Memory::{MEM_RESERVE, PAGE_NOACCESS, VirtualAlloc};
        TEST_KEEP.store(keep, Relaxed);
        TEST_HEADROOM.store(8 << 30, Relaxed);
        TEST_TITLE_LOCK.store(false, Ordering::Release);
        TEST_USED.store(0, Relaxed);
        TEST_BUDGET.store(budget, Relaxed);
        TEST_STARVED.store(0, Relaxed);
        TEST_PEAK.store(0, Relaxed);
        install(
            Title {
                lock: std::ptr::addr_of!(TEST_TITLE_LOCK) as usize,
                lock_fn: (test_lock as extern "system" fn(usize)) as usize,
                unlock_fn: (test_unlock as extern "system" fn(usize)) as usize,
                used: TEST_USED.as_ptr() as usize,
                budget: TEST_BUDGET.as_ptr() as usize,
                starved: TEST_STARVED.as_ptr() as usize,
                peak: TEST_PEAK.as_ptr() as usize,
                categories: TEST_CATEGORIES[0].as_ptr() as usize,
            },
            |at, len| {
                (at..at + len).contains(&TEST_WRITING.load(Relaxed))
                    || test_reads().iter().any(|&(a, n)| a < at + len && at < a + n)
            },
            None,
        );
        let len = pages * PAGE;
        let ptr = unsafe { VirtualAlloc(std::ptr::null(), len, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!ptr.is_null(), "VirtualAlloc reserve failed");
        let base = ptr as usize;
        open(base, len);
        Self { base }
    }
}

impl Drop for TestArena {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        FAIL_DECOMMIT.store(false, Relaxed);
        TEST_WRITING.store(0, Relaxed);
        test_reads().clear();
        clear_arena();
        TEST_HEADROOM.store(u64::MAX, Relaxed);
        TEST_KEEP.store(true, Relaxed);
        // SAFETY: clear_arena drained all batches before release.
        let ok = unsafe { VirtualFree(self.base as *mut _, 0, MEM_RELEASE) };
        assert_ne!(ok, 0, "VirtualFree release failed");
    }
}

const WAIT_READY_TIMEOUT: Duration = Duration::from_secs(5);

impl RefusalKind {
    fn waiters(self) -> &'static AtomicUsize {
        match self {
            Self::Budget => &BUDGET_FREE.waiters[0],
            Self::CpuSlots(n) => &CPU_SLOT_FREE.waiters[Self::slot_index(n)],
            Self::GpuSlots(n) => &GPU_SLOT_FREE.waiters[Self::slot_index(n)],
        }
    }

    fn wait_lock(self) -> &'static Mutex<u64> {
        match self {
            Self::Budget => &BUDGET_FREE.wait.0,
            Self::CpuSlots(_) => &CPU_SLOT_FREE.wait.0,
            Self::GpuSlots(_) => &GPU_SLOT_FREE.wait.0,
        }
    }
}

struct ParkedWaiter {
    kind: RefusalKind,
    handle: Option<std::thread::JoinHandle<Duration>>,
}

impl ParkedWaiter {
    fn join(mut self) -> Duration {
        self.handle.take().expect("waiter already joined").join().expect("waiter thread should join")
    }
}

impl Drop for ParkedWaiter {
    fn drop(&mut self) {
        if let Some(handle) = self.handle.take() {
            match self.kind {
                RefusalKind::Budget => BUDGET_FREE.notify_up_to(1),
                RefusalKind::CpuSlots(_) => CPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS),
                RefusalKind::GpuSlots(_) => GPU_SLOT_FREE.notify_up_to(MAX_REUSABLE_SLOTS),
            }
            let _ = handle.join();
        }
    }
}

fn spawn_parked_waiter(kind: RefusalKind, backoff: Duration) -> ParkedWaiter {
    let waiters_before = kind.waiters().load(Ordering::SeqCst);
    let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel(1);
    let handle = std::thread::spawn(move || {
        reset_refusal_spin();
        for _ in 0..REFUSAL_SPIN_THRESHOLD {
            backoff_refusal_with(kind, backoff);
        }
        let wait_start = std::time::Instant::now();
        backoff_refusal_with_hook(kind, backoff, move || {
            let _ = ready_tx.send(());
        });
        wait_start.elapsed()
    });
    let waiter = ParkedWaiter { kind, handle: Some(handle) };
    ready_rx
        .recv_timeout(WAIT_READY_TIMEOUT)
        .expect("waiter should reach condvar wait boundary before timeout");
    let _guard = kind.wait_lock().lock().unwrap_or_else(|e| e.into_inner());
    assert_eq!(
        kind.waiters().load(Ordering::SeqCst),
        waiters_before + 1,
        "waiter exited condvar wait before the test thread acquired the wait-boundary lock"
    );
    waiter
}

fn assert_all_waiters_zero() {
    assert_eq!(BUDGET_FREE.waiters[0].load(Ordering::SeqCst), 0);
    assert!(CPU_SLOT_FREE.waiters.iter().all(|w| w.load(Ordering::SeqCst) == 0));
    assert!(GPU_SLOT_FREE.waiters.iter().all(|w| w.load(Ordering::SeqCst) == 0));
}

fn single_virtual_map(size: u64) -> [u8; 40] {
    let mut map = [0u8; 40];
    map[0] = 1;
    map[1] = 0;
    map[32..40].copy_from_slice(&size.to_le_bytes());
    map
}

fn single_physical_map(size: u64) -> [u8; 40] {
    let mut map = [0u8; 40];
    map[0] = 0;
    map[1] = 1;
    map[32..40].copy_from_slice(&size.to_le_bytes());
    map
}

fn mixed_small_map(virtual_size: u64, physical_size: u64) -> [u8; 64] {
    let mut map = [0u8; 64];
    map[0] = 1;
    map[1] = 1;
    map[32..40].copy_from_slice(&virtual_size.to_le_bytes());
    map[56..64].copy_from_slice(&physical_size.to_le_bytes());
    map
}

fn map_dest(map: &[u8; 40]) -> usize {
    u64::from_le_bytes(map[24..32].try_into().expect("destination slice is 8 bytes")) as usize
}

#[test]
fn warm_cap_scales_with_system_commit_headroom() {
    assert_eq!(warm_cap_for_headroom(None), WARM_CAP_NORMAL);
    assert_eq!(warm_cap_for_headroom(Some(16 << 30)), WARM_CAP_NORMAL);
    assert_eq!(warm_cap_for_headroom(Some(HEADROOM_LOW)), WARM_CAP_NORMAL);
    assert_eq!(warm_cap_for_headroom(Some(HEADROOM_LOW - 1)), WARM_CAP_LOW);
    assert_eq!(warm_cap_for_headroom(Some(HEADROOM_CRITICAL)), WARM_CAP_LOW);
    assert_eq!(warm_cap_for_headroom(Some(HEADROOM_CRITICAL - 1)), WARM_CAP_CRITICAL);
    assert_eq!(warm_cap_for_headroom(Some(0)), WARM_CAP_CRITICAL);
}

#[test]
fn warm_pool_reuses_lifo_within_order_and_evicts_oldest_globally() {
    let mut pool = WarmPool::default();
    assert_eq!(pool.bytes, 0);
    pool.push(1, 0, 1);
    pool.push(2, 1, 2);
    pool.push(5, 0, 1);
    assert_eq!(pool.bytes, 4 * PAGE as u64);

    // LIFO within order 0 pops page 5 before page 1.
    assert_eq!(pool.pop_for(0, 1).map(|b| (b.page, b.committed)), Some((5, 1)));
    assert_eq!(pool.bytes, 3 * PAGE as u64);

    // New push at order 2 gets seq 3; global oldest is order 0 (page 1), then order 1 (page 2).
    pool.push(8, 2, 4);
    assert_eq!(pool.bytes, 7 * PAGE as u64);
    let mut pending = Vec::new();
    assert!(pool.evict_oldest(&mut pending));
    assert!(pool.evict_oldest(&mut pending));
    assert_eq!(
        pending.iter().map(|p| (p.page, p.order, p.committed)).collect::<Vec<_>>(),
        vec![(1, Some(0), 1), (2, Some(1), 2)]
    );
    assert_eq!(pool.bytes, 4 * PAGE as u64);

    pool.evict_over(0, &mut pending);
    assert_eq!(pool.bytes, 0);
    assert_eq!(pending.len(), 3);
}

#[test]
fn warm_pool_reuses_real_arena_blocks_and_small_pages_without_commit_churn() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open(8, 16 * PAGE as u64);

    let commits0 = FRAME[COMMITS].load(Relaxed);
    let decommits0 = FRAME[DECOMMITS].load(Relaxed);
    let hits0 = FRAME[WARM_HITS].load(Relaxed);
    let misses0 = FRAME[WARM_MISSES].load(Relaxed);
    let committed0 = COMMITTED.load(Relaxed);

    let mut map = resource_map(2, &[2 * PAGE as u64, SLOT as u64]);
    // SAFETY: valid test map header and chunk array.
    assert!(unsafe { alloc_map(map.as_mut_ptr().cast()) });
    let first_block = map[3];
    let first_small = map[6];
    assert_eq!(FRAME[WARM_MISSES].load(Relaxed), misses0 + 2);
    assert_eq!(FRAME[COMMITS].load(Relaxed), commits0 + 2);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

    // SAFETY: map holds the live allocations from above.
    unsafe { free_map(map.as_mut_ptr().cast()) };
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

    // Re-allocating must hit LIFO warm entries with zero commit/decommit syscalls.
    let mut map2 = resource_map(2, &[2 * PAGE as u64, SLOT as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(map2.as_mut_ptr().cast()) });
    assert_eq!(map2[3], first_block);
    assert_eq!(map2[6], first_small);
    assert_eq!(FRAME[WARM_HITS].load(Relaxed), hits0 + 2);
    assert_eq!(FRAME[COMMITS].load(Relaxed), commits0 + 2);
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0);

    // SAFETY: map2 is live.
    unsafe { free_map(map2.as_mut_ptr().cast()) };
}

#[test]
fn warm_pool_handles_partial_tail_commit_and_shrinking_reuse() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open_keeping(false, 8, 16 * PAGE as u64);

    let commits0 = FRAME[COMMITS].load(Relaxed);
    let decommits0 = FRAME[DECOMMITS].load(Relaxed);
    let hits0 = FRAME[WARM_HITS].load(Relaxed);
    let committed0 = COMMITTED.load(Relaxed);

    let mut grow_map = resource_map(1, &[3 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(grow_map.as_mut_ptr().cast()) });
    let base_addr = grow_map[3];
    // SAFETY: live map.
    unsafe { free_map(grow_map.as_mut_ptr().cast()) };
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

    // Growing from 3 pages to 4 pages in order 2 hits warm and commits only the 4th page.
    let mut full_map = resource_map(1, &[4 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(full_map.as_mut_ptr().cast()) });
    assert_eq!(full_map[3], base_addr);
    assert_eq!(FRAME[WARM_HITS].load(Relaxed), hits0 + 1);
    assert_eq!(FRAME[COMMITS].load(Relaxed), commits0 + 2);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
    // SAFETY: live map.
    unsafe { free_map(full_map.as_mut_ptr().cast()) };

    // Shrinking from 4 pages back to 3 pages in order 2 hits warm and trims the 4th page.
    let mut shrink_map = resource_map(1, &[3 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(shrink_map.as_mut_ptr().cast()) });
    assert_eq!(shrink_map[3], base_addr);
    assert_eq!(FRAME[WARM_HITS].load(Relaxed), hits0 + 2);
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

    // SAFETY: live map.
    unsafe { free_map(shrink_map.as_mut_ptr().cast()) };
    assert_eq!(state().as_ref().expect("open").counted, 0);
}

#[test]
fn warm_pool_evicts_on_critical_headroom_and_drains_on_buddy_miss_and_drop() {
    // The four adjacent pages go back in one call, or in four.
    for (keep, calls) in [(true, 1), (false, 4)] {
        evict_and_drain(keep, calls);
    }
}

fn evict_and_drain(keep: bool, calls: u64) {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open_keeping(keep, 4, 16 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);

    // Fragment all 4 pages with four 1-page warm entries.
    let mut four_ones = resource_map(4, &[PAGE as u64, PAGE as u64, PAGE as u64, PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(four_ones.as_mut_ptr().cast()) });
    // SAFETY: live map.
    unsafe { free_map(four_ones.as_mut_ptr().cast()) };
    assert_eq!(state().as_ref().expect("open").warm.bytes, 4 * PAGE as u64);

    // Allocating one 4-page block (order 2) stages warm reclaim and retries without refusal.
    let decommits_before_drain = FRAME[DECOMMITS].load(Relaxed);
    let refused_room0 = FRAME[REFUSED_ROOM].load(Relaxed);
    let refused_total0 = REFUSED_FOR_SPACE.load(Relaxed);
    let mut whole = resource_map(1, &[4 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(whole.as_mut_ptr().cast()) });
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits_before_drain + calls);
    assert_eq!(FRAME[REFUSED_ROOM].load(Relaxed), refused_room0);
    assert_eq!(REFUSED_FOR_SPACE.load(Relaxed), refused_total0);
    assert_eq!(state().as_ref().expect("open").warm.bytes, 0);

    // Under critical headroom (< 3 GiB), free_map stages deferred decommit outside locks.
    TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed);
    let decommits_before_crit = FRAME[DECOMMITS].load(Relaxed);
    // SAFETY: live map.
    unsafe { free_map(whole.as_mut_ptr().cast()) };
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits_before_crit + 1);
    assert_eq!(COMMITTED.load(Relaxed), committed0);

    // Re-warm under healthy headroom, then verify Drop decommits cleanly before MEM_RELEASE.
    TEST_HEADROOM.store(8 << 30, Relaxed);
    let mut rewarm = resource_map(1, &[2 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(rewarm.as_mut_ptr().cast()) });
    // SAFETY: live map.
    unsafe { free_map(rewarm.as_mut_ptr().cast()) };
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 2 * PAGE as u64);

    drop(arena);
    assert_eq!(COMMITTED.load(Relaxed), committed0);
}

/// `LARP_PAGER_BG_DECOMMIT` for the tests (off unless a test turns it
/// on: the others count decommits right after the call).
pub(super) static TEST_BG_DECOMMIT: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Turns the background decommitter on while it lives; drains it and
/// turns it off at the end, before the arena is dropped.
struct BgOn;
impl BgOn {
    fn new() -> Self {
        TEST_BG_DECOMMIT.store(true, Relaxed);
        Self
    }
}
impl Drop for BgOn {
    fn drop(&mut self) {
        flush_bg_decommits();
        TEST_BG_DECOMMIT.store(false, Relaxed);
    }
}

#[test]
fn background_decommit_queue_is_bounded() {
    assert!(bg_admits(0, 0, BG_MOST_BYTES));
    assert!(!bg_admits(0, 0, BG_MOST_BYTES + 1));
    assert!(bg_admits(BG_MOST_BATCHES - 1, BG_MOST_BYTES - PAGE as u64, PAGE as u64));
    assert!(!bg_admits(BG_MOST_BATCHES, 0, PAGE as u64));
    assert!(!bg_admits(1, BG_MOST_BYTES, 1));
    assert!(!bg_admits(1, u64::MAX, 1));
}

#[test]
fn background_decommit_gives_a_shrunk_tail_back_off_the_calling_thread() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open_keeping(false, 8, 16 * PAGE as u64);
    let bg_on = BgOn::new();
    let committed0 = COMMITTED.load(Relaxed);
    let done0 = BG_DONE.load(Relaxed);
    let decommits0 = FRAME[DECOMMITS].load(Relaxed);

    let mut four = resource_map(1, &[4 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(four.as_mut_ptr().cast()) });
    let at = four[3];
    // SAFETY: live map.
    unsafe { free_map(four.as_mut_ptr().cast()) };
    // A 3-page map reuses the warm block; its 4th page is decommitted
    // by the background thread.
    let mut three = resource_map(1, &[3 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(three.as_mut_ptr().cast()) });
    assert_eq!(three[3], at);
    flush_bg_decommits();
    assert_eq!(BG_DONE.load(Relaxed), done0 + 1);
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);
    assert_eq!(query_page_state(at as usize + 3 * PAGE), windows_sys::Win32::System::Memory::MEM_RESERVE);
    assert_eq!(BG_ITEMS.load(Relaxed), 0);
    {
        let g = state();
        let st = g.as_ref().expect("open");
        assert!(st.trimming.is_empty());
        assert!(st.pending_decommits.is_empty());
    }
    // SAFETY: live map.
    unsafe { free_map(three.as_mut_ptr().cast()) };
    drop(bg_on);
    assert_eq!(state().as_ref().expect("open").counted, 0);
}

#[test]
fn background_decommit_stays_on_the_calling_thread_under_pressure() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open(4, 16 * PAGE as u64);
    let bg_on = BgOn::new();
    let committed0 = COMMITTED.load(Relaxed);
    let inline0 = BG_INLINE.load(Relaxed);
    let done0 = BG_DONE.load(Relaxed);
    let mut two = resource_map(1, &[2 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(two.as_mut_ptr().cast()) });
    // Low commit headroom: the release decommits before it returns.
    TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed);
    assert!(decommit_urgent(false));
    let decommits0 = FRAME[DECOMMITS].load(Relaxed);
    // SAFETY: live map.
    unsafe { free_map(two.as_mut_ptr().cast()) };
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
    assert_eq!(COMMITTED.load(Relaxed), committed0);
    assert_eq!(BG_INLINE.load(Relaxed), inline0 + 1);
    assert_eq!(BG_DONE.load(Relaxed), done0);
    for headroom in [HEADROOM_CRITICAL, HEADROOM_LOW - 1, 8 << 30] {
        TEST_HEADROOM.store(headroom, Relaxed);
        assert!(!decommit_urgent(false));
    }
    drop(bg_on);
}

#[test]
fn background_decommit_never_refuses_a_map_that_reclaim_would_serve() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(4, 16 * PAGE as u64);
    let bg_on = BgOn::new();
    let committed0 = COMMITTED.load(Relaxed);
    // Fragment all 4 pages with four 1-page warm entries.
    let mut four_ones = resource_map(4, &[PAGE as u64, PAGE as u64, PAGE as u64, PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(four_ones.as_mut_ptr().cast()) });
    // SAFETY: live map.
    unsafe { free_map(four_ones.as_mut_ptr().cast()) };
    // Every page leaves the warm pool for the decommitter: with the warm
    // pool and the pending list empty, only what the decommitter holds
    // (`BG_ITEMS`) tells the map below to wait for it and retry, if
    // the decommitter has not given the pages back yet.
    assert!(bg_worker());
    {
        let mut g = state();
        let st = g.as_mut().expect("open");
        st.warm.evict_over(0, &mut st.pending_decommits);
        assert_eq!(st.pending_decommits.len(), 4);
        let batch = st.take_pending();
        assert_eq!(st.warm.bytes, 0);
        drop(g);
        decommit_off_thread(batch, false);
    }
    let refused0 = REFUSED_FOR_SPACE.load(Relaxed);
    let mut whole = resource_map(1, &[4 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(whole.as_mut_ptr().cast()) });
    assert_eq!(REFUSED_FOR_SPACE.load(Relaxed), refused0);
    assert_eq!(BG_ITEMS.load(Relaxed), 0);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
    // SAFETY: live map.
    unsafe { free_map(whole.as_mut_ptr().cast()) };
    drop(bg_on);
    drop(arena);
    assert_eq!(COMMITTED.load(Relaxed), committed0);
}

#[test]
fn closing_the_arena_waits_for_queued_background_decommits() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(4, 16 * PAGE as u64);
    let bg_on = BgOn::new();
    let committed0 = COMMITTED.load(Relaxed);
    let mut two = resource_map(1, &[2 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(two.as_mut_ptr().cast()) });
    // SAFETY: live map.
    unsafe { free_map(two.as_mut_ptr().cast()) };
    {
        let mut g = state();
        let st = g.as_mut().expect("open");
        st.warm.evict_over(0, &mut st.pending_decommits);
        let batch = st.take_pending();
        drop(g);
        decommit_off_thread(batch, false);
    }
    // The arena's close (MEM_RELEASE after it) waits for the batch.
    drop(arena);
    assert_eq!(ACTIVE_DECOMMITS.load(Ordering::Acquire), 0);
    assert_eq!(BG_ITEMS.load(Ordering::Acquire), 0);
    assert_eq!(COMMITTED.load(Relaxed), committed0);
    drop(bg_on);
}

fn query_page_state(addr: usize) -> u32 {
    use windows_sys::Win32::System::Memory::{
        MEMORY_BASIC_INFORMATION, VirtualQuery,
    };
    let mut mbi = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::uninit();
    // SAFETY: `mbi` is writable for `size_of::<MEMORY_BASIC_INFORMATION>()`.
    let queried = unsafe {
        VirtualQuery(
            addr as *const _,
            mbi.as_mut_ptr(),
            std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    assert_ne!(queried, 0, "VirtualQuery failed");
    // SAFETY: initialized by `VirtualQuery`.
    unsafe { mbi.assume_init() }.State
}

#[test]
fn shrinking_reuse_rollback_absorbs_pending_tail_and_success_trims_outside_locks() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};

    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open_keeping(false, 8, 16 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);

    let mut four = resource_map(1, &[4 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(four.as_mut_ptr().cast()) });
    let base_addr = four[3] as usize;
    // SAFETY: live map.
    unsafe { free_map(four.as_mut_ptr().cast()) };

    // Map fails on second chunk after chunk 0 shrinks 4->3; rollback must absorb the tail.
    let decommits0 = FRAME[DECOMMITS].load(Relaxed);
    let mut fail_after_shrink = resource_map(2, &[3 * PAGE as u64, 10 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(!unsafe { alloc_map(fail_after_shrink.as_mut_ptr().cast()) });
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
    assert_eq!(state().as_ref().expect("open").warm.bytes, 4 * PAGE as u64);

    // Successful shrinking reuse trims the 4th page outside locks before returning.
    let mut three = resource_map(1, &[3 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(three.as_mut_ptr().cast()) });
    assert_eq!(three[3] as usize, base_addr);
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);
    for p in 0..3 {
        assert_eq!(query_page_state(base_addr + p * PAGE), MEM_COMMIT);
    }
    assert_eq!(query_page_state(base_addr + 3 * PAGE), MEM_RESERVE);

    // SAFETY: live map.
    unsafe { free_map(three.as_mut_ptr().cast()) };
}

#[test]
fn storage_destination_stays_committed_and_unavailable_until_write_finishes() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(1, PAGE as u64);
    TEST_HEADROOM.store(0, Relaxed);
    let mut map = single_virtual_map(SLOT as u64);
    assert!(unsafe { alloc_map(map.as_mut_ptr()) });
    TEST_WRITING.store(arena.base + SLOT - 1, Relaxed);
    unsafe { free_map(map.as_mut_ptr()) };
    reclaim_kept();
    assert!(!unsafe { alloc_map(map.as_mut_ptr()) });
    assert_eq!(query_page_state(arena.base), MEM_COMMIT);
    assert_eq!(TEST_USED.load(Relaxed), 0);
    TEST_WRITING.store(0, Relaxed);
    assert!(unsafe { alloc_map(map.as_mut_ptr()) });
    assert_eq!(map_dest(&map), arena.base);
    unsafe { free_map(map.as_mut_ptr()) };
    assert_eq!(query_page_state(arena.base), MEM_RESERVE);
}

#[test]
fn publication_keeps_window_and_whole_page_lengths_with_their_base() {
    let publication = ArenaPublication::new();
    let start = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            start.wait();
            for _ in 0..10_000 {
                publication.publish(PAGE, PAGE + 1);
                publication.publish(0, 0);
                publication.publish(4 * PAGE, 2 * PAGE + 3);
            }
        });
        start.wait();
        for _ in 0..10_000 {
            assert!([(0, 0), (PAGE, PAGE + 1), (4 * PAGE, 2 * PAGE + 3)].contains(&publication.window()));
            assert!([(0, 0), (PAGE, PAGE), (4 * PAGE, 2 * PAGE)].contains(&publication.arena()));
        }
    });
    assert_eq!(publication.window(), (4 * PAGE, 2 * PAGE + 3));
    assert_eq!(publication.arena(), (4 * PAGE, 2 * PAGE));
}

#[test]
fn reopening_same_base_preserves_a_storage_destination() {
    use windows_sys::Win32::System::Memory::MEM_COMMIT;
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(2, 2 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);
    let mut first = single_virtual_map(PAGE as u64);
    assert!(unsafe { alloc_map(first.as_mut_ptr()) });
    TEST_WRITING.store(arena.base + SLOT, Relaxed);
    unsafe { free_map(first.as_mut_ptr()) };

    open(arena.base, 2 * PAGE);
    let mut second = single_virtual_map(PAGE as u64);
    assert!(unsafe { alloc_map(second.as_mut_ptr()) });
    assert_eq!(map_dest(&second), arena.base + PAGE);
    assert!(!unsafe { alloc_map(first.as_mut_ptr()) });
    assert_eq!(query_page_state(arena.base), MEM_COMMIT);
    TEST_WRITING.store(0, Relaxed);
    assert!(unsafe { alloc_map(first.as_mut_ptr()) });
    assert_eq!(map_dest(&first), arena.base);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 2 * PAGE as u64);
    unsafe {
        free_map(first.as_mut_ptr());
        free_map(second.as_mut_ptr());
    }
    drop(arena);
    assert_eq!(COMMITTED.load(Relaxed), committed0);
}

#[test]
fn shifted_reopen_after_clear_keeps_only_overlapping_storage_pages() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(4, 4 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);
    let mut block = single_virtual_map(4 * PAGE as u64);
    assert!(unsafe { alloc_map(block.as_mut_ptr()) });
    TEST_WRITING.store(arena.base + 2 * PAGE + SLOT, Relaxed);
    unsafe { free_map(block.as_mut_ptr()) };
    clear_arena();
    open(arena.base + PAGE, 2 * PAGE);
    reclaim_kept();
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);
    let mut one = single_virtual_map(PAGE as u64);
    assert!(unsafe { alloc_map(one.as_mut_ptr()) });
    assert_eq!(map_dest(&one), arena.base + PAGE);
    let mut other = single_virtual_map(PAGE as u64);
    assert!(!unsafe { alloc_map(other.as_mut_ptr()) });
    unsafe { free_map(one.as_mut_ptr()) };

    open(arena.base, 4 * PAGE);
    assert!(!unsafe { alloc_map(block.as_mut_ptr()) });
    TEST_WRITING.store(0, Relaxed);
    assert!(unsafe { alloc_map(block.as_mut_ptr()) });
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
    unsafe { free_map(block.as_mut_ptr()) };
    drop(arena);
    assert_eq!(COMMITTED.load(Relaxed), committed0);
}

#[test]
fn kept_pool_grows_only_with_spare_commit_and_physical_memory() {
    const GB: u64 = 1 << 30;
    let warm_cap_for = |keep, headroom| warm_cap_for(keep, Some(32 * GB), headroom);
    // Switched off, physical memory and a large page file change nothing.
    for (commit, physical, cap) in [
        (40, 30, WARM_CAP_NORMAL), (6, 1, WARM_CAP_NORMAL), (5, 30, WARM_CAP_LOW), (2, 30, WARM_CAP_CRITICAL),
    ] {
        assert_eq!(warm_cap_for(false, Some((commit * GB, physical * GB))), cap);
    }
    // Without 8 GB to spare the caps stay the same, page file or not.
    for (commit, physical, cap) in [
        (40, 8, WARM_CAP_NORMAL), (40, 2, WARM_CAP_NORMAL), (8, 30, WARM_CAP_NORMAL), (5, 5, WARM_CAP_LOW),
        (5, 30, WARM_CAP_LOW), (2, 30, WARM_CAP_CRITICAL),
    ] {
        assert_eq!(warm_cap_for(true, Some((commit * GB, physical * GB))), cap, "{commit} {physical}");
    }
    assert_eq!(warm_cap_for(true, None), WARM_CAP_NORMAL);
    // A quarter of what both have to spare, whole pages, up to the most.
    assert_eq!(warm_cap_for(true, Some((40 * GB, 10 * GB))), GB);
    assert_eq!(warm_cap_for(true, Some((10 * GB, 40 * GB))), GB);
    assert_eq!(warm_cap_for(true, Some((10 * GB + 5, 40 * GB))) % PAGE as u64, 0);
    assert_eq!(warm_cap_for(true, Some((90 * GB, 80 * GB))), WARM_CAP_KEEP);
}

#[test]
fn the_kept_cap_falls_in_steps_and_does_not_follow_a_headroom_that_hovers() {
    const GB: u64 = 1 << 30;
    const MB: u64 = 1 << 20;
    let flat = |mb| Caps::flat(mb * MB);
    for installed in [Some(16 * GB), Some(32 * GB)] {
        let next = |last: Caps, held, commit| last.next(Some(held), false, true, installed, Some((commit, 8 * GB)));
        // Under a threshold: one step a refresh, down to the cap there.
        // What is freed meanwhile is kept no further than that.
        let mut caps = flat(512);
        for left in [448, 384, 320, 256, 192, 128, 128] {
            caps = next(caps, caps.keep, HEADROOM_LOW - 1);
            assert_eq!(caps, Caps { keep: left * MB, admit: WARM_CAP_LOW });
        }
        // A PC that hovers there collects and gives back nothing.
        for commit in [6200 * MB, 5900 * MB, 6500 * MB, 6143 * MB, 6655 * MB] {
            caps = next(caps, WARM_CAP_LOW, commit);
            assert_eq!(caps, flat(128));
        }
        assert_eq!(next(caps, WARM_CAP_LOW, HEADROOM_LOW + CAP_RISE), flat(512));
        // Critical: the same steps, and back past the same margin.
        assert_eq!(next(caps, WARM_CAP_LOW, HEADROOM_CRITICAL - 1), Caps { keep: 64 * MB, admit: 0 });
        assert_eq!(next(Caps { keep: 64 * MB, admit: 0 }, 64 * MB, HEADROOM_CRITICAL - 1), flat(0));
        assert_eq!(next(flat(0), 0, HEADROOM_CRITICAL), flat(0));
        assert_eq!(next(flat(0), 0, HEADROOM_CRITICAL + CAP_RISE), flat(128));
        // A fall that stops half way stops, and still admits nothing.
        let falling = Caps { keep: 100 * MB, admit: 0 };
        assert_eq!(next(falling, 100 * MB, HEADROOM_CRITICAL), falling);
        // The steps start at what is kept, not at a cap nothing filled.
        assert_eq!(next(flat(512), 100 * MB, HEADROOM_CRITICAL - 1), Caps { keep: 36 * MB, admit: 0 });
        // None is taken before the last is done, or while the pager is
        // too busy to say. What is freed is refused all the same.
        let step = Caps { keep: 448 * MB, admit: 0 };
        assert_eq!(next(step, 448 * MB + PAGE as u64, HEADROOM_CRITICAL - 1), step);
        let busy = flat(512).next(None, false, true, installed, Some((GB, 8 * GB)));
        assert_eq!(busy, Caps { keep: 512 * MB, admit: 0 });
        // Little RAM: down to nothing in the same steps, whatever the
        // headroom, and back up with it.
        let mut caps = flat(512);
        for left in [448, 384, 320, 256, 192, 128, 64, 0, 0] {
            caps = caps.next(Some(caps.keep), true, true, installed, Some((40 * GB, 8 * GB)));
            assert_eq!(caps, Caps { keep: left * MB, admit: 0 });
        }
        assert_eq!(next(caps, 0, 8 * GB), flat(512));
    }
    // More to spare on a larger host: up with it, down in steps again.
    let next = |last: Caps, free| last.next(Some(last.keep), false, true, Some(32 * GB), Some((free, free)));
    assert_eq!(next(flat(512), 10 * GB + CAP_RISE), flat(1024));
    assert_eq!(next(flat(1024), 8 * GB), Caps { keep: GB - CAP_FALL, admit: WARM_CAP_NORMAL });
}

/// The cap moves in steps from its normal size while this lives.
struct CapSteps;
impl CapSteps {
    fn new() -> Self {
        Caps::flat(WARM_CAP_NORMAL).store();
        TEST_STEPS.store(true, Relaxed);
        Self
    }
}
impl Drop for CapSteps {
    fn drop(&mut self) {
        TEST_LOW_RAM.store(false, Relaxed);
        TEST_STEPS.store(false, Relaxed);
        Caps::flat(WARM_CAP_NORMAL).store();
    }
}

fn kept_mb() -> u64 {
    let g = state();
    let st = g.as_ref().expect("open");
    (st.warm.bytes + st.tail_bytes) >> 20
}

#[test]
fn low_ram_empties_the_pool_in_steps_off_the_title_and_present_threads() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    const MB: u64 = 1 << 20;
    // The threads that stream, then the sweep of the present thread.
    for sweep in [false, true] {
        let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
        let _arena = TestArena::open(256 * MB as usize / PAGE, 256 * MB);
        let _steps = CapSteps::new();
        let bg_on = BgOn::new();
        let committed0 = COMMITTED.load(Relaxed);
        let mut pool = resource_map(5, &[32 * MB; 5]);
        let mut live = [(); 2].map(|()| resource_map(1, &[8 * MB]));
        let mut small = resource_map(1, &[PAGE as u64]);
        // SAFETY: valid maps in the test arena, each freed once while live.
        unsafe {
            assert!(alloc_map(pool.as_mut_ptr().cast()));
            for map in &mut live {
                assert!(alloc_map(map.as_mut_ptr().cast()));
            }
            free_map(pool.as_mut_ptr().cast());
        }
        assert_eq!(kept_mb(), 160);

        let inline0 = BG_INLINE.load(Relaxed);
        TEST_LOW_RAM.store(true, Relaxed);
        if sweep {
            reclaim_kept();
            flush_bg_decommits();
            assert_eq!(kept_mb(), 96, "one step");
        }
        // The next step, and nothing freed takes the place of what went.
        // SAFETY: as above.
        unsafe { free_map(live[0].as_mut_ptr().cast()) };
        assert_eq!(kept_mb(), if sweep { 32 } else { 96 });
        if sweep {
            flush_bg_decommits();
            reclaim_kept();
        } else {
            // The next step waits while the background thread has the pager.
            flush_bg_decommits();
            // SAFETY: as above.
            unsafe {
                assert!(alloc_map(small.as_mut_ptr().cast()));
                assert_eq!(kept_mb(), 32);
                flush_bg_decommits();
                free_map(small.as_mut_ptr().cast());
            }
        }
        assert_eq!(kept_mb(), 0);
        assert_eq!(BG_INLINE.load(Relaxed), inline0, "no step, the last one included, is this thread's");
        flush_bg_decommits();
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 8 * MB);
        for at in (0..5).map(|i| pool[3 + 3 * i]).chain([live[0][3]]) {
            assert_eq!(query_page_state(at as usize), MEM_RESERVE);
        }

        // The pool is down: what is freed goes back before the call returns.
        // SAFETY: as above.
        unsafe { free_map(live[1].as_mut_ptr().cast()) };
        assert_eq!(BG_INLINE.load(Relaxed), inline0 + 1);
        assert_eq!(COMMITTED.load(Relaxed), committed0);

        // With RAM free again a block is kept as before.
        TEST_LOW_RAM.store(false, Relaxed);
        // SAFETY: as above.
        unsafe {
            assert!(alloc_map(live[0].as_mut_ptr().cast()));
            free_map(live[0].as_mut_ptr().cast());
        }
        assert_eq!(kept_mb(), 8);
        assert_eq!(query_page_state(live[0][3] as usize), MEM_COMMIT);
        drop(bg_on);
    }
}

#[test]
fn hosts_up_to_16_gib_never_keep_more_than_before_however_much_is_free() {
    const GB: u64 = 1 << 30;
    let expanded = warm_cap_for(true, Some(16 * GB + 1), Some((40 * GB, 10 * GB)));
    assert_eq!(expanded, GB);
    for installed in [None, Some(0), Some(8 * GB), Some(16 * GB - 1), Some(16 * GB)] {
        for (commit, physical) in [(40, 16), (40, 10), (16, 12), (6, 6), (5, 5), (3, 10), (2, 16), (0, 0)] {
            let headroom = Some((commit * GB, physical * GB));
            let before = warm_cap_for(false, installed, headroom);
            assert!([WARM_CAP_NORMAL, WARM_CAP_LOW, WARM_CAP_CRITICAL].contains(&before));
            assert_eq!(warm_cap_for(true, installed, headroom), before, "{installed:?} {commit} {physical}");
        }
        assert_eq!(warm_cap_for(true, installed, None), WARM_CAP_NORMAL);
    }
    // Just over it the pool still needs the headroom.
    assert_eq!(warm_cap_for(true, Some(16 * GB + 1), Some((40 * GB, 8 * GB))), WARM_CAP_NORMAL);
    assert_eq!(warm_cap_for(false, Some(64 * GB), Some((90 * GB, 50 * GB))), WARM_CAP_NORMAL);
    assert!(installed_memory().is_some_and(|bytes| bytes > 0));
}

#[test]
fn best_fit_prefers_the_shortest_cover_then_the_longest_prefix() {
    let mut pool = WarmPool::default();
    for (page, committed) in [(0, 8), (8, 6), (16, 5), (24, 6)] {
        pool.push(page, 3, committed);
    }
    let mut take = |needed| pool.pop_fitting(3, needed).map(|b| (b.page, b.committed));
    assert_eq!(take(6), Some((24, 6)), "the newest exact fit");
    assert_eq!(take(6), Some((8, 6)));
    assert_eq!(take(7), Some((0, 8)));
    assert_eq!(take(7), Some((16, 5)), "the least to commit");
    assert_eq!(take(5), None);
    assert_eq!(pool.bytes, 0);
    // An older exact fit past the scan is not looked for.
    pool.push(0, 3, 5);
    for i in 1..=FIT_SCAN as u32 {
        pool.push(8 * i, 3, 8);
    }
    assert_eq!(pool.pop_fitting(3, 5).map(|b| b.page), Some(8 * FIT_SCAN as u32));
}

#[test]
fn recycled_blocks_of_changing_length_make_no_system_calls_only_while_kept() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    const ROUNDS: u64 = 32;
    for (keep, calls) in [(true, 0), (false, ROUNDS)] {
        let arena = TestArena::open_keeping(keep, 4, 4 * PAGE as u64);
        let committed0 = COMMITTED.load(Relaxed);
        let mut four = single_virtual_map(4 * PAGE as u64);
        let mut three = single_virtual_map(3 * PAGE as u64);
        // SAFETY: single-chunk maps in the test arena, written while live.
        unsafe {
            assert!(alloc_map(four.as_mut_ptr()));
            free_map(four.as_mut_ptr());
            let before = [COMMITS, DECOMMITS].map(|i| FRAME[i].load(Relaxed));
            for _ in 0..ROUNDS {
                assert!(alloc_map(three.as_mut_ptr()));
                assert_eq!(map_dest(&three), arena.base);
                // The title pays for its chunk, kept tail or not.
                assert_eq!(TEST_USED.load(Relaxed), 3 * PAGE as u64);
                let pages = if keep { 4 } else { 3 };
                assert_eq!(COMMITTED.load(Relaxed), committed0 + pages * PAGE as u64);
                free_map(three.as_mut_ptr());
                assert!(alloc_map(four.as_mut_ptr()));
                assert_eq!(map_dest(&four), arena.base);
                std::ptr::write_bytes(arena.base as *mut u8, 0x5a, 4 * PAGE);
                free_map(four.as_mut_ptr());
            }
            let after = [COMMITS, DECOMMITS].map(|i| FRAME[i].load(Relaxed));
            assert_eq!([after[0] - before[0], after[1] - before[1]], [calls; 2], "keep {keep}");
        }
        assert_eq!(state().as_ref().unwrap().tail_bytes, 0);
        assert_eq!(TEST_USED.load(Relaxed), 0);
        drop(arena);
        assert_eq!(COMMITTED.load(Relaxed), committed0);
    }
}

#[test]
fn pressure_gives_back_kept_tails_and_blocks_but_never_the_live_prefix() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for sweep in [false, true] {
        let arena = TestArena::open(16, 16 * PAGE as u64);
        let committed0 = COMMITTED.load(Relaxed);
        let mut four = single_virtual_map(4 * PAGE as u64);
        let mut three = single_virtual_map(3 * PAGE as u64);
        let mut idle = single_virtual_map(2 * PAGE as u64);
        let mut slot = single_virtual_map(1);
        // SAFETY: single-chunk maps in the test arena.
        unsafe {
            assert!(alloc_map(four.as_mut_ptr()));
            free_map(four.as_mut_ptr());
            assert!(alloc_map(three.as_mut_ptr()));
            assert!(alloc_map(idle.as_mut_ptr()));
            free_map(idle.as_mut_ptr());
        }
        let tail = map_dest(&three) + 3 * PAGE;
        assert_eq!(query_page_state(tail), MEM_COMMIT);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 6 * PAGE as u64);
        TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed);
        let live = if sweep {
            // The once-a-second sweep under low memory.
            reclaim_kept();
            3
        } else {
            // The next hand-out, before anything is freed.
            assert!(unsafe { alloc_map(slot.as_mut_ptr()) });
            4
        };
        {
            let g = state();
            let st = g.as_ref().unwrap();
            assert_eq!((st.warm.bytes, st.tail_bytes, st.pending_decommits.len()), (0, 0, 0));
        }
        assert_eq!(query_page_state(tail), MEM_RESERVE);
        assert_eq!(query_page_state(map_dest(&idle)), MEM_RESERVE);
        for page in 0..3 {
            assert_eq!(query_page_state(map_dest(&three) + page * PAGE), MEM_COMMIT);
        }
        assert_eq!(COMMITTED.load(Relaxed), committed0 + live * PAGE as u64);
        // SAFETY: live maps of the test arena.
        unsafe {
            free_map(three.as_mut_ptr());
            if !sweep {
                free_map(slot.as_mut_ptr());
            }
            assert!(alloc_map(four.as_mut_ptr()));
            free_map(four.as_mut_ptr());
        }
        assert_eq!(COMMITTED.load(Relaxed), committed0);
        drop(arena);
    }
}

#[test]
fn a_tail_freed_during_its_pressure_trim_waits_for_it() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(4, 4 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);
    let mut four = single_virtual_map(4 * PAGE as u64);
    let mut three = single_virtual_map(3 * PAGE as u64);
    for fail in [false, true] {
        // SAFETY: single-chunk maps in the test arena.
        unsafe {
            assert!(alloc_map(four.as_mut_ptr()));
            free_map(four.as_mut_ptr());
            assert!(alloc_map(three.as_mut_ptr()));
            let batch = {
                let mut g = state();
                let st = g.as_mut().unwrap();
                assert_eq!(st.tail_bytes, PAGE as u64);
                st.trim_tails(0, usize::MAX);
                st.take_pending()
            };
            free_map(three.as_mut_ptr());
            assert!(!alloc_map(four.as_mut_ptr()), "the tail is still being given back");
            FAIL_DECOMMIT.store(fail, Relaxed);
            finish_decommits(batch);
            assert_eq!(COMMITTED.load(Relaxed), committed0 + if fail { 4 } else { 3 } * PAGE as u64);
            assert!(alloc_map(four.as_mut_ptr()));
            assert_eq!(map_dest(&four), arena.base);
            free_map(four.as_mut_ptr());
        }
    }
    drop(arena);
    assert_eq!(COMMITTED.load(Relaxed), committed0);
}

#[test]
fn teardown_waits_for_a_trim_in_flight_and_leaves_its_tail_to_it() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for fail in [false, true] {
        let arena = TestArena::open(8, 8 * PAGE as u64);
        let base = arena.base;
        let committed0 = COMMITTED.load(Relaxed);
        let mut four = single_virtual_map(4 * PAGE as u64);
        let mut three = single_virtual_map(3 * PAGE as u64);
        let mut beside = four;
        // SAFETY: single-chunk maps in the test arena.
        let batch = unsafe {
            assert!(alloc_map(four.as_mut_ptr()));
            assert!(alloc_map(beside.as_mut_ptr()));
            free_map(four.as_mut_ptr());
            assert!(alloc_map(three.as_mut_ptr()));
            assert_eq!((map_dest(&three), map_dest(&beside)), (base, base + 4 * PAGE));
            let batch = {
                let mut g = state();
                let st = g.as_mut().unwrap();
                st.trim_tails(0, usize::MAX);
                st.take_pending().unwrap()
            };
            // The prefix waits for its tail, beside a warm block that
            // would make one run with the whole of the first.
            free_map(three.as_mut_ptr());
            free_map(beside.as_mut_ptr());
            batch
        };
        assert_eq!(state().as_ref().unwrap().trimming.len(), 1);
        let decommits = FRAME[DECOMMITS].load(Relaxed);
        let worker = std::thread::spawn(clear_arena);
        let deadline = std::time::Instant::now() + WAIT_READY_TIMEOUT;
        while state().is_some() {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        // Nothing goes back while the other thread owns the tail.
        assert!(!worker.is_finished());
        assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits);
        for page in 0..8 {
            assert_eq!(query_page_state(base + page * PAGE), MEM_COMMIT);
        }
        FAIL_DECOMMIT.store(fail, Relaxed);
        finish_decommits(Some(batch));
        worker.join().unwrap();

        let tail = base + 3 * PAGE;
        let left = if fail { MEM_COMMIT } else { MEM_RESERVE };
        for page in 0..8 {
            let expected = if page == 3 { left } else { MEM_RESERVE };
            assert_eq!(query_page_state(base + page * PAGE), expected, "page {page}, fail {fail}");
        }
        assert_eq!(RETIRED_PAGES.lock().unwrap().contains(&tail), fail);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + u64::from(fail) * PAGE as u64);
        // An arena opened there takes a tail left committed over.
        open(base, 8 * PAGE);
        // SAFETY: as above.
        unsafe {
            assert!(alloc_map(four.as_mut_ptr()));
            assert!(alloc_map(beside.as_mut_ptr()));
            assert_eq!(COMMITTED.load(Relaxed), committed0 + 8 * PAGE as u64);
            free_map(four.as_mut_ptr());
            free_map(beside.as_mut_ptr());
        }
        drop(arena);
        assert_eq!(COMMITTED.load(Relaxed), committed0);
        assert!(!RETIRED_PAGES.lock().unwrap().contains(&tail));
    }
}

#[test]
fn kept_tails_stay_within_their_share_of_the_cap() {
    with_map_pool(64 * PAGE as u64, 64, |t, st| {
        st.warm_cap = 32 * PAGE as u64;
        let mut full: Vec<_> = (0..8).map(|_| resource_map(1, &[4 * PAGE as u64])).collect();
        // SAFETY: live single-chunk maps in an isolated pool.
        unsafe {
            for map in &mut full {
                assert!(alloc_map_locked(t, st, map.as_mut_ptr().cast()));
            }
            for map in &full {
                st.unblock(map[3] as usize, 4 * PAGE as u64, Kind::Cpu, "a test").unwrap();
                t.release_used(4 * PAGE as u64);
            }
            for _ in 0..8 {
                assert!(alloc_map_locked(t, st, resource_map(1, &[3 * PAGE as u64]).as_mut_ptr().cast()));
            }
        }
        // The share holds all eight tails, and none of them once it halves.
        assert_eq!(st.tail_bytes, 8 * PAGE as u64);
        assert!(st.pending_decommits.is_empty());
        st.enforce_cap(16 * PAGE as u64);
        assert_eq!(st.tail_bytes, 4 * PAGE as u64);
        assert_eq!(st.pending_decommits.len(), 4);
        assert!(st.pending_decommits.iter().all(|p| p.order.is_none() && p.committed == 1));
    });
}

#[test]
fn a_full_arena_gives_back_only_the_blocks_in_the_way() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for (keep, warm) in [(true, 5), (false, 0)] {
        let _arena = TestArena::open_keeping(keep, 8, 8 * PAGE as u64);
        let mut ones: Vec<_> = (0..8).map(|_| single_virtual_map(PAGE as u64)).collect();
        let mut two = single_virtual_map(2 * PAGE as u64);
        // SAFETY: single-chunk maps in the test arena.
        unsafe {
            for map in &mut ones {
                assert!(alloc_map(map.as_mut_ptr()));
            }
            // Page 0 stays live, so its neighbour cannot make room.
            for map in &mut ones[1..] {
                free_map(map.as_mut_ptr());
            }
            let refused = REFUSED_FOR_SPACE.load(Relaxed);
            let decommits = FRAME[DECOMMITS].load(Relaxed);
            assert!(alloc_map(two.as_mut_ptr()));
            assert_eq!(REFUSED_FOR_SPACE.load(Relaxed), refused);
            assert_eq!(FRAME[DECOMMITS].load(Relaxed) - decommits, if keep { 1 } else { 7 });
            assert_eq!(state().as_ref().unwrap().warm.bytes, warm * PAGE as u64);
            free_map(two.as_mut_ptr());
            free_map(ones[0].as_mut_ptr());
        }
    }
}

#[test]
fn room_is_made_around_live_blocks_and_beside_free_pages() {
    with_map_pool(64 * PAGE as u64, 16, |_, st| {
        // Window 0..4 holds a live page, 4..8 is warm with more committed,
        // 8..12 is warm and free, and 12..16 is free.
        let live = st.buddy.take(0).unwrap();
        assert_eq!(live, 0);
        st.buddy = Buddy::new(16, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].into_iter());
        st.warm.push(2, 1, 2);
        st.warm.push(4, 2, 3);
        st.warm.push(8, 1, 1);
        assert!(st.reclaim_window(2));
        let pending: Vec<_> = st.pending_decommits.drain(..).map(|p| (p.page, p.order, p.committed)).collect();
        assert_eq!(pending, [(8, Some(1), 1)]);
        assert_eq!(st.warm.bytes, 5 * PAGE as u64);
        // Only a larger warm block covers this one.
        assert!(st.reclaim_window(1));
        assert_eq!(st.pending_decommits.len(), 1);
        // No window of eight pages is free of owners.
        st.warm = WarmPool::default();
        st.pending_decommits.clear();
        st.warm.push(2, 1, 2);
        assert!(!st.reclaim_window(3));
        assert!(st.pending_decommits.is_empty());
        st.warm = WarmPool::default();
    });
}

#[test]
fn adjacent_decommits_share_a_call_and_a_refused_run_is_retried_by_block() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for (fail, calls) in [(false, 2), (true, 4)] {
        let arena = TestArena::open(16, 16 * PAGE as u64);
        let committed0 = COMMITTED.load(Relaxed);
        let item = |page, order, committed| PendingDecommit { page, order, committed };
        // Two whole blocks with uncommitted ends, a tail beside them, and
        // one block apart.
        let mut items = [item(12, Some(1), 2), item(4, Some(2), 3), item(0, Some(2), 3), item(8, None, 1)];
        {
            let g = state();
            let st = g.as_ref().unwrap();
            for i in &items {
                assert!(st.commit(i.page, i.committed));
            }
        }
        let decommits = FRAME[DECOMMITS].load(Relaxed);
        FAIL_DECOMMIT.store(fail, Relaxed);
        decommit_items(arena.base, &mut items);
        assert!(items.iter().all(|i| i.committed == 0));
        assert_eq!(FRAME[DECOMMITS].load(Relaxed) - decommits, calls);
        assert_eq!(COMMITTED.load(Relaxed), committed0);
        for page in 0..16 {
            assert_eq!(query_page_state(arena.base + page * PAGE), windows_sys::Win32::System::Memory::MEM_RESERVE);
        }
    }
}

#[test]
fn churn_under_changing_headroom_never_overlaps_or_miscounts() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for keep in [true, false] {
        let arena = TestArena::open_keeping(keep, 64, 48 * PAGE as u64);
        let committed0 = COMMITTED.load(Relaxed);
        let mut live: Vec<([u8; 40], usize, u8)> = Vec::new();
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |n: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % n
        };
        for round in 0..4000u64 {
            match random(64) {
                0 => TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed),
                1 => reclaim_kept(),
                2 => FAIL_DECOMMIT.store(true, Relaxed),
                _ => TEST_HEADROOM.store(8 << 30, Relaxed),
            }
            if random(2) == 0 {
                let pages = 1 + random(9) as usize;
                let mut map = single_virtual_map((pages * PAGE) as u64);
                // SAFETY: a valid map; what it gets is this test's to write.
                unsafe {
                    if alloc_map(map.as_mut_ptr()) {
                        for page in 0..pages {
                            ((map_dest(&map) + page * PAGE) as *mut u8).write(round as u8);
                        }
                        live.push((map, pages, round as u8));
                    }
                }
            } else if !live.is_empty() {
                let (mut map, pages, tag) = live.swap_remove(random(live.len() as u64) as usize);
                // SAFETY: the map is live, so each page is committed and its own.
                unsafe {
                    for page in 0..pages {
                        assert_eq!(((map_dest(&map) + page * PAGE) as *const u8).read(), tag);
                    }
                    free_map(map.as_mut_ptr());
                }
            }
            let g = state();
            let st = g.as_ref().unwrap();
            let owned: u32 = st.blocks.values().map(|b| b.committed + b.tail).sum();
            let pending: u32 = st.pending_decommits.iter().map(|p| p.committed).sum();
            let tails: u32 = st.blocks.values().map(|b| b.tail).sum();
            assert_eq!(st.tail_bytes, u64::from(tails) * PAGE as u64);
            assert!(keep || tails == 0);
            assert_eq!(
                COMMITTED.load(Relaxed) - committed0,
                u64::from(owned + pending) * PAGE as u64 + st.warm.bytes
            );
            assert_eq!(st.counted, TEST_USED.load(Relaxed));
        }
        for (mut map, ..) in live {
            // SAFETY: the remaining live maps.
            unsafe { free_map(map.as_mut_ptr()) };
        }
        FAIL_DECOMMIT.store(false, Relaxed);
        drop(arena);
        assert_eq!(COMMITTED.load(Relaxed), committed0);
    }
}

#[test]
fn failed_decommits_keep_whole_blocks_and_shrinking_tails_until_retry() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open_keeping(false, 4, 4 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);
    let mut four = single_virtual_map(4 * PAGE as u64);
    assert!(unsafe { alloc_map(four.as_mut_ptr()) });
    unsafe { free_map(four.as_mut_ptr()) };
    let mut three = single_virtual_map(3 * PAGE as u64);
    FAIL_DECOMMIT.store(true, Relaxed);
    assert!(unsafe { alloc_map(three.as_mut_ptr()) });
    let tail = arena.base + 3 * PAGE;
    assert_eq!(query_page_state(tail), MEM_COMMIT);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
    reclaim_kept();
    assert_eq!(query_page_state(tail), MEM_RESERVE);
    assert_eq!(query_page_state(arena.base), MEM_COMMIT);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);

    TEST_HEADROOM.store(0, Relaxed);
    FAIL_DECOMMIT.store(true, Relaxed);
    unsafe { free_map(three.as_mut_ptr()) };
    assert_eq!(query_page_state(arena.base), MEM_COMMIT);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 3 * PAGE as u64);
    assert!(state().as_ref().unwrap().buddy.free.iter().all(BTreeSet::is_empty));
    assert!(unsafe { alloc_map(four.as_mut_ptr()) });
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
    unsafe { free_map(four.as_mut_ptr()) };
    assert_eq!(COMMITTED.load(Relaxed), committed0);
}

#[test]
fn a_free_during_a_tail_retry_cannot_race_growing_reuse() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open_keeping(false, 4, 4 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);
    let mut four = single_virtual_map(4 * PAGE as u64);
    let mut three = single_virtual_map(3 * PAGE as u64);
    for fail_retry in [false, true] {
        assert!(unsafe { alloc_map(four.as_mut_ptr()) });
        unsafe { free_map(four.as_mut_ptr()) };
        FAIL_DECOMMIT.store(true, Relaxed);
        assert!(unsafe { alloc_map(three.as_mut_ptr()) });
        // Pause the retry after releasing STATE, before VirtualFree.
        let retry = state().as_mut().unwrap().take_pending().unwrap();
        unsafe { free_map(three.as_mut_ptr()) };
        assert!(!unsafe { alloc_map(four.as_mut_ptr()) });
        FAIL_DECOMMIT.store(fail_retry, Relaxed);
        finish_decommits(Some(retry));
        let pages = if fail_retry { 4 } else { 3 };
        assert_eq!(COMMITTED.load(Relaxed), committed0 + pages * PAGE as u64);
        assert!(unsafe { alloc_map(four.as_mut_ptr()) });
        assert_eq!(map_dest(&four), arena.base);
        assert_eq!(COMMITTED.load(Relaxed), committed0 + 4 * PAGE as u64);
        unsafe { free_map(four.as_mut_ptr()) };
        reclaim_kept();
        assert_eq!(COMMITTED.load(Relaxed), committed0);
    }
}

#[test]
fn tail_retry_return_evicts_from_an_already_full_warm_pool() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open_keeping(false, 8, 8 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);
    let cap = 4 * PAGE as u64;
    for fail_retry in [false, true] {
        let mut other = single_virtual_map(cap);
        let mut four = single_virtual_map(cap);
        let mut three = single_virtual_map(3 * PAGE as u64);
        assert!(unsafe { alloc_map(other.as_mut_ptr()) });
        assert!(unsafe { alloc_map(four.as_mut_ptr()) });
        unsafe { free_map(four.as_mut_ptr()) };
        FAIL_DECOMMIT.store(true, Relaxed);
        assert!(unsafe { alloc_map(three.as_mut_ptr()) });
        let retry = state().as_mut().unwrap().take_pending().unwrap();
        unsafe {
            free_map(three.as_mut_ptr());
            free_map(other.as_mut_ptr());
        }
        // Model a cap of one block without committing a production-size pool.
        state().as_mut().unwrap().warm_cap = cap;
        FAIL_DECOMMIT.store(fail_retry, Relaxed);
        finish_decommits(Some(retry));
        {
            let g = state();
            let st = g.as_ref().unwrap();
            assert_eq!(st.warm.bytes, if fail_retry { cap } else { 3 * PAGE as u64 });
            assert_eq!(st.pending_decommits.len(), 1);
            let evicted = &st.pending_decommits[0];
            assert_eq!(st.address(evicted.page), map_dest(&other));
            assert_eq!((evicted.order, evicted.committed), (Some(2), 4));
        }
        reclaim_kept();
        assert_eq!(COMMITTED.load(Relaxed), committed0);
    }
}

#[test]
fn warm_exact_prefix_avoids_resize_and_preserves_eviction_order() {
    let mut pool = WarmPool::default();
    for (page, committed) in [(0, 5), (8, 8), (16, 6), (24, 8), (32, 7)] {
        pool.push(page, 3, committed);
    }
    assert_eq!(pool.pop_for(3, 8).unwrap().page, 24);
    assert_eq!(pool.pop_for(3, 5).unwrap().page, 0);
    assert_eq!(pool.pop_for(3, 5).unwrap().page, 32); // no exact match
    assert_eq!(pool.bytes, 14 * PAGE as u64);
    let mut pending = Vec::new();
    pool.evict_over(0, &mut pending);
    assert_eq!(pending.iter().map(|p| p.page).collect::<Vec<_>>(), [8, 16]);
    assert_eq!(pool.bytes, 0);
}

#[test]
fn critical_headroom_with_completed_resting_block_preserves_matching_warm_block() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open(8, 16 * PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);

    // Warm one matching 2-page block and commit a separate 1-page block to rest in `resting`.
    let mut setup = resource_map(2, &[2 * PAGE as u64, PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(setup.as_mut_ptr().cast()) });
    let warm_addr = setup[3] as usize;
    // Hold an interior destination of the second block across free.
    TEST_WRITING.store(setup[6] as usize + SLOT, Relaxed);
    unsafe { free_map(setup.as_mut_ptr().cast()) };
    {
        let g = state();
        let st = g.as_ref().unwrap();
        assert_eq!(st.resting.len(), 1);
        assert_eq!(st.warm.bytes, 2 * PAGE as u64);
    }
    TEST_WRITING.store(0, Relaxed);
    TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed);
    let hits0 = FRAME[WARM_HITS].load(Relaxed);
    let commits0 = FRAME[COMMITS].load(Relaxed);
    let decommits0 = FRAME[DECOMMITS].load(Relaxed);
    let mut req = resource_map(1, &[2 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(req.as_mut_ptr().cast()) });
    assert_eq!(req[3] as usize, warm_addr);
    assert_eq!(FRAME[WARM_HITS].load(Relaxed), hits0 + 1);
    assert_eq!(FRAME[COMMITS].load(Relaxed), commits0);
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
    assert_eq!(state().as_ref().expect("open").warm.bytes, 0);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + 2 * PAGE as u64);

    // SAFETY: live map.
    unsafe { free_map(req.as_mut_ptr().cast()) };
}

#[test]
fn warm_reuse_by_earlier_chunk_reclaims_for_buddy_coalescing_without_refusal() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(4, 16 * PAGE as u64);

    // Allocate four 1-page blocks cleanly at pages 0, 1, 2, 3.
    let mut p0 = resource_map(1, &[PAGE as u64]);
    let mut p1 = resource_map(1, &[PAGE as u64]);
    let mut p2 = resource_map(1, &[PAGE as u64]);
    let mut p3 = resource_map(1, &[PAGE as u64]);
    // SAFETY: valid test maps.
    assert!(unsafe { alloc_map(p0.as_mut_ptr().cast()) });
    assert!(unsafe { alloc_map(p1.as_mut_ptr().cast()) });
    assert!(unsafe { alloc_map(p2.as_mut_ptr().cast()) });
    assert!(unsafe { alloc_map(p3.as_mut_ptr().cast()) });

    // Free pages 0 and 3 under critical headroom so buddy owns them; keep page 1 live.
    TEST_HEADROOM.store(HEADROOM_CRITICAL - 1, Relaxed);
    // SAFETY: live maps.
    unsafe {
        free_map(p0.as_mut_ptr().cast());
        free_map(p3.as_mut_ptr().cast());
    }
    // Free page 2 under healthy headroom so only page 2 sits warm.
    TEST_HEADROOM.store(8 << 30, Relaxed);
    // SAFETY: live map.
    unsafe { free_map(p2.as_mut_ptr().cast()) };
    assert_eq!(state().as_ref().expect("open").warm.bytes, PAGE as u64);

    // Request [1, 2]: chunk 0 consumes warm page 2, blocking [2, 3] coalescing unless rolled
    // back, drained, and retried with zero refusal counter bumps.
    let decommits0 = FRAME[DECOMMITS].load(Relaxed);
    let refused_room0 = FRAME[REFUSED_ROOM].load(Relaxed);
    let refused_maps0 = FRAME[REFUSED_MAPS].load(Relaxed);
    let refused_total0 = REFUSED_FOR_SPACE.load(Relaxed);

    let mut req = resource_map(2, &[PAGE as u64, 2 * PAGE as u64]);
    // SAFETY: valid test map.
    assert!(unsafe { alloc_map(req.as_mut_ptr().cast()) });
    assert_eq!(req[3] as usize, arena.base);
    let pair_addr = req[6] as usize;
    assert_eq!(pair_addr, arena.base + 2 * PAGE);
    assert_eq!(FRAME[DECOMMITS].load(Relaxed), decommits0 + 1);
    assert_eq!(FRAME[REFUSED_ROOM].load(Relaxed), refused_room0);
    assert_eq!(FRAME[REFUSED_MAPS].load(Relaxed), refused_maps0);
    assert_eq!(REFUSED_FOR_SPACE.load(Relaxed), refused_total0);

    // SAFETY: live maps.
    unsafe {
        free_map(req.as_mut_ptr().cast());
        free_map(p1.as_mut_ptr().cast());
    }
}

#[test]
fn reclaim_is_bounded_and_only_decommits_returned_pages() {
    use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE};
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open(32, 32 * PAGE as u64);
    let mut pinned = single_virtual_map(PAGE as u64);
    let mut returned = resource_map(20, &[PAGE as u64; 20]);
    assert!(unsafe { alloc_map(pinned.as_mut_ptr()) });
    assert!(unsafe { alloc_map(returned.as_mut_ptr().cast()) });
    unsafe { free_map(returned.as_mut_ptr().cast()) };
    reclaim_kept();
    assert_eq!(state().as_ref().unwrap().warm.bytes, 4 * PAGE as u64);
    reclaim_kept();
    assert_eq!(state().as_ref().unwrap().warm.bytes, 0);
    for i in 0..20 {
        assert_eq!(query_page_state(returned[3 + 3 * i] as usize), MEM_RESERVE);
    }
    assert_eq!(query_page_state(map_dest(&pinned)), MEM_COMMIT);
    unsafe { free_map(pinned.as_mut_ptr()) };
}

#[test]
fn reopening_same_base_waits_for_in_flight_decommit_batch() {
    for fail in [false, true] {
        reopen_during_decommit(fail);
    }
}

fn reopen_during_decommit(fail: bool) {
    use windows_sys::Win32::System::Memory::MEM_COMMIT;
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(1, PAGE as u64);
    let committed0 = COMMITTED.load(Relaxed);
    let base = arena.base;
    let mut first = single_virtual_map(PAGE as u64);
    assert!(unsafe { alloc_map(first.as_mut_ptr()) });
    unsafe { free_map(first.as_mut_ptr()) };
    let batch = {
        let mut g = state();
        let st = g.as_mut().unwrap();
        st.warm.evict_over(0, &mut st.pending_decommits);
        st.take_pending().unwrap()
    };
    assert_eq!(ACTIVE_DECOMMITS.load(Ordering::Acquire), 1);
    let old_gen = batch.arena_gen;
    let worker = std::thread::spawn(move || open(base, PAGE));
    // Wait until the previous state is detached, rather than assuming
    // that the worker has started after a fixed sleep.
    let deadline = std::time::Instant::now() + WAIT_READY_TIMEOUT;
    while state().is_some() {
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert!(!worker.is_finished());
    assert_eq!(query_page_state(base), MEM_COMMIT);
    FAIL_DECOMMIT.store(fail, Relaxed);
    finish_decommits(Some(batch));
    worker.join().unwrap();
    assert_eq!(ACTIVE_DECOMMITS.load(Ordering::Acquire), 0);
    assert_ne!(state().as_ref().unwrap().arena_gen, old_gen);
    assert!(unsafe { alloc_map(first.as_mut_ptr()) });
    assert_eq!(map_dest(&first), base);
    assert_eq!(query_page_state(base), MEM_COMMIT);
    assert_eq!(COMMITTED.load(Relaxed), committed0 + PAGE as u64);
    unsafe { free_map(first.as_mut_ptr()) };
    drop(arena);
    assert_eq!(COMMITTED.load(Relaxed), committed0);
}

#[test]
fn release_cannot_wrap_the_streaming_budget_counter() {
    with_map_pool(PAGE as u64, 1, |t, _| {
        let before = BREACHES.load(Relaxed);
        t.set_used(1);
        t.release_used(PAGE as u64);
        assert_eq!(t.used(), 0);
        assert_eq!(BREACHES.load(Relaxed), before + 1);
    });
}

/// A released GPU block leaves the placed textures' table under the
/// allocator's lock, before the warm pool can hand its address out
/// again (it hands the block freed last out first); what is owed for
/// it runs once the locks are let go.
#[test]
fn released_gpu_blocks_leave_the_placed_table_before_their_address_is_reused() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let page = PAGE as u64;
    let _arena = TestArena::open(4, 4 * page);
    let mut map = single_physical_map(2 * page);
    assert!(unsafe { alloc_map(map.as_mut_ptr()) });
    let at = map_dest(&map) as u64;
    let desc = [3, 0, 0, 0, 4, 0, 4, 0x10001, 28, 1, 0, 0, 0, 0];
    crate::resource::place_unmade(at + 0x100, desc);
    LAST_BLOCK_UNMAP.set(None);
    LAST_UNMAP_FINISH.set(None);
    unsafe { free_map(map.as_mut_ptr()) };
    let (unmapped_at, len) = LAST_BLOCK_UNMAP.take().expect("a GPU block unmapped");
    assert_eq!(unmapped_at as u64, at);
    assert_eq!(crate::resource::placed_keys_at(at + 0x100), Some(Vec::new()));
    assert_eq!(LAST_UNMAP_FINISH.take(), Some((vec![(at, len as u64)], true)));
    // The next map of that shape is given the same block.
    let mut again = single_physical_map(2 * page);
    assert!(unsafe { alloc_map(again.as_mut_ptr()) });
    assert_eq!(map_dest(&again) as u64, at);
    unsafe { free_map(again.as_mut_ptr()) };
    crate::resource::forget_placed(at + 0x100);
}

#[test]
fn three_page_map_rejects_bad_frees_then_returns_its_whole_buddy() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let page = PAGE as u64;
    let arena = TestArena::open(4, 4 * page);
    let before = BREACHES.load(Relaxed);
    let epochs = || [BUDGET_FREE.epoch(0), CPU_SLOT_FREE.epoch(14), GPU_SLOT_FREE.epoch(14)];
    let initial = epochs();
    let mut map = single_physical_map(2 * page + 1);
    assert!(unsafe { alloc_map(map.as_mut_ptr()) });
    assert_eq!(TEST_PEAK.load(Relaxed), 3 * page);
    LAST_BLOCK_UNMAP.set(None);
    for bad in [4 * page, 2 * page, u64::MAX, 0] {
        map[32..].copy_from_slice(&bad.to_le_bytes());
        unsafe { free_map(map.as_mut_ptr()) };
        assert_eq!(TEST_USED.load(Relaxed), 3 * page);
        assert_eq!(state().as_ref().unwrap().counted, 3 * page);
        assert_eq!(epochs(), initial);
        assert_eq!(LAST_BLOCK_UNMAP.get(), None);
    }
    map[32..].copy_from_slice(&(2 * page + 1).to_le_bytes());
    map[..2].copy_from_slice(&[1, 0]); // Wrong class.
    unsafe { free_map(map.as_mut_ptr()) };
    assert_eq!(epochs(), initial);
    map[..2].copy_from_slice(&[0, 1]);
    let waiter = spawn_parked_waiter(RefusalKind::Budget, WAIT_READY_TIMEOUT);
    unsafe { free_map(map.as_mut_ptr()) };
    assert!(waiter.join() < Duration::from_secs(1));
    assert_eq!(LAST_BLOCK_UNMAP.take(), Some((arena.base, 3 * PAGE)));
    assert_eq!(epochs(), initial.map(|n| n + 1));
    unsafe { free_map(map.as_mut_ptr()) };
    assert_eq!(LAST_BLOCK_UNMAP.get(), None);
    assert_eq!(epochs(), initial.map(|n| n + 1));
    assert_eq!(BREACHES.load(Relaxed), before + 6);
    assert_eq!(TEST_USED.load(Relaxed), 0);
    assert_eq!(state().as_ref().unwrap().counted, 0);
    let mut full = single_virtual_map(4 * page);
    assert!(unsafe { alloc_map(full.as_mut_ptr()) });
    assert_eq!(map_dest(&full), arena.base);
    unsafe { free_map(full.as_mut_ptr()) };
    assert_eq!(TEST_USED.load(Relaxed), 0);
}

#[test]
fn mixed_rollback_returns_even_unattempted_blocks_and_preserves_prior_slots() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let page = PAGE as u64;
    let _arena = TestArena::open(8, 5 * page);
    let mut pinned = single_virtual_map(1);
    assert!(unsafe { alloc_map(pinned.as_mut_ptr()) });
    // CPU slot reuses pinned. The GPU slot needs a sixth charged
    // page once both blocks have been reserved.
    let mut map = resource_map(2, &[1, page, 1, 3 * page]);
    let epoch = BUDGET_FREE.epoch(0);
    assert!(!unsafe { alloc_map(map.as_mut_ptr().cast()) });
    assert_eq!(TEST_USED.load(Relaxed), page);
    assert_eq!(BUDGET_FREE.epoch(0), epoch);
    {
        let guard = state();
        let st = guard.as_ref().unwrap();
        assert_eq!(st.counted, page);
        assert!(st.blocks.is_empty());
        assert_eq!(st.small[&0].used, 1);
    }
    unsafe { free_map(pinned.as_mut_ptr()) };
    TEST_BUDGET.store(6 * page, Relaxed);
    assert!(unsafe { alloc_map(map.as_mut_ptr().cast()) });
    assert_eq!(TEST_USED.load(Relaxed), 6 * page);
    unsafe { free_map(map.as_mut_ptr().cast()) };
    assert_eq!(TEST_USED.load(Relaxed), 0);
    assert_eq!(state().as_ref().unwrap().counted, 0);
}

#[test]
fn shared_slots_skip_storage_writes_then_return_to_first_fit() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for map in [single_virtual_map, single_physical_map] {
        let _arena = TestArena::open(1, PAGE as u64);
        let mut first = map(SLOT as u64);
        let mut neighbor = first;
        let mut next = map(14 * SLOT as u64);
        let mut reused = first;
        // SAFETY: all maps describe a single valid chunk in the test arena.
        unsafe {
            assert!(alloc_map(first.as_mut_ptr()));
            assert!(alloc_map(neighbor.as_mut_ptr()));
            let at = map_dest(&first);
            assert_eq!(map_dest(&neighbor), at + SLOT);
            TEST_WRITING.store(at + SLOT - 1, Relaxed);
            free_map(first.as_mut_ptr());
            // A failed two-chunk map must roll back only its own slot.
            let mut refused = resource_map(2 * first[0], &[SLOT as u64, 14 * SLOT as u64]);
            assert!(!alloc_map(refused.as_mut_ptr().cast()));
            assert!(alloc_map(next.as_mut_ptr()));
            assert_eq!(map_dest(&next), at + 2 * SLOT);
            assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
            assert!(!alloc_map(reused.as_mut_ptr()));
            TEST_WRITING.store(0, Relaxed);
            assert!(alloc_map(reused.as_mut_ptr()));
            assert_eq!(map_dest(&reused), at);
            free_map(reused.as_mut_ptr());
            free_map(next.as_mut_ptr());
            free_map(neighbor.as_mut_ptr());
        }
        assert_eq!(TEST_USED.load(Relaxed), 0);
    }
}

#[test]
fn trimmed_slots_do_not_reuse_an_active_destination() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open(1, PAGE as u64);
    let mut map = single_virtual_map(PAGE as u64);
    let mut other = single_virtual_map(14 * SLOT as u64);
    let mut tail = single_virtual_map(SLOT as u64);
    // SAFETY: trim the one-page allocation and then free the retained prefix.
    unsafe {
        assert!(alloc_map(map.as_mut_ptr()));
        let at = map_dest(&map);
        TEST_WRITING.store(at + SLOT, Relaxed);
        map[2] = 1;
        free_map(map.as_mut_ptr());
        assert!(alloc_map(other.as_mut_ptr()));
        assert_eq!(map_dest(&other), at + 2 * SLOT);
        assert!(!alloc_map(tail.as_mut_ptr()));
        TEST_WRITING.store(0, Relaxed);
        assert!(alloc_map(tail.as_mut_ptr()));
        assert_eq!(map_dest(&tail), at + SLOT);
        map[2] = 0;
        map[32..].copy_from_slice(&(SLOT as u64).to_le_bytes());
        free_map(map.as_mut_ptr());
        free_map(other.as_mut_ptr());
        free_map(tail.as_mut_ptr());
    }
    assert_eq!(TEST_USED.load(Relaxed), 0);
}

#[test]
fn shared_slot_write_survives_last_owner_or_arena_reopen() {
    use windows_sys::Win32::System::Memory::MEM_COMMIT;
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    for reopen in [false, true] {
        let committed = COMMITTED.load(Relaxed);
        let arena = TestArena::open(1, PAGE as u64);
        let mut first = single_virtual_map(SLOT as u64);
        let mut neighbor = first;
        let mut whole = single_virtual_map(PAGE as u64);
        // SAFETY: single-chunk maps in a reservation kept alive across open.
        unsafe {
            assert!(alloc_map(first.as_mut_ptr()));
            assert!(alloc_map(neighbor.as_mut_ptr()));
            TEST_WRITING.store(map_dest(&first) + 1, Relaxed);
            free_map(first.as_mut_ptr());
            if reopen {
                // The title starts a new pool with no live allocations.
                TEST_USED.store(0, Relaxed);
                open(arena.base, PAGE);
            } else {
                free_map(neighbor.as_mut_ptr());
            }
            assert_eq!(TEST_USED.load(Relaxed), 0);
            assert!(!alloc_map(whole.as_mut_ptr()));
            // The page no longer holds slots, so a slot's recheck must not look for it.
            assert!(!alloc_map(first.as_mut_ptr()));
            assert_eq!(query_page_state(arena.base), MEM_COMMIT);
            TEST_WRITING.store(0, Relaxed);
            assert!(alloc_map(whole.as_mut_ptr()));
            assert_eq!(map_dest(&whole), arena.base);
            free_map(whole.as_mut_ptr());
        }
        drop(arena);
        assert_eq!(COMMITTED.load(Relaxed), committed);
    }
}

#[test]
fn overlapping_storage_writes_hold_each_slot_until_its_last_one_ends() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(1, PAGE as u64);
    let at = arena.base;
    let held = || state().as_ref().unwrap().small[&0].resting;
    let mut one = single_virtual_map(SLOT as u64);
    let mut two = single_virtual_map(2 * SLOT as u64);
    let mut rest = single_virtual_map(13 * SLOT as u64);
    // Two reads of the same slot, and one across the next two.
    let (same, across) = ((at, SLOT), (at + SLOT + 100, SLOT));
    // SAFETY: single-chunk maps in the test arena.
    unsafe {
        assert!(alloc_map(one.as_mut_ptr()));
        assert!(alloc_map(two.as_mut_ptr()));
        assert!(alloc_map(rest.as_mut_ptr()));
        assert_eq!(map_dest(&two), at + SLOT);
        test_reads().extend([same, across, same]);
        free_map(two.as_mut_ptr());
        free_map(one.as_mut_ptr());
        assert_eq!(held(), 0b111);
        assert_eq!(state().as_ref().unwrap().resting_small, [0], "a page is listed once");

        end_read(same);
        assert!(!alloc_map(one.as_mut_ptr()));
        assert_eq!(held(), 0b111);
        // The later read ends first. The slot under the earlier one stays held.
        end_read(across);
        assert!(alloc_map(two.as_mut_ptr()));
        assert_eq!(map_dest(&two), at + SLOT);
        assert!(!alloc_map(one.as_mut_ptr()));
        assert_eq!(held(), 0b001);
        end_read(same);
        assert!(alloc_map(one.as_mut_ptr()));
        assert_eq!(map_dest(&one), at);
        assert_eq!(held(), 0);
        assert!(state().as_ref().unwrap().resting_small.is_empty());
        for map in [&mut one, &mut two, &mut rest] {
            free_map(map.as_mut_ptr());
        }
    }
    assert_eq!(TEST_USED.load(Relaxed), 0);
}

#[test]
fn dropped_storage_writes_never_leak_shared_slots() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let breaches = BREACHES.load(Relaxed);
    let arena = TestArena::open(1, PAGE as u64);
    let mut keep = single_physical_map(SLOT as u64);
    let mut map = single_physical_map(15 * SLOT as u64);
    // SAFETY: single-chunk maps in the test arena.
    unsafe {
        assert!(alloc_map(keep.as_mut_ptr()));
        for i in 0..64 {
            assert!(alloc_map(map.as_mut_ptr()), "round {i}");
            assert_eq!(map_dest(&map), arena.base + SLOT);
            let read = (map_dest(&map) + i % 15 * SLOT, SLOT);
            test_reads().push(read);
            free_map(map.as_mut_ptr());
            assert!(!alloc_map(map.as_mut_ptr()));
            // The refused map must not disturb what rests.
            assert_eq!(state().as_ref().unwrap().small[&0].resting, 2 << (i % 15));
            end_read(read);
        }
        assert!(alloc_map(map.as_mut_ptr()));
        assert!(state().as_ref().unwrap().resting_small.is_empty());
        free_map(map.as_mut_ptr());
        free_map(keep.as_mut_ptr());
    }
    assert_eq!(TEST_USED.load(Relaxed), 0);
    assert_eq!(BREACHES.load(Relaxed), breaches);
}

#[test]
fn resting_slots_are_asked_about_only_when_their_class_needs_a_page() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open(2, 2 * PAGE as u64);
    let asks = || FRAME[IN_FLIGHT_ASKS].load(Relaxed);
    let mut first = single_virtual_map(SLOT as u64);
    let mut neighbor = first;
    let mut other = first;
    let mut gpu = single_physical_map(15 * SLOT as u64);
    // SAFETY: valid maps in the test arena.
    unsafe {
        assert!(alloc_map(first.as_mut_ptr()));
        assert!(alloc_map(neighbor.as_mut_ptr()));
        TEST_WRITING.store(map_dest(&first), Relaxed);
        free_map(first.as_mut_ptr());
        assert!(alloc_map(gpu.as_mut_ptr()));

        // A page of the class has room: nothing to ask.
        let before = asks();
        assert!(alloc_map(other.as_mut_ptr()));
        assert_eq!(asks(), before);
        // One recheck for the whole map, and none for the slots its
        // refusal gives back.
        let mut refused =
            resource_map(4, &[SLOT as u64, SLOT as u64, SLOT as u64, 15 * SLOT as u64]);
        assert!(!alloc_map(refused.as_mut_ptr().cast()));
        assert_eq!(asks(), before + 1);
        TEST_WRITING.store(0, Relaxed);
        for map in [&mut neighbor, &mut other, &mut gpu] {
            free_map(map.as_mut_ptr());
        }
    }
    assert_eq!(TEST_USED.load(Relaxed), 0);
}

#[test]
fn closing_the_arena_leaves_a_finished_resting_slots_neighbor_committed() {
    use windows_sys::Win32::System::Memory::MEM_COMMIT;
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let arena = TestArena::open(1, PAGE as u64);
    let mut first = single_virtual_map(SLOT as u64);
    let mut neighbor = first;
    // SAFETY: single-chunk maps in the test arena.
    unsafe {
        assert!(alloc_map(first.as_mut_ptr()));
        assert!(alloc_map(neighbor.as_mut_ptr()));
        TEST_WRITING.store(map_dest(&first), Relaxed);
        free_map(first.as_mut_ptr());
    }
    TEST_WRITING.store(0, Relaxed);
    clear_arena();
    assert_eq!(query_page_state(map_dest(&neighbor)), MEM_COMMIT);
    assert!(!RETIRED_PAGES.lock().unwrap().contains(&arena.base));
}

#[test]
fn public_trim_wakes_only_fitting_cpu_slots_until_the_page_empties() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let _arena = TestArena::open(1, PAGE as u64);
    let mut map = single_virtual_map(PAGE as u64);
    assert!(unsafe { alloc_map(map.as_mut_ptr()) });
    let epochs = || [BUDGET_FREE.epoch(0), CPU_SLOT_FREE.epoch(11), CPU_SLOT_FREE.epoch(12), GPU_SLOT_FREE.epoch(0)];
    let [budget, cpu12, cpu13, gpu] = epochs();
    map[2] = 4;
    unsafe { free_map(map.as_mut_ptr()) };
    assert_eq!(epochs(), [budget, cpu12 + 1, cpu13, gpu]);
    assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);
    assert_eq!(state().as_ref().unwrap().small[&0].used, 15);
    map[2] = 0;
    map[32..].copy_from_slice(&((4 * SLOT) as u64).to_le_bytes());
    unsafe { free_map(map.as_mut_ptr()) };
    assert_eq!(epochs(), [budget + 1, cpu12 + 2, cpu13 + 1, gpu + 1]);
    assert_eq!(TEST_USED.load(Relaxed), 0);
}

#[test]
fn refusal_streak_yields_only_after_threshold_and_resets_on_epoch_change() {
    reset_refusal_spin();
    let kind = RefusalKind::CpuSlots(2);
    for _ in 0..REFUSAL_SPIN_THRESHOLD {
        assert_eq!(refusal_backoff(note_refusal(kind, 4)), RefusalBackoff::Spin);
    }
    assert_eq!(refusal_backoff(note_refusal(kind, 4)), RefusalBackoff::Yield);
    assert_eq!(note_refusal(kind, 5), 1);
    reset_refusal_spin();
}

#[test]
fn sustained_refusal_parks_by_default_and_yields_only_when_opted_out() {
    for park in [false, true] {
        assert_eq!(refusal_backoff_with(16, park), RefusalBackoff::Spin);
        for count in [17, 64] {
            assert_eq!(refusal_backoff_with(count, park), RefusalBackoff::Yield);
        }
    }
    for count in [65, 100_000, u32::MAX] {
        assert_eq!(refusal_backoff_with(count, false), RefusalBackoff::Yield, "opted out: keep yielding");
        assert_eq!(refusal_backoff_with(count, true), RefusalBackoff::Sleep(Duration::from_millis(1)));
    }
    assert!(parse_refusal_park(None), "parks by default");
    assert!(parse_refusal_park(Some("")));
    assert!(parse_refusal_park(Some("1")));
    assert!(parse_refusal_park(Some(" ON ")));
    for off in ["0", "off", " OFF ", "false", "no"] {
        assert!(!parse_refusal_park(Some(off)), "{off:?} opts out");
    }
}

#[test]
fn sustained_refusals_reset_on_free_or_success_and_stay_local_to_the_kind() {
    reset_refusal_spin();
    let kind = RefusalKind::CpuSlots(2);
    for epoch in [4, 5] {
        for expected in 1..=REFUSAL_YIELD_THRESHOLD {
            assert_eq!(note_refusal(kind, epoch), expected);
        }
        assert_eq!(note_refusal(RefusalKind::Budget, epoch), 1);
        assert_eq!(
            refusal_backoff_with(note_refusal(kind, epoch), true),
            RefusalBackoff::Sleep(Duration::from_millis(1))
        );
    }
    reset_refusal_spin();
    assert_eq!(note_refusal(kind, 5), 1);
    assert_eq!(note_refusal(RefusalKind::Budget, 5), 1);
    reset_refusal_spin();
}

#[test]
fn refusal_backoff_skips_short_bursts_and_times_out() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    reset_refusal_spin();

    let t0 = std::time::Instant::now();
    for _ in 0..REFUSAL_SPIN_THRESHOLD {
        backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
    }
    assert!(t0.elapsed() < Duration::from_millis(50), "short bursts must not sleep");

    reset_refusal_spin();
    let t1 = std::time::Instant::now();
    for _ in 0..REFUSAL_SPIN_THRESHOLD {
        backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
    }
    assert!(t1.elapsed() < Duration::from_millis(50), "reset_refusal_spin must restore burst budget");

    notify_freed(true, FreedSlots::default());
    let t2 = std::time::Instant::now();
    for _ in 0..REFUSAL_SPIN_THRESHOLD {
        backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(200));
    }
    assert!(t2.elapsed() < Duration::from_millis(50), "notify_freed(true, _) must restore budget burst");

    let wait_start = std::time::Instant::now();
    backoff_refusal_with(RefusalKind::Budget, Duration::from_millis(60));
    let waited = wait_start.elapsed();
    assert!(waited >= Duration::from_millis(35), "timeout path must park until backoff expires (waited {waited:?})");
    assert_all_waiters_zero();
}

#[test]
fn refusal_backoff_wakes_promptly_at_wait_boundary() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    assert_all_waiters_zero();

    let waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(5));
    notify_freed(true, FreedSlots::default());

    let waited = waiter.join();
    assert!(waited < Duration::from_secs(1), "notify_freed should wake parked waiter promptly (waited {waited:?})");
    assert_all_waiters_zero();
}

#[test]
fn slot_only_free_keeps_budget_backoff_throttled_until_last_slot_empties_page() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let breaches_before = BREACHES.load(Relaxed);
    let _arena = TestArena::open(4, (2 * PAGE) as u64);

    let mut map_a = single_virtual_map(SLOT as u64);
    let mut map_b = single_virtual_map(SLOT as u64);
    assert!(unsafe { alloc_map(map_a.as_mut_ptr()) });
    assert!(unsafe { alloc_map(map_b.as_mut_ptr()) });
    assert_eq!(map_dest(&map_a) / PAGE, map_dest(&map_b) / PAGE, "both small chunks must share one 64 KiB page");
    assert_eq!(TEST_USED.load(Relaxed), PAGE as u64);

    let mut map_big = single_virtual_map((2 * PAGE) as u64);
    reset_refusal_spin();
    for _ in 0..REFUSAL_SPIN_THRESHOLD {
        assert!(!unsafe { alloc_map(map_big.as_mut_ptr()) });
    }
    assert_eq!(TEST_STARVED.load(Relaxed), 1);

    let budget_epoch_before = BUDGET_FREE.epoch(0);
    let cpu_epoch_before = CPU_SLOT_FREE.epoch(0);
    let gpu_epoch_before = GPU_SLOT_FREE.epoch(0);

    let cpu_slot_waiter = spawn_parked_waiter(RefusalKind::CpuSlots(1), Duration::from_secs(5));
    let budget_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_millis(250));

    unsafe { free_map(map_a.as_mut_ptr()) };

    assert_eq!(TEST_USED.load(Relaxed), PAGE as u64, "partially occupied small page stays charged");
    assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before, "slot-only free must not advance BUDGET_FREE");
    assert_eq!(GPU_SLOT_FREE.epoch(0), gpu_epoch_before, "CPU slot-only free must not advance GPU_SLOT_FREE");
    assert_eq!(CPU_SLOT_FREE.epoch(0), cpu_epoch_before + 1, "CPU slot-only free must advance CPU_SLOT_FREE");

    let cpu_waited = cpu_slot_waiter.join();
    assert!(cpu_waited < Duration::from_secs(1));
    let budget_waited = budget_waiter.join();
    assert!(budget_waited >= Duration::from_millis(120));

    let empty_waiter = spawn_parked_waiter(RefusalKind::Budget, Duration::from_secs(5));
    unsafe { free_map(map_b.as_mut_ptr()) };
    assert_eq!(TEST_USED.load(Relaxed), 0);
    assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before + 1);
    let empty_waited = empty_waiter.join();
    assert!(empty_waited < Duration::from_secs(1));

    assert!(unsafe { alloc_map(map_big.as_mut_ptr()) });
    unsafe { free_map(map_big.as_mut_ptr()) };
    assert_eq!(TEST_USED.load(Relaxed), 0);
    assert_all_waiters_zero();
    assert_eq!(BREACHES.load(Relaxed), breaches_before);
}

#[test]
fn partial_handout_budget_refusal_stays_throttled_across_unrelated_slot_churn() {
    let _serial = TEST_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let breaches_before = BREACHES.load(Relaxed);
    let _arena = TestArena::open(6, (3 * PAGE) as u64);

    let mut cpu_pinned = single_virtual_map((15 * SLOT) as u64);
    let mut gpu_pinned_a = single_physical_map((15 * SLOT) as u64);
    let mut gpu_pinned_b = single_physical_map(SLOT as u64);
    assert!(unsafe { alloc_map(cpu_pinned.as_mut_ptr()) });
    assert!(unsafe { alloc_map(gpu_pinned_a.as_mut_ptr()) });
    assert!(unsafe { alloc_map(gpu_pinned_b.as_mut_ptr()) });
    assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

    let mut mixed = mixed_small_map((2 * SLOT) as u64, SLOT as u64);
    reset_refusal_spin();
    for _ in 0..REFUSAL_SPIN_THRESHOLD {
        assert!(!unsafe { alloc_map(mixed.as_mut_ptr()) });
    }
    assert_eq!(TEST_USED.load(Relaxed), (2 * PAGE) as u64);

    let budget_epoch_before = BUDGET_FREE.epoch(0);
    let gpu1_epoch_before = GPU_SLOT_FREE.epoch(0);

    let gpu_slot_wake = spawn_parked_waiter(RefusalKind::GpuSlots(1), Duration::from_secs(5));
    unsafe { free_map(gpu_pinned_b.as_mut_ptr()) };
    assert_eq!(BUDGET_FREE.epoch(0), budget_epoch_before);
    assert_eq!(GPU_SLOT_FREE.epoch(0), gpu1_epoch_before + 1);
    assert!(gpu_slot_wake.join() < Duration::from_secs(1));
    assert!(unsafe { alloc_map(mixed.as_mut_ptr()) });
    unsafe {
        free_map(mixed.as_mut_ptr());
        free_map(gpu_pinned_a.as_mut_ptr());
        free_map(cpu_pinned.as_mut_ptr());
    }
    assert_eq!(TEST_USED.load(Relaxed), 0);
    assert_all_waiters_zero();
    assert_eq!(BREACHES.load(Relaxed), breaches_before);
}
