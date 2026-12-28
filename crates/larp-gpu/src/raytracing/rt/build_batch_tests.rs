use super::BuildScratch::{LayerOffset, TitleAddress};
use super::{
    BuildBatch, BuildMemory, DecodeCache, InstanceBatch, InstanceWait, PARALLEL_SCRATCH_LIMIT,
    changed_position_views, instance_table, ordered_builds, ordered_disjoint, ordered_scratch_addresses,
    next_scratch, parallel_scratch,
};
use std::sync::Arc;

fn build(need: u64) -> BuildMemory {
    BuildMemory { scratch: TitleAddress(0x8000), need, size: 256 }
}

#[test]
fn scratch_is_reused_across_batches_only_in_the_same_recording() {
    let pool = super::ScratchPool::default();
    let first = super::recording_scratch(&pool, 10, 120_000, Some).unwrap();
    let other = super::recording_scratch(&pool, 20, 4096, Some).unwrap();
    assert!(!Arc::ptr_eq(&first, &other));
    drop(other);
    let replay = super::recording_scratch(&pool, 10, 4096, |_| panic!("same recording")).unwrap();
    assert!(Arc::ptr_eq(&first, &replay));
    drop(first);
    assert_eq!(super::drain_idle_scratch(&pool).1, 65536);
    assert!(super::recording_scratch(&pool, 11, 4096, |_| None).is_none());
    assert!(super::recording_scratch(&pool, 10, 140_000, |_| None).is_none());
    drop(replay);
    let reset = super::recording_scratch(&pool, 11, 4096, |_| panic!("now idle")).unwrap();
    assert_eq!(*reset, 131072);
    assert!(super::recording_scratch(&pool, 10, 4096, |_| None).is_none());
}

#[test]
fn scratch_reuses_the_smallest_idle_slot_only_after_the_recording_drops() {
    let pool = super::ScratchPool::default();
    let a = super::pooled_scratch(&pool, 1, |_| Some(1)).unwrap();
    let b = super::pooled_scratch(&pool, 128 << 10, |_| Some(2)).unwrap();
    assert!(super::pooled_scratch(&pool, 1, |_| None).is_none());
    let replay = a.clone();
    drop(a);
    drop(b);
    let c = super::pooled_scratch(&pool, 1, |_| panic!("idle slot")).unwrap();
    assert_eq!(*c, 2);
    drop(c);
    drop(replay);
    assert_eq!(*super::pooled_scratch(&pool, 1, |_| panic!("idle slot")).unwrap(), 1);
    assert!(super::pooled_scratch(&pool, 256 << 10, |_| None).is_none());
}

#[test]
fn scratch_pool_caps_residency_and_does_not_wait_for_busy_slots() {
    for size in [1, PARALLEL_SCRATCH_LIMIT] {
        let pool = super::ScratchPool::default();
        let busy: Vec<_> = (0..16).map(|i| super::pooled_scratch(&pool, size, |_| Some(i)).unwrap()).collect();
        assert_eq!(*busy[15], 15);
        let slots = pool.lock().unwrap();
        assert_eq!(slots.len(), if size == 1 { super::SCRATCH_SLOTS } else { 2 });
        assert!(slots.iter().map(|s| s.0).sum::<u64>() <= super::SCRATCH_POOL_BYTES);
    }
}

#[test]
fn pressure_drains_only_idle_scratch_and_the_pool_refills() {
    let pool = super::ScratchPool::default();
    let held = super::pooled_scratch(&pool, 1, |n| Some(n)).unwrap();
    drop(super::pooled_scratch(&pool, 256 << 10, |n| Some(n)).unwrap());
    drop(super::pooled_scratch(&pool, 1 << 20, |n| Some(n)).unwrap());
    // The idle slots go, with their bytes; the one a recording holds stays.
    let (idle, bytes) = super::drain_idle_scratch(&pool);
    assert_eq!((idle.len(), bytes), (2, (256 << 10) + (1 << 20)));
    assert_eq!(pool.lock().unwrap().len(), 1);
    assert!(super::drain_idle_scratch(&pool).0.is_empty());
    // Released by its recording, the held slot drains on the next trim.
    drop(held);
    assert_eq!(super::drain_idle_scratch(&pool), (vec![64 << 10], 64 << 10));
    // An emptied pool makes and keeps scratch again.
    assert_eq!(*super::pooled_scratch(&pool, 1, |n| Some(n)).unwrap(), 64 << 10);
    assert_eq!(pool.lock().unwrap().len(), 1);
}

#[test]
fn larger_spawn_can_replace_an_idle_small_slot() {
    let pool = super::ScratchPool::default();
    let busy: Vec<_> = (0..super::SCRATCH_SLOTS).map(|_| super::pooled_scratch(&pool, 1, Some).unwrap()).collect();
    drop(busy);
    drop(super::pooled_scratch(&pool, 131072, Some).unwrap());
    let large = super::pooled_scratch(&pool, 131072, |_| panic!("should now fit")).unwrap();
    assert_eq!(*large, 131072);
}

#[test]
fn ordered_disjoint_scratch_skips_planning_and_unordered_ranges_need_no_buffer() {
    let mut builds = [build(256), build(256)];
    assert!(!ordered_disjoint(&builds));
    builds[1].scratch = TitleAddress(0x8100);
    assert!(ordered_disjoint(&builds));
    builds.reverse();
    assert!(!ordered_disjoint(&builds));
    let plan = builds.iter_mut().enumerate().map(|(i, m)| (false, 256 * i as u64, m));
    assert_eq!(parallel_scratch(plan, false, false, |_| panic!("unexpected allocation")), None::<u64>);
}

#[test]
fn largest_shared_scratch_stays_on_title_without_a_segment_break() {
    let dests = [0x1000, 0x1100, 0x1200];
    let mut memory = [build(257), build(PARALLEL_SCRATCH_LIMIT), build(0)];
    let mut old = [build(257), build(PARALLEL_SCRATCH_LIMIT), build(0)];
    let old_plan = dests.into_iter().zip(&mut old).map(|(d, m)| (false, d, m));
    assert_eq!(parallel_scratch(old_plan, true, true, Some), Some(PARALLEL_SCRATCH_LIMIT));
    let barriers = |memory: &[BuildMemory]| {
        let mut batch = BuildBatch::default();
        dests.into_iter().zip(memory).filter(|(dest, m)| {
            batch.push(false, *dest, m.size, m.scratch.address(0x4000000), m.need)
        }).count()
    };
    assert_eq!(barriers(&old), 1);
    let plan = super::shared_title_plan(dests.into_iter(), &memory).unwrap();
    assert_eq!(plan.assign(&mut memory, Some), Some(768));
    assert_eq!(barriers(&memory), 0);
    assert_eq!(memory.map(|m| m.scratch), [LayerOffset(0), TitleAddress(0x8000), LayerOffset(512)]);
}

#[test]
fn instance_row_hits_and_misses_are_scoped_to_one_table() {
    let high = 0x1_0000_1000;
    let mut row = super::instance_rows(&[0x1000, 8, 0x3000, 16, 0x1_0000_1000, 32]);
    for (name, expected) in [(0, None), (high, Some(2)), (0x2000, None), (0x1000, Some(0)), (0x3000, Some(1))] {
        assert_eq!(row(name), expected);
        assert_eq!(row(name), expected);
    }
    assert_eq!(super::instance_rows(&[0x2000, 8])(0x3000), None);
    assert_eq!(super::instance_rows(&[])(high), None);
}

#[test]
fn interleaved_scratch_keeps_each_largest_user_without_a_wait() {
    let mut memory = [build(1), build(257), build(PARALLEL_SCRATCH_LIMIT), build(4096)];
    for i in [1, 3] {
        memory[i].scratch = TitleAddress(0x2000000);
    }
    let at = |i: usize| (false, [0x1300, 0x1000, 0x1200, 0x1100][i]);
    let plan = super::mixed_title_plan(&memory, at).unwrap();
    assert_eq!(plan.assign(&mut memory, |_| None::<u64>), None);
    assert_eq!(memory.each_ref().map(|m| m.scratch), [
        TitleAddress(0x8000), TitleAddress(0x2000000), TitleAddress(0x8000), TitleAddress(0x2000000),
    ]);
    let plan = super::mixed_title_plan(&memory, at).unwrap();
    assert_eq!(plan.assign(&mut memory, Some), Some(768));
    let mut batch = BuildBatch::default();
    for (i, m) in memory.iter().enumerate() {
        assert!(!batch.push(false, at(i).1, m.size, m.scratch.address(0x4000000), m.need));
    }
    assert_eq!(memory.map(|m| m.scratch), [
        LayerOffset(0), LayerOffset(256), TitleAddress(0x8000), TitleAddress(0x2000000),
    ]);
}

#[test]
fn grouped_plan_falls_back_on_aliases_overflow_and_excess_budget() {
    let mut memory = [build(512), build(512), build(256)];
    let at = |i: usize| (true, 0x1000 + 256 * i as u64);
    for addr in [0x8100, 0x1100, u64::MAX - 128] {
        memory[2].scratch = TitleAddress(addr);
        assert!(super::mixed_title_plan(&memory, at).is_none());
    }
    memory[2].scratch = TitleAddress(0x9000);
    assert!(super::mixed_title_plan(&memory, |_| (true, 0x1000)).is_none());
    let large = [build(PARALLEL_SCRATCH_LIMIT), build(PARALLEL_SCRATCH_LIMIT), build(1)];
    assert!(super::mixed_title_plan(&large, at).is_none());
    let independent = [build(256), BuildMemory { scratch: TitleAddress(0x7000), ..build(256) }];
    let plan = super::mixed_title_plan(&independent, at).unwrap();
    assert_eq!(plan.peak, 0);
}

#[test]
fn mixed_levels_keep_their_largest_scratch_and_share_one_peak_lease() {
    let mut memory = [build(256), build(PARALLEL_SCRATCH_LIMIT), build(1), build(512), build(4096)];
    let at = |i: usize| (i >= 3, 0x1000 + 256 * i as u64);
    let plan = super::mixed_title_plan(&memory, at).unwrap();
    assert_eq!(plan.assign(&mut memory, |_| None::<u64>), None);
    assert!(memory.iter().all(|m| m.scratch == TitleAddress(0x8000)));
    let plan = super::mixed_title_plan(&memory, at).unwrap();
    assert_eq!(plan.assign(&mut memory, Some), Some(512));
    let mut batch = BuildBatch::default();
    let waits: Vec<_> = memory.iter().enumerate().filter_map(|(i, m)| {
        let (top, dest) = at(i);
        batch.push(top, dest, m.size, m.scratch.address(0x4000000), m.need).then_some(i)
    }).collect();
    assert_eq!(waits, [3]);
    assert_eq!(memory.map(|m| m.scratch), [
        LayerOffset(0), TitleAddress(0x8000), LayerOffset(256), LayerOffset(0), TitleAddress(0x8000),
    ]);
}

#[test]
fn shared_scratch_rejects_dependencies_and_preserves_addresses_on_failure() {
    let mut memory = [build(256), build(512)];
    let plan = |dests: [u64; 2], m: &[BuildMemory]| super::shared_title_plan(dests.into_iter(), m);
    for dests in [[1, 2], [511, 256], [256, 0x8100], [256, u64::MAX]] {
        assert!(plan(dests, &memory).is_none());
    }
    let descending = plan([512, 256], &memory).unwrap();
    assert_eq!((descending.keep, descending.bytes), (1, 256));
    let dests = [0x1000, 0x1100];
    assert_eq!(plan(dests, &memory).unwrap().assign(&mut memory, |_| None::<u64>), None);
    assert!(memory.iter().all(|m| m.scratch == TitleAddress(0x8000)));
    memory[1].scratch = TitleAddress(0x8100);
    assert!(plan(dests, &memory).is_none());
    memory[1].scratch = LayerOffset(0);
    assert!(plan(dests, &memory).is_none());
    for need in [PARALLEL_SCRATCH_LIMIT + 1, u64::MAX] {
        assert!(plan(dests, &[build(need), build(need)]).is_none());
    }
}

#[test]
fn parallel_blas_redirects_only_scratch_conflicts_and_retains_result_dependencies() {
    let mut builds = [
        (false, 0x1000, build(256)),
        (false, 0x1100, build(257)),
        (false, 0x1200, build(1)),
        (false, 0x1100, build(256)),
        (true, 0x1300, build(256)),
        (true, 0x1400, build(256)),
    ];
    let plan = builds.iter_mut().map(|(top, dest, memory)| (*top, *dest, memory));
    assert_eq!(parallel_scratch(plan, false, false, Some), Some(768));
    let mut batch = BuildBatch::default();
    let barriers = builds.map(|(top, dest, memory)| {
        let scratch = memory.scratch.address(0x10000);
        batch.push(top, dest, memory.size, scratch, memory.need)
    });
    assert_eq!(barriers, [false, false, false, true, true, true]);
}

#[test]
fn private_scratch_restarts_only_at_a_level_barrier() {
    let private = |need| BuildMemory { scratch: LayerOffset(999), ..build(need) };
    let mut builds = [
        (false, private(257)), (false, private(1)), (true, build(256)),
        (true, private(512)), (false, private(0)),
    ];
    let bytes = super::pack_level_scratch(builds.iter_mut().map(|(top, m)| (*top, m)));
    assert_eq!(bytes, 768);
    assert_eq!(builds.map(|(_, m)| m.scratch),
        [LayerOffset(0), LayerOffset(512), TitleAddress(0x8000), LayerOffset(0), LayerOffset(0)]);
}

#[test]
fn inter_build_wait_covers_scratch_and_tlas_reads() {
    use windows::Win32::Graphics::Direct3D12::*;
    let wait = super::inter_build_wait();
    assert!(wait.SyncBefore.contains(D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE));
    assert_eq!(wait.SyncAfter, wait.SyncBefore);
    assert!(wait.AccessBefore.contains(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS));
    assert!(wait.AccessBefore.contains(D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE));
    assert!(wait.AccessAfter.contains(D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ));
    assert!(wait.AccessAfter.contains(wait.AccessBefore));
}

#[test]
fn parallel_tlas_only_redirects_scratch_within_a_level() {
    let mut builds = [(true, 0x1000, build(256)), (true, 0x1100, build(256)), (false, 0x1200, build(256))];
    let plan = builds.iter_mut().map(|(top, dest, memory)| (*top, *dest, memory));
    assert_eq!(parallel_scratch(plan, true, true, Some), Some(256));
    assert_eq!(builds.map(|(_, _, m)| m.scratch), [TitleAddress(0x8000), LayerOffset(0), TitleAddress(0x8000)]);
}

#[test]
fn parallel_scratch_preserves_title_addresses_on_failure_or_exhaustion() {
    let mut builds = [build(256), build(PARALLEL_SCRATCH_LIMIT), build(0), build(u64::MAX)];
    let plan = builds.iter_mut().enumerate().map(|(i, m)| (false, 256 * i as u64, m));
    assert_eq!(parallel_scratch(plan, false, false, |_| None::<u64>), None);
    assert!(builds.iter().all(|m| m.scratch == TitleAddress(0x8000)));
    let plan = builds.iter_mut().enumerate().map(|(i, m)| (false, 256 * i as u64, m));
    assert_eq!(parallel_scratch(plan, false, false, Some), Some(PARALLEL_SCRATCH_LIMIT));
    assert_eq!(builds.map(|m| m.scratch), [TitleAddress(0x8000), LayerOffset(0), TitleAddress(0x8000), TitleAddress(0x8000)]);
}

#[test]
fn ordered_blas_require_separate_arenas_and_disjoint_actual_ranges() {
    let first = build(256);
    let second = BuildMemory { scratch: LayerOffset(0), ..build(256) };
    let ordered = |top, dest, base| {
        ordered_builds([(false, 0x1000, &first), (top, dest, &second)].into_iter(), base)
    };
    assert!(ordered(false, 0x1100, 0x8100));
    assert!(ordered_builds([(true, 0x1000, &first), (true, 0x1100, &second)].into_iter(), 0x8100));
    assert!(!ordered(true, 0x1100, 0x8100));
    assert!(!ordered(false, 0x10ff, 0x8100));
    assert!(!ordered(false, 0x1100, 0x80ff));
    assert!(!ordered(false, 0x8000, 0x8100));
    assert!(!ordered(false, 0x1100, u64::MAX));
}

#[test]
fn independent_blas_share_one_barrier_before_tlas_even_after_scratch_reuse() {
    // Two full segments sharing title scratch. Only a repeated result
    // separates them. The second segment can reuse the entire redirect.
    for reuse in [false, true] {
        let mut builds = [
            (false, 0x1000, build(256)),
            (false, 0x1100, build(PARALLEL_SCRATCH_LIMIT)),
            (false, 0x1000, build(256)),
            (false, 0x1200, build(PARALLEL_SCRATCH_LIMIT)),
            (true, 0x1300, build(256)),
        ];
        let plan = builds.iter_mut().map(|(top, dest, memory)| (*top, *dest, memory));
        assert_eq!(parallel_scratch(plan, reuse, false, Some), Some(PARALLEL_SCRATCH_LIMIT));
        assert_eq!(builds[3].2.scratch, if reuse { LayerOffset(0) } else { TitleAddress(0x8000) });
        let mut batch = BuildBatch::default();
        let barriers = builds.map(|(top, dest, m)| {
            batch.push(top, dest, m.size, m.scratch.address(0x2000000), m.need)
        });
        assert_eq!(barriers, [false, false, true, !reuse, true]);
    }
}

#[test]
fn decode_sharing_checks_the_full_view_and_every_shader_constant() {
    fn check<const N: usize>(params: [u32; N]) {
        let mut pass = DecodeCache::default();
        let mut calls = 0usize;
        assert_eq!(pass.output(0x1000, params, 0x8000, || calls += 1), 0x8000);
        assert_eq!(pass.output(0x1000, params, 0x8100, || panic!("duplicate")), 0x8000);
        // Identical low address bits and constants, different GPU mapping.
        assert_eq!(pass.output(0x1_0000_1000, params, 0x8200, || calls += 1), 0x8200);
        assert_eq!(calls, 2);
        for i in 0..N {
            let mut changed = params;
            changed[i] ^= 1;
            assert_eq!(pass.output(0x1_0000_1000, changed, 0x8300, || calls += 1), 0x8300);
            assert_eq!(pass.output(0x1_0000_1000, params, 0x8400, || calls += 1), 0x8400);
        }
        assert_eq!(calls, 2 + 2 * N);
    }
    check([77, 1, 4, 512, 4096]); // triangles, swap, bias, vertex bound, stream bound
    check([512, 12, 8, 0]); // vertices, stride, bias, reserved
}

#[test]
fn interleaved_decodes_reuse_only_matching_views_within_the_pass() {
    let mut pass = DecodeCache::default();
    let params = [512, 12, 8, 0];
    for (source, target) in [(0x1000, 0x8000), (0x2000, 0x9000)] {
        assert_eq!(pass.output(source, params, target, || {}), target);
    }
    assert_eq!(pass.output(0x1000, params, 0xa000, || panic!("duplicate")), 0x8000);
    assert_eq!(pass.output(0x2000, params, 0xb000, || panic!("duplicate")), 0x9000);
}

#[test]
fn refits_and_independent_recordings_never_inherit_decode_addresses() {
    let params = [512, 12, 8, 0];
    let mut first = DecodeCache::default();
    let mut concurrent = DecodeCache::default();
    let mut calls = 0;
    assert_eq!(first.output(0x1000, params, 0x8000, || calls += 1), 0x8000);
    assert_eq!(concurrent.output(0x1000, params, 0x9000, || calls += 1), 0x9000);
    assert_eq!(first.output(0x1000, params, 0x8100, || panic!("lost first result")), 0x8000);
    // A refit refreshes the same source address in a new recording call.
    let mut refit = DecodeCache::default();
    assert_eq!(refit.output(0x1000, params, 0xa000, || calls += 1), 0xa000);
    assert_eq!(calls, 3);
}

#[test]
fn scratch_ranges_follow_address_order_and_ignore_duplicate_starts() {
    let inputs = [0x5000, 0x1000, 0, 0x1100, 0x1000];
    let sorted = ordered_scratch_addresses(&inputs);
    let mut after = 0;
    assert_eq!(inputs.map(|at| next_scratch(&sorted, at, &mut after)),
        [None, Some(0x1100), Some(0x1000), Some(0x5000), Some(0x1100)]);
    assert_eq!(inputs[0], 0x5000);
    assert!(matches!(ordered_scratch_addresses(&sorted), std::borrow::Cow::Borrowed(_)));
}

#[test]
fn sorted_scratch_cursor_includes_refused_jobs_and_duplicate_starts() {
    let starts = [0, 256, 256, 512, 768, 1024, 1024, u64::MAX];
    let sorted = ordered_scratch_addresses(&starts);
    for keep in 0..256 {
        let mut after = 0;
        for (i, &at) in starts.iter().enumerate() {
            if keep & (1 << i) != 0 {
                assert_eq!(next_scratch(&sorted, at, &mut after), starts.iter().copied().find(|&a| a > at));
            }
        }
    }
}

#[test]
fn position_views_rebind_only_when_their_gpu_address_changes() {
    let mut previous = None;
    assert_eq!(changed_position_views(&mut previous, [0, 2, 3, 4]), [true; 4]);
    assert_eq!(changed_position_views(&mut previous, [0, 2, 3, 4]), [false; 4]);
    assert_eq!(changed_position_views(&mut previous, [0, 5, 3, 6]), [false, true, false, true]);
    assert_eq!(changed_position_views(&mut previous, [0, 5, 3, 6]), [false; 4]);
}

#[test]
fn only_move_a_larger_independent_top_without_updates_or_queries() {
    let first = |flags, query| {
        super::largest_full_top([(4, 0, false), (500, 0, false), (500, flags, query)].into_iter())
    };
    assert_eq!(first(0, false), Some(1));
    assert_eq!(first(super::PERFORM_UPDATE, false), None);
    assert_eq!(first(super::ALLOW_COMPACTION, false), None);
    assert_eq!(first(0, true), None);
    assert_eq!(super::largest_full_top([(500, 0, false), (5, 0, false)].into_iter()), None);
}

#[test]
fn instance_batch_uses_one_lease_or_falls_back_to_individual_allocations() {
    let counts = [530, 5, 1713, 600, 1];
    let total = counts.map(super::instance_bytes).iter().sum::<u64>();
    let first = super::instance_bytes(counts[0]);
    let mut calls = Vec::new();
    let bytes = super::instance_buffer(first, total, |n| { calls.push(n); Some(n) }).unwrap();
    assert_eq!(calls, [total]);
    let mut tail = super::InstanceTail { next: 0x10000, left: bytes };
    for count in counts {
        let (at, rest) = tail.take(count).unwrap();
        assert!(at.is_multiple_of(256));
        assert!(rest.next >= at + u64::from(count) * 64);
        tail = rest;
    }
    assert_eq!(tail.left, 0);
    calls.clear();
    assert_eq!(super::instance_buffer(first, total, |n| {
        calls.push(n);
        (n == first).then_some(n)
    }), Some(first));
    assert_eq!(calls, [total, first]);
    assert_eq!(super::instance_buffer(first, u64::MAX, Some), Some(first));
}

#[test]
fn instance_slices_fit_the_actual_lease_and_never_reuse_rejected_rows() {
    let mut tail = super::InstanceTail { next: 0x10000, left: 64 << 10 };
    let mut addresses = Vec::new();
    for count in [1, 3, 4, 5, 1004] {
        let (gpu, rest) = tail.take(count).unwrap();
        addresses.push(gpu);
        tail = rest;
    }
    assert_eq!(addresses, [0x10000, 0x10100, 0x10200, 0x10300, 0x10500]);
    assert_eq!(tail.left, 0);
    assert!(tail.take(1).is_none());
    let exact = super::InstanceTail { next: 0x20000, left: 512 };
    assert!(exact.take(9).is_none());
    assert!(exact.take(u32::MAX).is_none());
    assert_eq!(exact.take(8).unwrap().1.left, 0);
    assert!((super::InstanceTail { next: u64::MAX - 255, left: 256 }).take(1).is_none());
}

#[test]
fn instance_dispatches_bind_once_and_wait_for_prior_work_or_a_reused_array() {
    let mut instances = InstanceBatch::default();
    assert_eq!(instances.push(0x1000, false), (true, InstanceWait::PriorWork));
    assert_eq!(instances.push(0x2000, true), (false, InstanceWait::None));
    assert_eq!(instances.push(0x1000, true), (false, InstanceWait::SameArray));
    assert_eq!(instances.push(0x2000, true), (false, InstanceWait::None));
    assert_eq!(instances.push(0x2000, true), (false, InstanceWait::SameArray));

    let mut with_decodes = InstanceBatch::default();
    assert_eq!(with_decodes.push(0x1000, true), (true, InstanceWait::None));
}

#[test]
fn instance_upload_reuses_only_the_same_snapshot_and_retries_failure() {
    let first = Arc::new(1);
    let second = Arc::new(1);
    let mut cached = None;
    assert_eq!(instance_table(&mut cached, &first, |_| Some([16, 32])), Some([16, 32]));
    assert_eq!(instance_table(&mut cached, &first, |_| panic!("already uploaded")), Some([16, 32]));
    assert_eq!(instance_table(&mut cached, &second, |_| None), None);
    assert_eq!(instance_table(&mut cached, &first, |_| panic!("failed upload did not replace it")), Some([16, 32]));
    assert_eq!(instance_table(&mut cached, &second, |_| Some([48, 64])), Some([48, 64]));
}

#[test]
fn interleaved_scratch_and_results_end_the_batch() {
    let mut batch = BuildBatch::default();
    assert!(!batch.push(false, 0x1000, 0x200, 0x8000, 0x200));
    assert!(batch.push(false, 0x8100, 0x200, 0x9000, 0x200));
    assert!(batch.push(false, 0x6000, 0x200, 0x8000, 0x200));
}

#[test]
fn builds_share_an_end_barrier_until_result_scratch_or_level_changes() {
    let mut batch = BuildBatch::default();
    assert!(!batch.push(false, 0x1000, 0x100, 0x8000, 0x100));
    assert!(!batch.push(false, 0x1100, 0x100, 0x8100, 0x100));
    assert!(batch.push(false, 0x1200, 0x100, 0x8180, 0x100));
    assert!(!batch.push(false, 0x1000, 0x100, 0x8000, 0x100));
    assert!(batch.push(false, 0x1000, 0x100, 0x9000, 0x100));
    assert!(batch.push(true, 0x2000, 0x100, 0xA000, 0x100));
    assert!(!batch.push(true, 0x2100, 0x100, 0xA100, 0x100));
    assert!(batch.push(false, 0x3000, 0x100, 0xB000, 0x100));
}

/// A busy route's 25 top levels a frame on one shared title scratch: the
/// plan moves all but the first to the layer's ring, and recording the
/// final addresses then orders none of them against another.
#[test]
fn top_levels_on_one_title_scratch_record_without_ordering_barriers() {
    const BASE: u64 = 0x10_0000;
    let mut builds: Vec<(bool, u64, BuildMemory)> = (0..25).map(|i| (true, 0x1000 + 0x400 * i, build(0x300))).collect();
    let plan = builds.iter_mut().map(|(top, dest, memory)| (*top, *dest, memory));
    assert_eq!(parallel_scratch(plan, true, true, Some), Some(24 * 0x300));
    let mut batch = BuildBatch::default();
    let barriers = builds
        .iter()
        .filter(|(top, dest, m)| batch.push(*top, *dest, m.size, m.scratch.address(BASE), m.need))
        .count();
    assert_eq!(barriers, 0);
    // Without parallel top levels every one after the first waits.
    let mut builds: Vec<(bool, u64, BuildMemory)> = (0..25).map(|i| (true, 0x1000 + 0x400 * i, build(0x300))).collect();
    let plan = builds.iter_mut().map(|(top, dest, memory)| (*top, *dest, memory));
    assert_eq!(parallel_scratch(plan, true, false, Some), None);
    let mut batch = BuildBatch::default();
    let barriers = builds
        .iter()
        .filter(|(top, dest, m)| batch.push(*top, *dest, m.size, m.scratch.address(BASE), m.need))
        .count();
    assert_eq!(barriers, 24);
}

/// A mixed recording orders its top levels once behind its bottom levels,
/// however many top levels follow.
#[test]
fn a_mixed_recording_orders_its_top_levels_once() {
    let mut batch = BuildBatch::default();
    let blas = (0..3u64).filter(|i| batch.push(false, 0x1000 + 0x100 * i, 0x100, 0x8000 + 0x100 * i, 0x100)).count();
    let tlas = (0..6u64).filter(|i| batch.push(true, 0x2000 + 0x100 * i, 0x100, 0x9000 + 0x100 * i, 0x100)).count();
    assert_eq!((blas, tlas), (0, 1));
}
