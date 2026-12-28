use super::*;

#[test]
fn root_invalidation_preserves_bind_point_isolation_and_constant_storage() {
    for lazy in [false, true] {
        let mut sent = Sent::default();
        for param in [0, 4, 63] {
            let h = sent.at(false, param);
            h.kind = Some(Arg::Constants);
            h.set_words(&[7; HAD_INLINE_WORDS + 1]);
            let c = sent.at(true, param);
            c.kind = Some(Arg::Table);
            c.value = 0x1234;
        }
        let storage = sent.at(false, 4).overflow.as_ptr();
        sent.invalidate(false, lazy);
        for param in [0, 4, 63] {
            assert_eq!(sent.at(false, param).kind, None);
            assert_eq!(sent.at(true, param).kind, Some(Arg::Table));
            assert_eq!(sent.at(true, param).value, 0x1234);
        }
        assert_eq!(sent.at(false, 4).overflow.as_ptr(), storage);
        sent.forget(true, 4);
        assert_eq!(sent.at(true, 4).kind, None);
        assert_eq!(sent.at(true, 63).kind, Some(Arg::Table));
        sent.generation[1] = u32::MAX;
        sent.invalidate(true, lazy);
        assert_eq!(sent.at(true, 63).kind, None);
    }
}

#[test]
fn sparse_vertex_slots_keep_order_holes_and_high_bit() {
    for mask in [0, 1, 0x8000_0000, 0x8000_0005, 0xaaaa_5555, u32::MAX] {
        let expected: Vec<_> = (0..32).filter(|i| mask & (1 << i) != 0).collect();
        for sparse in [false, true] {
            assert!(vertex_slots(mask, sparse).eq(expected.iter().copied()));
        }
        assert_eq!((32 - mask.leading_zeros()) as usize, expected.last().map_or(0, |n| n + 1));
    }
}

fn vb(at: u64, size: u32, stride: u32) -> D3D12_VERTEX_BUFFER_VIEW {
    D3D12_VERTEX_BUFFER_VIEW { BufferLocation: at, SizeInBytes: size, StrideInBytes: stride }
}

fn ib(at: u64, size: u32, format: i32) -> D3D12_INDEX_BUFFER_VIEW {
    D3D12_INDEX_BUFFER_VIEW { BufferLocation: at, SizeInBytes: size, Format: DXGI_FORMAT(format) }
}

#[test]
fn span_bits_cover_exactly_the_span() {
    assert_eq!(span_bits(&(0..1)), 1);
    assert_eq!(span_bits(&(0..4)), 0xf);
    assert_eq!(span_bits(&(2..5)), 0b1_1100);
    assert_eq!(span_bits(&(31..32)), 0x8000_0000);
    assert_eq!(span_bits(&(0..32)), u32::MAX);
    assert_eq!(span_bits(&(5..32)), u32::MAX << 5);
}

#[test]
fn vertex_sets_are_skipped_only_when_every_slot_is_known_and_identical() {
    let mut vi = VertexInput::default();
    vi.views[0] = vb(0x1000, 256, 16);
    vi.views[1] = vb(0x2000, 512, 32);
    // Nothing known: set, and then known.
    assert!(vi.vertex_needs_set(7, 0..2));
    assert!(!vi.vertex_needs_set(7, 0..2), "the same views again on the same list");
    assert!(!vi.vertex_needs_set(7, 1..2), "a known sub-span");
    // Any field of any slot differing sets the span again.
    for changed in [vb(0x2010, 512, 32), vb(0x2000, 500, 32), vb(0x2000, 512, 16)] {
        vi.views[1] = changed;
        assert!(vi.vertex_needs_set(7, 0..2), "{changed:?}");
        assert!(!vi.vertex_needs_set(7, 0..2));
    }
    // A span reaching a slot never set here is set.
    assert!(vi.vertex_needs_set(7, 0..3));
    assert!(!vi.vertex_needs_set(7, 0..3));
    // Zero views (holes) are views like any other.
    vi.views[2] = D3D12_VERTEX_BUFFER_VIEW::default();
    assert!(!vi.vertex_needs_set(7, 2..3));
}

#[test]
fn index_sets_are_skipped_only_for_the_identical_view_on_the_same_list() {
    let mut vi = VertexInput::default();
    assert!(vi.index_needs_set(3, &ib(0x4000, 1024, 57)));
    assert!(!vi.index_needs_set(3, &ib(0x4000, 1024, 57)));
    assert!(vi.index_needs_set(3, &ib(0x4000, 1024, 42)), "another format");
    assert!(vi.index_needs_set(3, &ib(0x4000, 2048, 42)), "another size");
    assert!(vi.index_needs_set(3, &ib(0x8000, 2048, 42)), "another address");
    assert!(!vi.index_needs_set(3, &ib(0x8000, 2048, 42)));
}

/// No stale input assembler state: another host list, a forget (new
/// list part, foreign recording, rectangle expansion) and a clear (tables
/// done, reset) each make the next draw set its inputs.
#[test]
fn input_assembler_mirror_is_forgotten_at_every_list_boundary() {
    let fill = |vi: &mut VertexInput, list: u64| {
        vi.views[0] = vb(0x1000, 256, 16);
        vi.vertex_needs_set(list, 0..1);
        vi.index_needs_set(list, &ib(0x4000, 1024, 57));
        assert!(!vi.vertex_needs_set(list, 0..1));
        assert!(!vi.index_needs_set(list, &ib(0x4000, 1024, 57)));
    };
    let mut vi = VertexInput::default();
    fill(&mut vi, 1);
    // Another host list (a reset gives the list a fresh id).
    assert!(vi.vertex_needs_set(2, 0..1));
    assert!(vi.index_needs_set(2, &ib(0x4000, 1024, 57)));

    fill(&mut vi, 1);
    vi.forget();
    assert!(vi.vertex_needs_set(1, 0..1));
    assert!(vi.index_needs_set(1, &ib(0x4000, 1024, 57)));

    fill(&mut vi, 1);
    vi.views[0] = vb(0x1000, 256, 16);
    vi.clear();
    vi.views[0] = vb(0x1000, 256, 16);
    assert!(vi.vertex_needs_set(1, 0..1));
    assert!(vi.index_needs_set(1, &ib(0x4000, 1024, 57)));

    // Through the draw state: a replay (cut list or foreign recording)
    // and a state clear forget the mirror too.
    let mut s = State::default();
    fill(&mut s.vertex_input, 9);
    s.mark_replay_needed(false);
    assert!(s.vertex_input.vertex_needs_set(9, 0..1));
    assert!(s.vertex_input.index_needs_set(9, &ib(0x4000, 1024, 57)));
    fill(&mut s.vertex_input, 9);
    s.clear();
    assert_eq!((s.vertex_input.host_list, s.vertex_input.host_known, s.vertex_input.host_index), (0, 0, None));
    fill(&mut s.vertex_input, 9);
    s.tables_done();
    assert_eq!((s.vertex_input.host_list, s.vertex_input.host_known, s.vertex_input.host_index), (0, 0, None));
}

#[test]
fn ia_dedup_follows_its_variable() {
    assert_eq!(ia_dedup(), crate::optimization("LARP_IA_DEDUP"));
}

fn make_epoch() -> PromotedStageEpoch {
    PromotedStageEpoch {
        list_id: 10,
        refresh_epoch: 1,
        indirect_epoch: 2,
        stage_seq: 3,
        stage_moved: 4,
        published: 8,
        texture_writes: 5,
        objects_emptied: 6,
        live_serial: 7,
        heap_key: 0xDEAD_BEEF,
    }
}

fn insert_entry(
    state: &mut State,
    stage_ptr: usize,
    pso_raw: usize,
    compute: bool,
    slot: u8,
    shifts: u32,
    srv_val: u64,
    cbv_val: u64,
) -> PromotedTableSnapshot {
    let roots = if compute { &state.compute } else { &state.graphics };
    let table_slots = &state.table_slots[usize::from(compute)];
    let snap = snapshot_table_slot(roots, table_slots, slot).expect("described table slot");
    let mut tables = [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES];
    tables[0] = snap;
    let cache = &mut state.promoted_stage_cache;
    let epoch = cache.epoch;
    let mut pending = PendingStage::new(epoch, tables, 1);
    pending.push(PromotedStageArg { value: srv_val, param: 1, kind: Arg::Srv }, true);
    pending.push(PromotedStageArg { value: cbv_val, param: 2, kind: Arg::Cbv }, true);
    assert!(cache.finish(&pending, shifts, stage_ptr, pso_raw, compute, epoch));
    snap
}

#[test]
fn promoted_stage_cache_mru_replaces_lru_without_swapping() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    state.promoted_stage_cache.sync_epoch(make_epoch());
    let stage = 0x5000;
    let set = promoted_stage_set(stage);
    let lookup = |state: &mut State, pso| {
        state.promoted_stage_cache.lookup(stage, pso, false, &state.graphics, &state.table_slots[0])
    };
    let snap = insert_entry(&mut state, stage, 1, false, 0, 3, 11, 12);
    insert_entry(&mut state, stage, 2, false, 0, 4, 21, 22);
    assert_eq!(lookup(&mut state, 2), Some((set, 1)));
    assert_eq!(lookup(&mut state, 1), Some((set, 0)));
    insert_entry(&mut state, stage, 3, false, 0, 5, 31, 32);
    assert_eq!(lookup(&mut state, 2), None);
    assert_eq!(lookup(&mut state, 3), Some((set, 1)));
    assert_eq!(lookup(&mut state, 1), Some((set, 0)));
    let entry = state.promoted_stage_cache.entry(set, 0);
    assert_eq!(entry.promoted_srv_shifts, 3);
    assert_eq!(&entry.tables[..usize::from(entry.table_count)], &[snap]);
    assert_eq!(entry.srv_table_len, 1);
    assert_eq!(&entry.args[..usize::from(entry.total_len)], &[
        PromotedStageArg { value: 11, param: 1, kind: Arg::Srv },
        PromotedStageArg { value: 12, param: 2, kind: Arg::Cbv },
    ]);

    // Refresh the matching MRU way, even though the other way is LRU.
    insert_entry(&mut state, stage, 1, false, 0, 6, 41, 42);
    assert_eq!(lookup(&mut state, 1), Some((set, 0)));
    assert_eq!(state.promoted_stage_cache.entry(set, 0).args[0].value, 41);
    assert_eq!(lookup(&mut state, 3), Some((set, 1)));
}

#[test]
fn promoted_stage_cache_hit_ping_pong_and_root_invalidation() {
    let mut state = State::default();
    let epoch = make_epoch();
    state.promoted_stage_cache.sync_epoch(epoch);

    // Undescribed table (Described::None) must never be snapshot/cached.
    state.set_table_noted(false, 0, 0x1000, None);
    assert!(snapshot_table_slot(&state.graphics, &state.table_slots[0], 0).is_none());

    // Transient fill A at 0x2000 -> insert & hit.
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0x3, 0xA000, 0xA100);

    let hit = state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .expect("hit for table A");
    let e = state.promoted_stage_cache.entry(hit.0, hit.1);
    assert_eq!(e.promoted_srv_shifts, 0x3);
    assert_eq!(e.args[0].value, 0xA000);
    assert_eq!(e.args[1].value, 0xA100);

    // Redundant set_table with same address and noted=None keeps the hit.
    state.set_table_noted(false, 0, 0x2000, None);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_some());

    // A fresh fill at a new address advances the transient ring generation.
    state.set_table_noted(false, 0, 0x3000, Some(0xBB));
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_none());
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0x1, 0xB000, 0xB100);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_some());

    // Ring wrap: refilling the same address must also invalidate the binding.
    state.set_table_noted(false, 0, 0x3000, Some(0xBB));
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_none());

    // Re-insert for 0x3000, then overwrite root slot 0 with Root::View -> must miss!
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0x2, 0xB200, 0xB300);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_some());
    state.set_view(false, 0, 0x4000, 64);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_none());

    // Different pso_raw (ABA protection on stage_ptr) or compute flag must miss.
    state.set_table_noted(false, 0, 0x3000, Some(0xCC));
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0xC000, 0xC100);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9001, false, &state.graphics, &state.table_slots[0])
        .is_none());
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, true, &state.compute, &state.table_slots[1])
        .is_none());
}

fn hit(state: &mut State) -> bool {
    state.promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_some()
}

const LIST_RESETS: [fn(&mut State); 4] = [
    State::tables_done,
    State::clear,
    |s| s.begin_raw_list(2),
    |s| {
        assert!(s.try_table_slots(|s| {
            s.held_raw_bufs.hold(6, || {});
            None
        }).is_none());
    },
];

#[test]
fn fed_table_srv_cache_l1_reuses_and_invalidates_on_epoch_and_rollback() {
    let mut state = State::default();
    state.begin_raw_list(1);
    let key = (7, 0x1004, 64);
    let cache = &mut state.fed_table_srv_cache;
    assert_eq!(cache.entries.len(), 256);
    cache.insert(key, 9, 4, false);
    assert_eq!(cache.get(key, false), Some((9, 4)));
    assert_eq!(cache.get(key, true), None);
    cache.insert(key, 10, 4, true);
    assert_eq!(cache.get(key, true), Some((10, 4)));
    assert_eq!(cache.get(key, false), Some((10, 4)));
    let other = (1..).map(|i| (7, key.1 + i * 16, 64))
        .find(|&k| FedTableSrvCache::index(k) == FedTableSrvCache::index(key)).unwrap();
    let third = (1..).map(|i| (7, other.1 + i * 16, 64))
        .find(|&k| FedTableSrvCache::index(k) == FedTableSrvCache::index(key)).unwrap();
    cache.insert(other, 11, 4, false);
    assert_eq!(cache.get(key, false), Some((10, 4)));
    assert_eq!(cache.get(other, false), Some((11, 4)));
    cache.insert(third, 12, 8, true);
    let idx = FedTableSrvCache::index(key);
    assert!(cache.entries[idx].iter().all(|e| (e.heap, e.at, e.len) != key));
    assert_eq!(cache.get(other, false), Some((11, 4)));
    assert_eq!(cache.get(third, true), Some((12, 8)));
    // #3971 / #3999: the evicted range keeps its slot via spill and refills the front ways.
    assert_eq!(cache.get(key, false), Some((10, 4)));
    assert_eq!(cache.get(key, true), Some((10, 4)));
    assert_eq!(cache.get(other, true), None);
    cache.clear();
    assert_eq!(cache.get(key, false), None);
    assert_eq!(cache.get(other, false), None);
    assert_eq!(cache.get(third, true), None);
    cache.epoch = 1;
    cache.insert(key, 12, 4, true);
    cache.epoch = u16::MAX;
    cache.clear();
    assert_eq!(cache.get(key, true), None);

    let direct = (7, 0x1004, 0, 64, false);
    let shadow = (7, 0x1004, 0, 64, true);
    assert_eq!(state.table_raw_slot(direct, |_| Some(9)), Some((9, true)));
    assert_eq!(state.table_raw_slot(shadow, |_| Some(10)), Some((10, true)));
    assert_eq!(state.table_raw_slot(shadow, |_| None), Some((10, false)));
    for reset in LIST_RESETS {
        state.fed_table_srv_cache.insert(key, 13, 4, true);
        reset(&mut state);
        assert_eq!(state.fed_table_srv_cache.get(key, false), None);
    }
}

#[test]
fn fed_table_srv_cache_keeps_one_slot_per_range_past_the_ways() {
    let mut cache = FedTableSrvCache::default();
    let keys: Vec<_> = (0..4096u64).map(|i| (7usize, 0x10_0000 + i * 256, 64u32)).collect();
    for (n, &key) in keys.iter().enumerate() {
        assert_eq!(cache.get(key, true), None);
        cache.insert(key, n as u32, 0, true);
    }
    for (n, &key) in keys.iter().enumerate().rev() {
        assert_eq!(cache.get(key, true), Some((n as u32, 0)));
    }
    cache.clear();
    assert!(keys.iter().all(|&key| cache.get(key, false).is_none()));
}

#[test]
fn fed_table_srv_cache_takes_a_second_slot_only_for_a_bundle_after_a_direct_bind() {
    fn bind(cache: &mut FedTableSrvCache, taken: &mut u32, key: (usize, u64, u32), in_bundle: bool) -> u32 {
        cache.get(key, in_bundle).map(|(slot, _)| slot).unwrap_or_else(|| {
            let slot = *taken;
            *taken += 1;
            cache.insert(key, slot, 0, in_bundle);
            slot
        })
    }
    let others = || (0..4096u64).map(|i| (9usize, 0x90_0000 + i * 256, 64u32));
    let key = (7, 0x10_0000, 64);
    for (order, slots) in [([false, true], 2), ([true, false], 1)] {
        for evicted in [false, true] {
            let mut cache = FedTableSrvCache::default();
            let mut taken = 0;
            let first = bind(&mut cache, &mut taken, key, order[0]);
            if evicted {
                others().for_each(|other| cache.insert(other, u32::MAX, 0, true));
            }
            let second = bind(&mut cache, &mut taken, key, order[1]);
            assert_eq!(taken, slots, "bundle order {order:?}, evicted {evicted}");
            assert_eq!(first == second, slots == 1);
            for in_bundle in [false, true] {
                assert_eq!(bind(&mut cache, &mut taken, key, in_bundle), second);
            }
            assert_eq!(taken, slots);
        }
    }
}

#[test]
fn rectangles_refuse_a_vertex_range_whose_u32_sum_wraps() {
    let (first, count, stride, size) = (0xffff_fff0u32, 0x20u32, 4u64, 4096u64);
    assert_eq!(u64::from(first.wrapping_add(count)) * stride, 64);
    assert!(!vertices_fit(first, count, stride, size));
    assert!(vertices_fit(100, 300, 16, 6400));
    assert!(!vertices_fit(100, 301, 16, 6400));
    assert!(!vertices_fit(u32::MAX, u32::MAX, u64::MAX, u64::MAX));
}

#[test]
fn a_list_before_short_of_a_record_word_or_place_is_built_whole() {
    assert!(before_sized_for(4, 3, 3, 4, 4));
    assert!(before_sized_for(0, 0, 0, 1, 1));
    assert!(!before_sized_for(4, 3, 2, 4, 4));
    assert!(!before_sized_for(4, 3, 0, 4, 4));
    assert!(!before_sized_for(5, 3, 3, 4, 4));
    assert!(!before_sized_for(4, 3, 3, 4, 3));
}

#[test]
fn a_list_built_whole_is_sized_for_the_carry_at_the_next_fill() {
    for (count, len) in [(256u32, 32u32), (32, 32), (65, 3), (1, 1), (64, 1), (255, 31), (0, 0)] {
        let mut b = Built::default();
        b.entries = (0..len).map(|i| count - 1 - i * (count / len)).collect();
        b.words.clear();
        b.words.resize(count.max(1) as usize, 99);
        b.at.clear();
        b.at.resize(b.words.len(), 0);
        b.records.clear();
        for i in 0..len as usize {
            let entry = Entry { word: 7 + i as u32, owed: false, lasts: Lasts::List, own: Own::Place };
            b.write_entry(i, 0, [0; 4], &entry);
        }
        let snapshot = vec![[1u64; 4]; len as usize];
        b.records.extend_from_slice(&snapshot[..b.entries.len()]);
        assert!(b.sized_for(count), "count {count}, {len} entries");
        if count > 0 {
            assert!(!b.sized_for(count + 1));
        }
    }
}

#[test]
fn window_fence_defaults_on_and_zero_disables_it() {
    for on in [None, Some(""), Some("1"), Some("unknown")] {
        assert!(window_fence_setting(on), "{on:?}");
    }
    for off in ["0", " 0 \n"] {
        assert!(!window_fence_setting(Some(off)), "{off:?}");
    }
}

#[test]
fn window_mask_wait_is_only_for_the_distant_window_pixel_shader() {
    for geometry in ["vertex", "mesh"] {
        let target = [(geometry, "1111111111111111"), ("pixel", "a09dcf112c9345a7")];
        assert!(needs_window_mask_wait(target.into_iter(), || true));
        assert!(!needs_window_mask_wait(target.into_iter(), || false));
    }
    let others: [&[(&str, &str)]; 6] = [
        &[],
        &[("compute", "2dc364df5d3278b8")],
        &[("compute", "a09dcf112c9345a7")],
        &[("mesh", "a09dcf112c9345a7"), ("pixel", "0000000000000000")],
        &[("vertex", "1111111111111111"), ("pixel", "a09dcf112c9345a6")],
        &[("vertex", "a09dcf112c9345a7")],
    ];
    for stages in others {
        assert!(!needs_window_mask_wait(stages.iter().copied(), || panic!("switch asked for {stages:?}")));
    }
}

#[test]
fn window_mask_wait_dedups_consecutive_draws_and_rearms_on_cut_or_replay() {
    let mut state = State::default();
    let target = [("vertex", "1111111111111111"), ("pixel", WINDOW_MASK_PIXEL)];
    assert!(take_window_mask_wait(&mut state.window_mask_synced, 42, target.into_iter(), || true));
    // Second draw on the same host list with no compute dispatch in between skips the barrier.
    assert!(!take_window_mask_wait(&mut state.window_mask_synced, 42, target.into_iter(), || panic!("already synced")));
    // Cutting onto a new host list re-arms the barrier.
    assert!(take_window_mask_wait(&mut state.window_mask_synced, 43, target.into_iter(), || true));
    assert!(!take_window_mask_wait(&mut state.window_mask_synced, 43, target.into_iter(), || panic!("already synced")));
    // Foreign passes / list replay and clear re-arm it too.
    state.mark_replay_needed(true);
    assert!(take_window_mask_wait(&mut state.window_mask_synced, 43, target.into_iter(), || true));
    state.clear();
    assert!(take_window_mask_wait(&mut state.window_mask_synced, 43, target.into_iter(), || true));
}

#[test]
fn refused_fed_raw_is_not_cached_or_steady() {
    let mut state = State::default();
    let range = (7, 0x5000, 64);
    for in_bundle in [false, true] {
        let mut steady = true;
        assert_eq!(state.keep_fed_raw(range, RawSlot::Refused(9), 4, in_bundle, &mut steady), 9);
        assert!(!steady);
        assert_eq!(state.fed_table_srv_cache.get(range, in_bundle), None);
    }
    let mut steady = true;
    assert_eq!(state.keep_fed_raw(range, RawSlot::Made(10), 4, true, &mut steady), 10);
    assert!(steady);
    assert_eq!(state.fed_table_srv_cache.get(range, true), Some((10, 4)));
}

#[test]
fn host_views_survive_epoch_bumps_and_clear_on_reset_and_rollback() {
    let mut state = State::default();
    state.flags.host_view_cache = true;
    let key = HostViewKey::Raw { heap: 7, resource: 0xAA, offset: 0, len: 64, write_shadow: false };
    let other = HostViewKey::Raw { heap: 8, resource: 0xBB, offset: 0, len: 64, write_shadow: false };
    state.made_view(key, 11);
    state.prepare_cbv_cache((1, 2), 3, 4);
    assert_eq!(state.reused_view(&key), Some(11));
    state.singles = SingleSlots { heap: 7, remaining: 11..16 };
    state.made_view(other, 20);
    assert!(state.try_table_slots(|s| {
        let drop_me = HostViewKey::Raw { heap: 7, resource: 0xCC, offset: 0, len: 64, write_shadow: false };
        let slot = s.singles.take(7).unwrap();
        s.made_view(drop_me, slot);
        None
    }).is_none());
    assert_eq!(state.reused_view(&other), Some(20));
    state.tables_done();
    assert_eq!(state.reused_view(&other), None);
    state.made_view(other, 21);
    state.clear();
    assert_eq!(state.reused_view(&other), None);
}

#[test]
fn depth_srv_stands_through_read_only_depth_until_write_or_reset() {
    use crate::host::use_class;
    let side = crate::descriptor::host::TextureSide::default();
    assert!(!steady_texture_read(&side, false, 2, None, false));
    assert!(steady_texture_read(&side, false, 2, None, true));
    let mut seen = Seen::default();
    seen.texture.set(3);
    let read = |seen: &mut Seen, writes| {
        seen.ready_with(3, ResourceType::Srv, true, |s| {
            if writes != s.textures {
                s.textures = writes;
                s.texture.clear();
                s.textures_emptied += 1;
            }
        })
    };
    assert_eq!(use_class(DEPTH_READ), use_class(0x40 | 0x80));
    assert_eq!(read(&mut seen, 0), Some(Lasts::Textures));
    assert_ne!(use_class(DEPTH_WRITE), use_class(0x40 | 0x80));
    assert_eq!(read(&mut seen, 1), None);
    seen.texture.set(3);
    assert_eq!(read(&mut seen, 1), Some(Lasts::Textures));
    seen.clear();
    assert_eq!(read(&mut seen, 0), None);
}

#[test]
fn only_a_kept_registry_texture_leaves_its_read_nothing_to_do() {
    use crate::descriptor::host::{TextureUse, texture_use};
    let handle = crate::mips::HANDLE | 1 << 24 | 8913;
    let mut desc = [0; 16];
    (desc[10], desc[11]) = (handle as u32, (handle >> 32) as u32);
    let view = View::Placed(false, [3; 14], desc);
    let kept = texture_use(&view).expect("a view of a texture");
    assert!(kept.placed.is_none() && kept.side.copy.is_none() && kept.side.alias.is_none());
    assert!(registry_read(Some(&kept), &view, ResourceType::Srv));
    assert!(!registry_read(None, &view, ResourceType::Srv));
    assert!(!registry_read(Some(&kept), &view, ResourceType::Uav));
    assert!(!registry_read(Some(&kept), &View::Placed(true, [3; 14], desc), ResourceType::Srv));
    assert!(!registry_read(Some(&kept), &View::Placed(false, [1; 14], desc), ResourceType::Srv));
    // Placed over a texture object: its reads are the list's to note.
    let over = TextureUse { placed: Some(View::Shader(7, None)), side: Default::default() };
    assert!(!registry_read(Some(&over), &View::Shader(7, None), ResourceType::Srv));
    assert!(!registry_read(Some(&over), &view, ResourceType::Srv));
}

/// A view table of streamed textures alone, bound as `State::stage_lists`
/// binds one, on a real device.
struct StreamedTable {
    list: HostList,
    heap: Box<crate::descriptor::Heap>,
    records: Box<[[u64; 4]; 32]>,
    layout: Box<[u32; 6 + 32]>,
    named: Vec<Option<ResourceType>>,
    bits: [u64; 1],
    state: Box<State>,
    built: Built,
    snapshot: TableSnapshot,
    bundle: crate::pipeline::host::BundlePlan,
}

impl StreamedTable {
    const TEXTURE_2D: u8 = 2;

    fn new(first: u32, n: u32) -> Self {
        let list = crate::host::host().expect("D3D12 host").new_list().unwrap();
        let mut records = Box::new([[0u64; 4]; 32]);
        let heap = crate::descriptor::test_view_heap_at(records.as_ptr() as u64);
        heap.host().expect("shader-visible view heap");
        for (i, record) in records[..n as usize].iter_mut().enumerate() {
            *record = crate::descriptor::stage::test_streamed_view(first + i as u32, Self::TEXTURE_2D);
        }
        let mut state = Box::<State>::default();
        let live = state.live.begin();
        state.seen.begin(&list, live);
        state.graphics.push(Root::Table(records.as_ptr() as u64));
        let mut table = Self {
            list, heap, records, layout: Box::new([0; 6 + 32]), named: Vec::new(), bits: [0], state,
            built: Built::default(), snapshot: TableSnapshot::default(),
            bundle: crate::pipeline::host::BundlePlan::srvs(0, 0, 0, &[]),
        };
        table.name(n);
        table
    }

    /// The first `n` textures are the table's from now on, none bound yet.
    fn name(&mut self, n: u32) {
        // The title's layout: slots at +8, a fill's textures at +11, the
        // slot of each from +24 on.
        self.layout[2] = 32 | n << 24;
        for (k, word) in self.layout[6..][..n as usize].iter_mut().enumerate() {
            *word = (k as u32) << 16;
        }
        self.named = (0..32).map(|k| (k < n).then_some(ResourceType::Srv)).collect();
        self.bits = [(1 << n) - 1];
        (self.built, self.snapshot) = Default::default();
        let views: Vec<_> = (0..n).map(|k| (k as u8, 0, k, Self::TEXTURE_2D)).collect();
        self.bundle = crate::pipeline::host::BundlePlan::srvs(0, 0, n as u8, &views);
    }

    /// The table's textures bound as `State::bind_pipeline` binds a
    /// stage's bundle of promoted views: the bundle's first slot, and
    /// whether every view was steady (the stage's arguments are then
    /// kept).
    fn bind_bundle(&mut self) -> (u32, bool) {
        use crate::descriptor::stage;
        let Self { list, heap, state, bundle, .. } = self;
        let host = heap.host().unwrap();
        let heap_key = std::ptr::from_ref(&**heap) as usize;
        let (refresh, seq) = (list.refresh_key(), stage::seq());
        state.seen.refreshes_now(list);
        state.seen.textures_now(list);
        state.staged_memo.sync(StagedScope {
            heap_key, list_id: list.id(), live_serial: state.live.serial(),
            moved: stage::moved(), seq, published: stage::published(),
        }, false);
        state.prepare_cbv_cache(refresh, list.indirect_epoch(), seq);
        state.prepare_table_srv_cache(refresh, seq, stage::moved());
        let (mut shifts, mut steady) = (0, true);
        let first = state.promoted_bundle_slot(
            list, host, heap, heap_key, stage::region_in(&host.heap), false, bundle, ResourceType::Srv,
            &mut shifts, &mut steady,
        );
        (first.expect("a bundle"), steady)
    }

    /// The same table filled again with the same views.
    fn refill(&mut self) {
        self.built.prior |= std::mem::take(&mut self.built.made);
    }

    /// Whether the list stood with nothing left to do.
    fn bind(&mut self) -> bool {
        let Self { list, heap, records, layout, named, bits, state, built, snapshot, .. } = self;
        let host = heap.host().unwrap();
        state.seen.refreshes_now(list);
        state.seen.textures_now(list);
        let now = Counts {
            moved: crate::descriptor::stage::moved(),
            buffers: state.seen.buffers_emptied,
            textures: state.seen.textures_emptied,
            objects: state.seen.objects_emptied,
        };
        state.staged_memo.observe_move(now.moved);
        let reads = Reads { named, bits, picks: &[], slot_bits: None };
        if built.made && built.reuse_standing(now, reads, 32, false, &[], |_, _| false) {
            return true;
        }
        state
            .stand(
                list, host, heap, std::ptr::from_ref(&**heap) as usize,
                crate::descriptor::stage::region_in(&host.heap),
                (records.as_ptr() as u64, 0, Described::Transient(layout.as_ptr() as u64)),
                now, reads, built, snapshot, &[],
            )
            .expect("a list");
        false
    }

    fn done(mut self) {
        self.state.live.end();
        self.list.close();
        self.list.release();
    }
}

#[test]
#[ignore = "requires an isolated D3D12 device; run with --ignored --exact"]
fn streamed_texture_reads_stand_until_their_view_is_made_again() {
    let mut table = StreamedTable::new(0x100, 5);
    assert!(!table.bind());
    let words = table.built.words[..5].to_vec();
    assert_eq!(table.built.owed, 0);
    assert!(table.bind(), "nothing of the list's is left to do for them");
    table.refill();
    assert!(!table.bind());
    assert_eq!((table.built.owed, &table.built.words[..5]), (0, &words[..]));
    assert!(table.bind());
    // Other levels of the first one are shown: its staged view ends, and
    // the list that names its slot is walked again.
    crate::descriptor::stage::mips_changed(&[crate::mips::HANDLE | 1 << 24 | 0x100]);
    assert!(!table.bind());
    assert_ne!(table.built.words[0], words[0]);
    assert_eq!(table.built.words[1..5], words[1..]);
    table.done();
}

#[test]
#[ignore = "requires an isolated D3D12 device; run with --ignored --exact"]
fn bundles_of_streamed_textures_stand_until_a_view_is_made_again() {
    let mut table = StreamedTable::new(0x200, 5);
    let (first, steady) = table.bind_bundle();
    assert!(steady, "their stage's arguments can be kept");
    assert_eq!(table.bind_bundle(), (first, true));
    crate::descriptor::stage::mips_changed(&[crate::mips::HANDLE | 1 << 24 | 0x200]);
    assert_ne!(table.bind_bundle().0, first, "other levels are shown: another descriptor");
    table.done();
}

/// `LARP_REGISTRY_READS_STAND=0` measures the way before.
#[test]
#[ignore = "CPU microbenchmark on a D3D12 device, run alone with optimized larp-gpu and --nocapture"]
fn benchmark_binds_of_a_table_of_streamed_textures() {
    const BINDS: u32 = 100_000;
    let stands = crate::perf_flags::registry_reads_stand();
    // One heap throughout: the staged views' region lies in the first.
    let mut table = StreamedTable::new(0x300, 16);
    for n in [1, 4, 8, 16] {
        table.name(n);
        for refilled in [false, true] {
            let mut samples = [0.; 9];
            for sample in &mut samples {
                let start = std::time::Instant::now();
                for _ in 0..BINDS {
                    if refilled {
                        table.refill();
                    }
                    std::hint::black_box(table.bind());
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / f64::from(BINDS);
            }
            assert_eq!(table.built.owed == 0, stands, "the reads measured are streamed textures'");
            samples.sort_by(f64::total_cmp);
            let how = if refilled { "filled again alike" } else { "standing" };
            eprintln!("{n:2} streamed textures, table {how}: {:6.1} ns/bind", samples[4]);
        }
        let mut samples = [0.; 9];
        for sample in &mut samples {
            let start = std::time::Instant::now();
            for _ in 0..BINDS {
                std::hint::black_box(table.bind_bundle());
            }
            *sample = start.elapsed().as_secs_f64() * 1e9 / f64::from(BINDS);
        }
        assert_eq!(table.bind_bundle().1, stands);
        samples.sort_by(f64::total_cmp);
        eprintln!("{n:2} streamed textures, promoted bundle: {:6.1} ns/bind", samples[4]);
    }
    table.done();
}

#[test]
fn segment_rest_and_special_reads_cannot_leave_texture_readiness() {
    let mut side = crate::descriptor::host::TextureSide::default();
    for flags in [0, 2] {
        for rest in [0, DEPTH_WRITE, DEPTH_READ, 0x40 | 0x80] {
            assert!(!steady_texture_read(&side, false, flags, Some(rest), true));
        }
        assert!(!steady_texture_read(&side, true, flags, None, true));
        side.cast = true;
        assert!(!steady_texture_read(&side, false, flags, None, true));
        side.cast = false;
        side.alias = Some(1);
        assert!(!steady_texture_read(&side, false, flags, None, true));
        side.alias = None;
    }
    assert!(steady_texture_read(&side, false, 0, Some(0), false));
}

#[test]
fn transient_keep_on_stream_retains_generation_for_seq_only_and_revalidates() {
    let scope = StagedScope { heap_key: 1, list_id: 2, live_serial: 3, moved: 4, seq: 5, published: 6 };
    let mut seen = Seen::default();
    seen.named.set(0);
    seen.named.set(1);
    let mut good = Built {
        made: true, layout: 100, count: 2, chunk: 7, offset: 128, heap: 1, list: 2, live: 3,
        counts: Counts { moved: 4, ..Default::default() },
        revision: (scope.seq, scope.published),
        entries: vec![(Own::Place as u32) << OWN_SHIFT, 1 | ((Own::Place as u32) << OWN_SHIFT)],
        records: vec![[1, 2, 3, 4], [5, 6, 7, 8]],
        words: vec![larp_shader::emit::CONSTANTS_IN_HEAP | 7, larp_shader::emit::CONSTANTS_IN_HEAP | 8],
        at: vec![1, 2],
        ..Default::default()
    };
    good.owe();
    let mut cache = TransientTableCache::default();
    cache.sync(0, scope, true);
    let generation = cache.generation;
    cache.remember(9, &good, (10, 2), 99, &seen);
    let streamed = StagedScope { seq: scope.seq + 1, ..scope };
    cache.sync(0, streamed, true);
    assert_eq!(cache.generation, generation);
    assert!(cache.retained_stream);
    let hit = cache.lookup(9, good.layout, good.count, &good.entries, &good.records, (10, 2)).unwrap();
    assert_eq!(hit.revision.0, streamed.seq);
    // A moved or published change still bumps the generation.
    cache.sync(0, StagedScope { moved: scope.moved + 1, ..streamed }, true);
    assert_ne!(cache.generation, generation);
    assert!(!cache.retained_stream);
}

#[test]
fn sparse_reset_clears_vertex_high_water_and_persistent_used_bits() {
    let mut state = State::default();
    state.set_vertex_buffers(3, &[VertexView { address: 0x1000, size: 64, stride: 16 }]);
    assert_eq!(state.vertex_end, 4);
    let _ = state.built_mut(false, At::Persistent(0));
    let _ = state.built_mut(false, At::Persistent(65));
    assert_eq!(state.persistent_used[0], 1);
    assert_eq!(state.persistent_used[1], 2);
    state.tables_done();
    assert_eq!(state.persistent_used, [0; PERSISTENT_FAST.div_ceil(64)]);
    assert!(state.persistent_fast.iter().all(Option::is_none));
    state.clear();
    assert_eq!(state.vertex_end, 0);
    assert_eq!(state.vertex, [VertexView::default(); 32]);
}

#[test]
fn held_raw_bufs_dedups_within_list_and_clears_on_reset_and_rollback() {
    let mut state = State::default();
    let mut holds = Vec::new();
    state.begin_raw_list(1);
    for id in [1, 2, 3, 4, 1, 2, 3, 4, 5, 5] {
        state.held_raw_bufs.hold(id, || holds.push(id));
    }
    assert_eq!(holds, [1, 2, 3, 4, 5]);
    state.begin_raw_list(1);
    state.held_raw_bufs.hold(5, || panic!("same list"));
    for reset in LIST_RESETS {
        reset(&mut state);
        assert_eq!(state.held_raw_bufs.ids, [0; 4]);
        state.held_raw_bufs.hold(5, || holds.push(5));
        state.held_raw_bufs.hold(5, || panic!("second hold"));
    }
    assert_eq!(holds.len(), 9);
}

#[test]
fn promoted_stage_cache_survives_transient_fill_for_persistent_stage_and_invalidates_transient() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x1000, Some(1));
    state.table_slots[0][0].described = Described::Persistent(u32::MAX);
    state.set_table_noted(false, 1, 0x2000, Some(2));
    state.promoted_stage_cache.sync_epoch(make_epoch());
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 2);
    insert_entry(&mut state, 0x6000, 0x9000, false, 1, 0, 3, 4);
    let transient_hit = |s: &mut State| s.promoted_stage_cache
        .lookup(0x6000, 0x9000, false, &s.graphics, &s.table_slots[0]).is_some();
    assert!(hit(&mut state) && transient_hit(&mut state));
    state.set_table_noted(true, 3, 0x2000, Some(2));
    assert!(hit(&mut state));
    assert!(!transient_hit(&mut state));
}

#[test]
fn flat_bundle_cache_and_bundle_record_cache_exact_hit_collision_and_invalidation() {
    let mut state = State::default();
    let flat = &mut state.bundle_cache;
    // Force identical hashes through multiple growths. Neither heap,
    // kind, order nor a changed slot can alias another immutable run.
    for i in 0..400 {
        flat.insert(17, 7, false, &[i, 55], 500 + i);
    }
    for i in 0..400 {
        assert_eq!(flat.lookup(17, 7, false, &[i, 55]), Some(500 + i));
    }
    assert_eq!(flat.lookup(17, 8, false, &[1, 55]), None);
    assert_eq!(flat.lookup(17, 7, true, &[1, 55]), None);
    assert_eq!(flat.lookup(17, 7, false, &[55, 1]), None);
    flat.generation = u32::MAX;
    flat.clear();
    flat.insert(17, 7, false, &[1, 54], 85);
    assert_eq!(flat.lookup(17, 7, false, &[1, 55]), None);

    let mut plan = crate::pipeline::host::BundlePlan {
        param: 3, count: 2, entries: vec![(0, 0, 0, 0, 11), (1, 0xFF, 0, 1, 2)],
    };
    let a = [[1, 2, 3, 4], [0; 4]];
    let b = [[1, 2, 3, 4], [0, 0, 0, 1]];
    let c = [[1, 2, 3, 5], [0; 4]];
    let cache = &mut state.bundle_records;
    let scope = make_epoch();
    cache.sync(scope);
    cache.insert(7, &plan, &a, 42, 3);
    cache.insert(7, &plan, &b, 43, 2);
    assert_eq!(cache.lookup(7, &plan, &c), None);
    assert_eq!(cache.lookup(7, &plan, &a), Some((42, 3)));
    cache.insert(7, &plan, &c, 44, 1);
    assert_eq!(cache.lookup(7, &plan, &b), None);
    assert_eq!(cache.lookup(7, &plan, &a), Some((42, 3)));
    plan.entries[0].4 = 2;
    assert_eq!(cache.lookup(7, &plan, &a), None);
    plan.entries[0].4 = 11;
    for changed in [
        PromotedStageEpoch { list_id: 99, ..scope }, PromotedStageEpoch { heap_key: 99, ..scope },
        PromotedStageEpoch { live_serial: 99, ..scope }, PromotedStageEpoch { stage_seq: 99, ..scope },
        PromotedStageEpoch { stage_moved: 99, ..scope }, PromotedStageEpoch { published: 99, ..scope },
        PromotedStageEpoch { refresh_epoch: 99, ..scope }, PromotedStageEpoch { indirect_epoch: 99, ..scope },
        PromotedStageEpoch { texture_writes: 99, ..scope }, PromotedStageEpoch { objects_emptied: 99, ..scope },
    ] {
        cache.sync(scope);
        cache.insert(7, &plan, &a, 42, 3);
        cache.sync(changed);
        assert_eq!(cache.lookup(7, &plan, &a), None);
    }
    for reset in LIST_RESETS {
        state.bundle_cache.insert(17, 7, false, &[1, 55], 42);
        state.bundle_records.sync(scope);
        state.bundle_records.insert(7, &plan, &a, 42, 3);
        reset(&mut state);
        assert_eq!(state.bundle_cache.lookup(17, 7, false, &[1, 55]), None);
        assert_eq!(state.bundle_records.lookup(7, &plan, &a), None);
    }
}

#[test]
fn bundle_batch_rereads_ring_records_and_rejects_mixed_or_incomplete_tables() {
    let mut state = State::default();
    let mut heap = crate::descriptor::test_view_heap();
    let mut data = [[0u64; 4]; 32];
    heap.start = data.as_mut_ptr() as u64;
    state.set_table_noted(false, 0, heap.start, Some(1));
    let mut plan = crate::pipeline::host::BundlePlan {
        param: 3, count: 2, entries: vec![(0, 0, 0, 2, 11), (1, 0xFF, 0, 1, 2)],
    };
    let mut records = [[0; 4]; BUNDLE_RECORDS];
    for value in [7, 8, 7] {
        data[2] = [value; 4];
        state.set_table_noted(false, 0, heap.start, Some(1));
        assert!(state.read_bundle_records(false, &heap, &plan, &mut records).is_some());
        assert_eq!(records[..2], [data[2], data[1]]);
    }
    plan.entries[1].2 = 1;
    assert!(state.read_bundle_records(false, &heap, &plan, &mut records).is_none());
    plan.entries[1].2 = 0;
    plan.entries[1].3 = 31;
    state.set_table_noted(false, 0, heap.start + 4, Some(1));
    assert!(state.read_bundle_records(false, &heap, &plan, &mut records).is_none());
    plan.count = 19;
    assert!(state.read_bundle_records(false, &heap, &plan, &mut records).is_none());
}

#[test]
fn transient_fill_through_an_alias_invalidates_the_original_slot() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    state.promoted_stage_cache.sync_epoch(make_epoch());
    for compute in [false, true] {
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 2);
        assert!(hit(&mut state));
        state.set_table_noted(compute, 3, 0x2000, Some(0xAA));
        assert!(!hit(&mut state));
    }
}

#[test]
fn stage_move_between_stages_rejects_the_previous_binding() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    // Model an entry from just before the move without mutating the
    // global descriptor registry shared with other tests.
    let before = PromotedStageEpoch {
        stage_moved: crate::descriptor::stage::moved().wrapping_sub(1),
        ..make_epoch()
    };
    state.promoted_stage_cache.sync_epoch(before);
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 2);
    assert!(hit(&mut state));
    let next = state.promoted_stage_cache.begin_stage(before);
    assert_ne!(next.stage_moved, before.stage_moved);
    assert!(!hit(&mut state));
}

const NULL_SRV: u64 = 0xD000;
const REAL_SRV: u64 = 0xD040;

/// One bind of stage 0x5000 on the same graphics list, in draw order:
/// look up the cache, otherwise resolve every promoted view (sharing one
/// steady flag, as a bundle does) and offer the result to the cache.
/// `resolve` gives the bound handle and updates the shared steady flag.
/// Returns the bound handle, whether it was replayed and whether the
/// fresh resolution was inserted.
fn bind(state: &mut State, resolve: impl FnOnce(&mut State, &mut bool) -> u64) -> (u64, bool, bool) {
    let epoch = make_epoch();
    state.promoted_stage_cache.sync_epoch(epoch);
    if let Some((set, way)) =
        state.promoted_stage_cache.lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
    {
        return (state.promoted_stage_cache.entry(set, way).args[0].value, true, false);
    }
    let snap = snapshot_table_slot(&state.graphics, &state.table_slots[0], 0).expect("described table slot");
    let mut tables = [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES];
    tables[0] = snap;
    let mut pending = PendingStage::new(epoch, tables, 1);
    let mut steady = true;
    let value = resolve(state, &mut steady);
    pending.push(PromotedStageArg { value, param: 3, kind: Arg::Table }, steady);
    let inserted = state.promoted_stage_cache.finish(
        &pending,
        0,
        0x5000,
        0x9000,
        false,
        epoch,
    );
    (value, false, inserted)
}

/// Resolve a single view or a real bundle plan, substituting only the
/// result of stage::take and the host slots for this device-free test.
fn refused_then_published(views: u8, missed_at: u8, miss: crate::descriptor::stage::Got) {
    use crate::descriptor::stage::Got;
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    let bundle = crate::pipeline::host::BundlePlan {
        param: 3,
        count: views,
        entries: (0..views).map(|i| (i, 0xFF, 0, u32::from(i), 2)).collect(),
    };
    let resolve = |mut miss: Option<Got>, steady: &mut bool| {
        let published = miss.is_none();
        let mut entry = |_, i, _, steady: &mut bool| {
            let missed = if i == u32::from(missed_at) { miss.take() } else { None };
            let got = missed.unwrap_or_else(|| Got::Direct(View::Shader(1, None)));
            match promoted_take(got, steady)? {
                PromotedTake::Null => Some((9, 0)),
                PromotedTake::Direct(_) => Some((10, 0)),
                PromotedTake::Staged(_) => unreachable!(),
            }
        };
        let slot = if views == 1 {
            entry(0, 0, 2, steady).unwrap().0
        } else {
            let mut slots = vec![u32::MAX; usize::from(views)];
            assert!(resolve_bundle_entries(&bundle, &mut slots, &mut 0, steady, entry));
            slots[usize::from(missed_at)]
        };
        assert_eq!(*steady, published);
        if slot == 9 { NULL_SRV } else { REAL_SRV }
    };
    assert_eq!(bind(&mut state, |_, steady| resolve(Some(miss), steady)), (NULL_SRV, false, false));
    assert_eq!(bind(&mut state, |_, steady| resolve(None, steady)), (REAL_SRV, false, true));
    assert_eq!(bind(&mut state, |_, _| panic!("a steady stage must be replayed")), (REAL_SRV, true, false));
}

#[test]
fn refused_promoted_view_is_never_replayed_single() {
    use crate::descriptor::stage::Got;
    refused_then_published(1, 0, Got::Refused(View::Shader(1, None)));
    refused_then_published(1, 0, Got::Gone);
}

#[test]
fn refused_promoted_view_is_never_replayed_bundled() {
    use crate::descriptor::stage::Got;
    for missed_at in 0..3 {
        refused_then_published(3, missed_at, Got::Refused(View::Shader(1, None)));
        refused_then_published(3, missed_at, Got::Gone);
    }
}

const HELD_KEY: (usize, u32, u32, u8) = (7, 21, 33, 2);

// Use the list's real single-slot cursor and simulate the host's resource
// holds by slot number so the tests don't need a device or a COM object.
fn resolve_held(state: &mut State, steady: &mut bool, holds: &mut Vec<u32>, ready: bool) -> (u32, u32) {
    if let Some(hit) = state.cached_placeholder(HELD_KEY, steady) {
        return hit;
    }
    let slot = state.singles.take(HELD_KEY.0).unwrap();
    let (kind, resource) = HeldViewKind::resolve(&View::Shader(1, None), ready.then_some(slot), || slot);
    holds.push(resource);
    let binding = PromotedTableSlot { slot, bias: 0, mip_stamp: 0, steady: Some(Steady::Texture), texture_writes: 5 };
    state.bind_promoted_held(HELD_KEY, binding, kind, false, steady)
}

#[test]
fn placeholder_reuses_one_slot_per_list() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    state.singles = SingleSlots { heap: 7, remaining: 9..15 };
    let mut holds = Vec::new();
    for _ in 0..3 {
        let result = bind(&mut state, |s, steady| {
            let (slot, bias) = resolve_held(s, steady, &mut holds, false);
            assert!(!*steady);
            assert_eq!(bias, 0);
            u64::from(slot)
        });
        assert_eq!(result, (9, false, false));
    }
    assert_eq!(holds, [9]);
    assert_eq!(state.singles.remaining, 10..15);
    assert!(state.table_srv_slot_cache.is_empty());
    assert!(state.promoted_stage_cache.sets.is_none());
}

#[test]
fn placeholder_retries_when_published_or_moved() {
    use crate::descriptor::stage;
    let mut state = State::default();
    state.singles = SingleSlots { heap: 7, remaining: 9..15 };
    let mut holds = Vec::new();
    let moved = stage::moved();
    state.prepare_table_srv_cache((12, 4), 2, moved);
    let other = (7, 22, 33, 11);
    state.table_srv_slot_cache.insert(other, PromotedTableSlot::buffer(8, 4));
    let mut steady = true;
    assert_eq!(resolve_held(&mut state, &mut steady, &mut holds, false), (9, 0));
    assert!(!steady);

    stage::note_published();
    state.prepare_table_srv_cache((12, 4), 2, moved);
    assert_eq!(state.table_srv_slot_cache[&other].slot, 8);
    steady = true;
    assert_eq!(resolve_held(&mut state, &mut steady, &mut holds, false), (10, 0));
    assert!(!steady);

    state.prepare_table_srv_cache((12, 4), 2, moved.wrapping_add(1));
    steady = true;
    assert_eq!(resolve_held(&mut state, &mut steady, &mut holds, true), (11, 0));
    assert!(steady);
    assert!(state.placeholder_slots.is_empty());
    assert_eq!(state.table_srv_slot_cache[&HELD_KEY].slot, 11);
    assert_eq!(holds, [9, 10, 11]);
    assert_eq!(state.singles.remaining, 12..15);
}

#[test]
fn bundle_with_placeholder_hits_bundle_cache() {
    let mut state = State::default();
    state.singles = SingleSlots { heap: 7, remaining: 9..15 };
    state.bundle_slots = SingleSlots { heap: 7, remaining: 40..48 };
    let bundle = crate::pipeline::host::BundlePlan {
        param: 3,
        count: 2,
        entries: vec![(0, 0xFF, 0, 0, 2), (1, 0xFF, 0, 1, 2)],
    };
    let mut holds = Vec::new();
    for _ in 0..2 {
        let mut steady = true;
        let mut slots = [u32::MAX; 2];
        let all = resolve_bundle_entries(&bundle, &mut slots, &mut 0, &mut steady, |_, i, _, steady| {
            Some(if i == 0 { (3, 0) } else { resolve_held(&mut state, steady, &mut holds, false) })
        });
        assert!(!steady);
        assert!(all);
        let first = state.finish_bundle(&slots, 7, ResourceType::Srv, |s, sources| {
            assert_eq!(sources, [3, 9]);
            s.bundle_slots.run(7, sources.len() as u32)
        });
        assert_eq!(first, Some(40));
    }
    assert_eq!(state.bundle_slots.remaining, 42..48);
    assert_eq!(state.bundle_cache.copies.len(), 1);
    assert_eq!(state.bundle_cache.pool, [3, 9]);
    assert_eq!(holds, [9]);
}

#[test]
fn wide_bundle_scratch_drops_previous_slots_without_reallocating() {
    let mut inline = [u32::MAX; BUNDLE_INLINE];
    let mut wide = vec![7; 255];
    let ptr = wide.as_ptr();
    for count in [49, 255, 50] {
        let slots = bundle_slots(count, &mut inline, &mut wide);
        assert_eq!(slots.as_ptr(), ptr);
        assert_eq!(slots, vec![u32::MAX; usize::from(count)]);
        slots.fill(42);
    }
}

#[test]
fn bundle_keys_preserve_inline_and_wider_register_spans() {
    for count in [8, 9, 16, 18, 19, 48, 49, 255] {
        let mut state = State::default();
        let mut inline = [u32::MAX; BUNDLE_INLINE];
        let mut wide = Vec::new();
        let slots = bundle_slots(count, &mut inline, &mut wide);
        assert_eq!(slots, vec![u32::MAX; usize::from(count)]);
        for (i, slot) in slots.iter_mut().enumerate() {
            *slot = i as u32;
        }
        let start = state.finish_bundle(slots, 7, ResourceType::Srv, |_, sources| {
            assert_eq!(sources, slots);
            Some(42)
        });
        assert_eq!(start, Some(42));
        assert_eq!(&state.bundle_cache.pool[..], slots);
        let hit = state.finish_bundle(slots, 7, ResourceType::Srv, |_, _| panic!("already copied"));
        assert_eq!(hit, Some(42));
        assert_eq!(wide.is_empty(), usize::from(count) <= BUNDLE_INLINE);
    }
}

#[test]
fn constant_raw_srv_cache_follows_cbv_key() {
    let mut state = State::default();
    state.singles = SingleSlots { heap: 7, remaining: 9..15 };
    let key = (7, 0x1004, 64);
    let mut bind_cpu = |refresh, indirect, seq| {
        state.prepare_cbv_cache((12, refresh), indirect, seq);
        *state.const_raw_srv.entry(key).or_insert_with(|| state.singles.take(7).unwrap())
    };
    assert_eq!(bind_cpu(4, 8, 2), 9);
    assert_eq!(bind_cpu(4, 8, 2), 9);
    assert_eq!(bind_cpu(5, 8, 2), 10); // defer_copy ended earlier refreshes
    assert_eq!(bind_cpu(5, 9, 2), 11);
    assert_eq!(bind_cpu(5, 9, 3), 12);
}

#[test]
fn transient_zero_is_not_steady_or_cached() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    let key = (7, 3, 16);
    // Exhausted scratch binds the nonzero address of the zero buffer.
    // Retrying under the very same epochs must see the new snapshot.
    let resolve = |s: &mut State, steady: &mut bool, scratch| {
        if let Some((gpu, _)) = s.cached_srv(key) {
            return gpu;
        }
        let (gpu, _) = s.bind_srv_snapshot(key, scratch, |why| {
            why.mark(steady);
            (NULL_SRV, 0)
        });
        assert_eq!(*steady, gpu == REAL_SRV);
        gpu
    };
    for missing in [None, Some(0)] {
        assert_eq!(bind(&mut state, |s, steady| resolve(s, steady, missing)), (NULL_SRV, false, false));
        assert!(!state.srv_gpu_cache.contains_key(&key));
        assert!(!state.srv_pad_gpu_cache.contains_key(&key));
    }
    assert_eq!(bind(&mut state, |s, steady| resolve(s, steady, Some(REAL_SRV))), (REAL_SRV, false, true));
    assert_eq!(state.cached_srv(key), Some((REAL_SRV, 0)));
}

#[test]
fn same_shape_placeholder_is_replaced_on_the_next_bind() {
    // Stand-ins can be a neutral texture with its own hold or a shaped
    // null. Neither may survive publication under the same descriptor key.
    for fallback in [Some(1), None] {
        let mut state = State::default();
        state.set_table_noted(false, 0, 0x2000, Some(0xAA));
        let key = (7, 21, 33, 2);
        let view = View::Shader(1, None);
        let resolve = |state: &mut State, steady: &mut bool, published: bool| {
            state.prepare_table_srv_cache((12, 4), 2, 1);
            assert!(!state.table_srv_slot_cache.contains_key(&key));
            assert!(state.cached_placeholder(key, steady).is_none());
            let made = published.then_some((Some(2), 0, 2));
            let (kind, (resource, bias, shape)) = HeldViewKind::resolve(&view, made, || (fallback, 0, 2));
            assert_eq!(resource, if published { Some(2) } else { fallback });
            assert_eq!(shape, key.3);
            let slot = if published { 10 } else { 9 };
            // Even a successful readability check cannot repair a slot
            // that was already published with a stand-in.
            let binding = PromotedTableSlot { slot, bias, mip_stamp: 0, steady: Some(Steady::Texture), texture_writes: 5 };
            assert_eq!(state.bind_promoted_held(key, binding, kind, false, steady), (slot, 0));
            assert_eq!(*steady, published);
            if published { REAL_SRV } else { NULL_SRV }
        };
        assert_eq!(bind(&mut state, |s, steady| resolve(s, steady, false)), (NULL_SRV, false, false));
        assert!(state.table_srv_slot_cache.is_empty());
        crate::descriptor::stage::note_published();
        assert_eq!(bind(&mut state, |s, steady| resolve(s, steady, true)), (REAL_SRV, false, true));
        assert_eq!(state.table_srv_slot_cache[&key].slot, 10);
        assert_eq!(bind(&mut state, |_, _| panic!("real view is replayed")), (REAL_SRV, true, false));
    }
}

#[test]
fn described_null_stays_cacheable() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    let key = (7, 21, 33, 2);
    let described = |state: &mut State, steady: &mut bool| {
        let (kind, ()) = HeldViewKind::resolve(&View::Shader(0, None), None, || ());
        assert_eq!(kind, HeldViewKind::DescribedNull);
        let binding = PromotedTableSlot { slot: 9, bias: 0, mip_stamp: 0, steady: Some(Steady::Any), texture_writes: 5 };
        state.bind_promoted_held(key, binding, kind, false, steady);
        NULL_SRV
    };
    assert_eq!(bind(&mut state, described), (NULL_SRV, false, true));
    assert_eq!(state.table_srv_slot_cache[&key].slot, 9);
    assert_eq!(bind(&mut state, |_, _| panic!("described null is replayed")), (NULL_SRV, true, false));
}

#[test]
fn promoted_null_mark_only_clears() {
    for (why, start, end) in [
        (PromotedNull::Described, true, true),
        (PromotedNull::Described, false, false),
        (PromotedNull::Missed, true, false),
        (PromotedNull::Missed, false, false),
    ] {
        let mut steady = start;
        why.mark(&mut steady);
        assert_eq!(steady, end, "{why:?}");
    }
}

#[test]
fn pending_stage_keeps_srv_and_cbv_split() {
    let mut pending = PendingStage::new(make_epoch(), [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES], 0);
    pending.push(PromotedStageArg { value: 1, param: 0, kind: Arg::Srv }, true);
    pending.push(PromotedStageArg { value: 2, param: 1, kind: Arg::Table }, true);
    pending.push(PromotedStageArg { value: 3, param: 2, kind: Arg::Cbv }, true);
    assert_eq!((pending.srv_table_len, pending.total_len, pending.all_steady), (2, 3, true));
    pending.push(PromotedStageArg { value: 4, param: 3, kind: Arg::Cbv }, false);
    assert_eq!((pending.srv_table_len, pending.total_len, pending.all_steady), (2, 4, false));
}

#[test]
fn finish_refuses_epoch_changes_during_resolution() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    let epoch = make_epoch();
    let snap = snapshot_table_slot(&state.graphics, &state.table_slots[0], 0).unwrap();
    let mut tables = [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES];
    tables[0] = snap;
    let pending = PendingStage::new(epoch, tables, 1);
    let cache = &mut state.promoted_stage_cache;
    for changed in [
        PromotedStageEpoch { texture_writes: epoch.texture_writes + 1, ..epoch },
        PromotedStageEpoch { stage_moved: epoch.stage_moved + 1, ..epoch },
        PromotedStageEpoch { refresh_epoch: epoch.refresh_epoch + 1, ..epoch },
        PromotedStageEpoch { indirect_epoch: epoch.indirect_epoch + 1, ..epoch },
        PromotedStageEpoch { stage_seq: epoch.stage_seq + 1, ..epoch },
        PromotedStageEpoch { published: epoch.published + 1, ..epoch },
        PromotedStageEpoch { objects_emptied: epoch.objects_emptied + 1, ..epoch },
    ] {
        assert!(!cache.finish(&pending, 0, 0x5000, 0x9000, false, changed), "{changed:?}");
    }
    assert!(cache.finish(&pending, 0, 0x5000, 0x9000, false, epoch));
}

#[test]
fn first_raw_buffer_bind_skips_stage_cache_but_keeps_the_list_slot() {
    let mut state = State::default();
    let key = (7, 21, 33, 11);
    let mut steady = true;
    assert_eq!(state.insert_promoted_raw_srv(key, 9, 4, &mut steady), (9, 4));
    assert!(!steady);
    let mut pending = PendingStage::new(make_epoch(), [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES], 0);
    let arg = PromotedStageArg { value: REAL_SRV, param: 3, kind: Arg::Table };
    pending.push(arg, steady);
    let epoch = pending.epoch;
    assert!(!state.promoted_stage_cache.finish(
        &pending, 0, 0x5000, 0x9000, false, epoch,
    ));

    let slot = state.table_srv_slot_cache.get_mut(&key).unwrap();
    let got = slot.reuse(ResourceType::Srv, false, 77, || panic!("a buffer slot is already readable"));
    assert_eq!(got.ok(), Some((9, 4)));
    assert!(slot.steady.is_some());
}

#[test]
fn direct_create_cbv_invalidates_persistent_promoted_entry() {
    // Persistent table discovery is process-wide and intentionally
    // one-shot. Keep this synthetic registry out of all other tests.
    const CHILD: &str = "TEST_DIRECT_CBV_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap()])
            .env(CHILD, "1")
            .status().unwrap();
        assert!(status.success());
        return;
    }
    #[repr(align(32))]
    struct Slot([u32; 8]);
    let mut slot = Slot([0; 8]);
    let handle = slot.0.as_mut_ptr() as u64;
    let layout = [0u64, 1, 0]; // one slot at byte offset 8
    let object = [layout.as_ptr() as u64, handle];
    let array = [object.as_ptr() as usize];
    let made = 1u8;
    crate::tablefill::persistent_tables(array.as_ptr() as usize, 1, &raw const made as usize, 0, 8);
    let mut state = State::default();
    state.set_table_noted(false, 0, handle, None);
    assert_eq!(state.table_slots[0][0].described, Described::Persistent(0));
    crate::descriptor::create_cbv(std::ptr::null(), &[0x1000, 0, 256, 0], handle);
    state.promoted_stage_cache.sync_epoch(make_epoch());
    let snap = insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 0x1000);
    assert!(hit(&mut state));
    crate::descriptor::create_cbv(std::ptr::null(), &[0x2000, 0, 256, 0], handle);
    assert!(!persistent_tables_unchanged(&[snap]));
    assert!(!hit(&mut state));
}

#[test]
fn promoted_stage_cache_invalidates_on_write_texture_and_all_epochs_read_write_read() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    let base = make_epoch();

    // Simulate v0.7.3 `read -> write -> read` sequence:
    // 1) Read at indirect_epoch=2 populates cache and hits on consecutive read.
    state.promoted_stage_cache.sync_epoch(base);
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x1000, 0x2000);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_some());

    // 2) Intervening GPU write / barrier / dispatch / UAV draw advances `indirect_epoch` -> MUST miss!
    let mut after_write = base;
    after_write.indirect_epoch += 1;
    state.promoted_stage_cache.sync_epoch(after_write);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_none());

    // 3) Re-read after write re-populates with updated GPU VA.
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x3000, 0x4000);
    let hit = state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .expect("hit after re-read");
    assert_eq!(state.promoted_stage_cache.entry(hit.0, hit.1).args[0].value, 0x3000);

    // Verify EVERY single epoch component invalidates immediately.
    let mut current = after_write;
    let bumps: [fn(&mut PromotedStageEpoch); 9] = [
        |e| e.texture_writes += 1,
        |e| e.refresh_epoch += 1,
        |e| e.stage_seq += 1,
        |e| e.stage_moved += 1,
        |e| e.published += 1,
        |e| e.objects_emptied += 1,
        |e| e.live_serial += 1,
        |e| e.heap_key += 0x100,
        |e| e.list_id += 1,
    ];
    for bump in bumps {
        bump(&mut current);
        state.promoted_stage_cache.sync_epoch(current);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_none());
        insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x5000, 0x6000);
        assert!(state
            .promoted_stage_cache
            .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
            .is_some());
    }
}

#[test]
fn promoted_stage_cache_invalidates_on_tables_done_clear_reset_and_gen_wrap() {
    let mut state = State::default();
    let populate_slots = |state: &mut State| {
        state.placeholder_slots.insert(HELD_KEY, PlaceholderSlot { slot: 9, bias: 0 });
        state.const_raw_srv.insert((7, 0x1004, 64), 10);
    };
    let check_slots = |state: &State| {
        assert!(state.placeholder_slots.is_empty());
        assert!(state.const_raw_srv.is_empty());
    };
    let epoch = make_epoch();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    state.promoted_stage_cache.sync_epoch(epoch);
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x1000, 0x2000);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_some());

    // `tables_done` invalidates.
    populate_slots(&mut state);
    state.tables_done();
    check_slots(&state);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_none());

    // Re-populate, then `reset` / `clear` invalidates.
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    state.promoted_stage_cache.sync_epoch(epoch);
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x1000, 0x2000);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_some());
    populate_slots(&mut state);
    state.reset(std::ptr::null());
    check_slots(&state);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_none());

    populate_slots(&mut state);
    state.clear();
    check_slots(&state);

    // Generation u32::MAX wraparound must clear stale ways so gen=1 cannot alias old entries.
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    state.promoted_stage_cache.sync_epoch(epoch);
    state.promoted_stage_cache.persistent_gen = 1;
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 0x1000, 0x2000);
    state.promoted_stage_cache.persistent_gen = u64::MAX;
    state.promoted_stage_cache.bump_generation();
    assert_eq!(state.promoted_stage_cache.persistent_gen, 1);
    check_slots(&state);
    assert!(state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .is_none());
}

#[test]
fn promoted_stage_cache_keeps_stages_without_transient_tables_across_ring_refills() {
    let mut state = State::default();
    state.set_table_noted(false, 0, 0x2000, Some(0xAA));
    state.promoted_stage_cache.sync_epoch(make_epoch());
    // A stage reading the transient table at slot 0.
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 2);
    // A stage reading no transient table.
    let cache = &mut state.promoted_stage_cache;
    let epoch = cache.epoch;
    let mut pending = PendingStage::new(epoch, [PromotedTableSnapshot::default(); PROMOTED_STAGE_MAX_TABLES], 0);
    pending.push(PromotedStageArg { value: 0x3000, param: 2, kind: Arg::Cbv }, true);
    assert!(cache.finish(&pending, 0, 0x7000, 0x9100, false, epoch));
    let hit = |state: &mut State, stage, pso| {
        state.promoted_stage_cache.lookup(stage, pso, false, &state.graphics, &state.table_slots[0]).is_some()
    };
    assert!(hit(&mut state, 0x5000, 0x9000) && hit(&mut state, 0x7000, 0x9100));
    let (entry_set, entry_way) = state
        .promoted_stage_cache
        .lookup(0x5000, 0x9000, false, &state.graphics, &state.table_slots[0])
        .unwrap();
    assert!(state.promoted_stage_cache.entry(entry_set, entry_way).uses_transient);

    // The ring fills the transient table again: only its reader goes.
    state.set_table_noted(false, 0, 0x2000, Some(0xAB));
    assert!(!hit(&mut state, 0x5000, 0x9000));
    assert!(hit(&mut state, 0x7000, 0x9100));
    // Made again, it stands until the next fill.
    insert_entry(&mut state, 0x5000, 0x9000, false, 0, 0, 1, 2);
    assert!(hit(&mut state, 0x5000, 0x9000));

    // An invalidation (or a new epoch) lets go of both.
    state.promoted_stage_cache.invalidate();
    assert!(!hit(&mut state, 0x5000, 0x9000) && !hit(&mut state, 0x7000, 0x9100));
}

#[test]
fn vertex_slots_are_recorded_again_only_where_they_changed() {
    // A new epoch: every slot read, set from slot 0 through the highest.
    assert_eq!(vertex_plan(true, 0b1011, 0, 0b1111), 0b1011);
    assert_eq!(vertex_span(true, 0b1011, 0b1011), Some(0..4));
    assert_eq!(vertex_span(true, 0, 0), None);
    // Same epoch, nothing changed: nothing recorded.
    assert_eq!(vertex_plan(false, 0b1011, 0, 0b1011), 0);
    assert_eq!(vertex_span(false, 0b1011, 0), None);
    // One stream changed: that slot alone.
    let todo = vertex_plan(false, 0b1011, 0b0010, 0b1011);
    assert_eq!(todo, 0b0010);
    assert_eq!(vertex_span(false, 0b1011, todo), Some(1..2));
    // A changed slot the pipeline does not read waits for one that does.
    assert_eq!(vertex_plan(false, 0b0011, 0b0100, 0b0111), 0);
    assert_eq!(vertex_plan(false, 0b0111, 0b0100, 0b0111), 0b0100);
    // A slot read for the first time, or not recorded whole, is recorded.
    let todo = vertex_plan(false, 0b1001_0001, 0, 0b0000_0001);
    assert_eq!(todo, 0b1001_0000);
    assert_eq!(vertex_span(false, 0b1001_0001, todo), Some(4..8));
    assert_eq!(vertex_span(false, u32::MAX, 1 << 31), Some(31..32));
}

#[test]
fn index_copy_is_reusable_only_for_the_identical_guest_view() {
    let mut state = State::default();
    let view = IndexView { address: 0x1000, size: 1024, format: 42 };
    let key = ((3, 2), 1, 9);
    for other in [
        Some(IndexView { address: 0x2000, ..view }),
        Some(IndexView { size: 512, ..view }),
        Some(IndexView { format: 57, ..view }),
        None,
    ] {
        state.set_index_buffer(Some(&view));
        state.input_index = Some(key);
        state.set_index_buffer(Some(&view));
        assert_eq!(state.input_index, Some(key));
        state.set_index_buffer(other.as_ref());
        assert_eq!(state.input_index, None);
    }
    for reset in [State::tables_done, State::clear] {
        state.input_index = Some(key);
        reset(&mut state);
        assert_eq!(state.input_index, None);
    }
    state.input_index = Some(key);
    state.mark_replay_needed(true);
    assert_eq!(state.input_index, None);
}

#[test]
fn set_vertex_buffers_marks_only_the_slots_that_changed() {
    let mut state = State::default();
    let view = |address, size, stride| VertexView { address, size, stride };
    state.set_vertex_buffers(0, &[view(0x1000, 64, 16), view(0x2000, 64, 16), view(0x3000, 64, 16)]);
    assert_eq!(state.vertex_input.dirty, 0b111);
    state.vertex_input.dirty = 0;
    // The same views again: nothing marked.
    state.set_vertex_buffers(0, &[view(0x1000, 64, 16), view(0x2000, 64, 16), view(0x3000, 64, 16)]);
    assert_eq!(state.vertex_input.dirty, 0);
    // One of three changed.
    state.set_vertex_buffers(0, &[view(0x1000, 64, 16), view(0x2400, 64, 16), view(0x3000, 64, 16)]);
    assert_eq!(state.vertex_input.dirty, 0b010);
    // Cleared slots: only those that held a view.
    state.vertex_input.dirty = 0;
    state.clear_vertex_buffers(2, 4);
    assert_eq!(state.vertex_input.dirty, 0b100);
    // Out of range: ignored.
    state.set_vertex_buffers(31, &[view(0x9000, 4, 4), view(0xA000, 4, 4)]);
    assert_eq!(state.vertex_input.dirty, 0b100 | 1 << 31);
    // The list's copies let go: every mark and recording gone.
    state.vertex_input.epoch = Some(((1, 2), 3, 4));
    state.vertex_input.resolved = 0b11;
    state.tables_done();
    let vi = &state.vertex_input;
    assert!(vi.epoch.is_none() && vi.dirty == 0 && vi.resolved == 0);
    assert!(vi.shadows.iter().all(Option::is_none));
    // A foreign recording forgets the host list's slots only.
    state.vertex_input.epoch = Some(((1, 2), 3, 4));
    state.vertex_input.resolved = 0b11;
    state.mark_replay_needed(true);
    assert!(state.vertex_input.epoch.is_none());
    assert_eq!(state.vertex_input.resolved, 0b11);
}
