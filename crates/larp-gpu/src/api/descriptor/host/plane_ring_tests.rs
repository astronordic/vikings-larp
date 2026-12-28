use super::*;

#[test]
fn plane_ring_takes_the_last_singles_and_leaves_the_staged_views() {
    let ring = crate::host::PLANE_RING_SLOTS;
    assert_eq!(singles_for_lists(false), (SINGLES, None));
    let (lists, at) = singles_for_lists(true);
    assert_eq!(lists, SINGLES - ring);
    assert_eq!(at, Some(lists));
    // The ring ends exactly where the staged views begin.
    assert_eq!(at.unwrap() + ring, SINGLES);
    // Plenty of single slots stay with the lists.
    assert!(lists > SINGLES - SINGLES / 256);
}

fn ready(keys: &[(u32, u64)]) -> Vec<std::sync::atomic::AtomicU64> {
    let mut slots: Vec<_> = (0..64).map(|_| std::sync::atomic::AtomicU64::new(0)).collect();
    for &(at, key) in keys {
        slots[at as usize] = std::sync::atomic::AtomicU64::new(key);
    }
    slots
}

fn looked_up(index: &ReadySlots, key: u64) -> Vec<u32> {
    let mut out = Vec::new();
    index.slots_of(key, &mut out);
    assert!(out.iter().all(|&(_, k)| k == key));
    let mut slots: Vec<u32> = out.into_iter().map(|(at, _)| at).collect();
    slots.sort_unstable();
    slots
}

#[test]
fn ended_view_sweep_finds_every_slot_a_key_was_published_in() {
    let index = ReadySlots::new();
    let shows = ready(&[]);
    let shows = |at: u32| shows[at as usize].load(std::sync::atomic::Ordering::Relaxed);
    let (a, b) = ((7u64 << 32) | 5, (9u64 << 32) | 6);
    index.note(a, 3, shows);
    index.note(a, 3, shows);
    index.note(a, 11, shows);
    index.note(b, 4, shows);
    assert_eq!(looked_up(&index, a), [3, 11]);
    assert_eq!(looked_up(&index, b), [4]);
    assert!(looked_up(&index, (7u64 << 32) | 6).is_empty());
    let listed: usize = index.shards.iter().map(|s| s.lock().unwrap().listed).sum();
    assert_eq!(listed, 3);
}

#[test]
fn ended_view_sweep_prunes_slots_shown_again_with_other_keys() {
    let index = ReadySlots::new();
    // Keys of one shard (the view index's low bits are its shard).
    let key = |i: u64| (i << 32) | 64;
    // Slot 1 still shows key(1); the others were made again since.
    let slots = ready(&[(1, key(1))]);
    let shows = |at: u32| slots[at as usize].load(std::sync::atomic::Ordering::Relaxed);
    for i in 0..=READY_PRUNE_MIN as u64 {
        index.note(key(i), (i % 64) as u32, shows);
    }
    let shard = index.shards[64 % READY_SHARDS].lock().unwrap();
    // The pruning kept the key just published and the slot still shown.
    assert!(shard.listed <= 2, "{} still listed", shard.listed);
    assert!(shard.by_key.contains_key(&key(1)));
    assert!(shard.by_key.contains_key(&key(READY_PRUNE_MIN as u64)));
    assert_eq!(shard.prune_at, READY_PRUNE_MIN);
}

#[test]
fn ended_view_sweep_keeps_shared_keys_as_one_list() {
    let mut shard = ReadyShard { by_key: Default::default(), listed: 3, prune_at: 1 };
    let k = 42u64;
    shard.by_key.insert(k, ReadyList::Many(vec![1, 2, 3]));
    // Only slot 2 still shows the key.
    shard.prune(0, &|at| if at == 2 { k } else { 0 });
    assert_eq!(shard.by_key.get(&k), Some(&ReadyList::One(2)));
    assert_eq!(shard.listed, 1);
    shard.prune(0, &|_| 0);
    assert!(shard.by_key.is_empty());
    assert_eq!(shard.listed, 0);
}

#[test]
fn a_frame_reset_takes_the_held_slots_of_ended_views_alone() {
    let key = |generation: u64, i: u64| generation << 32 | i;
    let shows = ready(&[(1, key(2, 5)), (3, key(1, 6)), (8, key(4, 7)), (63, key(3, 5))]);
    let held = AtomicSlotSet::new(64);
    // Slot 2 holds something, but is not published as made; slot 8 is,
    // and holds nothing.
    for at in [1, 2, 3, 63] {
        held.insert(at);
    }
    // Entry 5 is at its third generation, the others are at their first.
    let ended = |i: u32, generation: u32| generation != if i == 5 { 3 } else { 1 };
    assert_eq!(holding_ended(&held, &shows, ended), [(1, key(2, 5))]);
    assert!(holding_ended(&held, &shows, |_, _| false).is_empty());
}

#[test]
fn buffer_range_and_extent_resolves_buffer_bytes_once_for_non_placed_views() {
    let mut srv = [0u32; 10];
    srv[0] = DXGI_FORMAT_UNKNOWN.0 as u32;
    srv[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
    srv[4] = 2; // FirstElement
    srv[6] = 5; // NumElements
    srv[7] = 16; // StructureByteStride
    let view = View::Shader(7, Some(srv));
    let mut lookups = 0usize;
    let out = buffer_range_and_extent_with(&view, |r| {
        lookups += 1;
        assert_eq!(r, 7);
        Some((0x10_0000, 0x1000))
    });
    assert_eq!(lookups, 1);
    assert_eq!(out, Some(((0x10_0020, 80), Some((0x10_0000, 0x1000)))));

    // UAV path also performs a single lookup and honors zero-length early exit.
    // D3D12_UNORDERED_ACCESS_VIEW_DESC: [2..4]=FirstElement (u64), [4]=NumElements, [5]=StructureByteStride.
    let mut uav = [0u32; 10];
    uav[0] = DXGI_FORMAT_UNKNOWN.0 as u32;
    uav[1] = D3D12_UAV_DIMENSION_BUFFER.0 as u32;
    uav[2] = 1; // FirstElement
    uav[4] = 4; // NumElements
    uav[5] = 8; // StructureByteStride
    let view = View::Unordered(9, 0, Some(uav));
    lookups = 0;
    let out = buffer_range_and_extent_with(&view, |r| {
        lookups += 1;
        assert_eq!(r, 9);
        Some((0x20_0000, 0x400))
    });
    assert_eq!(lookups, 1);
    assert_eq!(out, Some(((0x20_0008, 32), Some((0x20_0000, 0x400)))));

    // Zero-length buffer view returns None without touching extent.
    uav[4] = 0;
    lookups = 0;
    assert_eq!(
        buffer_range_and_extent_with(&View::Unordered(9, 0, Some(uav)), |_| {
            lookups += 1;
            Some((0x20_0000, 0x400))
        }),
        None
    );
    assert_eq!(lookups, 1);

    // Placed buffer view avoids buffer_bytes entirely and keeps view_extent semantics.
    let mut resource = [0u32; 14];
    resource[0] = 1;
    resource[4] = 0x2000;
    let mut desc = [0u32; 16];
    desc[..10].copy_from_slice(&srv);
    desc[10] = 0x30_0000;
    let out = buffer_range_and_extent_with(&View::Placed(false, resource, desc), |_| {
        panic!("placed view must not query resource::buffer_bytes");
    });
    assert_eq!(out, Some(((0x30_0020, 80), Some((0x30_0000, 0x2000)))));
}

#[test]
fn single_decode_stride_and_kind_match_helpers() {
    let mut srv = [0u32; 10];
    srv[0] = 42; // integer format (R32_UINT-family in console numbering)
    srv[1] = D3D12_SRV_DIMENSION_BUFFER.0 as u32;
    let view = View::Shader(1, Some(srv));
    let elements = view_elements(&view);
    assert_eq!(stride_from_elements(elements), view_stride(&view));
    assert_eq!(kind_from_elements(elements), view_kind(&view));
    assert_eq!(stride_from_elements(None), None);
    assert_eq!(kind_from_elements(None), 0);
}
