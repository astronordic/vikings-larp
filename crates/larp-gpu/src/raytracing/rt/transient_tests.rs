use super::*;

#[test]
fn transient_pool_takes_the_smallest_fit_within_four_times_and_is_bounded() {
    let pool: TransientSpares<u32> = Mutex::new((Vec::new(), 0));
    let give_spare = |pool: &TransientSpares<u32>, spare| give_spare(pool, spare, TRANSIENT_SPARES_MAX_BYTES);
    assert!(take_spare(&pool, 1024).is_none());
    assert!(give_spare(&pool, SpareUav { resource: 1, cap: 1 << 20, since: 0 }).is_none());
    assert!(give_spare(&pool, SpareUav { resource: 2, cap: 64 << 10, since: 0 }).is_none());
    assert!(give_spare(&pool, SpareUav { resource: 3, cap: 128 << 10, since: 0 }).is_none());
    assert_eq!(pool.lock().unwrap().1, (1 << 20) + (192 << 10));
    // The smallest that fits.
    assert_eq!(take_spare(&pool, 100 << 10).map(|s| s.resource), Some(3));
    // A 1 MiB buffer is over four times a 64 KiB ask (and the 256 KiB floor).
    assert!(take_spare(&pool, 65 << 10).is_none());
    assert_eq!(take_spare(&pool, 4096).map(|s| s.resource), Some(2));
    assert_eq!(take_spare(&pool, 512 << 10).map(|s| s.resource), Some(1));
    assert!(pool.lock().unwrap().0.is_empty());
    assert_eq!(pool.lock().unwrap().1, 0, "bytes follow the buffers taken");

    // At most TRANSIENT_SPARES_MAX idle buffers...
    for i in 0..TRANSIENT_SPARES_MAX as u32 {
        assert!(give_spare(&pool, SpareUav { resource: i, cap: 64 << 10, since: 0 }).is_none());
    }
    assert_eq!(give_spare(&pool, SpareUav { resource: 99, cap: 64 << 10, since: 0 }), Some(99));
    pool.lock().unwrap().0.clear();
    pool.lock().unwrap().1 = 0;
    // ...and at most TRANSIENT_SPARES_MAX_BYTES of them.
    assert!(give_spare(&pool, SpareUav { resource: 1, cap: TRANSIENT_SPARES_MAX_BYTES / 2, since: 0 }).is_none());
    assert!(give_spare(&pool, SpareUav { resource: 2, cap: TRANSIENT_SPARES_MAX_BYTES / 2, since: 0 }).is_none());
    assert_eq!(give_spare(&pool, SpareUav { resource: 3, cap: 64 << 10, since: 0 }), Some(3));
}

#[test]
fn idle_transients_age_out_and_reused_ones_stay() {
    let pool: TransientSpares<u32> = Mutex::new((Vec::new(), 0));
    let limit = TRANSIENT_SPARES_MAX_BYTES;
    assert!(give_spare(&pool, SpareUav { resource: 1, cap: 64 << 10, since: 10 }, limit).is_none());
    assert!(give_spare(&pool, SpareUav { resource: 2, cap: 128 << 10, since: 200 }, limit).is_none());
    // Within the idle bound: nothing goes.
    assert!(take_stale(&pool, 10 + TRANSIENT_IDLE_FRAMES, TRANSIENT_IDLE_FRAMES).is_empty());
    // Past it: only the burst's buffer goes, and its bytes with it.
    assert_eq!(take_stale(&pool, 11 + TRANSIENT_IDLE_FRAMES, TRANSIENT_IDLE_FRAMES), vec![1]);
    assert_eq!(pool.lock().unwrap().1, 128 << 10);
    // A buffer taken and given back is young again (steady frames reuse theirs).
    let s = take_spare(&pool, 100 << 10).unwrap();
    assert_eq!(s.resource, 2);
    assert!(give_spare(&pool, SpareUav { since: 1000, ..s }, limit).is_none());
    assert!(take_stale(&pool, 1000 + TRANSIENT_IDLE_FRAMES, TRANSIENT_IDLE_FRAMES).is_empty());
    // A frame count that went back (a new device) never underflows into age.
    assert!(take_stale(&pool, 0, TRANSIENT_IDLE_FRAMES).is_empty());
    assert_eq!(pool.lock().unwrap().0.len(), 1);
}

#[test]
fn transient_caps_round_to_powers_of_two_and_giants_are_not_pooled() {
    let transient_cap = |need| transient_cap(need, TRANSIENT_SPARES_MAX_BYTES);
    assert_eq!(transient_cap(256), Some(64 << 10));
    assert_eq!(transient_cap(64 << 10), Some(64 << 10));
    assert_eq!(transient_cap((64 << 10) + 256), Some(128 << 10));
    assert_eq!(transient_cap(TRANSIENT_POOLED_MOST), Some(TRANSIENT_POOLED_MOST));
    assert_eq!(transient_cap(TRANSIENT_POOLED_MOST + 256), None);
}

/// Adapted from VODKA v0.8.0, GPL-3.0-or-later.
#[test]
fn transient_pools_shrink_under_pressure_and_on_small_cards() {
    let gib = 1u64 << 30;
    let figures = |used| crate::cardmem::Figures { budget: 10 * gib, system: 10 * gib, used };
    assert_eq!(transient_limit(false, 0, None), TRANSIENT_SPARES_MAX_BYTES);
    assert_eq!(transient_limit(true, 0, None), 16 << 20);
    assert_eq!(transient_limit(false, 0, Some(figures(4 * gib))), TRANSIENT_SPARES_MAX_BYTES);
    // Streaming pressure, or the card's use at its target less the reserve: none kept.
    assert_eq!(transient_limit(false, 1, None), 0);
    assert_eq!(transient_limit(true, 0, Some(figures(10 * gib - (512 << 20)))), 0);
    // A zero budget gives no signal.
    let none = crate::cardmem::Figures { budget: 0, system: 0, used: 9 * gib };
    assert_eq!(transient_limit(true, 0, Some(none)), 16 << 20);
    // No limit: nothing pooled, every buffer one-shot.
    let pool: TransientSpares<u32> = Mutex::new((Vec::new(), 0));
    assert_eq!(give_spare(&pool, SpareUav { resource: 1, cap: 64 << 10, since: 0 }, 0), Some(1));
    assert!(give_spare(&pool, SpareUav { resource: 2, cap: 8 << 20, since: 0 }, 16 << 20).is_none());
    assert_eq!(give_spare(&pool, SpareUav { resource: 3, cap: 16 << 20, since: 0 }, 16 << 20), Some(3));
    assert_eq!(transient_cap(64 << 10, 0), None);
    assert_eq!(transient_cap(17 << 20, 16 << 20), None);
    assert_eq!(transient_cap(1 << 20, 16 << 20), Some(1 << 20));
}

/// Adapted from VODKA v0.8.0, GPL-3.0-or-later.
#[test]
fn slabs_are_half_a_tile_heap_under_ten_gib() {
    let gib = 1u64 << 30;
    assert!(tight_vram_for(8 * gib) && tight_vram_for(10 * gib - 1));
    assert!(!tight_vram_for(10 * gib) && !tight_vram_for(12 * gib) && !tight_vram_for(0));
    assert_eq!(slab_size(true), 2 << 20);
    assert_eq!(slab_size(false), crate::heaps::FIXED_TILE_HEAP);
    assert_eq!(slab_own(slab_size(true)), 1 << 20);
    assert_eq!(slab_own(slab_size(false)), 2 << 20);
    // Two tight slabs fill one fixed tile heap.
    assert_eq!(2 * slab_size(true), crate::heaps::FIXED_TILE_HEAP);
    assert_eq!(slab_heap_kind(slab_size(tight_vram()), true), crate::heaps::rt_slab_kind(slab_size(tight_vram()), true));
    assert_eq!(slab_heap_kind(slab_size(tight_vram()), false), crate::heaps::rt_slab_kind(crate::heaps::FIXED_TILE_HEAP, false));
}

const COMPACT: u32 = ALLOW_COMPACTION;

#[test]
fn traversal_flags_fast_build_tlas_and_fast_trace_static_blas() {
    let on = |top, flags| traversal_flags_with(top, flags, true, true, FastTrace::TlasOnly);
    // TLAS: PREFER_FAST_BUILD, whatever the title asked.
    assert_eq!(on(true, 0), FAST_BUILD);
    assert_eq!(on(true, FAST_TRACE | ALLOW_UPDATE), FAST_BUILD | ALLOW_UPDATE);
    assert_eq!(on(true, FAST_TRACE | ALLOW_UPDATE | PERFORM_UPDATE), FAST_BUILD | ALLOW_UPDATE | PERFORM_UPDATE);
    // Static BLAS: PREFER_FAST_TRACE, other flags kept.
    assert_eq!(on(false, 0), FAST_TRACE);
    assert_eq!(on(false, FAST_BUILD | COMPACT), FAST_TRACE | COMPACT);
    assert_eq!(on(false, FAST_TRACE), FAST_TRACE);
    // Updatable (or updating) BLAS: the title's own.
    assert_eq!(on(false, ALLOW_UPDATE | FAST_BUILD), ALLOW_UPDATE | FAST_BUILD);
    assert_eq!(on(false, ALLOW_UPDATE | PERFORM_UPDATE), ALLOW_UPDATE | PERFORM_UPDATE);
    // The same answer for the size query and the build: a pure function.
    for flags in 0..0x40u32 {
        for top in [false, true] {
            assert_eq!(on(top, flags), on(top, flags));
            if flags & (FAST_BUILD | FAST_TRACE) != FAST_BUILD | FAST_TRACE {
                assert_ne!(on(top, flags) & (FAST_BUILD | FAST_TRACE), FAST_BUILD | FAST_TRACE, "never both");
            }
        }
    }
}

#[test]
fn traversal_flags_with_both_switches_off_keep_the_legacy_mode() {
    let off = |top, flags, legacy| traversal_flags_with(top, flags, false, false, legacy);
    // Default legacy: TLAS fast trace, BLAS untouched (issue #66's default).
    assert_eq!(off(true, FAST_BUILD, FastTrace::TlasOnly), FAST_TRACE);
    assert_eq!(off(false, FAST_BUILD, FastTrace::TlasOnly), FAST_BUILD);
    assert_eq!(off(false, 0, FastTrace::All), FAST_TRACE);
    assert_eq!(off(false, ALLOW_UPDATE, FastTrace::All), ALLOW_UPDATE);
    assert_eq!(off(true, FAST_BUILD, FastTrace::Off), FAST_BUILD);
    assert_eq!(off(false, 0, FastTrace::Off), 0);
    // One switch alone.
    assert_eq!(traversal_flags_with(true, 0, false, true, FastTrace::Off), 0);
    assert_eq!(traversal_flags_with(false, 0, true, false, FastTrace::TlasOnly), 0);
}

#[test]
fn legacy_fast_trace_modes_parse() {
    assert_eq!(parse_fast_trace(None), FastTrace::TlasOnly);
    assert_eq!(parse_fast_trace(Some(" off ")), FastTrace::Off);
    assert_eq!(parse_fast_trace(Some("0")), FastTrace::Off);
    assert_eq!(parse_fast_trace(Some("all")), FastTrace::All);
    assert_eq!(parse_fast_trace(Some("blas")), FastTrace::All);
    assert_eq!(parse_fast_trace(Some("tlas")), FastTrace::TlasOnly);
}

#[test]
fn lean_barriers_skip_the_post_transition_only_without_card_copies() {
    assert!(post_transition_skippable(true, false));
    assert!(!post_transition_skippable(true, true));
    assert!(!post_transition_skippable(false, false));
    assert!(!post_transition_skippable(false, true));
}

#[test]
fn spare_slabs_default_to_four_and_clamp() {
    assert_eq!(parse_spare_slabs(None), SPARE_SLABS_DEFAULT);
    assert_eq!(SPARE_SLABS_DEFAULT, 4);
    assert_eq!(parse_spare_slabs(Some("0")), 0);
    assert_eq!(parse_spare_slabs(Some("off")), 0);
    assert_eq!(parse_spare_slabs(Some(" 8 ")), 8);
    assert_eq!(parse_spare_slabs(Some("99")), 32);
    assert_eq!(parse_spare_slabs(Some("lots")), SPARE_SLABS_DEFAULT);
}

/// A fake map entry: (card address, differs by list).
type Fake = (u64, bool);

fn collect(entries: std::collections::btree_map::Range<'_, u64, Fake>) -> LivePart {
    let mut part = LivePart::default();
    for (&name, &(gpu, scoped)) in entries {
        part.table.extend([name, gpu]);
        part.offsets.push(gpu as u32);
        part.scoped |= scoped;
    }
    part
}

fn flat(m: &BTreeMap<u64, Fake>) -> (Vec<u64>, bool) {
    let p = collect(m.range(..));
    (p.table, p.scoped)
}

const MIB4: u64 = 1 << LIVE_CHUNK_SHIFT;

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
#[test]
fn obsolete_live_bucket_drops_cache_ownership_but_keeps_reader_holds() {
    let mut c = LiveChunks::new();
    let mut m = BTreeMap::from([(MIB4, (1, false)), (MIB4 + 16, (2, false)), (2 * MIB4, (3, false))]);
    let mut let_go = Vec::new();
    let mut cache = LiveCache::new();
    let snapshot = Arc::new(live_chunked_in(&mut c, &m, &mut let_go, collect));
    cache.put(1, Some(7), snapshot);
    let reader = cache.get(1, 7).unwrap();
    let weak = Arc::downgrade(&c.chunks[&1].holds);
    let unchanged = c.chunks[&2].clone();

    m.remove(&MIB4);
    c.mark(MIB4);
    let old = cache.take_before(2, 2).unwrap();
    let retired = remove_obsolete_live_chunks(&mut c);
    assert_eq!(retired.len(), 1);
    assert!(c.dirty.contains(&1));
    assert!(remove_obsolete_live_chunks(&mut c).is_empty());
    drop((old, retired));
    assert_eq!(weak.strong_count(), 1);
    drop(reader);
    assert!(weak.upgrade().is_none());

    let fresh = Arc::new(live_chunked_in(&mut c, &m, &mut let_go, collect));
    assert_eq!(fresh.table, flat(&m).0);
    assert!(Arc::ptr_eq(&unchanged, &c.chunks[&2]));
    cache.put(2, None, fresh);
    assert!(cache.take_before(2, 2).is_none(), "a rebuilt table survives pruning");
}

#[test]
fn live_chunks_remake_only_marked_and_volatile_buckets() {
    let mut c = LiveChunks::new();
    let mut m: BTreeMap<u64, Fake> = BTreeMap::new();
    m.insert(MIB4, (1, false));
    m.insert(MIB4 + 0x1000, (2, false));
    m.insert(3 * MIB4, (3, true));
    let mut let_go = Vec::new();
    let first = live_chunked_in(&mut c, &m, &mut let_go, collect);
    assert!(c.primed);
    assert_eq!((first.table.clone(), first.scoped), flat(&m));
    assert_eq!(c.chunks.keys().copied().collect::<Vec<_>>(), [1], "a volatile bucket is never kept");
    assert_eq!(c.volatile.iter().copied().collect::<Vec<_>>(), [3]);
    assert_eq!(first.holds.chunks.len(), 2);

    // An unmarked change of a kept bucket is not read: it is kept.
    m.insert(MIB4, (100, false));
    let kept = live_chunked_in(&mut c, &m, &mut let_go, collect);
    assert_eq!(kept.table[..2], [MIB4, 1]);
    // Marked: the bucket's part goes at once and is made again.
    c.mark(MIB4);
    assert!(c.chunks.is_empty() && c.evicted.len() == 1);
    let marked = live_chunked_in(&mut c, &m, &mut let_go, collect);
    assert!(c.evicted.is_empty(), "evicted parts go to the caller to drop unlocked");
    assert_eq!(let_go.len(), 1);
    assert_eq!((marked.table, marked.scoped), flat(&m));

    // A volatile bucket that no longer differs by list is kept again.
    m.insert(3 * MIB4, (3, false));
    let settled = live_chunked_in(&mut c, &m, &mut let_go, collect);
    assert!(!settled.scoped && c.volatile.is_empty());
    assert_eq!(c.chunks.keys().copied().collect::<Vec<_>>(), [1, 3]);
    // A bucket left without names is forgotten.
    m.remove(&(3 * MIB4));
    c.mark(3 * MIB4);
    let emptied = live_chunked_in(&mut c, &m, &mut let_go, collect);
    assert_eq!(c.chunks.keys().copied().collect::<Vec<_>>(), [1]);
    assert_eq!((emptied.table, emptied.scoped), flat(&m));
    // A reset forgets everything; the next read is whole.
    assert_eq!(c.reset().len(), 1);
    assert!(!c.primed);
    m.insert(MIB4 + 0x2000, (5, false));
    assert_eq!(live_chunked_in(&mut c, &m, &mut let_go, collect).table, flat(&m).0);
}

#[test]
fn marked_chunked_reads_equal_the_flat_read_after_any_changes() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = move |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    let mut c = LiveChunks::new();
    let mut m: BTreeMap<u64, Fake> = BTreeMap::new();
    let mut let_go = Vec::new();
    for step in 0..2000 {
        let at = next(6) * MIB4 + next(32) * 0x2_0000;
        match next(4) {
            0 => {
                m.remove(&at);
            }
            1 => {
                m.insert(at, (step, next(8) == 0));
            }
            _ => {
                if let Some(e) = m.get_mut(&at) {
                    e.0 = step;
                }
            }
        }
        // Every change is said ([`bottoms_changed`]).
        c.mark(at);
        if next(3) == 0 {
            let read = live_chunked_in(&mut c, &m, &mut let_go, collect);
            let (table, scoped) = flat(&m);
            assert_eq!(read.table, table, "step {step}");
            assert_eq!(read.offsets.len() * 2, table.len());
            assert_eq!(read.scoped, scoped, "step {step}");
            assert!(read.table.chunks_exact(2).map(|p| p[0]).is_sorted(), "names in order");
        }
        if next(500) == 0 {
            let_go.extend(c.reset());
        }
    }
}

#[test]
fn assembled_parts_interleave_kept_and_volatile_buckets_in_order() {
    let chunk = |name: u64| {
        Arc::new(LiveChunk { table: vec![name, 1], offsets: vec![0], holds: Arc::new(Holds::default()) })
    };
    let kept: BTreeMap<u64, Arc<LiveChunk>> = [(0, chunk(0x10)), (2, chunk(2 * MIB4)), (5, chunk(5 * MIB4))].into();
    let fresh = |name: u64| LivePart { table: vec![name, 2], offsets: vec![0], scoped: true, ..LivePart::default() };
    let out = assemble_parts(&kept, vec![(1, fresh(MIB4)), (3, fresh(3 * MIB4)), (9, fresh(9 * MIB4))]);
    let names: Vec<u64> = out.table.chunks_exact(2).map(|p| p[0]).collect();
    assert_eq!(names, [0x10, MIB4, 2 * MIB4, 3 * MIB4, 5 * MIB4, 9 * MIB4]);
    assert!(out.scoped);
    assert_eq!(out.holds.chunks.len(), 6);
    assert!(!assemble_parts(&kept, Vec::new()).scoped);
}
