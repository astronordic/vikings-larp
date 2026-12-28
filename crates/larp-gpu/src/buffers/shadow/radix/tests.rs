use super::*;
use std::collections::BTreeMap;
use std::sync::Barrier;

#[derive(Debug, PartialEq, Eq)]
struct TestPayload {
    id: u64,
    start: u64,
    end: u64,
}

struct Harness {
    radix: Box<BufferRadix<TestPayload>>,
    state: RwLock<(BTreeMap<(u64, usize), (u64, RadixHandle, Option<Arc<TestPayload>>, bool)>, RadixWriter)>,
}

impl Harness {
    fn new() -> Self {
        Self {
            radix: Box::new(BufferRadix::new()),
            state: RwLock::new((BTreeMap::new(), RadixWriter::new())),
        }
    }

    fn insert(&self, resource: usize, start: u64, len: u64, payload: Option<Arc<TestPayload>>, fed_kept: bool) {
        let end = start.saturating_add(len);
        let mut old_shadows = Vec::new();
        {
            let mut guard = self.state.write().unwrap();
            self.radix.begin_write();
            let (map, writer) = &mut *guard;
            if let Some((_, old_handle, old_shadow, _)) = map.remove(&(start, resource)) {
                old_shadows.extend(writer.remove(&self.radix, old_handle));
                old_shadows.extend(old_shadow);
            }
            let handle = writer.insert(&self.radix, start, end, resource, false, payload.clone(), fed_kept);
            map.insert((start, resource), (end, handle, payload, fed_kept));
            self.radix.end_write();
        }
        drop(old_shadows);
    }

    fn set_shadow(&self, resource: usize, start: u64, payload: Arc<TestPayload>, fed_kept: bool) {
        let old = {
            let mut guard = self.state.write().unwrap();
            self.radix.begin_write();
            let (map, writer) = &mut *guard;
            let mut old = Vec::new();
            if let Some((_, handle, slot, fk)) = map.get_mut(&(start, resource)) {
                old.extend(writer.set_shadow(&self.radix, handle, payload.clone(), fed_kept));
                old.extend(slot.replace(payload));
                *fk = fed_kept;
            }
            self.radix.end_write();
            old
        };
        drop(old);
    }

    fn remove(&self, resource: usize, start: u64) -> Option<Arc<TestPayload>> {
        let (removed, slot_shadow) = {
            let mut guard = self.state.write().unwrap();
            self.radix.begin_write();
            let (map, writer) = &mut *guard;
            let res = if let Some((_, handle, shadow, _)) = map.remove(&(start, resource)) {
                let s2 = writer.remove(&self.radix, handle);
                (shadow, s2)
            } else {
                (None, None)
            };
            self.radix.end_write();
            res
        };
        drop(slot_shadow);
        removed
    }

    /// Reference `BTreeMap` lookup matching `shadow::holding_entry` semantics.
    fn reference_lookup(&self, address: u64, end: u64) -> Option<Option<Arc<TestPayload>>> {
        let guard = self.state.read().unwrap();
        let (map, _) = &*guard;
        map.range(..=(address, usize::MAX))
            .rev()
            .find(|(_, (e_end, ..))| *e_end >= end)
            .map(|(_, (_, _, shadow, _))| shadow.clone())
    }

    fn lookup(&self, tls: &mut TlsCache<TestPayload>, address: u64, end: u64) -> Option<Option<Arc<TestPayload>>> {
        let epoch = self.radix.epoch();
        match self.radix.lookup_with_tls(tls, epoch, address, end) {
            FastLookup::Hit { copy, .. } => Some(Some(copy)),
            FastLookup::Miss => None,
            FastLookup::SlowPath => self.reference_lookup(address, end),
        }
    }
}

#[test]
fn multi_granule_spans_and_leaf_boundary_crossing() {
    let h = Harness::new();
    let mut tls = TlsCache::new();

    // Span crossing the 4 GiB leaf 0 -> leaf 1 boundary (`0xFFFF_0000 .. 0x1_0003_0000`).
    let start = (1u64 << 32) - GRANULE_SIZE;
    let len = 4 * GRANULE_SIZE;
    let p = Arc::new(TestPayload { id: 42, start, end: start + len });
    h.insert(1, start, len, Some(p.clone()), false);

    for (addr, qlen, expect_hit) in [
        (start - 1, 1, false),
        (start, 1, true),
        (start, len, true),
        (start + GRANULE_SIZE - 16, 64, true), // crosses 4 GiB leaf boundary
        (1u64 << 32, GRANULE_SIZE, true),      // inside leaf 1
        (start + len - 1, 1, true),
        (start + len - 1, 2, false),           // extends 1 byte past end
        (start + len, 1, false),
    ] {
        let epoch = h.radix.epoch();
        let fast = h.radix.lookup_with_tls(&mut tls, epoch, addr, addr + qlen);
        if expect_hit {
            match fast {
                FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p), "at {addr:#x}+{qlen:#x}"),
                _ => panic!("expected fast Hit at {addr:#x}+{qlen:#x}"),
            }
        } else {
            assert!(matches!(fast, FastLookup::Miss), "expected fast Miss at {addr:#x}+{qlen:#x}");
        }
    }

    // Unregistering leaves all 4 granules across both leaves empty.
    h.remove(1, start);
    for off in [0, GRANULE_SIZE, 2 * GRANULE_SIZE, 3 * GRANULE_SIZE] {
        let epoch = h.radix.epoch();
        assert!(matches!(
            h.radix.lookup_with_tls(&mut tls, epoch, start + off, start + off + 1),
            FastLookup::Miss
        ));
    }
}

#[test]
fn sub_64k_split_overlap_nested_duplicate_start_and_spill_fallback() {
    let h = Harness::new();
    let mut tls = TlsCache::new();
    let base = 0x2000_0000u64;

    // Outer buffer [base, base + 256 KiB)
    let outer = Arc::new(TestPayload { id: 1, start: base, end: base + 4 * GRANULE_SIZE });
    h.insert(1, base, 4 * GRANULE_SIZE, Some(outer.clone()), false);

    // Inner buffer 1: [base + 0x1000, base + 0x2000), resource = 2
    let inner1 = Arc::new(TestPayload { id: 2, start: base + 0x1000, end: base + 0x2000 });
    h.insert(2, base + 0x1000, 0x1000, Some(inner1.clone()), false);

    // Duplicate start at base + 0x1000 with higher resource = 5, SHORTER end, UNMATERIALIZED (`None`)!
    // Must mask `inner1` for asks ending <= base + 0x1800, while asks ending in (0x1800, 0x2000] fall through to `inner1`!
    h.insert(5, base + 0x1000, 0x0800, None, false);

    // Inner buffer 2 crossing granule 0 -> granule 1 boundary: [base + 0xFFE0, base + 0x1_0040)
    let cross = Arc::new(TestPayload { id: 3, start: base + 0xFFE0, end: base + 0x1_0040 });
    h.insert(3, base + 0xFFE0, 0x60, Some(cross.clone()), false);

    // Force spill beyond SPLIT_INLINE (4): add 6 more tiny buffers in granule 0.
    let mut extras = Vec::new();
    for i in 0..6u64 {
        let s = base + 0x4000 + i * 0x200;
        let p = Arc::new(TestPayload { id: 100 + i, start: s, end: s + 0x100 });
        h.insert(10 + i as usize, s, 0x100, Some(p.clone()), false);
        extras.push((s, p));
    }

    // Verify unmaterialized duplicate-start masking returns SlowPath (never leaks inner1!).
    let epoch = h.radix.epoch();
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, epoch, base + 0x1000, base + 0x1400), FastLookup::SlowPath));
    assert!(h.lookup(&mut tls, base + 0x1000, base + 0x1400).unwrap().is_none());

    // Ask extending past unmaterialized shorter entry (0x1800) hits `inner1` (ends 0x2000) directly via fast path!
    match h.radix.lookup_with_tls(&mut tls, epoch, base + 0x1000, base + 0x1900) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &inner1)),
        _ => panic!("expected fast Hit on inner1"),
    }

    // Ask extending past `inner1` (0x2000) falls through to `outer` directly via fast path!
    match h.radix.lookup_with_tls(&mut tls, epoch, base + 0x1000, base + 0x3000) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
        _ => panic!("expected fast Hit on outer"),
    }

    // Boundary-crossing tiny buffer in both granule 0 and granule 1.
    for (a, b) in [(base + 0xFFE0, base + 0x1_0020), (base + 0x1_0000, base + 0x1_0040)] {
        match h.radix.lookup_with_tls(&mut tls, epoch, a, b) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &cross)),
            _ => panic!("expected fast Hit on boundary-crossing buffer at {a:#x}..{b:#x}"),
        }
    }
    // Extending 1 byte past `cross` falls back to `outer`.
    match h.radix.lookup_with_tls(&mut tls, epoch, base + 0x1_0000, base + 0x1_0041) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
        _ => panic!("expected fallback to outer past cross end"),
    }

    // Spilled (>4) split entries all resolve accurately; gaps between them hit `outer`.
    for (s, p) in &extras {
        match h.radix.lookup_with_tls(&mut tls, epoch, *s, *s + 0x100) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, p)),
            _ => panic!("expected fast Hit on spilled entry at {s:#x}"),
        }
        match h.radix.lookup_with_tls(&mut tls, epoch, *s + 0x100, *s + 0x180) {
            FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
            _ => panic!("expected outer in gap at {:#x}", *s + 0x100),
        }
    }

    // Remove all inner/spilled entries and verify split collapses cleanly back to DIRECT (`outer`) then EMPTY!
    h.remove(5, base + 0x1000);
    h.remove(2, base + 0x1000);
    h.remove(3, base + 0xFFE0);
    for (i, (s, _)) in extras.iter().enumerate() {
        h.remove(10 + i, *s);
    }
    let epoch2 = h.radix.epoch();
    match h.radix.lookup_with_tls(&mut tls, epoch2, base + 0x1000, base + 0x1400) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
        _ => panic!("expected outer after collapsing split back to direct"),
    }
    h.remove(1, base);
    let epoch3 = h.radix.epoch();
    assert!(matches!(
        h.radix.lookup_with_tls(&mut tls, epoch3, base + 0x1000, base + 0x1400),
        FastLookup::Miss
    ));
}

#[test]
fn unmap_reinsert_same_leaf_invalidates_epoch_and_does_not_pin_retired_arc() {
    let h = Harness::new();
    let mut tls = TlsCache::new();
    let addr = 0x5000_0000u64;

    let p1 = Arc::new(TestPayload { id: 1, start: addr, end: addr + GRANULE_SIZE });
    let weak_p1 = Arc::downgrade(&p1);
    h.insert(1, addr, GRANULE_SIZE, Some(p1), false);
    let ep1 = h.radix.epoch();

    // Prime TLS cache.
    match h.radix.lookup_with_tls(&mut tls, ep1, addr, addr + 64) {
        FastLookup::Hit { copy, .. } => assert_eq!(copy.id, 1),
        _ => panic!("expected Hit for p1"),
    }
    // TLS cache stores Weak<T> only, so strong count is solely owned by Harness.
    assert_eq!(weak_p1.strong_count(), 2); // map + slot_shards

    // Remove p1 -> strong count must drop to 0 IMMEDIATELY even while TLS still holds its Weak!
    let dropped = h.remove(1, addr);
    drop(dropped);
    assert_eq!(weak_p1.strong_count(), 0, "TLS cache must never pin retired Arc<Shadow>");
    let ep2 = h.radix.epoch();
    assert!(ep2 > ep1, "unmap inside same allocated leaf must advance monotonic epoch");

    // Reinsert a brand-new payload at the EXACT SAME address in the SAME leaf (the exact
    // scenario v2's buggy active_leaf_count() missed!).
    let p2 = Arc::new(TestPayload { id: 2, start: addr, end: addr + GRANULE_SIZE });
    h.insert(1, addr, GRANULE_SIZE, Some(p2.clone()), false);
    let ep3 = h.radix.epoch();
    assert!(ep3 > ep2, "reinsert inside same allocated leaf must advance monotonic epoch");

    match h.radix.lookup_with_tls(&mut tls, ep3, addr, addr + 64) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p2), "must observe p2, never stale p1"),
        _ => panic!("expected Hit for p2"),
    }

    // Replace payload in-place via set_shadow -> epoch & slot_gen must both advance!
    let p3 = Arc::new(TestPayload { id: 3, start: addr, end: addr + GRANULE_SIZE });
    h.set_shadow(1, addr, p3.clone(), false);
    let ep4 = h.radix.epoch();
    assert!(ep4 > ep3);
    match h.radix.lookup_with_tls(&mut tls, ep4, addr, addr + 64) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p3), "must observe replaced p3"),
        _ => panic!("expected Hit for p3"),
    }
}

#[test]
fn boundary_vas_aperture_straddle_high_va_zero_len_and_giant_overflow() {
    let h = Harness::new();
    let mut tls = TlsCache::new();

    // 1. Address 0..0x10000 (first granule).
    let p_zero = Arc::new(TestPayload { id: 1, start: 0, end: 0x1000 });
    h.insert(1, 0, 0x1000, Some(p_zero.clone()), false);
    let ep = h.radix.epoch();
    match h.radix.lookup_with_tls(&mut tls, ep, 0, 1) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p_zero)),
        _ => panic!("expected Hit at VA 0"),
    }
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, 0x1000, 0x1001), FastLookup::Miss));

    // 2. Last granule of leaf 255 straddling APERTURE_END (1 TiB).
    let straddle_start = APERTURE_END - GRANULE_SIZE;
    let straddle_len = 2 * GRANULE_SIZE;
    let p_straddle = Arc::new(TestPayload { id: 2, start: straddle_start, end: straddle_start + straddle_len });
    h.insert(2, straddle_start, straddle_len, Some(p_straddle.clone()), false);
    let ep = h.radix.epoch();
    // Ask starting below 1 TiB and extending above 1 TiB hits radix DIRECT cell!
    match h.radix.lookup_with_tls(&mut tls, ep, straddle_start + 0x8000, APERTURE_END + 0x8000) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &p_straddle)),
        _ => panic!("expected Hit straddling APERTURE_END"),
    }
    // Ask starting >= 1 TiB falls back cleanly to SlowPath -> reference BTreeMap finds it.
    assert!(matches!(
        h.radix.lookup_with_tls(&mut tls, ep, APERTURE_END, APERTURE_END + 64),
        FastLookup::SlowPath
    ));
    assert!(Arc::ptr_eq(&h.lookup(&mut tls, APERTURE_END, APERTURE_END + 64).unwrap().unwrap(), &p_straddle));

    // 3. Pure high VA >= 1 TiB (e.g. 47-bit Windows user space 0x7e00_0000_0000) does NOT disable radix for < 1 TiB!
    let high_va = 0x7e00_0000_0000u64;
    let p_high = Arc::new(TestPayload { id: 3, start: high_va, end: high_va + 0x4000 });
    h.insert(3, high_va, 0x4000, Some(p_high.clone()), false);
    assert_eq!(h.radix.header.overflow_entries.load(Ordering::Acquire), 0);
    let ep = h.radix.epoch();
    // Low VA still hits fast path while high VA is registered.
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, 0, 1), FastLookup::Hit { .. }));
    assert!(Arc::ptr_eq(&h.lookup(&mut tls, high_va + 16, high_va + 32).unwrap().unwrap(), &p_high));

    // 4. Zero-length entry is safely unindexed and never holds a non-empty ask.
    h.insert(4, 0x10_0000, 0, None, false);
    let ep = h.radix.epoch();
    assert!(matches!(
        h.radix.lookup_with_tls(&mut tls, ep, 0x10_0000, 0x10_0001),
        FastLookup::Miss
    ));
    h.remove(4, 0x10_0000);

    // 5. Giant span (> 16 GiB) activates overflow_entries cleanly and restores fast path upon removal.
    let giant_len = (MAX_RADIX_SPAN_GRANULES + 16) * GRANULE_SIZE;
    let p_giant = Arc::new(TestPayload { id: 5, start: 0x1_0000_0000, end: 0x1_0000_0000 + giant_len });
    h.insert(5, 0x1_0000_0000, giant_len, Some(p_giant.clone()), false);
    assert_eq!(h.radix.header.overflow_entries.load(Ordering::Acquire), 1);
    let ep = h.radix.epoch();
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, 0, 1), FastLookup::SlowPath));
    assert!(Arc::ptr_eq(
        &h.lookup(&mut tls, 0x2_0000_0000, 0x2_0000_0100).unwrap().unwrap(),
        &p_giant
    ));
    h.remove(5, 0x1_0000_0000);
    assert_eq!(h.radix.header.overflow_entries.load(Ordering::Acquire), 0);
    let ep = h.radix.epoch();
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, 0, 1), FastLookup::Hit { .. }));
}

#[test]
fn concurrent_readers_and_writers_preserve_linearizable_invariants() {
    let h = Arc::new(Harness::new());
    let base = 0x3000_0000u64;
    // Pre-install a permanent outer buffer so split/direct transitions happen continuously.
    let outer = Arc::new(TestPayload { id: 999, start: base, end: base + 16 * GRANULE_SIZE });
    h.insert(1, base, 16 * GRANULE_SIZE, Some(outer.clone()), false);

    const READERS: usize = 6;
    const WRITERS: usize = 2;
    let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let start_barrier = Arc::new(Barrier::new(READERS + WRITERS));

    std::thread::scope(|scope| {
        let mut readers = Vec::new();
        for tid in 0..READERS {
            let h = h.clone();
            let done = done.clone();
            let start_barrier = start_barrier.clone();
            readers.push(scope.spawn(move || {
                let mut tls = TlsCache::new();
                let mut seed = 0x9E37_79B9_7F4A_7C15u64 ^ (tid as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                let mut next = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                };
                start_barrier.wait();
                let mut checks = 0u64;
                while !done.load(Ordering::Acquire) || checks < 2_000 {
                    let off = (next() % (18 * GRANULE_SIZE)) & !15;
                    let len = 1 + (next() % 0x2000);
                    let addr = base + off;
                    let end = addr + len;
                    if let Some(Some(copy)) = h.lookup(&mut tls, addr, end) {
                        assert!(
                            copy.start <= addr && end <= copy.end,
                            "torn/invalid payload {:?} for [{addr:#x}, {end:#x})",
                            copy
                        );
                    }
                    let ep = h.radix.epoch();
                    let _ = h.radix.check_held_with_tls(&mut tls, ep, addr, end);
                    checks += 1;
                }
            }));
        }

        let mut writers = Vec::new();
        for wid in 0..WRITERS {
            let h = h.clone();
            let start_barrier = start_barrier.clone();
            writers.push(scope.spawn(move || {
                let mut seed = 0xD1B5_4A32_D192_ED03u64 ^ (wid as u64 + 1).wrapping_mul(0x94D0_49BB_1331_11EB);
                let mut next = || {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                };
                let res_base = 100 + wid * 64;
                let mut live: Vec<(usize, u64)> = Vec::new();
                start_barrier.wait();
                for step in 0..600u64 {
                    let op = next() % 4;
                    if (op == 0 || live.is_empty()) && live.len() < 16 {
                        let res = res_base + (next() as usize % 32);
                        let off = (next() % (17 * GRANULE_SIZE)) & !0xFF;
                        let len = 0x100 + (next() % (3 * GRANULE_SIZE));
                        let start = base + off;
                        let mat = (next() & 1) == 0;
                        let payload = mat.then(|| {
                            Arc::new(TestPayload { id: step * 10 + wid as u64, start, end: start + len })
                        });
                        h.insert(res, start, len, payload, false);
                        if !live.contains(&(res, start)) {
                            live.push((res, start));
                        }
                    } else if op == 1 {
                        let idx = (next() as usize) % live.len();
                        let (res, start) = live[idx];
                        // Read authoritative end so TestPayload.end matches stored end.
                        let end = {
                            let g = h.state.read().unwrap();
                            g.0.get(&(start, res)).map(|(e, ..)| *e)
                        };
                        if let Some(end) = end {
                            let p = Arc::new(TestPayload { id: 100_000 + step, start, end });
                            h.set_shadow(res, start, p, false);
                        }
                    } else {
                        let idx = (next() as usize) % live.len();
                        let (res, start) = live.swap_remove(idx);
                        h.remove(res, start);
                    }
                }
                for (res, start) in live {
                    h.remove(res, start);
                }
            }));
        }

        for w in writers {
            w.join().unwrap();
        }
        done.store(true, Ordering::Release);
        for r in readers {
            r.join().unwrap();
        }
    });

    // After all writers settle, only `outer` remains and matches reference everywhere.
    let mut tls = TlsCache::new();
    for g in 0..18u64 {
        let addr = base + g * GRANULE_SIZE + 0x100;
        let got = h.lookup(&mut tls, addr, addr + 0x200);
        let want = h.reference_lookup(addr, addr + 0x200);
        assert_eq!(got, want, "post-stress mismatch at granule {g}");
    }
}

#[test]
fn differential_fuzz_matches_btreemap_exactly() {
    let h = Harness::new();
    let mut tls = TlsCache::new();
    let base = 0x8000_0000u64;
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut live: Vec<(usize, u64, u64)> = Vec::new();

    for step in 0..500u64 {
        match next() % 5 {
            0 | 1 if live.len() < 40 => {
                let res = 1 + (next() as usize % 64);
                let off = (next() % (8 * GRANULE_SIZE)) & !0xFF;
                let len = if next() % 5 == 0 {
                    (1 + next() % 4) * GRANULE_SIZE
                } else {
                    0x100 + (next() % 0x4000)
                };
                let start = base + off;
                let mat = next() % 3 != 0;
                let payload = mat.then(|| Arc::new(TestPayload { id: step, start, end: start + len }));
                h.insert(res, start, len, payload, false);
                live.retain(|&(r, s, _)| !(r == res && s == start));
                live.push((res, start, start + len));
            }
            2 if !live.is_empty() => {
                let idx = (next() as usize) % live.len();
                let (res, start, end) = live[idx];
                h.set_shadow(res, start, Arc::new(TestPayload { id: 10_000 + step, start, end }), false);
            }
            3 if !live.is_empty() => {
                let idx = (next() as usize) % live.len();
                let (res, start, _) = live.swap_remove(idx);
                h.remove(res, start);
            }
            _ => {}
        }

        // Probe 16 random addresses & ranges and assert exact parity with BTreeMap.
        let ep = h.radix.epoch();
        for _ in 0..16 {
            let off = (next() % (10 * GRANULE_SIZE)) & !0xF;
            let len = 1 + (next() % 0x8000);
            let addr = base + off;
            let end = addr + len;
            let got = h.lookup(&mut tls, addr, end);
            let want = h.reference_lookup(addr, end);
            assert_eq!(got, want, "step {step} addr={addr:#x}..{end:#x}");

            let held_fast = h.radix.check_held_with_tls(&mut tls, ep, addr, end);
            if matches!(held_fast, FastViewExtent::Held) {
                assert!(want.is_some(), "check_held_with_tls false positive at {addr:#x}..{end:#x}");
            }
            if matches!(held_fast, FastViewExtent::EmptyGranule) {
                assert!(want.is_none(), "check_held_with_tls EmptyGranule false negative at {addr:#x}..{end:#x}");
            }
        }
    }
}

#[test]
fn fed_kept_routes_to_slow_path_and_copies_probe_handles_direct_and_split() {
    let h = Harness::new();
    let mut tls = TlsCache::new();
    let base = 0x4000_0000u64;

    let fed = Arc::new(TestPayload { id: 77, start: base, end: base + 2 * GRANULE_SIZE });
    h.insert(1, base, 2 * GRANULE_SIZE, Some(fed.clone()), true);
    let ep = h.radix.epoch();
    // Direct fed_kept entry must route to SlowPath so KEPT_ANSWERS (Rc<Arc<Shadow>>) is populated.
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep, base + 0x10, base + 0x20), FastLookup::SlowPath));

    // Add non-fed inner buffer in granule 0 -> split cell.
    let inner = Arc::new(TestPayload { id: 88, start: base + 0x100, end: base + 0x200 });
    h.insert(2, base + 0x100, 0x100, Some(inner.clone()), false);
    let ep2 = h.radix.epoch();
    // Inside inner -> fast Hit on inner.
    match h.radix.lookup_with_tls(&mut tls, ep2, base + 0x100, base + 0x180) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &inner)),
        _ => panic!("expected fast Hit on non-fed inner buffer inside fed split granule"),
    }
    // Outside inner -> fed_kept outer routes to SlowPath.
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep2, base + 0x300, base + 0x320), FastLookup::SlowPath));
}

#[test]
fn outer_buffer_behind_more_than_64_inner_buffers_agrees_across_all_paths() {
    let h = Harness::new();
    let mut tls = TlsCache::new();
    let base = 0x6000_0000u64;
    let outer_len = 8 * GRANULE_SIZE;

    // Register outer buffer P initially UNMATERIALIZED, then 80 small inner buffers
    // between P.start and a gap X in granule 4 (`base + 4 * GRANULE_SIZE + 0x400`).
    h.insert(1, base, outer_len, None, false);
    for i in 0..80u64 {
        let s = base + 0x1000 + i * 0x800;
        let p = Arc::new(TestPayload { id: 1000 + i, start: s, end: s + 0x400 });
        h.insert(10 + i as usize, s, 0x400, Some(p), false);
    }
    let gap = base + 4 * GRANULE_SIZE + 0x400;
    let gap_end = gap + 0x100;

    // Before P is materialized: fast path routes to SlowPath, locked radix lookup
    // AND unbounded reference lookup BOTH find P (key = (base, 1)) — zero .take(64) drop!
    let ep1 = h.radix.epoch();
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep1, gap, gap_end), FastLookup::SlowPath));
    assert!(matches!(h.radix.check_held_with_tls(&mut tls, ep1, gap, gap_end), FastViewExtent::Held));
    {
        let _g = h.state.read().unwrap();
        let locked = h.radix.holding_locked(gap, gap_end).unwrap().expect("outer P must be found");
        assert_eq!(locked.key, (base, 1));
        assert!(locked.min_from <= gap);
    }
    assert!(h.reference_lookup(gap, gap_end).unwrap().is_none());

    // Materialize P: fast lookup, locked lookup and check_held all agree on P.
    let outer = Arc::new(TestPayload { id: 42, start: base, end: base + outer_len });
    h.set_shadow(1, base, outer.clone(), false);
    let ep2 = h.radix.epoch();
    match h.radix.lookup_with_tls(&mut tls, ep2, gap, gap_end) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &outer)),
        _ => panic!("expected fast Hit on outer P behind >64 inner buffers"),
    }
    assert!(matches!(h.radix.check_held_with_tls(&mut tls, ep2, gap, gap_end), FastViewExtent::Held));
    {
        let _g = h.state.read().unwrap();
        let locked = h.radix.holding_locked(gap, gap_end).unwrap().expect("outer P must be found");
        assert_eq!(locked.key, (base, 1));
    }
    assert!(Arc::ptr_eq(&h.reference_lookup(gap, gap_end).unwrap().unwrap(), &outer));
}

#[test]
fn clear_shadow_drops_strong_ref_and_routes_readers_to_slow_path() {
    let h = Harness::new();
    let base = 0x0000_3000_0000u64;
    let len = 4 * GRANULE_SIZE;
    let payload = Arc::new(TestPayload { id: 77, start: base, end: base + len });
    h.insert(1, base, base + len, Some(payload.clone()), false);

    let mut tls = TlsCache::new();
    let ep1 = h.radix.epoch();
    match h.radix.lookup_with_tls(&mut tls, ep1, base, base + 64) {
        FastLookup::Hit { copy, .. } => assert!(Arc::ptr_eq(&copy, &payload)),
        _ => panic!("expected Hit before clear_shadow"),
    }

    // Clear materialized shadow while keeping entry registered.
    let (old_entry, old_radix) = {
        let mut guard = h.state.write().unwrap();
        h.radix.begin_write();
        let (map, writer) = &mut *guard;
        let entry = map.get_mut(&(base, 1)).unwrap();
        assert!(entry.1.has_shadow());
        let old_r = writer.clear_shadow(&h.radix, &mut entry.1);
        let old_e = entry.2.take();
        h.radix.end_write();
        (old_e, old_r)
    };
    assert!(old_entry.is_some() && old_radix.is_some());
    drop(old_entry);
    drop(old_radix);
    assert_eq!(Arc::strong_count(&payload), 1, "only test local Arc remains after clear_shadow");

    // Readers now route to SlowPath (remake) instead of returning stale Hit.
    let ep2 = h.radix.epoch();
    assert!(matches!(h.radix.lookup_with_tls(&mut tls, ep2, base, base + 64), FastLookup::SlowPath));
}
