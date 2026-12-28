use super::*;

// Ownership only. These leases are never dereferenced or submitted.
fn lease() -> Arc<HostLease> {
    Arc::new(HostLease { host: None, ran: false.into() })
}

#[test]
fn repeats_mark_a_different_host_and_reset_consumes_the_spare_once() {
    let mut list = Recorded { host: Some(lease()), ..Recorded::default() };
    assert!(!list.clear_recording());
    list.borrowed = true;
    list.earlier.push(Part { waits: Vec::new(), host: lease() });
    let spare = lease();
    let (original, earlier) = list.take_hosts(spare.clone()).unwrap();
    assert!(list.taken && list.spare);
    assert_eq!(list.pins.len(), 2);
    assert!(Arc::ptr_eq(&list.pins[0], &earlier[0].host));
    assert!(Arc::ptr_eq(&list.pins[1], &original));
    for _ in 0..3 {
        let repeat = lease();
        let (marked, parts) = list.take_hosts(repeat.clone()).unwrap();
        assert!(Arc::ptr_eq(&marked, &repeat));
        assert!(parts.is_empty());
        assert!(Arc::ptr_eq(list.host.as_ref().unwrap(), &spare));
        assert_eq!(list.pins.len(), 2);
    }
    assert!(list.clear_recording());
    assert!(list.pins.is_empty() && !list.taken && !list.borrowed);
    assert!(!list.clear_recording());
}

#[test]
fn a_detached_draw_state_moves_by_pointer() {
    let mut list = Recorded::default();
    let before = &raw const *list.state;
    let (_, state) = list.take_payload();
    assert!(std::ptr::eq(before, &raw const *state));
    // The list goes on with a state of its own.
    assert!(!std::ptr::eq(before, &raw const *list.state));
    assert_eq!(size_of_val(&state), size_of::<usize>());
    // What made the copies worth avoiding.
    assert!(size_of::<crate::draw::State>() > 4096);
    assert!(size_of::<HostLease>() <= 2 * size_of::<usize>());
}

#[test]
fn only_an_unused_spare_state_skips_the_clear_at_reset() {
    let mut list = Recorded::default();
    // A state never cleared for the pool is cleared by its first reset.
    assert!(!list.state.clean);
    list.state.reset(8 as This);
    let (_, used) = list.take_payload();
    assert!(list.state.clean);
    drop(used);
    // Looking leaves the mark, and any mutable use takes it.
    assert!(!list.state.hudless_candidate);
    list.clear_recording();
    assert!(list.state.clean);
    list.state.tables_done();
    assert!(!list.state.clean);
    // So does a call on the closed list, which D3D12 does not allow.
    list.take_payload();
    list.state.set_quad_mask(0x1234);
    assert!(!list.state.clean);
}

/// What a hand-over costs with the states and hosts moved by value, as
/// they were, and by pointer, and what the second clear costs.
#[test]
#[ignore = "a measurement: run with --release --nocapture"]
fn hand_over_cost() {
    use crate::draw::State;
    use std::hint::black_box;
    const LISTS: usize = 208;
    const HOST: usize = size_of::<crate::host::HostList>();
    println!("State {} bytes, HostList {HOST} bytes", size_of::<State>());
    // Boxed or not, every list's state is one of its own, not in cache.
    let mut cold = vec![0u8; 64 << 20];
    let mut chill = || cold.iter_mut().step_by(64).for_each(|b| *b = b.wrapping_add(1));
    let per_list = |t: std::time::Duration| t.as_nanos() as f64 / LISTS as f64;
    let cleared = || {
        let mut state = Box::<State>::default();
        state.clear();
        state
    };
    for round in 0..4 {
        let mut titles: Vec<State> = (0..LISTS).map(|_| *cleared()).collect();
        let mut pool: Vec<Payload2> = (0..LISTS).map(|_| (Vec::new(), *cleared())).collect();
        type Payload2 = (Vec<Vec<u8>>, State);
        type Taken2 = (Vec<Vec<u8>>, Option<State>);
        #[inline(never)]
        fn pop(pool: &mut Vec<Payload2>) -> Payload2 {
            pool.pop().unwrap()
        }
        #[inline(never)]
        fn take(pool: &mut Vec<Payload2>, title: &mut State) -> Option<Payload2> {
            let (uploads, state) = pop(pool);
            Some((uploads, std::mem::replace(title, state)))
        }
        chill();
        let at = std::time::Instant::now();
        let mut taken: Vec<Taken2> = Vec::new();
        for title in &mut titles {
            let (uploads, state) = black_box(take(&mut pool, title)).unwrap();
            taken.push((uploads, Some(state)));
        }
        let by_value = per_list(at.elapsed());
        black_box(&taken);

        let mut titles: Vec<Box<State>> = (0..LISTS).map(|_| cleared()).collect();
        let mut pool: Vec<Payload> = (0..LISTS).map(|_| (Vec::new(), cleared())).collect();
        chill();
        let at = std::time::Instant::now();
        let mut taken: Vec<(Vec<Vec<u8>>, Option<Box<State>>)> = Vec::with_capacity(LISTS);
        for title in &mut titles {
            let (uploads, state) = black_box(pool.pop()).unwrap();
            taken.push((uploads, Some(std::mem::replace(title, state))));
        }
        let by_pointer = per_list(at.elapsed());
        black_box(&taken);

        chill();
        let at = std::time::Instant::now();
        for title in &mut titles {
            black_box(title).clear();
        }
        let clear = per_list(at.elapsed());

        // A host list out of the idle pool, into its lease and an Arc.
        let mut idle: Vec<[u8; HOST]> = vec![[1; HOST]; LISTS];
        chill();
        let at = std::time::Instant::now();
        let leases: Vec<_> = (0..LISTS).map(|_| Arc::new(black_box(idle.pop()))).collect();
        let host_by_value = per_list(at.elapsed());
        black_box(&leases);
        let mut idle: Vec<Box<[u8; HOST]>> = (0..LISTS).map(|_| Box::new([1; HOST])).collect();
        chill();
        let at = std::time::Instant::now();
        let leases: Vec<_> = (0..LISTS).map(|_| Arc::new(black_box(idle.pop()))).collect();
        let host_by_pointer = per_list(at.elapsed());
        black_box(&leases);
        println!(
            "round {round}: ns a list: state by value {by_value:.0}, by pointer {by_pointer:.0}, second clear \
             {clear:.0}; host by value {host_by_value:.0}, by pointer {host_by_pointer:.0}"
        );
    }
}

#[test]
fn reset_keeps_small_metadata_and_releases_oversized_allocations() {
    let mut list = Recorded::default();
    let capacities = |list: &Recorded| {
        [list.uploads.capacity(), list.earlier.capacity(), list.gate.capacity(), list.pins.capacity()]
    };
    let wait = ValueWait { address: 8, comparison: 3, reference: 1, mask: None };
    list.uploads.push(vec![1]);
    list.earlier.push(Part { waits: vec![wait], host: lease() });
    list.gate.push(wait);
    list.pins.push(lease());
    let hot = capacities(&list);
    assert!(!list.earlier.spilled());
    list.clear_recording();
    assert!(list.uploads.is_empty() && list.earlier.is_empty() && list.pins.is_empty());
    assert!(take_waits(&mut list.gate).is_empty());
    assert_eq!(capacities(&list), hot);
    list.gate.push(wait);
    assert_eq!(take_waits(&mut list.gate)[0].address, wait.address);
    assert!(list.gate.is_empty());

    list.uploads.reserve(RECORDING_KEEP_BYTES / size_of::<Vec<u8>>() + 1);
    list.earlier.reserve(RECORDING_KEEP_BYTES / size_of::<Part>() + 1);
    list.gate.reserve(RECORDING_KEEP_BYTES / size_of::<ValueWait>() + 1);
    list.pins.reserve(RECORDING_KEEP_BYTES / size_of::<Arc<HostLease>>() + 1);
    list.clear_recording();
    assert_eq!(capacities(&list), [0, Earlier::new().capacity(), 0, 0]);
}

#[test]
fn indirect_alias_uses_one_lookup_and_checks_both_ranges() {
    let mut data = [0u8; 32];
    let args = data.as_ptr().cast();
    let separate = data[16..].as_ptr().cast();
    let base = data.as_ptr() as u64;
    for (count, count_offset, lookups, valid) in [
        (args, 28, 1, true),
        (args, 32, 1, false),
        (args, 1, 1, false),
        (separate, 0, 2, true),
        (std::ptr::null(), 1, 1, true),
    ] {
        let mut calls = 0;
        let (source, counter) = indirect_buffers(args, 4, count, count_offset, |resource| {
            calls += 1;
            let start = if resource == args { 0 } else { 16 };
            Some((data[start..].as_mut_ptr(), (32 - start) as u64))
        });
        assert_eq!(calls, lookups);
        let records = crate::indirect::records((2, 12, 2), source.unwrap(), counter);
        assert_eq!(records.is_some(), valid);
        if let Some(records) = records {
            assert_eq!(records.address, base + 4);
            assert_eq!(records.counter, (!count.is_null()).then_some(count as u64 + count_offset));
        }
    }
}

/// What handing a list over costs the thread that submits it, and giving
/// it back the thread that lands it, for a frame's lists. Run with
/// `cargo test -p larp-gpu --release --lib -- --ignored --nocapture hand_over_cost`.
#[test]
#[ignore = "a measurement, not a check; requires an isolated D3D12 device"]
fn hand_over_cost_per_list() {
    use std::time::{Duration, Instant};

    const CALLS: usize = 8;
    const LISTS: usize = 26;
    const FRAMES: u32 = 300;
    let mut owned: Vec<_> = (0..CALLS * LISTS).map(|_| back_list_boxed(0)).collect();
    let lists: Vec<This> = owned.iter_mut().map(|l| (&raw mut **l).cast_const().cast()).collect();
    for round in 1..=5 {
        let (mut out, mut back) = (Duration::ZERO, Duration::ZERO);
        for _ in 0..FRAMES {
            let start = Instant::now();
            let frame: Vec<_> = lists.chunks(LISTS).map(detach).collect();
            out += start.elapsed();
            let start = Instant::now();
            for (taken, order) in frame {
                assert_eq!(order.len(), LISTS);
                recycle(taken, &order);
            }
            back += start.elapsed();
            for &list in &lists {
                locked_recording(list).clear_recording();
            }
        }
        let each = |t: Duration| t.as_secs_f64() * 1e6 / f64::from(FRAMES) / lists.len() as f64;
        eprintln!("hand-over, round {round}: {:.2} us a list out, {:.2} us back", each(out), each(back));
    }
}

#[test]
#[ignore = "requires an isolated D3D12 device with enhanced barriers"]
fn spare_reset_preserves_only_fresh_closed_host_ids() {
    let mut list = back_list_boxed(0);
    let this: This = (&raw mut *list).cast_const().cast();
    let host_id = || locked_recording(this).host.as_ref().unwrap().id();
    let fresh = host_id();
    assert!(locked_recording(this).host.as_ref().unwrap().released());
    // The host's debug assertions also check its private repeat and dirty bits.
    assert_eq!(reset(this, this, std::ptr::null()), S_OK);
    assert_eq!(host_id(), fresh);
    assert_eq!(close(this), S_OK);
    assert_eq!(reset(this, this, std::ptr::null()), S_OK);
    assert_ne!(host_id(), fresh);
    assert_eq!(close(this), S_OK);
    locked_recording(this).syncs = 1;
    let (first, _) = detach(&[this]);
    let spare = host_id();
    let (repeat, _) = detach(&[this]);
    assert_ne!(repeat[0].host().id(), spare);
    assert_eq!(host_id(), spare);
    assert_eq!(reset(this, this, std::ptr::null()), S_OK);
    assert_eq!(host_id(), spare);
    assert_eq!(close(this), S_OK);
    // Empty, closed lists with no outstanding GPU work. A marked
    // repeat must be cleared by release before idle reuse.
    recycle(first, &[0]);
    recycle(repeat, &[0]);
    let idle = fresh_list(compute_for(0)).unwrap();
    assert!(!idle.released());
    idle.close();
}
