use super::*;

#[test]
fn constant_spans_match_every_pair_of_changed_edges() {
    let mut point = SentPoint::EMPTY;
    let mut words = [0; MAX_ROOT_DWORDS];
    for len in [1, 2, 3, 7, 16, 31, 32, 63, 64] {
        point.clear();
        assert_eq!(point.check_and_update_constants(63, 5, &words[..len]), Some((0, len)));
        for first in 0..len {
            for last in first..len {
                words[first] ^= u32::MAX;
                words[last] ^= 1;
                assert_eq!(
                    point.check_and_update_constants(63, 5, &words[..len]),
                    Some((first, last - first + 1))
                );
                assert_eq!(point.check_and_update_constants(63, 5, &words[..len]), None);
                assert_eq!(&point.const_values[..len], &words[..len]);
            }
        }
    }
}

#[test]
fn split_base_write_is_restored_by_the_next_minimal_constant_span() {
    let mut sent = FastSent::new();
    let words = [9, 1, 0, 2, 8];
    for compute in [false, true] {
        assert_eq!(sent.check_and_update_constants(compute, 3, 5, &words), Some((0, 5)));
    }
    *sent.compute_constant_mut(3, 5, 2).unwrap() = 65535;
    assert_eq!(sent.check_and_update_constants(false, 3, 5, &words), None);
    assert_eq!(sent.check_and_update_constants(true, 3, 5, &words), Some((2, 1)));
    assert_eq!(sent.check_and_update_constants(true, 3, 5, &words), None);
    *sent.compute_constant_mut(3, 5, 2).unwrap() = 131070;
    assert_eq!(sent.check_and_update_constants(true, 3, 5, &[9, 4, 0, 6, 8]), Some((1, 3)));
    sent.invalidate_all();
    assert!(sent.compute_constant_mut(3, 5, 2).is_none());
    assert_eq!(sent.check_and_update_constants(true, 3, 5, &words), Some((0, 5)));
}

#[test]
fn constant_storage_survives_forget_but_never_claims_stale_words() {
    let mut sent = FastSent::new();
    let (constants, table) = (5, 4);
    assert_eq!(sent.check_and_update_constants(true, 0, constants, &[9; 60]), Some((0, 60)));
    let words = [3, 0, 5, 6];
    for _ in 0..4 {
        assert_eq!(sent.check_and_update_constants(true, 63, constants, &words), Some((0, 4)));
        assert_eq!(sent.compute_constant(63, constants, 1), Some(0));
        assert_eq!(sent.compute_constant(63, constants, 3), Some(6));
        assert_eq!(sent.compute_constant(63, constants, 4), None);
        assert_eq!(sent.compute_constant(64, constants, 0), None);
        assert!(sent.check_and_update_slot(true, 63, table, 0));
        assert_eq!(sent.compute_constant(63, constants, 1), None);
        assert_eq!(sent.check_and_update_constants(true, 63, constants, &words), Some((0, 4)));
        sent.forget(true, 63);
        assert_eq!(sent.compute_constant(63, constants, 1), None);
        assert_eq!(sent.check_and_update_constants(true, 0, constants, &[9; 60]), None);
    }
    // No space for a different length. The old value cannot be a hit
    // when the original size returns, even though the storage fits.
    assert_eq!(sent.check_and_update_constants(true, 63, constants, &words), Some((0, 4)));
    assert_eq!(sent.check_and_update_constants(true, 63, constants, &[0; 5]), Some((0, 5)));
    assert_eq!(sent.compute_constant(63, constants, 1), None);
    assert_eq!(sent.check_and_update_constants(true, 63, constants, &words), Some((0, 4)));
    sent.begin(false);
    assert_eq!(sent.compute_constant(63, constants, 1), Some(0));
    sent.begin(true);
    assert_eq!(sent.compute_constant(63, constants, 1), None);
}

#[test]
fn fast_sent_dedups_slots_and_partial_constants_zero_alloc() {
    const { assert!(!std::mem::needs_drop::<FastSent>()) };
    let mut sent = FastSent::new();
    let (srv, cbv, uav, table, constants) = (1, 2, 3, 4, 5);
    for (param, kind) in [srv, cbv, uav, table].into_iter().enumerate() {
        let param = param as u32;
        assert!(sent.check_and_update_slot(false, param, kind, 256));
        assert!(!sent.check_and_update_slot(false, param, kind, 256));
    }
    assert_eq!(sent.current_cbv(false, 1, cbv), Some(256));
    assert_eq!(sent.current_cbv(true, 1, cbv), None);
    assert!(sent.check_and_update_slot(true, 1, cbv, 512));
    assert!(sent.check_and_update_slot(false, 1, srv, 256));
    assert_eq!(sent.current_cbv(false, 1, cbv), None);
    assert!(sent.check_and_update_slot(false, 1, cbv, 256));

    let mut words = [1, 2, 3, 4, 5, 6];
    assert_eq!(
        sent.check_and_update_constants(false, 4, constants, &words),
        Some((0, 6))
    );
    assert_eq!(
        sent.check_and_update_constants(false, 4, constants, &words),
        None
    );
    words[2] = 42;
    words[4] = 99;
    assert_eq!(
        sent.check_and_update_constants(false, 4, constants, &words),
        Some((2, 3))
    );
    assert_eq!(
        sent.check_and_update_constants(false, 4, constants, &words),
        None
    );
    assert_eq!(
        sent.check_and_update_constants(false, 4, constants, &[]),
        None
    );
    // Repeated forget + re-set reuses the allocated constant slice without exhausting const_cursor.
    for _ in 0..32 {
        sent.forget(false, 4);
        assert_eq!(
            sent.check_and_update_constants(false, 4, constants, &words),
            Some((0, 6))
        );
        assert_eq!(
            sent.check_and_update_constants(false, 4, constants, &words),
            None
        );
    }
    sent.forget(false, 1);
    assert!(sent.check_and_update_slot(false, 1, cbv, 256));

    let rt_a = OmTargetKey {
        host_resource: 0x1000,
        bounds: (1920, 1080),
        described: 1,
        desc: [28, 4, 0, 0, 0, 0],
    };
    let rt_a_mip1 = OmTargetKey {
        desc: [28, 4, 1, 0, 0, 0],
        ..rt_a
    };
    let rt_b = OmTargetKey {
        host_resource: 0x2000,
        ..rt_a
    };
    let dsv_a = OmDepthKey {
        host_resource: 0x3000,
        described: 1,
        desc: [40, 3, 0, 0, 0, 0],
    };
    let dsv_a_ro = OmDepthKey {
        desc: [40, 3, 1, 0, 0, 0],
        ..dsv_a
    };
    let dsv_b = OmDepthKey {
        host_resource: 0x4000,
        ..dsv_a
    };
    assert!(sent.check_and_update_om(&[rt_a, rt_b], Some(dsv_a)));
    assert!(!sent.check_and_update_om(&[rt_a, rt_b], Some(dsv_a)));
    // Changing mip, depth target, or read-only flag must never elide even when scratch handles match.
    assert!(sent.check_and_update_om(&[rt_a_mip1, rt_b], Some(dsv_a)));
    assert!(sent.check_and_update_om(&[rt_a_mip1, rt_b], Some(dsv_a_ro)));
    assert!(sent.check_and_update_om(&[rt_a_mip1, rt_b], Some(dsv_b)));
    assert!(sent.check_and_update_om(&[rt_b, rt_a], Some(dsv_a)));
    assert!(sent.check_and_update_om(&[rt_b, rt_a], None));
    assert!(sent.check_and_update_om(&[OmTargetKey::default(); MAX_RTVS + 1], None));
    assert!(sent.check_and_update_om(&[rt_b, rt_a], None));
    sent.set_om_empty();
    assert!(!sent.check_and_update_om(&[], None));
    assert!(sent.check_and_update_topology(4));
    assert!(!sent.check_and_update_topology(4));

    sent.begin(false);
    assert_eq!(
        sent.check_and_update_constants(false, 4, constants, &words),
        Some((0, 6))
    );
    assert!(!sent.check_and_update_slot(true, 1, cbv, 512));
    sent.begin(true);
    assert!(sent.check_and_update_slot(true, 1, cbv, 512));
    sent.invalidate_compute();
    assert!(sent.check_and_update_slot(true, 1, cbv, 512));
    assert_eq!(
        sent.check_and_update_constants(false, 4, constants, &words),
        None
    );
    assert!(!sent.check_and_update_om(&[], None));
    assert!(!sent.check_and_update_topology(4));
    sent.invalidate_all();
    assert!(sent.check_and_update_slot(true, 1, cbv, 512));
    assert!(sent.check_and_update_om(&[], None));
    assert!(sent.check_and_update_topology(4));

    assert!(sent.check_and_update_slot(false, 64, srv, 256));
    assert!(sent.check_and_update_slot(false, 64, srv, 256));
    assert_eq!(
        sent.check_and_update_constants(false, 64, constants, &words),
        Some((0, 6))
    );
    let mut full = [9; 64];
    assert_eq!(
        sent.check_and_update_constants(false, 63, constants, &full),
        Some((0, 64))
    );
    full[63] = 8;
    assert_eq!(
        sent.check_and_update_constants(false, 63, constants, &full),
        Some((63, 1))
    );
    assert_eq!(
        sent.check_and_update_constants(false, 2, constants, &words),
        Some((0, 6))
    );
    assert_eq!(
        sent.check_and_update_constants(false, 63, constants, &full),
        None
    );
    assert_eq!(
        sent.check_and_update_constants(false, 63, constants, &[9; 65]),
        Some((0, 65))
    );
    assert_eq!(
        sent.check_and_update_constants(false, 63, constants, &full),
        Some((0, 64))
    );
}
