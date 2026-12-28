use super::copy_fills;
use std::cell::{Cell, RefCell};

#[test]
fn empty_closes_leave_storage_untouched() {
    let mut close = super::AtClose::default();
    for _ in 0..200 {
        close.run(true);
        close.run(false);
    }
    assert_eq!(close.fills.capacity(), 0);
    close.fills.reserve(16);
    let capacity = close.fills.capacity();
    close.run(true);
    assert_eq!(close.fills.capacity(), capacity);
}

#[test]
fn lone_fill_uses_one_mapped_read_without_a_range_proof() {
    let fill = (32, 128, 16);
    let mut copied = Vec::new();
    copy_fills::<()>(&[fill], |_, _| unreachable!(), |_| unreachable!(), |f| copied.push(f));
    assert_eq!(copied, [fill]);
}

#[test]
fn aligned_padding_shares_a_check_but_never_crosses_a_page_gap() {
    let fills = [(0, 512, 48), (1, 256, 80), (2, 768, 32), (3, 3840, 80), (4, 4096, 32)];
    for allow in [true, false] {
        let mut checks = Vec::new();
        let mut copied = Vec::new();
        let mut mapped = Vec::new();
        copy_fills(&fills, |start, len| {
            checks.push((start, len));
            allow.then_some(())
        }, |fill| {
            copied.push(fill);
            true
        }, |fill| mapped.push(fill));
        // Include the distant fourth view on this page, but the
        // padding before 4096 must still terminate the run.
        assert_eq!(checks, [(256, 3664)]);
        let n = if allow { 4 } else { 0 };
        assert_eq!(copied, fills[..n]);
        assert_eq!(mapped, fills[n..]);
    }
}

#[test]
fn sparse_page_shares_one_proof_without_copying_holes() {
    let fills = [(1, 4031, 17), (2, 1, 4), (3, 1883, 20), (4, 4097, 4)];
    let mut checks = Vec::new();
    let mut copied = Vec::new();
    let mut mapped = Vec::new();
    copy_fills(&fills, |at, n| {
        checks.push((at, n));
        Some(())
    }, |fill| {
        copied.push(fill);
        true
    }, |fill| mapped.push(fill));
    assert_eq!(checks, [(1, 4047)]);
    assert_eq!(copied, fills[..3]);
    assert_eq!(mapped, fills[3..]);
    assert!(super::separated(4096, 4097));
    assert!(!super::separated(4096, 4096));
}

#[test]
fn batches_match_scalar_copies_even_after_a_partial_read_or_refused_span() {
    struct Held<'a>(&'a Cell<bool>);
    impl Drop for Held<'_> {
        fn drop(&mut self) {
            assert!(self.0.replace(false));
        }
    }

    // Touching sources in reverse order, an overlap, a gap and a single
    // fill. Overlapping destinations make out-of-order retries observable.
    let fills = [(0, 8, 4), (2, 4, 4), (4, 10, 6), (8, 4100, 3), (10, 4102, 4), (13, 8193, 1)];
    let src: [u8; 8194] = std::array::from_fn(|i| i as u8);
    let mut expected = [0; 16];
    for (dst, at, n) in fills {
        expected[dst..dst + n].copy_from_slice(&src[at..at + n]);
    }
    for allow in [true, false] {
        for fault in [None, Some(0), Some(2), Some(4), Some(8), Some(10)] {
            let mut checks = Vec::new();
            let held = Cell::new(false);
            let out = RefCell::new([0; 16]);
            let mut fallback = Vec::new();
            copy_fills(
                &fills,
                |start, len| {
                    checks.push((start, len));
                    allow.then(|| {
                        assert!(!held.replace(true));
                        Held(&held)
                    })
                },
                |(dst, at, n)| {
                    assert!(held.get());
                    let failed = fault == Some(dst);
                    let bytes = if failed { 1 } else { n };
                    out.borrow_mut()[dst..dst + bytes].copy_from_slice(&src[at..at + bytes]);
                    !failed
                },
                |(dst, at, n)| {
                    assert!(!held.get());
                    fallback.push(dst);
                    out.borrow_mut()[dst..dst + n].copy_from_slice(&src[at..at + n]);
                },
            );
            assert_eq!(checks, [(4, 12), (4100, 6)]);
            assert_eq!(out.into_inner(), expected);
            assert!(!held.get());
            if !allow {
                assert_eq!(fallback, [0, 2, 4, 8, 10, 13]);
            } else if fault.is_none() {
                assert_eq!(fallback, [13]);
            } else {
                assert_eq!(fallback.first().copied(), fault);
            }
        }
    }
}

#[test]
fn contiguous_runs_merge_only_after_proof_and_retry_from_the_first_failed_fill() {
    let fills = [(100, 10, 4), (104, 14, 4), (108, 18, 2), (112, 20, 2), (114, 24, 2)];
    for allow in [false, true] {
        for fail in [false, true] {
            let mut direct = Vec::new();
            let mut mapped = Vec::new();
            copy_fills(
                &fills,
                |start, bytes| {
                    assert_eq!((start, bytes), (10, 16));
                    allow.then_some(())
                },
                |fill| {
                    direct.push(fill);
                    !fail
                },
                |fill| mapped.push(fill),
            );
            if !allow {
                assert!(direct.is_empty());
            } else if fail {
                assert_eq!(direct, [(100, 10, 10)]);
            } else {
                assert_eq!(direct, [(100, 10, 10), fills[3], fills[4]]);
            }
            if fail || !allow {
                assert_eq!(mapped, fills);
            } else {
                assert!(mapped.is_empty());
            }
        }
    }
}

#[test]
fn empty_and_overflowing_sources_never_enter_a_batch() {
    let fills = [
        (0, usize::MAX - 8, 4),
        (1, usize::MAX - 4, 8),
        (2, 0, 0),
        (3, usize::MAX - 4, 2),
        (4, usize::MAX - 2, 2),
    ];
    let mut checks = Vec::new();
    let mut direct = Vec::new();
    let mut mapped = Vec::new();
    copy_fills(
        &fills,
        |start, len| {
            checks.push((start, len));
            Some(())
        },
        |(dst, _, _)| {
            direct.push(dst);
            true
        },
        |(dst, _, _)| mapped.push(dst),
    );
    assert_eq!(checks, [(usize::MAX - 4, 4)]);
    assert_eq!(direct, [3, 4]);
    assert_eq!(mapped, [0, 1, 2]);
}
