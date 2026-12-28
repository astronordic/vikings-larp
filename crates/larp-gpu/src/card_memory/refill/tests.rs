use super::*;
use std::sync::atomic::AtomicUsize;
use std::sync::{Barrier, mpsc};

const LIMIT: Duration = Duration::from_secs(2);

#[test]
fn simultaneous_misses_reuse_the_first_heap() {
    const N: usize = 8;
    let missed = Barrier::new(N);
    let refill = Refill::new();
    let pieces = Mutex::new(Vec::new());
    let allocations = AtomicUsize::new(0);
    let mut offsets = thread::scope(|scope| {
        let workers: Vec<_> = (0..N)
            .map(|_| {
                scope.spawn(|| {
                    let mut first = true;
                    refill
                        .get_or_grow(
                            LIMIT,
                            1,
                            || {
                                let piece = pieces.lock().unwrap().pop();
                                if first {
                                    first = false;
                                    missed.wait();
                                }
                                piece.map(Some)
                            },
                            || {
                                allocations.fetch_add(1, Relaxed);
                                // The creator reserves offset zero before publishing the rest.
                                pieces.lock().unwrap().extend(1..N);
                                Some(0)
                            },
                        )
                        .unwrap()
                })
            })
            .collect();
        workers
            .into_iter()
            .map(|w| w.join().unwrap())
            .collect::<Vec<_>>()
    });
    assert_eq!(allocations.load(Relaxed), 1);
    offsets.sort_unstable();
    assert_eq!(offsets, (0..N).collect::<Vec<_>>());
}

#[test]
fn returned_pieces_wake_waiters_during_growth() {
    let refill = Refill::new();
    let owner = refill.begin(Duration::ZERO).unwrap();
    let pieces = Mutex::new(Vec::new());
    let (checked, misses) = mpsc::channel();
    let (send, results) = mpsc::channel();
    thread::scope(|scope| {
        for _ in 0..2 {
            scope.spawn(|| {
                let result = refill.get_or_grow(
                    LIMIT * 4,
                    2,
                    || {
                        let piece = pieces.lock().unwrap().pop();
                        if piece.is_none() {
                            checked.send(()).unwrap();
                        }
                        piece.map(Some)
                    },
                    || panic!("must not race the owner"),
                );
                send.send(result).unwrap();
            });
        }
        // Both workers missed before registration and again afterwards.
        // A return can still race the transition into the condvar wait.
        for _ in 0..4 {
            misses.recv_timeout(LIMIT).unwrap();
        }
        refill.returned(1);
        assert_eq!(refill.gate.lock().unwrap().revision, 0);
        pieces.lock().unwrap().extend([1, 2]);
        refill.returned(4);
        let results = [results.recv_timeout(LIMIT), results.recv_timeout(LIMIT)];
        drop(owner);
        let mut got = results.map(|r| r.unwrap());
        got.sort_unstable();
        assert_eq!(got, [Some(1), Some(2)]);
    });
}

#[test]
fn timeout_rechecks_space_and_preserves_the_original_owner() {
    let refill = Refill::new();
    let owner = refill.begin(Duration::ZERO).unwrap();
    thread::scope(|scope| {
        scope
            .spawn(|| {
                let never = || panic!("unexpected second allocation");
                assert_eq!(
                    refill.get_or_grow(Duration::ZERO, 1, || Some(Some(5)), never),
                    Some(5)
                );
                let mut attempts = [None, Some(Some(7))].into_iter();
                assert_eq!(
                    refill.get_or_grow(Duration::ZERO, 1, || attempts.next().unwrap(), never),
                    Some(7)
                );
                assert_eq!(refill.get_or_grow(Duration::ZERO, 1, || None, never), None);
                assert!(refill.begin(Duration::ZERO).is_none());
            })
            .join()
            .unwrap();
    });
    drop(owner);
    assert_eq!(
        refill.get_or_grow(Duration::ZERO, 1, || None, || Some(9)),
        Some(9)
    );
}

#[test]
fn reentry_and_refusal_do_not_start_another_growth() {
    let refill = Refill::new();
    let made = refill.get_or_grow(
        LIMIT,
        1,
        || None,
        || {
            let nested = refill.get_or_grow(LIMIT, 1, || None, || panic!("recursive growth"));
            assert_eq!(nested, None::<usize>);
            assert!(refill.begin(Duration::ZERO).is_none());
            Some(3)
        },
    );
    assert_eq!(made, Some(3));
    assert_eq!(
        refill.get_or_grow(LIMIT, 1, || Some(None), || panic!("refused")),
        None::<usize>
    );
}

#[test]
fn failed_growth_releases_the_next_request() {
    let refill = Refill::new();
    let (tx, rx) = mpsc::channel();
    thread::scope(|scope| {
        let mut next = None;
        let failed = refill.get_or_grow(
            LIMIT,
            1,
            || None,
            || {
                let gate = &refill;
                next = Some(scope.spawn(move || {
                    gate.get_or_grow(
                        LIMIT,
                        1,
                        || {
                            tx.send(()).unwrap();
                            None
                        },
                        || Some(1),
                    )
                }));
                rx.recv_timeout(LIMIT).unwrap();
                None::<usize>
            },
        );
        assert_eq!(failed, None);
        assert_eq!(next.unwrap().join().unwrap(), Some(1));
    });
}
