use super::*;

/// No lock of table `i` is held for writing.
fn free(i: usize) -> bool {
    LOCKS[i][..lanes()].iter().all(|s| s.0.try_read().is_ok())
}

#[test]
fn a_rewrite_covers_the_inline_lane_and_every_worker_until_drop() {
    const TABLE: usize = 23;
    let rewrite = Rewriting::begin();
    table_writing(TABLE as u32);
    table_writing(TABLE as u32);
    assert_eq!(HELD.with_borrow(Vec::len), lanes());
    for shard in &LOCKS[TABLE][..lanes()] {
        assert!(matches!(shard.0.try_read(), Err(std::sync::TryLockError::WouldBlock)));
    }
    drop(rewrite);
    assert!(free(TABLE));
    assert!(HELD.with_borrow(Vec::is_empty));
}

#[test]
fn a_rewrite_keeps_draws_from_the_tables_it_writes_and_no_others() {
    // Outside a rewrite nothing is taken.
    table_writing(6);
    assert!(free(6));
    let rewrite = Rewriting::begin();
    assert!(free(6) && free(9));
    table_writing(6);
    table_writing(6);
    assert!(!free(6) && free(9));
    // A second table of the same rewrite (a block's setter binding another).
    table_writing(9);
    assert!(!free(6) && !free(9));
    drop(rewrite);
    assert!(free(6) && free(9) && !rewriting());
}

/// Runs `f` on its own thread; a hang past `secs` fails the test.
fn within(secs: u64, f: impl FnOnce() + Send + 'static) {
    let (tx, rx) = std::sync::mpsc::channel();
    let t = std::thread::spawn(move || {
        f();
        let _ = tx.send(());
    });
    match rx.recv_timeout(std::time::Duration::from_secs(secs)) {
        Ok(()) => t.join().unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => t.join().unwrap(),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => panic!("rewrites deadlocked"),
    }
}

/// Two concurrent rewrites (sharded global blocks under
/// `LARP_DEFER_LISTS`), each holding a table and then writing the
/// other's: a lock cycle with blocking table locks. One goes on without
/// the other's lock; both end and every lock is given back.
#[test]
fn crossed_rewrites_of_two_tables_never_deadlock() {
    const A: usize = 40;
    const B: usize = 41;
    within(30, || {
        let gave_up = OWNER_GAVE_UP.load(Relaxed);
        let both = Arc::new(std::sync::Barrier::new(2));
        let threads: Vec<_> = [(A, B), (B, A)]
            .into_iter()
            .map(|(first, second)| {
                let both = Arc::clone(&both);
                std::thread::spawn(move || {
                    let rewrite = Rewriting::begin();
                    table_writing(first as u32);
                    assert!(!free(first));
                    both.wait();
                    table_writing(second as u32);
                    drop(rewrite);
                })
            })
            .collect();
        for t in threads {
            t.join().unwrap();
        }
        assert!(OWNER_GAVE_UP.load(Relaxed) > gave_up, "the cycle was broken");
        assert!(free(A) && free(B));
        assert!(OWNER[A].load(SeqCst).is_null() && OWNER[B].load(SeqCst).is_null());
    });
}

/// Eight rewrites taking random overlapping sets of tables in random
/// order while draws read them: no deadlock; a table owned by a rewrite
/// is written by it alone and read by no draw meanwhile.
#[test]
fn concurrent_rewrites_in_any_table_order_stress() {
    const BASE: usize = 64;
    const SPAN: usize = 8;
    static WRITERS: [AtomicUsize; SPAN] = [const { AtomicUsize::new(0) }; SPAN];
    static VIOLATIONS: AtomicUsize = AtomicUsize::new(0);
    static OWNED: AtomicUsize = AtomicUsize::new(0);
    static STOP: AtomicBool = AtomicBool::new(false);
    within(60, || {
        let writers: Vec<_> = (0..8u64)
            .map(|t| {
                std::thread::spawn(move || {
                    let mut x = 0x9E37_79B9_7F4A_7C15u64 ^ (t + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    let mut next = move || {
                        x ^= x << 13;
                        x ^= x >> 7;
                        x ^= x << 17;
                        x
                    };
                    for _ in 0..300 {
                        let rewrite = Rewriting::begin();
                        let mut mine = Vec::new();
                        for _ in 0..(2 + next() % 4) {
                            let k = (next() % SPAN as u64) as usize;
                            table_writing((BASE + k) as u32);
                            if OWNER[BASE + k].load(SeqCst) == rewriter_cell() && !mine.contains(&k) {
                                if WRITERS[k].fetch_add(1, SeqCst) != 0 {
                                    VIOLATIONS.fetch_add(1, SeqCst);
                                }
                                OWNED.fetch_add(1, Relaxed);
                                mine.push(k);
                            }
                            if next() % 4 == 0 {
                                std::thread::yield_now();
                            }
                        }
                        for &k in &mine {
                            WRITERS[k].fetch_sub(1, SeqCst);
                        }
                        drop(rewrite);
                    }
                })
            })
            .collect();
        let readers: Vec<_> = (0..4usize)
            .map(|r| {
                std::thread::spawn(move || {
                    let mut k = r;
                    while !STOP.load(Relaxed) {
                        k = (k + 3) % SPAN;
                        let lane = r % lanes();
                        let _read = LOCKS[BASE + k][lane].0.read().unwrap_or_else(|e| e.into_inner());
                        if WRITERS[k].load(SeqCst) != 0 {
                            VIOLATIONS.fetch_add(1, SeqCst);
                        }
                    }
                })
            })
            .collect();
        for t in writers {
            t.join().unwrap();
        }
        STOP.store(true, Relaxed);
        for t in readers {
            t.join().unwrap();
        }
        assert_eq!(VIOLATIONS.load(SeqCst), 0, "an owned table was written or read alongside its rewrite");
        assert!(OWNED.load(Relaxed) > 1000, "rewrites owned their tables");
        for k in 0..SPAN {
            assert!(free(BASE + k));
            assert!(OWNER[BASE + k].load(SeqCst).is_null());
        }
    });
}

#[test]
fn alike_cores_ask_only_for_the_serial_tail() {
    use cores::TakeoverMode::*;
    assert!(alike_cores_tail(Auto, false, 1));
    assert!(!alike_cores_tail(Auto, false, 2), "parallel lists keep their threads");
    assert!(!alike_cores_tail(Auto, true, 1), "hybrid hosts: by core speed");
    assert!(!alike_cores_tail(Off, false, 1), "LARP_THIN_TAKEOVER=0");
}
