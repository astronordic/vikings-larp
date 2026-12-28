use super::*;

#[test]
fn parallel_guarded_copy_matches_unaligned_title_bytes() {
    let source = noise(1024 * 1024 + 7, 73);
    let mut dst = vec![0xad; source.len()];
    let range = 3..source.len() - 2;
    super::super::take(
        source[range.clone()].as_ptr() as usize,
        dst[range.clone()].as_mut_ptr(),
        range.len(),
    );
    assert_eq!(source[range.clone()], dst[range]);
    assert_eq!(&dst[..3], &[0xad; 3]);
    assert_eq!(&dst[source.len() - 2..], &[0xad; 2]);
}

#[test]
fn split_keeps_unaligned_ends_and_separate_pages() {
    for len in [8192, 262_145, 12 << 20] {
        let parts = split(0x1_0fff, 0x2_0003, len).unwrap();
        let mut n = 0;
        for piece in &parts {
            assert_eq!((piece.src, piece.dst), (0x1_0fff + n, 0x2_0003 + n));
            n += piece.len;
        }
        assert_eq!(n, len);
        assert!(!sharing_a_page(&parts) && !overlapping(&parts));
    }
    assert!(split(usize::MAX - 1, 1, 8192).is_none());
}

const UNIT: usize = 64 << 10;

fn plain_copy(src: usize, dst: *mut u8, len: usize) -> bool {
    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst, len) };
    true
}

fn on_helper() -> bool {
    std::thread::current()
        .name()
        .is_some_and(|n| n.starts_with("larp-heapfeed-copy"))
}

static HELPER_STARTED: AtomicUsize = AtomicUsize::new(0);
static HELPER_LANDED: AtomicUsize = AtomicUsize::new(0);
static RELEASED: AtomicBool = AtomicBool::new(false);

fn until(what: &str, done: impl Fn() -> bool) {
    let waiting = Instant::now();
    while !done() {
        assert!(waiting.elapsed() < Duration::from_secs(10), "{what}");
        std::hint::spin_loop();
    }
}

fn helper_held_on_a_latch(src: usize, dst: *mut u8, len: usize) -> bool {
    if on_helper() {
        HELPER_STARTED.fetch_add(1, Ordering::SeqCst);
        until("the latch was never released", || RELEASED.load(Ordering::SeqCst));
        plain_copy(src, dst, len);
        HELPER_LANDED.fetch_add(1, Ordering::SeqCst);
        return true;
    }
    until("no helper took a piece", || HELPER_STARTED.load(Ordering::SeqCst) > 0);
    plain_copy(src, dst, len)
}

fn leaked(helpers: usize) -> &'static Pool {
    Box::leak(Box::new(Pool::new(helpers, Duration::from_micros(50))))
}

fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut x = seed | 1;
    (0..len)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x as u8
        })
        .collect()
}

fn pieces_over(src: &[u8], dst: &mut [u8], seed: u64) -> Vec<Piece> {
    let mut x = seed | 1;
    let mut next = |most: usize| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x as usize) % most
    };
    let mut out = Vec::new();
    let mut at = 0;
    while at < src.len() {
        let gap = next(97);
        let len = (1 + next(3 * UNIT + 4099)).min(src.len().saturating_sub(at + gap));
        if len == 0 {
            break;
        }
        let from = at + gap;
        out.push(Piece {
            src: src.as_ptr() as usize + from,
            dst: dst.as_mut_ptr() as usize + from,
            len,
        });
        at = from + len;
    }
    out
}

fn serial(pieces: &[Piece]) {
    for p in pieces {
        plain_copy(p.src, p.dst as *mut u8, p.len);
    }
}

static POISON: AtomicUsize = AtomicUsize::new(usize::MAX);

fn poisoned_copy(src: usize, dst: *mut u8, len: usize) -> bool {
    let poison = POISON.load(Ordering::SeqCst);
    plain_copy(src, dst, len) && !(src..src + len).contains(&poison)
}

#[test]
fn each_piece_that_faults_is_reported_and_only_that_one() {
    let src = noise(16 * UNIT, 11);
    for helpers in [1, 2, 4] {
        let pool = leaked(helpers);
        let mut dst = vec![0u8; src.len()];
        let pieces: Vec<Piece> = (0..16)
            .map(|i| Piece {
                src: src.as_ptr() as usize + i * UNIT,
                dst: dst.as_mut_ptr() as usize + i * UNIT,
                len: UNIT,
            })
            .collect();
        for at in [0, 7 * UNIT + 1, 16 * UNIT - 1] {
            POISON.store(src.as_ptr() as usize + at, Ordering::SeqCst);
            let faulted = pool.run(&pieces, poisoned_copy).map(|l| l.faulted);
            POISON.store(usize::MAX, Ordering::SeqCst);
            let want: Vec<bool> = (0..16).map(|i| i == at / UNIT).collect();
            assert_eq!(faulted, Some(want), "helpers {helpers}: fault at {at}");
        }
        assert_eq!(
            pool.run(&pieces, poisoned_copy).map(|l| l.faulted),
            Some(vec![false; 16])
        );
    }
}

#[test]
fn a_pool_without_helpers_shares_nothing_and_copies_nothing() {
    let src = noise(4 * UNIT, 3);
    let mut dst = vec![0u8; src.len()];
    let pieces = pieces_over(&src, &mut dst, 5);
    assert!(!leaked(0).has_helpers() && leaked(2).has_helpers());
    assert!(leaked(0).run(&pieces, plain_copy).is_none());
    assert!(dst.iter().all(|&b| b == 0));
}

#[test]
fn overlapping_finds_any_two_pieces_writing_one_byte() {
    let p = |src: usize, dst: usize, len: usize| Piece { src, dst, len };
    assert!(!overlapping(&[]));
    assert!(!overlapping(&[p(0, 5000, 100), p(0, 4000, 1000), p(9, 5100, 1)]));
    assert!(!overlapping(&[p(0, 5000, 100), p(0, 5050, 0)]));
    assert!(overlapping(&[p(0, 5000, 100), p(7, 4000, 1001)]));
    assert!(overlapping(&[p(0, 5000, 100), p(0, 5000, 100)]));
    assert!(overlapping(&[p(0, 9000, 1), p(0, 5000, 100), p(100, 5099, 3)]));
}

#[test]
fn sharing_a_page_finds_any_two_pieces_reading_one_source_page() {
    let p = |src: usize, len: usize| Piece { src, dst: 0, len };
    assert!(!sharing_a_page(&[]));
    assert!(!sharing_a_page(&[p(2 * PAGE, PAGE), p(0, 2 * PAGE), p(3 * PAGE, 1)]));
    assert!(!sharing_a_page(&[p(0, PAGE), p(PAGE - 1, 0)]));
    assert!(sharing_a_page(&[p(0, PAGE + 1), p(2 * PAGE - 1, 1)]));
    assert!(sharing_a_page(&[p(5 * PAGE, 10), p(0, 1), p(5 * PAGE + 10, 1)]));
    assert!(sharing_a_page(&[p(7, 1), p(7, 1)]));
}

#[test]
fn pool_copy_is_byte_identical_to_serial_copy() {
    let src = noise(5 << 20, 0x5eed);
    for helpers in [1, 3] {
        let pool = leaked(helpers);
        for seed in 1..6u64 {
            let mut want = vec![0xa5u8; src.len()];
            let mut got = vec![0xa5u8; src.len()];
            serial(&pieces_over(&src, &mut want, seed));
            let pieces = pieces_over(&src, &mut got, seed);
            assert_eq!(
                pool.run(&pieces, plain_copy).map(|l| l.faulted),
                Some(vec![false; pieces.len()])
            );
            assert!(
                want == got,
                "helpers {helpers} seed {seed}: bytes differ from the serial copy"
            );
        }
    }
}

#[test]
fn run_returns_only_after_helpers_land_their_pieces() {
    let pool = leaked(3);
    let src: &'static [u8] = noise(32 * UNIT, 7).leak();
    for round in 0..3 {
        HELPER_STARTED.store(0, Ordering::SeqCst);
        HELPER_LANDED.store(0, Ordering::SeqCst);
        RELEASED.store(false, Ordering::SeqCst);
        let dst: &'static mut [u8] = vec![0u8; src.len()].leak();
        let pieces: Vec<Piece> = (0..32)
            .map(|i| Piece {
                src: src.as_ptr() as usize + i * UNIT,
                dst: dst.as_mut_ptr() as usize + i * UNIT,
                len: UNIT,
            })
            .collect();
        let returned = Arc::new(AtomicBool::new(false));
        let watcher = {
            let returned = returned.clone();
            std::thread::spawn(move || {
                until("no helper took a piece", || HELPER_STARTED.load(Ordering::SeqCst) > 0);
                std::thread::sleep(Duration::from_millis(50));
                let early = returned.load(Ordering::SeqCst);
                RELEASED.store(true, Ordering::SeqCst);
                early
            })
        };
        let landed = pool.run(&pieces, helper_held_on_a_latch);
        returned.store(true, Ordering::SeqCst);
        let early = watcher.join().expect("the watcher panicked");
        let started = HELPER_STARTED.load(Ordering::SeqCst);
        until("a held helper never landed", || {
            HELPER_LANDED.load(Ordering::SeqCst) == started
        });
        assert!(!early, "round {round}: run returned while a helper held a piece");
        assert!(landed.is_some_and(|l| l.helped));
        assert!(dst[..] == src[..], "round {round}: bytes differ");
    }
}

#[test]
fn concurrent_batches_each_copy_all_their_bytes() {
    let pool = leaked(2);
    let src = Arc::new(noise(2 << 20, 99));
    let handles: Vec<_> = (0..6u64)
        .map(|seed| {
            let src = src.clone();
            std::thread::spawn(move || {
                for round in 0..20u64 {
                    let mut want = vec![0u8; src.len()];
                    let mut got = vec![0u8; src.len()];
                    serial(&pieces_over(&src, &mut want, seed * 31 + round));
                    let pieces = pieces_over(&src, &mut got, seed * 31 + round);
                    match pool.run(&pieces, plain_copy) {
                        Some(landed) => assert!(landed.faulted.iter().all(|&f| !f)),
                        None => serial(&pieces),
                    }
                    assert!(want == got, "batch {seed}/{round} differs");
                }
            })
        })
        .collect();
    for h in handles {
        h.join().expect("a batch thread panicked");
    }
}

#[test]
fn flag_parsing_defaults_off_and_accepts_case_insensitive_opt_in() {
    assert!(!parse_on(None));
    for on in ["1", "true", "on", "yes", "TRUE", "ON", "YES"] {
        assert!(parse_on(Some(on)), "value={on:?}");
    }
    for off in ["0", "false", "off", "no", "FALSE", "OFF", "NO", "", "bogus"] {
        assert!(!parse_on(Some(off)), "value={off:?}");
    }
    assert_eq!(parse_count(None, 2, 8), 2);
    assert_eq!(parse_count(Some("5"), 2, 8), 5);
    assert_eq!(parse_count(Some("99"), 2, 8), 8);
    assert_eq!(parse_count(Some("x"), 2, 8), 2);
}
