use super::*;

#[test]
fn keep_budget_accepts_mib_and_legacy_switches() {
    for (raw, mib) in [
        (None, 64),
        (Some(""), 64),
        (Some(" "), 64),
        (Some("1"), 64),
        (Some(" On "), 64),
        (Some("true"), 64),
        (Some("yes"), 64),
        (Some("0"), 0),
        (Some("OFF"), 0),
        (Some("false"), 0),
        (Some("no"), 0),
        (Some("2"), 2),
        (Some(" 16 "), 16),
        (Some("32"), 32),
        (Some("512"), 256),
        (Some("18446744073709551615"), 256),
        (Some("invalid"), 64),
        (Some("-16"), 64),
    ] {
        assert_eq!(parse_keep_budget(raw), mib << 20, "{raw:?}");
    }
}

fn reserved() -> Kept {
    let mut k = Kept::new();
    k.reserve(0x10000, 0x10000 + 64 * PAGE);
    k
}

#[test]
fn commit_locking_and_reuse_are_independent() {
    for fast in [true, false] {
        for keep in [true, false] {
            let counters = [const { AtomicU64::new(0) }; 8];
            let kept = if keep { reserved() } else { Kept::new() };
            let state = Mutex::new(Live { ranges: BTreeMap::new(), next: 0, kept });
            let at = 0x12001;
            let mut calls = 0;
            let mut commit = |from, bytes| {
                calls += 1;
                assert_eq!((from, bytes), (0x12000, PAGE));
                if fast {
                    assert!(state.try_lock().unwrap().ranges.contains_key(&at));
                } else {
                    assert!(state.try_lock().is_err());
                }
                true
            };
            allocate(&state, at, 32, fast, &counters, &mut commit);
            let mut freed = Vec::new();
            release(&mut state.lock().unwrap(), at, if keep { PAGE } else { 0 }, &counters, |s, e| freed.push((s, e)));
            assert_eq!(freed.len(), usize::from(!keep));
            assert_eq!(counters[0].load(Relaxed), 0);
            allocate(&state, at, 32, fast, &counters, &mut commit);
            assert_eq!(calls, if keep { 1 } else { 2 });
            assert_eq!(state.lock().unwrap().kept.bytes, 0);
            assert_eq!(counters[0].load(Relaxed), PAGE as u64);
        }
    }
}

#[test]
fn free_and_trim_protect_neighbours_during_off_lock_commit() {
    let counters = [const { AtomicU64::new(0) }; 8];
    let state = Mutex::new(Live { ranges: BTreeMap::new(), next: 0, kept: reserved() });
    let base = 0x10000;
    allocate(&state, base, 3 * PAGE + 1, true, &counters, |_, _| true);
    // The new allocation shares the fourth page and needs a fifth.
    allocate(&state, base + 3 * PAGE + 1, PAGE, true, &counters, |_, _| {
        let mut live = state.try_lock().unwrap();
        let mut freed = Vec::new();
        release(&mut live, base, PAGE, &counters, |s, e| freed.push((s, e)));
        assert_eq!(freed, [(base, base + 3 * PAGE)]);
        assert!(live.kept.all(base + 3 * PAGE, base + 4 * PAGE));
        true
    });
    assert_eq!(counters[0].load(Relaxed), (2 * PAGE) as u64);
    assert!(state.lock().unwrap().kept.all(base + 3 * PAGE, base + 5 * PAGE));
}

#[test]
fn failed_commits_cannot_create_cache_hits_or_underflow_live_bytes() {
    let counters = [const { AtomicU64::new(0) }; 8];
    let state = Mutex::new(Live { ranges: BTreeMap::new(), next: 0, kept: reserved() });
    allocate(&state, 0x10000, PAGE, true, &counters, |_, _| false);
    release(&mut state.lock().unwrap(), 0x10000, PAGE, &counters, |_, _| unreachable!());
    assert_eq!(counters[0].load(Relaxed), 0);
    assert!(!state.lock().unwrap().kept.all(0x10000, 0x11000));
    allocate(&state, 0x10000, PAGE, true, &counters, |_, _| true);
    assert_eq!(counters[0].load(Relaxed), PAGE as u64);
}

#[test]
fn failed_commit_protects_shared_page_in_either_free_order() {
    for fast in [false, true] {
        for failed in [0x10000, 0x10000 + PAGE / 2] {
            let neighbour = failed ^ (PAGE / 2);
            for first in [failed, neighbour] {
                let counters = [const { AtomicU64::new(0) }; 8];
                let state = Mutex::new(Live { ranges: BTreeMap::new(), next: 0, kept: Kept::new() });
                allocate(&state, failed, PAGE / 2, fast, &counters, |_, _| false);
                assert_eq!(counters[0].load(Relaxed), 0);
                allocate(&state, neighbour, PAGE / 2, fast, &counters, |_, _| true);
                assert_eq!(counters[1].load(Relaxed), PAGE as u64);
                let mut live = state.lock().unwrap();
                release(&mut live, first, 0, &counters, |_, _| panic!("page still shared"));
                assert_eq!(counters[0].load(Relaxed), if first == failed { PAGE as u64 } else { 0 });
                let mut freed = Vec::new();
                release(&mut live, first ^ (PAGE / 2), 0, &counters, |s, e| freed.push((s, e)));
                assert_eq!(freed, [(0x10000, 0x10000 + PAGE)]);
                assert_eq!(counters[0].load(Relaxed), 0);
            }
        }
    }
}

#[test]
fn kept_ranges_split_and_age() {
    let mut k = Kept::new();
    k.keep(0x1000, 0x5000);
    k.keep(0x8000, 0x9000);
    assert_eq!(k.bytes, 0x5000);
    k.take(0x2000, 0x3000);
    assert_eq!(k.bytes, 0x4000);
    assert_eq!(k.oldest(), Some((0x1000, 0x2000)));
    assert_eq!(k.oldest(), Some((0x3000, 0x5000)));
    assert_eq!(k.oldest(), Some((0x8000, 0x9000)));
    assert_eq!((k.oldest(), k.bytes), (None, 0));
    k.keep(0x1000, 0x3000);
    k.keep(0x2000, 0x4000);
    assert_eq!(k.bytes, 0x3000);
    assert_eq!(k.oldest(), Some((0x1000, 0x2000)));
}

#[test]
fn committed_pages_serve_an_allocation_again() {
    let mut k = reserved();
    let (a, b) = (0x10000 + 4 * PAGE, 0x10000 + 8 * PAGE);
    assert!(!k.all(a, b));
    k.mark(a, b, true);
    k.keep(a, b);
    k.take(a, b);
    assert_eq!(k.bytes, 0);
    assert!(k.all(a, b));
    assert!(!k.all(a, b + PAGE));
    assert!(!k.all(0x1000, 0x3000));
}

#[test]
fn past_the_budget_the_oldest_are_let_go() {
    let mut k = reserved();
    let page = |n: usize| 0x10000 + n * PAGE;
    for n in [0, 2, 4] {
        k.mark(page(n), page(n + 2), true);
        k.keep(page(n), page(n + 2));
    }
    let none = BTreeMap::new();
    assert_eq!(k.trim(6 * PAGE, &none, |_, _| unreachable!()), 0);
    let mut freed = Vec::new();
    assert_eq!(k.trim(4 * PAGE, &none, |s, e| freed.push((s, e))), 0);
    assert_eq!(freed, [(page(0), page(2))]);
    assert_eq!(k.bytes, 4 * PAGE);
    assert!(!k.all(page(0), page(2)));
    assert!(k.all(page(2), page(6)));
    let live = BTreeMap::from([(page(3), LiveRange { len: 16, generation: 0, credited: 0 })]);
    freed.clear();
    assert_eq!(k.trim(0, &live, |s, e| freed.push((s, e))), 1);
    assert_eq!(freed, [(page(4), page(6))]);
    assert_eq!(k.bytes, 0);
    assert!(k.all(page(2), page(4)));
}

#[test]
fn stale_commit_cannot_credit_an_address_reused_after_a_failed_commit() {
    let counters = [const { AtomicU64::new(0) }; 8];
    let state = Mutex::new(Live { ranges: BTreeMap::new(), next: 0, kept: reserved() });
    let at = 0x12000;
    let old = state.lock().unwrap().add(at, 64, &counters);
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            barrier.wait();
            let mut state = state.lock().unwrap();
            assert!(!state.credit(at, old, PAGE as u64, &counters));
        });
        let mut state = state.lock().unwrap();
        let reused = state.add(at, 64, &counters);
        assert!(state.credit(at, reused, PAGE as u64, &counters));
        drop(state);
        barrier.wait();
    });
    assert_eq!(counters[0].load(Relaxed), PAGE as u64);
    assert_eq!(counters[1].load(Relaxed), PAGE as u64);
}

#[test]
fn concurrent_first_touches_commit_reserved_pages_without_live_metadata() {
    use windows_sys::Win32::System::Memory::{MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE};
    const PAGES: usize = 64;
    // SAFETY: the test owns this reservation until all threads join.
    let base = unsafe { VirtualAlloc(std::ptr::null(), PAGES * PAGE, MEM_RESERVE, PAGE_READWRITE) } as usize;
    assert_ne!(base, 0);
    struct Reservation(usize);
    impl Drop for Reservation {
        fn drop(&mut self) {
            // SAFETY: the reservation belongs to this test.
            unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
        }
    }
    let _reservation = Reservation(base);
    std::thread::scope(|scope| {
        for worker in 0..8 {
            scope.spawn(move || {
                for page in (0..PAGES).cycle().take(PAGES * 4) {
                    let address = base + page * PAGE;
                    assert!(commit_fault_page(address, PAGE_READWRITE));
                    // SAFETY: the page was committed and each worker owns
                    // a distinct byte, even when the commits overlap.
                    unsafe { ((address + worker) as *mut u8).write((worker + 1) as u8) };
                }
            });
        }
    });
    for page in 0..PAGES {
        // SAFETY: each byte was initialized before the threads joined.
        let bytes = unsafe { std::slice::from_raw_parts((base + page * PAGE) as *const u8, 8) };
        assert_eq!(bytes, &[1, 2, 3, 4, 5, 6, 7, 8]);
    }
}
