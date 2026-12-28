use super::*;

#[test]
fn cached_tails_require_exact_equality_and_a_valid_predecessor() {
    assert!(Snapshots::new(LARGE - 1).is_none());
    assert!(Snapshots::new((8 << 20) + 1).is_none());
    let n = LARGE as usize + 7;
    let mut cache = Snapshots::with(n as u64, n as u64).unwrap();
    assert_eq!(cache.advance(), n);
    assert_eq!(cache.advance(), 0);
    for (at, end) in [(4095, 4096), (4096, 8192), (n - 1, n)] {
        cache.next.copy_from_slice(&cache.previous);
        cache.next[at] ^= 1;
        assert_eq!(cache.advance(), end);
    }
    cache.valid = false;
    cache.next.copy_from_slice(&cache.previous);
    assert_eq!(cache.advance(), n);
}

#[test]
fn streaming_misses_release_the_cache_and_back_off_before_retrying() {
    let n = LARGE as usize;
    let mut title = vec![0u8; n];
    let object = crate::bufobj::Object::new(
        title.as_ptr() as usize, n, 0, 0, crate::bufobj::Heap::Coherent, false, false,
    );
    let mut staged = Staged::default();
    for i in 0..=4 {
        assert!(staged.cache(LARGE));
        title[n - 1] = i;
        assert_eq!(staged.capture(&object, crate::bufobj::Sent::Close), n);
        assert_eq!(staged.snapshots.as_ref().unwrap().previous.as_ref(), title);
        staged.release_streaming();
    }
    assert!(staged.snapshots.is_none());
    for _ in 0..32 {
        assert!(!staged.cache(LARGE));
    }
    assert!(staged.cache(LARGE));
    assert_eq!(staged.capture(&object, crate::bufobj::Sent::Close), n);
    assert_eq!(staged.capture(&object, crate::bufobj::Sent::Close), 0);
}

#[test]
fn pending_prefix_accumulates_changes_across_replacements_and_two_drains() {
    let n = LARGE as usize;
    for beside in [n, BLOCK] {
        let mut cache = Snapshots::with(n as u64, beside as u64).unwrap();
        let mut card = vec![0; n];
        let mut title = vec![37; n];
        for changes in [vec![0], vec![16384, 7, 7], vec![2, 3, n - 1], vec![]] {
            let mut upload = vec![0xee; n];
            let mut prefix = 0;
            for at in changes.into_iter().map(Some).chain([None]) {
                if let Some(i) = at { title[i] ^= 1; }
                let changed = cache.update(from(&title));
                upload[..changed].copy_from_slice(&cache.previous[..changed]);
                prefix = prefix.max(changed);
            }
            card[..prefix].copy_from_slice(&upload[..prefix]);
            assert_eq!(card, title);
        }
    }
}

/// Title memory with every page readable, for [`Snapshots::update`].
fn from(title: &[u8]) -> impl FnMut(usize, &mut [u8]) -> bool + '_ {
    |at, into| {
        into.copy_from_slice(&title[at..at + into.len()]);
        true
    }
}

/// Block by block, a capture finds the same end and leaves the same
/// bytes as with the whole object copied beside, wherever bytes change.
#[test]
fn blocks_find_what_the_whole_copy_finds() {
    let n = LARGE as usize + 5000;
    let mut whole = Snapshots::with(n as u64, n as u64).unwrap();
    let mut blocks = Snapshots::with(n as u64, BLOCK as u64).unwrap();
    let mut title = vec![0u8; n];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = |below: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed % below as u64) as usize
    };
    let edges = [0, 4095, 4096, BLOCK - 1, BLOCK, n - 5000, n - 5001, n / BLOCK * BLOCK, n / 4096 * 4096, n - 1];
    for turn in 0..400 {
        // No change, one of the edges, or some bytes anywhere.
        match turn % 4 {
            0 => {}
            1 => title[edges[random(edges.len())]] ^= 1,
            _ => {
                for _ in 0..=random(3) {
                    title[random(n)] ^= 1 << random(8);
                }
            }
        }
        if turn % 50 == 49 {
            whole.valid = false;
            blocks.valid = false;
        }
        assert_eq!(whole.update(from(&title)), blocks.update(from(&title)), "turn {turn}");
        assert!(*whole.previous == *title && *blocks.previous == *title, "turn {turn}");
    }
}

/// The same in memory that can be compared where it lies.
#[test]
fn blocks_compared_in_title_memory_find_the_same() {
    let n = LARGE as usize + 5000;
    // Never given back: such a heap is known for the rest of the run.
    let title: &'static mut [u8] = vec![7u8; n].leak();
    crate::regions::reserved(title.as_ptr() as usize, n, 0x3000, 0x183, 0x22004, false);
    let mut cache = Snapshots::with(n as u64, BLOCK as u64).unwrap();
    cache.title = title.as_ptr() as usize;
    assert_eq!(cache.update(from(title)), n);
    for at in [None, Some(0), Some(4095), Some(BLOCK), Some(n - 5000), Some(n - 1), None] {
        if let Some(at) = at {
            title[at] ^= 1;
        }
        let mut reads = 0;
        let end = cache.update(|start, into| {
            reads += 1;
            from(title)(start, into)
        });
        assert_eq!(end, at.map_or(0, |at| ((at & !4095) + 4096).min(n)), "{at:?}");
        assert!(*cache.previous == *title, "{at:?}");
        if at.is_none() && std::arch::is_x86_feature_detected!("avx2") {
            assert_eq!(reads, 0);
        }
    }
}

/// A page that cannot be read makes the object zeros and sends it whole,
/// wherever the page lies and whatever changed above it.
#[test]
fn blocks_read_an_unreadable_object_as_zeros() {
    let n = LARGE as usize;
    for bad in [0, 5 * BLOCK + 9, n - 1] {
        for touched in [None, Some(6 * BLOCK), Some(n - 1)] {
            let mut title = vec![7u8; n];
            let mut cache = Snapshots::with(n as u64, BLOCK as u64).unwrap();
            assert_eq!(cache.update(from(&title)), n);
            assert_eq!(cache.update(from(&title)), 0);
            if let Some(at) = touched {
                title[at] ^= 1;
            }
            let end = cache.update(|at, into| {
                into.copy_from_slice(&title[at..at + into.len()]);
                !(at..at + into.len()).contains(&bad)
            });
            assert_eq!(end, n);
            assert!(cache.previous.iter().all(|&b| b == 0));
            assert_eq!(cache.update(from(&title)), n);
            assert!(*cache.previous == *title);
        }
    }
}

#[test]
fn replacement_needs_the_untaken_snapshot_and_all_prior_work_retired() {
    let mut byte = 0u8;
    let direct = Direct::new(&raw mut byte);
    let mut staged = direct.lock();
    staged.prior = 9;
    direct.marks[0].store(PENDING, Relaxed);
    direct.marks[1].store(8, Relaxed);
    for state in [(9, 9, true), (9, 10, false), (8, 8, false), (7, 8, false)] {
        assert!(!direct.replace_now(&staged, state));
        assert!(direct.pending());
        assert_eq!(direct.marks[1].load(Relaxed), 8);
    }
    assert!(direct.replace_now(&staged, (9, 9, false)));
    assert_eq!(direct.marks[0].load(Relaxed), 9);
    assert_eq!(direct.marks[1].load(Relaxed), 10);
    assert!(!direct.replace_now(&staged, (10, 10, false)));
    assert!(!direct.reserve_now(|| (9, 10, false)));
}

#[test]
fn take_while_staging_blocks_replacement_even_after_writer_unlocks() {
    let mut byte = 0u8;
    let direct = Direct::new(&raw mut byte);
    let mut staged = direct.lock();
    staged.prior = 4;
    direct.marks[0].store(PENDING, Relaxed);
    std::thread::scope(|scope| {
        let drain = scope.spawn(|| {
            direct.marks[0].store(6, Relaxed);
            assert!(direct.try_write().is_none());
        });
        drain.join().unwrap();
    });
    drop(staged);
    let writer = direct.lock();
    assert!(!direct.replace_now(&writer, (5, 5, false)));
    assert!(!direct.reserve_now(|| (5, 5, false)));
    assert!(direct.reserve_now(|| (6, 6, false)));
}

/// On by default, off by name (`crate::bufobj::direct_wanted`, which
/// gates every object's mapped copy and this module's line).
#[test]
fn object_direct_is_on_by_default_and_keeps_its_opt_out() {
    let asked = std::env::var("LARP_OBJECT_DIRECT").ok();
    let off = asked
        .as_deref()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no"));
    assert_eq!(crate::bufobj::direct_wanted(), !off);
    if asked.is_none() {
        assert!(crate::bufobj::direct_wanted(), "unset: on");
    }
}

#[test]
fn pending_hint_never_grants_a_write_after_a_take() {
    let mut byte = 0u8;
    let direct = Direct::new(&raw mut byte);
    assert!(!direct.pending());
    direct.marks[0].store(PENDING, Relaxed);
    assert!(direct.pending());
    direct.marks[0].store(17, Relaxed);
    assert!(!direct.pending());
    let _writer = direct.try_write().unwrap();
    assert!(!direct.reserve_now(|| (16, 17, false)));
    assert!(!direct.reserve_now(|| (17, 17, true)));
    assert!(direct.reserve_now(|| (17, 17, false)));
}

#[test]
fn mapped_first_write_serializes_closes_and_marks_the_next_cut() {
    let mut byte = 0u8;
    let direct = Direct::new(&raw mut byte);
    let first = direct.try_write().unwrap();
    assert!(direct.reserve_now(|| (8, 10, false)));
    assert_eq!(direct.marks[1].load(Relaxed), 11);
    assert!(direct.try_write().is_none());
    drop(first);
    // A later close before the cut can replace the same bytes. Once
    // the cut has seen them, the GPU must finish before the next one.
    let _writer = direct.try_write().unwrap();
    assert!(direct.reserve_now(|| (8, 10, false)));
    assert!(!direct.reserve_now(|| (10, 11, false)));
    assert!(direct.reserve_now(|| (11, 11, false)));
    assert_eq!(direct.marks[1].load(Relaxed), 12);
}

#[test]
fn contended_writer_cannot_reuse_a_pre_cut_decision() {
    let mut byte = 0u8;
    let direct = Direct::new(&raw mut byte);
    let first = direct.try_write().unwrap();
    assert!(direct.reserve_now(|| (5, 5, false)));
    let busy = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        scope.spawn(|| {
            assert!(direct.try_write().is_none());
            busy.wait();
            drop(direct.lock());
            let _writer = direct.try_write().unwrap();
            assert!(!direct.reserve_now(|| (5, 6, false)));
            assert_eq!(direct.marks[1].load(Relaxed), 6);
        });
        busy.wait();
        drop(first);
    });
}

#[test]
fn a_queued_copy_cannot_be_overtaken_when_the_writer_lock_opens() {
    let mut byte = 0u8;
    let direct = Direct::new(&raw mut byte);
    let gate = std::sync::Barrier::new(2);
    let first = direct.lock();
    std::thread::scope(|scope| {
        scope.spawn(|| {
            assert!(direct.try_write().is_none());
            gate.wait();
            let _guard = direct.lock();
            assert!(!direct.reserve_now(|| unreachable!("a queued copy blocks the write")));
            assert_eq!(direct.marks[1].load(Relaxed), 0);
        });
        gate.wait();
        direct.marks[0].store(PENDING, Relaxed);
        drop(first);
    });
    direct.marks[0].store(9, Relaxed);
    let _guard = direct.lock();
    assert!(!direct.reserve_now(|| (8, 9, false)));
    assert!(direct.reserve_now(|| (9, 9, false)));
}

#[test]
fn transient_collision_rechecks_every_guard_before_writing() {
    let mut byte = 0u8;
    let direct = Direct::new(&raw mut byte);
    let _writer = direct.try_write().unwrap();
    direct.marks[0].store(PENDING, Relaxed);
    assert!(!direct.reserve_now(|| unreachable!("pending under the send lock")));
    direct.marks[0].store(7, Relaxed);
    let mut progress = [(6, 7, false), (7, 7, false)].into_iter();
    assert!(direct.reserve_now(|| progress.next().unwrap()));
    assert_eq!(direct.marks[1].load(Relaxed), 8);
    for second in [(7, 8, false), (8, 9, true)] {
        let mut progress = [(7, 8, true), second].into_iter();
        assert!(!direct.reserve_now(|| progress.next().unwrap()));
        assert_eq!(direct.marks[1].load(Relaxed), 8);
    }
    let mut progress = [(8, 9, true), (8, 9, false)].into_iter();
    assert!(direct.reserve_now(|| progress.next().unwrap()));
    assert_eq!(direct.marks[1].load(Relaxed), 10);
}

#[test]
fn mapped_first_write_falls_back_across_a_cut_or_queued_copy() {
    let mut byte = 0u8;
    let direct = Direct::new(&raw mut byte);
    let _writer = direct.try_write().unwrap();
    assert!(!direct.reserve_now(|| (4, 5, true)));
    direct.marks[0].store(PENDING, Relaxed);
    assert!(!direct.reserve_now(|| (5, 5, false)));
    direct.marks[0].store(6, Relaxed);
    assert!(!direct.reserve_now(|| (5, 6, false)));
    assert_eq!(direct.marks[1].load(Relaxed), 0);
    assert!(direct.reserve_now(|| (6, 6, false)));
}
