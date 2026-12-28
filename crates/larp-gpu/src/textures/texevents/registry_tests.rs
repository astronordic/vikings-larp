use super::*;

#[test]
fn cancelled_detiles_refund_once_and_keep_their_fifo_turn() {
    let mut retired = Vec::new();
    let mut state = Bytes::Reading;
    assert_eq!(state.cancel(&mut retired), Some(0));
    assert!(state.pending());
    assert!(state.cancel(&mut retired).is_none());

    let mut early = Bytes::Waiting;
    assert_eq!(early.cancel(&mut retired), Some(0));
    assert!(!early.pending());
    assert!(early.cancel(&mut retired).is_none());

    let mut ready = Bytes::Read(None, 456);
    assert_eq!(ready.cancel(&mut retired), Some(456));
    assert!(!ready.pending());
    assert!(ready.cancel(&mut retired).is_none());
    assert!(retired.is_empty());
}

fn queued_texture(hosted: &Arc<Hosted>, address: u64, level: u32, read_by: ReadBy) -> Arc<Late> {
    let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
    let shape = Arc::new(make_shape(&key, level, true).unwrap());
    Late::new(hosted.clone(), shape, address, read_by)
}

fn budget_event(address: u64) -> Arc<Late> {
    let late = queued_texture(&Hosted::for_compaction_test(0), address, 0, ReadBy::Either);
    with_queue(|q| q.enqueue(late.clone(), 0, &[]));
    late
}

/// Runs `test` alone in a child process (returning `true` in the parent)
/// so global `QUEUE` / `REGISTRY` state cannot race sibling tests.
pub(crate) fn run_isolated(test: &str) -> bool {
    const CHILD: &str = "LARP_TEXEVENTS_ISOLATED_TEST";
    if std::env::var_os(CHILD).is_some() {
        return false;
    }
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(CHILD, "1")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("1 passed;"),
        "{test} failed:\n{stdout}{}",
        String::from_utf8_lossy(&output.stderr)
    );
    true
}

#[test]
fn cancelled_worker_refunds_once_before_or_during_publication() {
    if run_isolated(
        "textures::texevents::registry_tests::cancelled_worker_refunds_once_before_or_during_publication",
    ) {
        return;
    }
    let bound = upload_bound();
    // A published read remains charged until its own release. Its bytes
    // also make a second refund of a cancelled read observable.
    let kept = budget_event(1);
    kept.read_with(false, |charge| {
        *charge = Some(with_queue(|q| q.charge(128)));
        Bytes::Read(None, 0)
    });
    assert!(matches!(*kept.state(), Bytes::Read(None, 128)));
    for (address, result) in [(2, Bytes::Dropped), (3, Bytes::Read(None, 0))] {
        let late = budget_event(address);
        late.read_with(false, |charge| {
            *charge = Some(with_queue(|q| {
                assert!(q.may_upload(&late, false, bound - 128, bound));
                assert!(!q.may_upload(&late, false, bound - 127, bound));
                q.charge(64)
            }));
            release(address, 1, RELEASES);
            assert!(matches!(*late.state(), Bytes::Cancelled));
            with_queue(|q| {
                assert_eq!(q.bytes, 192);
                assert!(!q.may_upload(&late, false, 1, bound));
                assert!(!q.may_upload(&late, true, 1, bound));
            });
            result
        });
        assert!(matches!(*late.state(), Bytes::Dropped));
        release(address, 1, RELEASES);
        assert_eq!(with_queue(|q| q.bytes), 128);
    }
    release(1, 1, RELEASES);
    assert_eq!(with_queue(|q| q.bytes), 0);
}

#[test]
#[cfg_attr(debug_assertions, should_panic(expected = "upload refund exceeds the queued bytes"))]
fn excessive_refund_asserts_in_debug_and_saturates_in_release() {
    let mut queue = Queue::default();
    let charge = queue.charge(64);
    queue.bytes = 32;
    queue.refund(charge);
    assert_eq!(queue.bytes, 0);
}

#[test]
fn worker_refund_cannot_debit_the_next_drain_generation() {
    if run_isolated(
        "textures::texevents::registry_tests::worker_refund_cannot_debit_the_next_drain_generation",
    ) {
        return;
    }
    let late = budget_event(1);
    late.read_with(false, |charge| {
        *charge = Some(with_queue(|q| q.charge(64)));
        release(1, 1, RELEASES);
        // take normally waits for Cancelled. Force the budget rollover
        // here to exercise the epoch guard even if that ordering changes.
        with_queue(|q| q.clear_bytes());
        budget_event(2).read_with(false, |next| {
            *next = Some(with_queue(|q| q.charge(128)));
            Bytes::Read(None, 0)
        });
        Bytes::Dropped
    });
    assert_eq!(with_queue(|q| q.bytes), 128);
    let epoch = with_queue(|q| q.bytes_epoch);
    assert_eq!(take().unwrap().uploads.len(), 2);
    assert_eq!(with_queue(|q| (q.bytes, q.bytes_epoch)), (0, epoch + 1));
}

#[test]
fn panicking_deferred_worker_refunds_before_retry_or_cancellation() {
    if run_isolated(
        "textures::texevents::registry_tests::panicking_deferred_worker_refunds_before_retry_or_cancellation",
    ) {
        return;
    }
    let shard = Arc::new(Shard::default());
    let bound = upload_bound();
    for cancel in [false, true] {
        let late = budget_event(1);
        let done = late.read_turn(ReadTurn::Defer(&shard), |charge| {
            *charge = Some(with_queue(|q| q.charge(bound)));
            if cancel {
                release(1, 1, RELEASES);
            }
            panic!("failure after cutting the upload");
        });
        assert_eq!(done, cancel);
        assert_eq!(with_queue(|q| q.bytes), 0);
        if cancel {
            assert!(matches!(*late.state(), Bytes::Dropped));
        } else {
            assert!(matches!(*late.state(), Bytes::Waiting));
            late.read_with(true, |_| Bytes::Read(None, 0));
            assert!(matches!(*late.state(), Bytes::Read(None, 0)));
        }
    }
}

#[test]
fn drain_timeout_reports_once_off_lock_and_still_requires_reader_completion() {
    use std::sync::mpsc;
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(5);
    for cancelled in [false, true] {
        let late = queued_texture(&Hosted::for_compaction_test(0), 1, 0, ReadBy::Either);
        *late.state() = if cancelled { Bytes::Cancelled } else { Bytes::Reading };
        let worker = late.clone();
        let (tx, rx) = mpsc::channel();
        let (done, finished) = mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let state = worker.wait_for_worker(worker.state(), Duration::ZERO, |flag| {
                assert!(worker.state.try_lock().is_ok());
                tx.send(flag).unwrap();
            });
            done.send(matches!(*state, Bytes::Dropped)).unwrap();
        });
        assert_eq!(rx.recv_timeout(LIMIT).unwrap(), cancelled);
        assert!(finished.try_recv().is_err());
        let mut state = late.state();
        assert!(matches!(*state, Bytes::Reading | Bytes::Cancelled));
        *state = Bytes::Dropped;
        drop(state);
        late.settled.notify_all();
        assert!(finished.recv_timeout(LIMIT).unwrap());
        waiter.join().unwrap();
        assert!(rx.try_recv().is_err());
        let state = late.wait_for_worker(late.state(), Duration::ZERO, |_| unreachable!());
        assert!(matches!(*state, Bytes::Dropped));
    }
}

#[test]
fn drain_observes_completion_during_wait_reporting_without_another_wake() {
    let late = queued_texture(&Hosted::for_compaction_test(0), 1, 0, ReadBy::Either);
    *late.state() = Bytes::Reading;
    let state = late.wait_for_worker(late.state(), std::time::Duration::ZERO, |_| {
        *late.state() = Bytes::Read(None, 0);
        late.settled.notify_all();
    });
    assert!(matches!(*state, Bytes::Read(..)));
}

#[test]
fn deferred_reads_keep_address_order_and_drain_in_submission_order() {
    use std::sync::mpsc;
    use std::time::Duration;

    if run_isolated(
        "textures::texevents::registry_tests::deferred_reads_keep_address_order_and_drain_in_submission_order",
    ) {
        return;
    }
    const LIMIT: Duration = Duration::from_secs(5);
    let shard = Arc::new(Shard::default());
    let [a, b, c] = [0, 1, 2].map(Hosted::for_compaction_test);
    let events = [
        queued_texture(&a, 0x1000, 2, ReadBy::DrainOnly),
        queued_texture(&a, 0x1000, 1, ReadBy::Either),
        queued_texture(&a, 0x1000, 0, ReadBy::Either),
        queued_texture(&b, 0x2000, 2, ReadBy::Either),
        queued_texture(&b, 0x2000, 1, ReadBy::Either),
        queued_texture(&c, 0x3000, 0, ReadBy::Either),
    ];
    with_queue(|q| {
        for event in &events {
            q.enqueue(event.clone(), 0, std::slice::from_ref(&shard));
        }
    });
    let (tx, rx) = mpsc::channel();
    let (go, resume) = mpsc::channel();
    let reader = shard.clone();
    let worker = std::thread::spawn(move || {
        reader.run_deferred(|late, _| {
            if (late.address, late.shape.base) == (0x2000, 2) {
                return Bytes::Waiting; // Over upload_bound, must wait for the drain.
            }
            let prev = late.hosted.read_for_copy(late.address, &late.shape, 0);
            tx.send((late.address, late.shape.base, prev)).unwrap();
            if (late.address, late.shape.base) == (0x1000, 1) {
                resume.recv_timeout(LIMIT).unwrap();
            }
            Bytes::Read(None, 0)
        });
    });
    // The sentinel proves both blocked heads and their followers were
    // encountered, with no timing assumption about worker scheduling.
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (0x3000, 0, NEVER_READ));
    for event in &events[..5] {
        assert!(matches!(*event.state(), Bytes::Waiting));
    }
    events[0].read_with(true, |_| {
        assert_eq!(a.read_for_copy(0x1000, &events[0].shape, 0), NEVER_READ);
        Bytes::Read(None, 0)
    });
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (0x1000, 1, 2));
    // A second external wake while the first address is resuming
    // must survive even if no further reads arrive.
    events[3].read_with(true, |_| {
        assert_eq!(b.read_for_copy(0x2000, &events[3].shape, 0), NEVER_READ);
        Bytes::Read(None, 0)
    });
    go.send(()).unwrap();
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (0x1000, 0, 1));
    assert_eq!(rx.recv_timeout(LIMIT).unwrap(), (0x2000, 1, 2));
    lock(&shard.waiting).push_back(ShardWork::Stop);
    shard.ready.notify_one();
    worker.join().unwrap();
    assert!(events.iter().all(|event| matches!(*event.state(), Bytes::Read(..))));
    assert_eq!(a.queued.load(Relaxed), 3);
    let drained = take().unwrap();
    assert_eq!(drained.uploads.len(), events.len());
    for (upload, event) in drained.uploads.iter().zip(&events) {
        assert!(Arc::ptr_eq(&upload.hosted, &event.hosted));
        assert_eq!(upload.hosted.queued.load(Relaxed), 0);
        assert_eq!(upload.hosted.sent.load(Relaxed), 0);
        assert!(!upload.hosted.ready());
        assert!(matches!(*event.state(), Bytes::Dropped));
    }
    assert!(take().is_none());
    assert!(lock(&shard.waiting).is_empty());
}

#[test]
fn only_external_settlement_wakes_a_blocked_head_once() {
    let shard = Arc::new(Shard::default());
    let hosted = Hosted::for_compaction_test(0);
    let event = |address| queued_texture(&hosted, address, 0, ReadBy::Either);
    let mut retired = Vec::new();
    let head = event(1);
    assert!(!head.read_turn(ReadTurn::Defer(&shard), |_| Bytes::Waiting));
    for address in 2..=257 {
        let other = event(address);
        assert!(other.read_turn(ReadTurn::Defer(&shard), |_| Bytes::Read(None, 0)));
        assert!(other.deferred.get().is_none());
        assert_eq!(other.discard(&mut retired), Some(0));
    }
    assert!(lock(&shard.waiting).is_empty());
    head.read_with(true, |_| Bytes::Read(None, 0));
    assert_eq!(head.discard(&mut retired), Some(0));
    assert_eq!(head.discard(&mut retired), None);
    assert!(matches!(lock(&shard.waiting).pop_front(), Some(ShardWork::Resume(1))));
    assert!(lock(&shard.waiting).is_empty());

    let cancelled = event(2);
    cancelled.read_with(true, |_| {
        assert!(!cancelled.read_turn(ReadTurn::Defer(&shard), |_| unreachable!()));
        assert_eq!(cancelled.discard(&mut retired), Some(0));
        assert!(matches!(*cancelled.state(), Bytes::Cancelled));
        assert!(lock(&shard.waiting).is_empty());
        Bytes::Read(None, 0)
    });
    assert!(matches!(*cancelled.state(), Bytes::Dropped));
    assert!(matches!(lock(&shard.waiting).pop_front(), Some(ShardWork::Resume(2))));
    assert!(lock(&shard.waiting).is_empty());
    assert!(retired.is_empty());
}

#[test]
fn release_resumes_followers_only_until_the_next_blocker() {
    let shard = Arc::new(Shard::default());
    let hosted = Hosted::for_compaction_test(0);
    let head = queued_texture(&hosted, 1, 2, ReadBy::DrainOnly);
    let next = queued_texture(&hosted, 1, 1, ReadBy::DrainOnly);
    let follower = queued_texture(&hosted, 1, 0, ReadBy::Either);
    for item in [&head, &next, &follower] {
        shard.push(item.clone());
    }
    for address in [2, 3] {
        shard.push(queued_texture(&hosted, address, 0, ReadBy::Either));
    }
    lock(&shard.waiting).push_back(ShardWork::Stop);
    let mut reads = Vec::new();
    let mut retired = Vec::new();
    shard.run_deferred(|late, _| {
        reads.push(late.address);
        match late.address {
            2 => {
                head.discard(&mut retired).unwrap();
            }
            3 => {
                next.discard(&mut retired).unwrap();
            }
            _ => {}
        }
        Bytes::Read(None, 0)
    });
    assert_eq!(reads, [2, 3, 1]);
    assert!(matches!(*head.state(), Bytes::Dropped));
    assert!(matches!(*next.state(), Bytes::Dropped));
    assert!(matches!(*follower.state(), Bytes::Read(..)));
    assert!(lock(&shard.waiting).is_empty());
    assert!(retired.is_empty());
}

#[test]
fn deferred_shutdown_releases_followers_and_leaves_the_drain_in_charge() {
    let shard = Arc::new(Shard::default());
    let weak = Arc::downgrade(&shard);
    let hosted = Hosted::for_compaction_test(0);
    let head = queued_texture(&hosted, 1, 1, ReadBy::DrainOnly);
    let follower = queued_texture(&hosted, 1, 0, ReadBy::Either);
    shard.push(head.clone());
    shard.push(follower.clone());
    lock(&shard.waiting).push_back(ShardWork::Stop);
    shard.run_deferred(|_, _| unreachable!());
    assert!(head.deferred.get().is_some());
    assert_eq!(Arc::strong_count(&follower), 1);
    drop(shard);
    assert!(weak.upgrade().is_none());
    let mut retired = Vec::new();
    assert_eq!(head.discard(&mut retired), Some(0));
    follower.read_with(true, |_| Bytes::Read(None, 0));
    assert!(matches!(*follower.state(), Bytes::Read(..)));
}

#[test]
fn texture_reader_sizing_and_routing() {
    assert_eq!(texture_threads(12, None), 2);
    // <=16 logical threads keep two readers (`mips::pool_workers`).
    assert_eq!(texture_threads(16, None), 2);
    assert_eq!(texture_threads(18, None), 3);
    assert_eq!(texture_threads(12, Some(" 1 ")), 1);
    assert_eq!(texture_threads(12, Some("8")), 8);
    for invalid in ["0", "9", "bogus"] {
        assert_eq!(texture_threads(12, Some(invalid)), 2);
    }
    assert_eq!(shard_index(0x1000, 2), 1);
    assert_eq!(shard_index(0x100_0000, 2), 1);
    assert_eq!(shard_index(0x100_1000, 2), 0);
}

#[test]
fn texture_shards_read_in_address_order_even_with_collisions() {
    let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
    let shape = Arc::new(make_shape(&key, 0, true).unwrap());
    let hosted = Hosted::for_compaction_test(0);
    let shards = [Shard::default(), Shard::default()];
    let events = [0x1000, 0x2000, 0x3000, 0x1000, 0x2000, 0x1000]
        .map(|address| Late::new(hosted.clone(), shape.clone(), address, ReadBy::Either));
    for late in &events {
        shards[shard_index(late.address, shards.len())].push(late.clone());
    }
    // Drain the second shard first. Same-address events and collisions
    // both retain their original order, independently of the first.
    for (index, expected) in [(1, &[0, 2, 3, 5][..]), (0, &[1, 4][..])] {
        assert_eq!(lock(&shards[index].waiting).len(), expected.len());
        for &i in expected {
            assert!(Arc::ptr_eq(&shards[index].pop(), &events[i]));
        }
    }
}

#[test]
fn drain_skips_only_the_completed_prefix_of_the_same_queue() {
    let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
    let shape = Arc::new(make_shape(&key, 1, true).unwrap());
    let event = || Late::new(Hosted::for_compaction_test(0), shape.clone(), 0x1000, ReadBy::Either);
    let mut q = Queue::default();
    let first = event();
    q.uploads.push(Pending { late: first.clone(), frame: 0 });
    let read = Some((0, first));
    assert!(q.after_read(&read).is_empty());
    q.uploads.push(Pending { late: event(), frame: 0 });
    assert_eq!(q.after_read(&read).len(), 1);
    q.uploads.remove(0);
    assert_eq!(q.after_read(&read).len(), 1);
}

#[test]
fn ours_blocks_same_address_placed_until_the_drain_publishes() {
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(5);
    let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
    let hosted = Hosted::for_compaction_test(0);
    let event = |level, read_by| {
        Late::new(hosted.clone(), Arc::new(make_shape(&key, level, true).unwrap()), 0x1000, read_by)
    };
    let mut queue = Queue::default();
    let shards = [Arc::new(Shard::default())];
    queue.enqueue(event(2, ReadBy::DrainOnly), 0, &shards); // ours
    queue.enqueue(event(1, ReadBy::Either), 0, &shards); // placed
    let ours = &queue.uploads[0].late;
    let placed = &queue.uploads[1].late;
    assert_eq!(lock(&shards[0].waiting).len(), 2);

    let (arrived, started) = mpsc::sync_channel(0);
    let (published, result) = mpsc::channel();
    let worker = std::thread::spawn(move || {
        for i in 0..2 {
            let late = shards[0].pop();
            if i == 0 {
                arrived.send(()).unwrap();
            }
            late.read_with(false, |_| {
                published.send(late.hosted.read_for_copy(late.address, &late.shape, 0)).unwrap();
                Bytes::Read(None, 0)
            });
        }
    });
    started.recv_timeout(LIMIT).unwrap();
    assert_eq!(result.recv_timeout(Duration::from_millis(50)), Err(RecvTimeoutError::Timeout));
    assert!(matches!(*ours.state(), Bytes::Waiting));
    ours.read_with(true, |_| {
        assert!(matches!(*placed.state(), Bytes::Waiting));
        assert_eq!(hosted.read_for_copy(ours.address, &ours.shape, 0), NEVER_READ);
        Bytes::Read(None, 0)
    });
    assert_eq!(result.recv_timeout(LIMIT).unwrap(), 2);
    worker.join().unwrap();
    assert_eq!(hosted.present.load(Relaxed), 1);
}

#[test]
fn drain_and_shard_publish_same_address_reads_in_fifo_order() {
    use std::sync::mpsc::{self, RecvTimeoutError};
    use std::time::Duration;

    const LIMIT: Duration = Duration::from_secs(5);
    let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
    for deferred in [false, true] {
        let hosted = Hosted::for_compaction_test(0);
        let event = |level| {
            Late::new(hosted.clone(), Arc::new(make_shape(&key, level, true).unwrap()), 0x1000, ReadBy::Either)
        };
        let (first, second) = (event(2), event(1));
        let shard = Shard::default();
        shard.push(first.clone());
        shard.push(second.clone());
        let (go, ready) = mpsc::channel();
        let (arrived, started) = mpsc::sync_channel(0);
        let (published, result) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let older = shard.pop();
            if deferred {
                older.read_with(false, |_| {
                    arrived.send(()).unwrap();
                    Bytes::Waiting
                });
            } else {
                ready.recv_timeout(LIMIT).unwrap();
                arrived.send(()).unwrap();
                read_late(&older, false);
            }
            let newer = shard.pop();
            let mut before = None;
            newer.read_with(false, |_| {
                before = Some(newer.hosted.read_for_copy(newer.address, &newer.shape, 0));
                Bytes::Read(None, 0)
            });
            published.send(before).unwrap();
        });
        // Either the drain claimed the read first, or the worker had
        // to hand it back because the upload bound was reached.
        if deferred {
            started.recv_timeout(LIMIT).unwrap();
        }
        first.read_with(true, |_| {
            if !deferred {
                go.send(()).unwrap();
                started.recv_timeout(LIMIT).unwrap();
            }
            assert_eq!(result.recv_timeout(Duration::from_millis(50)), Err(RecvTimeoutError::Timeout));
            assert!(matches!(*first.state(), Bytes::Reading));
            assert_eq!(hosted.read_for_copy(first.address, &first.shape, 0), NEVER_READ);
            Bytes::Read(None, 0)
        });
        assert_eq!(result.recv_timeout(LIMIT).unwrap(), Some(2));
        assert!(matches!(*first.state(), Bytes::Read(..)));
        assert!(matches!(*second.state(), Bytes::Read(..)));
        assert_eq!(hosted.present.load(Relaxed), 1);
        worker.join().unwrap();
    }
}

#[test]
fn sent_advances_only_through_a_matching_texture_and_releases_each_predecessor() {
    let mut registry = Registry::default();
    let handle = crate::mips::HANDLE | (1 << 24) | 17;
    // One linear RGBA8 level, no host resource or device required.
    let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
    let shape = Arc::new(make_shape(&key, 0, true).unwrap());
    let make = || Arc::new(Hosted::described(Default::default(), key, MIP_HANDLE));
    let entry = |hosted: &Arc<Hosted>, serial| {
        hosted.enter();
        Entry {
            key, first: 0, serial, kind: LEVELS, shape: shape.clone(), hosted: hosted.clone(),
            hash: None, frame: 0,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        }
    };
    let (old, passed, shown, later) = (make(), make(), make(), make());
    registry.entries.insert(handle, entry(&old, 1));
    registry.waiting.insert(handle, vec![entry(&passed, 2), entry(&shown, 3), entry(&later, 4)]);
    assert!(!handle_sent_in(&mut registry, handle, &make()));
    assert_eq!(registry.entries[&handle].serial, 1);
    assert_eq!(registry.waiting[&handle].len(), 3);
    assert!(handle_sent_in(&mut registry, handle, &shown));
    assert_eq!(registry.entries[&handle].serial, 3);
    assert_eq!(registry.waiting[&handle].len(), 1);
    assert!(old.left.load(Relaxed) && passed.left.load(Relaxed));
    assert!(!shown.left.load(Relaxed) && !later.left.load(Relaxed));
    assert!(!handle_sent_in(&mut registry, handle, &passed));
    assert!(handle_sent_in(&mut registry, handle, &later));
    assert_eq!(registry.entries[&handle].serial, 4);
    assert!(registry.waiting.is_empty());
    assert!(shown.left.load(Relaxed));
    assert!(!later.left.load(Relaxed));
    registry.remove_entry(handle);
    assert!(later.left.load(Relaxed));
}

#[test]
fn unchanged_view_stays_coarse_until_the_matching_fine_texture_drains() {
    let mut registry = Registry::default();
    let handle = crate::mips::HANDLE | (1 << 24) | 18;
    // Seven linear RGBA8 levels. The same 2D view requests levels 1..7 throughout.
    let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
    let mut desc = [0; 16];
    desc[0] = 28;
    desc[1] = 4;
    desc[4] = 1;
    desc[5] = 6;
    desc[10] = handle as u32;
    desc[11] = (handle >> 32) as u32;
    let view = View::Placed(false, key, desc);
    let entry = |first, serial| {
        let shape = Arc::new(make_shape(&key, first, true).unwrap());
        let hosted = Arc::new(Hosted::described(Default::default(), shape.desc, MIP_HANDLE));
        hosted.enter();
        Entry {
            key, first, serial, kind: LEVELS, shape, hosted, hash: None, frame: 0,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        }
    };
    let visible = |r: &Registry, expected: &Arc<Hosted>, first: u32, count: u32| {
        let found = find(r, &view);
        let (texture, words) = found.texture.unwrap();
        assert!(Arc::ptr_eq(&texture, expected));
        // Both host textures start at mip zero, but at different title levels.
        let base = r.entries[&handle].shape.base;
        assert_eq!((base + crate::resource::first_mip(&words), words[5]), (first, count));
        assert_eq!(found.clamped, first != desc[4]);
    };

    let old = entry(3, 1);
    let coarse = old.hosted.clone();
    coarse.set_sent(1);
    registry.entries.insert(handle, old);
    visible(&registry, &coarse, 3, 4);

    // Seed handle_shows' waiting state without touching the shared registry or watchers.
    let pending = entry(1, 2);
    let fine = pending.hosted.clone();
    registry.waiting.insert(handle, vec![pending]);
    visible(&registry, &coarse, 3, 4);

    let unrelated = Arc::new(Hosted::described(Default::default(), fine.title, MIP_HANDLE));
    unrelated.set_sent(2);
    assert!(!handle_sent_in(&mut registry, handle, &unrelated));
    visible(&registry, &coarse, 3, 4);

    fine.set_sent(3);
    visible(&registry, &coarse, 3, 4);
    assert!(handle_sent_in(&mut registry, handle, &fine));
    visible(&registry, &fine, 1, 6);
    registry.remove_entry(handle);
}

/// One sent texture and one pending texture with the same description.
fn slot_texture(address: u64, sent: bool) -> View {
    let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
    let shape = Arc::new(make_shape(&key, 0, true).unwrap());
    let hosted = Arc::new(Hosted::described(Default::default(), shape.desc, MIP_HANDLE));
    hosted.enter();
    if sent {
        hosted.set_sent(1);
    }
    with_registry(|r| {
        assert!(r.entries.insert(address, Entry {
            key, first: 0, serial: 1, kind: LEVELS, shape, hosted, hash: None, frame: 0,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        }).is_none());
    });
    let mut desc = [0; 16];
    desc[..6].copy_from_slice(&[28, 4, 5768, 0, 0, 1]);
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    View::Placed(false, key, desc)
}

#[test]
fn six_workers_reject_colliding_misses_while_registry_is_locked() {
    use std::sync::mpsc;
    use std::time::Duration;

    let address = crate::mips::HANDLE | 0x200_0a01;
    let ready = slot_texture(address, true);
    let pending = slot_texture(address + 1, false);
    let [shown, held, freed, misses @ ..] = slots::collisions::<9>(0x1000_0000_0000_0000);
    assert!(matches!(hold(shown, 1, &ready, false), Hold::Make(..)));
    assert!(matches!(hold(held, 2, &pending, false), Hold::Keep));
    assert!(matches!(hold(freed, 1, &ready, false), Hold::Make(..)));
    slot_freed(freed);

    std::thread::scope(|scope| {
        let (tx, rx) = mpsc::channel();
        // Drop the lock before joining on failure, too.
        let complete = with_registry(|_| {
            for handle in misses {
                let tx = tx.clone();
                scope.spawn(move || {
                    for _ in 0..2500 {
                        not_held(handle);
                        not_shown(handle);
                        unshown(handle);
                        record_as_made(handle);
                        assert!(!freed_held(handle, None, false));
                        assert!(freed_held(freed, None, true));
                    }
                    tx.send(()).unwrap();
                });
            }
            drop(tx);
            misses.iter().all(|_| rx.recv_timeout(Duration::from_secs(10)).is_ok())
        });
        assert!(complete, "a buffer worker waited on the locked registry");
    });
    assert_eq!(slots::get(shown), slots::SHOWN);
    assert_eq!(slots::get(held), slots::HELD);
    assert_eq!(slots::get(freed), slots::FREED);
    not_shown(shown);
    not_held(held);
    slot_returning(freed);
    assert!(!freed_held(freed, None, false));
    with_queue(|q| q.unbind.retain(|(h, _)| *h != freed));
    with_registry(|r| {
        r.remove_entry(address);
        r.remove_entry(address + 1);
    });
}

#[test]
fn a_slot_on_a_released_texture_is_told_of_the_one_placed_there_since() {
    let address = crate::mips::HANDLE | 0x200_0c01;
    let view = slot_texture(address, true);
    let [slot, other] = slots::collisions::<2>(0x3000_0000_0000_0000);
    assert!(matches!(hold(slot, 1, &view, false), Hold::Make(..)));
    assert_eq!(slots::get(slot), slots::SHOWN);
    // It shows the texture there is.
    assert!(!placed_again(slot));
    assert_eq!(release(address, 1, at::HANDLE_RELEASES), 1);
    assert_eq!(slots::get(slot), slots::SHOWN | slots::LINGERS);
    // Nothing is there: the slot keeps the released one, and its record
    // names no texture.
    assert!(!placed_again(slot));
    assert!(peek_ready(&view).is_none());
    // The same view placed there again: the record's words are the same.
    let view = slot_texture(address, true);
    assert!(placed_again(slot) && !placed_again(other));
    assert_eq!(peek_ready(&view), Some(true));
    // Made of it, the slot lingers no more.
    assert!(matches!(hold(slot, 1, &view, false), Hold::Make(..)));
    assert_eq!(slots::get(slot), slots::SHOWN);
    assert!(!placed_again(slot));
    with_queue(|q| q.unbind.retain(|(h, _)| *h != slot));
    not_shown(slot);
    assert_eq!(slots::get(slot), 0);
    with_registry(|r| r.remove_entry(address));
}

#[test]
fn concurrent_holds_teardown_and_freed_slot_reuse() {
    // (Another test's host may drain the queue meanwhile and keep a part of the textures for lists it never ends.)
    if run_isolated("textures::texevents::registry_tests::concurrent_holds_teardown_and_freed_slot_reuse") {
        return;
    }
    let address = crate::mips::HANDLE | 0x200_0b01;
    let ready = slot_texture(address, true);
    let pending = slot_texture(address + 1, false);
    let [shared, workers @ ..] = slots::collisions::<7>(0x2000_0000_0000_0000);
    let start = std::sync::Barrier::new(workers.len());
    std::thread::scope(|scope| {
        for slot in workers {
            let (start, ready, pending) = (&start, &ready, &pending);
            scope.spawn(move || {
                start.wait();
                for i in 0..256 {
                    // Race on one handle while independently checking
                    // every state on another handle in the same bucket.
                    assert!(matches!(hold(shared, 2, pending, true), Hold::Keep));
                    if i % 2 == 0 {
                        not_held(shared);
                    } else {
                        not_shown(shared);
                    }
                    assert!(matches!(hold(slot, 2, pending, false), Hold::Keep));
                    assert!(!linger_over(slot));
                    record_as_made(slot);
                    assert_eq!(slots::get(slot), 0);
                    assert!(matches!(hold(slot, 1, ready, false), Hold::Make(..)));
                    slot_writing(slot, 2);
                    assert!(matches!(hold(slot, 2, pending, true), Hold::Keep));
                    assert_eq!(slots::get(slot), slots::SHOWN | slots::HELD | slots::WRITTEN);
                    if i % 2 == 0 {
                        not_held(slot);
                        assert_eq!(slots::get(slot), slots::SHOWN | slots::WRITTEN);
                    }
                    slot_freed(slot);
                    assert_eq!(slots::get(slot), slots::FREED);
                    // Simulate a stale mirror that read its record
                    // before the free and only now enters hold.
                    assert!(matches!(hold(slot, 1, ready, false), Hold::Keep));
                    not_shown(slot);
                    assert!(freed_held(slot, None, false));
                    assert!(!linger_over(slot));
                    assert!(!freed_held(slot, Some(ready), false));
                    assert!(linger_over(slot));
                    assert_eq!(slots::get(slot), 0);
                }
            });
        }
    });
    assert_eq!(slots::get(shared), 0);
    with_queue(|q| q.unbind.retain(|(h, _)| !workers.contains(h)));
    with_registry(|r| {
        assert!(!r.by_address.contains_key(&address));
        assert!(!r.held.contains_key(&shared));
        assert_eq!(Arc::strong_count(&r.entries[&address].hosted), 1);
        assert_eq!(Arc::strong_count(&r.entries[&(address + 1)].hosted), 1);
        r.remove_entry(address);
        r.remove_entry(address + 1);
    });
}

#[test]
fn showed_same_with_matching_key_returns_unchanged_without_rotating_or_remaking() {
    // Ported from VODKA v0.7.7 7b81822 (GPL-3.0-or-later).
    let address = crate::mips::HANDLE | (1 << 24) | 0x4b4;
    let slots = [0u64; 8];
    let slot = slots.as_ptr() as u64;
    let other = slot + 32;
    let key = [3, 0, 0, 0, 64, 0, 64, 0x70001, 28, 1, 0, 1, 0, 0];
    let mut desc = [0; 16];
    desc[..6].copy_from_slice(&[28, 4, 5768, 0, 0, 7]);
    desc[10] = address as u32;
    desc[11] = (address >> 32) as u32;
    let view = View::Placed(false, key, desc);
    let insert = |r: &mut Registry| {
        let shape = Arc::new(make_shape(&key, 0, true).unwrap());
        let hosted = Arc::new(Hosted::described(Default::default(), shape.desc, MIP_HANDLE));
        hosted.enter();
        hosted.set_sent(1);
        assert!(r.entries.insert(address, Entry {
            key, first: 0, serial: 1, kind: LEVELS, shape, hosted, hash: None, frame: 0,
            #[cfg(feature = "diagnostics")]
            chain: Default::default(),
        }).is_none());
    };
    let record = 1 << 32 | 42;
    let drain = |same_key, force_level_refresh| {
        hold_for(slot, record, &view, HoldFor::Drain { same_key, force_level_refresh })
    };
    let unchanged = |j: Judged| matches!(j, Judged::Unchanged);
    let make = |j: Judged| matches!(j, Judged::Hold(Hold::Make(..)));
    with_registry(|r| {
        insert(r);
        let found = find(r, &view);
        r.show(slot, &view, &found, None);
        r.show(other, &view, &found, None);
        r.publish_slot(slot);
        r.publish_slot(other);
    });
    let order = || with_registry(|r| collect_slots_showing(&[address], &r.by_address));
    assert!(unchanged(drain(true, false)));
    assert_eq!(order(), [slot, other]);
    assert!(make(drain(true, true)));
    assert_eq!(order(), [other, slot]);
    assert!(make(drain(false, false)));
    // A write or a draw never skips.
    assert!(make(hold_for(slot, record, &view, HoldFor::Write)));
    assert!(matches!(hold(slot, record, &view, false), Hold::Make(..)));

    // The same record and resource can resolve to different mip words.
    with_registry(|r| r.by_handle.get_mut(&slot).unwrap().resolved[4] = 2);
    assert!(make(drain(true, false)));
    let hosted = with_registry(|r| r.entries[&address].hosted.clone());
    hosted.ready.store(false, Relaxed);
    assert!(make(drain(true, false)));
    hosted.set_sent(1);
    with_slot(slot, |r| r.held.insert(slot, Held {
        key: record, hosted, started: 0, frame: 0, due: false, nothing: false,
    }));
    assert!(matches!(drain(true, false), Judged::Hold(Hold::Keep)));
    assert!(due().contains(&slot));
    assert!(make(drain(true, false)));
    assert!(!with_registry(|r| r.held.contains_key(&slot)));

    with_registry(|r| {
        let shown = r.by_handle.remove(&slot).unwrap();
        let (_, old) = r.by_address.get_mut(&address).unwrap().pop().unwrap();
        r.lingering.insert(slot, (shown, old));
    });
    assert!(make(drain(true, false)));
    with_registry(|r| {
        r.remove_entry(address);
        insert(r);
    });
    assert!(make(drain(true, false)));
    with_registry(|r| {
        r.forget_slot(slot);
        r.forget_slot(other);
        r.publish_slot(slot);
        r.publish_slot(other);
        r.remove_entry(address);
    });
}

#[test]
fn rebind_updates_the_resource_and_view_without_losing_other_slots() {
    let mut registry = Registry::default();
    let make = || Arc::new(Hosted::described(Default::default(), [0; 14], MIP_HANDLE));
    let (first, second) = (make(), make());
    let show = |r: &mut Registry, slot, address, level, hosted: &Arc<Hosted>| {
        let mut desc = [0; 16];
        desc[10] = address;
        desc[4] = level;
        let view = View::Placed(false, [0; 14], desc);
        let found = Found { texture: Ok((hosted.clone(), [0; 10])), miss: None, clamped: false };
        let position = r.by_address.get(&u64::from(address)).and_then(|v| v.iter().position(|(h, _)| *h == slot));
        r.show(slot, &view, &found, position);
    };
    show(&mut registry, 1, 4096, 0, &first);
    show(&mut registry, 1, 4096, 1, &second);
    assert_eq!(registry.by_handle[&1].view[4], 1);
    assert_eq!(registry.by_address[&4096].len(), 1);
    assert!(Arc::ptr_eq(&registry.by_address[&4096][0].1, &second));
    assert_eq!(Arc::strong_count(&first), 1);
    show(&mut registry, 2, 4096, 0, &first);
    show(&mut registry, 1, 4096, 2, &first);
    assert_eq!(registry.by_handle[&1].view[4], 2);
    assert_eq!(collect_slots_showing(&[4096], &registry.by_address), [2, 1]);
    assert!(Arc::ptr_eq(&registry.by_address[&4096][1].1, &first));
    assert_eq!(Arc::strong_count(&second), 1);
    show(&mut registry, 1, 8192, 0, &first);
    assert_eq!(registry.by_address[&4096][0].0, 2);
    assert_eq!(registry.by_address[&8192][0].0, 1);
    registry.forget_slot(1);
    assert!(!registry.by_address.contains_key(&8192));
    assert_eq!(registry.by_handle.len(), 1);
}
