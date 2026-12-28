use super::*;
use crate::queue::Written;
use crate::queues::{COMPUTE, GRAPHICS};

fn run(queue: usize, fence: u64) -> Late {
    run_copied(queue, fence, 0)
}

fn run_copied(queue: usize, fence: u64, copied: u64) -> Late {
    Late::Run(Flight {
        number: fence,
        queue,
        fence,
        copied,
        lists: Vec::new(),
        order: Vec::new(),
        card: None,
        back: Vec::new(),
        closed: Vec::new(),
        backs: Vec::new(),
        touch: None,
        layers: Vec::new(),
        sent_at: Default::default(),
        at: std::time::Instant::now(),
    })
}

#[test]
#[ignore = "requires an isolated D3D12 host with late submissions"]
fn fence_settle_releases_submission_lock_and_stops_at_the_published_prefix() {
    use super::wait_test_support::QueueGate;
    use std::sync::mpsc::channel;
    use std::time::Duration;

    let host = host().expect("D3D12 host");
    assert!(late());
    let first = host.new_list().unwrap();
    let second = host.new_list().unwrap();
    first.close();
    second.close();
    let timeout = Duration::from_secs(5);
    let gate = QueueGate::new(host, GRAPHICS, timeout);
    let prefix = host.execute_own(&first);
    assert!(prefix > finished());
    let (checking, checked) = channel();
    let (done, waited) = channel();
    let waiter = std::thread::spawn(move || {
        settle_for_fence(|| {
            // The first check proves the waiter has taken its snapshot.
            let _ = checking.send(());
            false
        });
        done.send(()).unwrap();
    });
    checked.recv_timeout(timeout).unwrap();
    assert!(host.submitted.try_lock().is_ok());
    let later = QueueGate::new(host, GRAPHICS, timeout);
    let tail = host.execute_own(&second);
    assert!(tail > prefix && gate.is_closed());
    assert!(waited.try_recv().is_err());
    drop(gate);
    waited.recv_timeout(timeout).unwrap();
    waiter.join().unwrap();
    assert!(later.is_closed());
    assert_eq!(finished(), prefix);
    drop(later);
    settle_now(WHY_SYNC);
    assert_eq!(finished(), tail);
}

#[test]
fn private_completion_reuses_proven_values_and_never_caches_removal() {
    let known = Completion::default();
    assert_eq!(known.through(0, || panic!("idle queue")), 0);
    assert_eq!(known.through(4, || 3), 3);
    assert_eq!(known.through(2, || panic!("already completed")), 3);
    assert_eq!(known.through(4, || u64::MAX), u64::MAX);
    assert_eq!(known.through(4, || 6), 6);
    assert_eq!(known.through(6, || panic!("equal target")), 6);
    // An older query racing with a newer one cannot lower the bound.
    known.through(7, || {
        known.through(10, || 10);
        7
    });
    assert_eq!(known.through(10, || panic!("lost the newer completion")), 10);
}

#[test]
fn relay_queries_each_queue_once_only_when_reached() {
    let mut line = Line::new();
    let mut batch = Vec::new();
    line.line = vec![run(GRAPHICS, 1), run(GRAPHICS, 2), run(GRAPHICS, 3), run(COMPUTE, 1)];
    let mut calls = [0; 2];
    line.take_ready(|q| {
        calls[q] += 1;
        2
    }, &mut batch).unwrap();
    assert_eq!(calls[GRAPHICS], 1);
    assert_eq!(calls[COMPUTE], 0);
    assert_eq!(batch.len(), 2);
    assert_eq!(line.line.len(), 2);
}

#[test]
fn relay_stops_at_the_first_unfinished_flight_across_queues() {
    let mut line = Line::new();
    let mut batch = Vec::new();
    line.line = vec![
        run(GRAPHICS, 5),
        Late::Write(16, Written::Value(1), 4, 5),
        run(COMPUTE, 9),
        Late::Write(32, Written::Value(2), 8, 9),
        run(GRAPHICS, 6),
    ];
    line.take_ready(|q| [6, 8][q], &mut batch).unwrap();
    assert!(matches!(&batch[..], [Late::Run(f), Late::Write(16, ..)] if f.fence == 5));
    assert!(line.settling);
    assert!(matches!(&line.in_hand[..], [(16, Written::Value(1), 4)]));

    batch.clear();
    line.in_hand.clear();
    line.settling = false;
    assert_eq!(line.take_ready(|q| {
        assert_eq!(q, COMPUTE, "the blocked head hides later graphics work");
        8
    }, &mut batch), Err((COMPUTE, 9)));
    assert!(!line.settling && batch.is_empty() && line.in_hand.is_empty());
    assert_eq!(line.line.len(), 3);

    line.take_ready(|q| [6, 9][q], &mut batch).unwrap();
    assert!(matches!(
        &batch[..],
        [Late::Run(a), Late::Write(32, ..), Late::Run(b)] if a.queue == COMPUTE && b.queue == GRAPHICS
    ));
    assert!(matches!(&line.in_hand[..], [(32, Written::Value(2), 8)]));
    assert!(line.line.is_empty());
}

#[test]
fn a_flight_lands_only_once_its_copies_have_gone_on() {
    let mut line = Line::new();
    let mut batch = Vec::new();
    line.line = vec![
        run(GRAPHICS, 1),
        run_copied(GRAPHICS, 2, 7),
        Late::Write(16, Written::Value(1), 4, 2),
        run(GRAPHICS, 3),
    ];
    // The card has run every list, and the copy queue is at the second's.
    let at = |copied: u64| move |q: usize| if q == STAGED { copied } else { 3 };
    line.take_ready(at(6), &mut batch).unwrap();
    assert!(matches!(&batch[..], [Late::Run(f)] if f.fence == 1));
    // Neither its value nor the flight behind it goes ahead of the copies.
    assert!(line.in_hand.is_empty());
    batch.clear();
    line.settling = false;
    assert_eq!(line.take_ready(at(6), &mut batch), Err((STAGED, 7)));
    assert!(batch.is_empty() && line.line.len() == 3);
    line.take_ready(at(7), &mut batch).unwrap();
    assert!(matches!(&batch[..], [Late::Run(a), Late::Write(16, ..), Late::Run(b)] if a.copied == 7 && b.fence == 3));
    assert!(line.line.is_empty());
}

#[test]
fn relay_takes_trailing_writes_without_copying_the_whole_buffer() {
    let mut line = Line::new();
    line.line.push(Late::Write(64, Written::GpuTimestamp, 8, 0));
    let mut batch = Vec::with_capacity(4);
    let (queued, spare) = (line.line.as_ptr(), batch.as_ptr());
    line.take_ready(|_| panic!("no flight to poll"), &mut batch).unwrap();
    assert_eq!(batch.as_ptr(), queued);
    assert_eq!(line.line.as_ptr(), spare);
    assert!(line.line.is_empty());
    assert!(matches!(&line.in_hand[..], [(64, Written::GpuTimestamp, 8)]));
}
