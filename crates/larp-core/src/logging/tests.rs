use super::*;
use crate::Scratch;
use std::fs;

/// How long a test waits for the log's thread. The game's own limit is for a
/// player who quits; on a PC busy with a build that thread can take longer.
const LONG: Duration = Duration::from_secs(20);

#[test]
fn log_mirrors_filtered_events_as_plain_text_for_the_current_run() {
    let dir = Scratch::new("log");
    let path = dir.0.join("last run.log");
    fs::write(&path, "previous run").unwrap();
    let sub = subscriber(EnvFilter::new("warn"), Some(&path));
    tracing::subscriber::with_default(sub, || {
        tracing::info!("filtered out");
        tracing::warn!("current run");
    });
    let log = fs::read_to_string(&path).unwrap();
    assert!(log.contains("current run"));
    assert!(!log.contains("previous run"));
    assert!(!log.contains("filtered out"));
    assert!(!log.contains('\x1b'));
}

#[test]
fn disabled_or_unavailable_log_keeps_stderr_enabled() {
    let dir = Scratch::new("log-fallback");
    let path = dir.0.join("last-run.log");
    fs::write(&path, "keep").unwrap();
    for dest in [None, Some(Path::new("")), Some(dir.0.as_path())] {
        let sub = subscriber(EnvFilter::new("info"), dest);
        tracing::subscriber::with_default(sub, || {
            assert!(tracing::enabled!(tracing::Level::INFO))
        });
    }
    fs::write(dir.0.join(crate::policy::ROOT_MARKER), "").unwrap();
    assert!(open_log(&path).is_err());
    assert_eq!(fs::read_to_string(path).unwrap(), "keep");
}

struct BlockOnce(Option<Arc<std::sync::Barrier>>);

impl Write for BlockOnce {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        if let Some(gate) = self.0.take() {
            gate.wait();
            gate.wait();
        }
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

fn stalled(path: &Path) -> (AsyncMakeWriter, Arc<std::sync::Barrier>) {
    let gate = Arc::new(std::sync::Barrier::new(2));
    let file = Some(Arc::new(open_log(path).unwrap()));
    let queue = Queue::start(BlockOnce(Some(gate.clone())), file.clone()).unwrap();
    let writer = AsyncMakeWriter {
        queue: Some(Arc::new(queue)),
        file,
    };
    writer.submit(b"stall\n".to_vec(), false);
    gate.wait();
    (writer, gate)
}

#[test]
fn bounded_queue_drops_non_error_without_blocking_and_reports_count() {
    let dir = Scratch::new("log-overflow");
    let path = dir.0.join("log");
    let (writer, gate) = stalled(&path);
    let queue = writer.queue.clone().unwrap();
    let (done, elapsed) = mpsc::channel();
    let producer = thread::spawn(move || {
        // Time just the producer, independent of the formatter and thread startup.
        let start = Instant::now();
        for _ in 0..QUEUE_CAP + 50 {
            writer.make_writer().write_all(b"info\n").unwrap();
        }
        let _ = done.send(start.elapsed());
    });
    let duration = elapsed.recv_timeout(Duration::from_secs(2));
    let count = queue.dropped.load(Ordering::Relaxed);
    gate.wait();
    producer.join().unwrap();
    assert!(duration.unwrap() < Duration::from_millis(100));
    assert_eq!(count, 50);
    assert!(queue.flush(LONG));
    let log = fs::read_to_string(&path).unwrap();
    assert_eq!(log.matches("info\n").count(), QUEUE_CAP);
    assert_eq!(
        log.matches("[logging: dropped 50 events while output was slow]\n")
            .count(),
        1
    );
}

#[test]
fn error_events_never_dropped_when_queue_full() {
    let dir = Scratch::new("log-error");
    let path = dir.0.join("log");
    let (writer, gate) = stalled(&path);
    let queue = writer.queue.clone().unwrap();
    let sub = with_writer(EnvFilter::new("info"), writer);
    let (done, ready) = mpsc::channel();
    // A fallback that takes the real stderr lock cannot signal completion.
    let stderr = io::stderr().lock();
    let producer = thread::spawn(move || {
        tracing::subscriber::with_default(sub, || {
            for _ in 0..QUEUE_CAP {
                tracing::info!("queued");
            }
            let start = Instant::now();
            for _ in 0..4 {
                tracing::error!("urgent failure");
            }
            let _ = done.send(start.elapsed());
        });
    });
    let result = ready.recv_timeout(Duration::from_secs(2));
    drop(stderr);
    let before_drain = fs::read_to_string(&path);
    gate.wait();
    producer.join().unwrap();
    assert!(result.unwrap() < ERROR_TIMEOUT);
    assert_eq!(before_drain.unwrap().matches("urgent failure").count(), 4);
    assert!(queue.flush(LONG));
    assert!(queue.wait_drained(Duration::ZERO));
    let log = fs::read_to_string(path).unwrap();
    assert_eq!(log.matches("urgent failure").count(), 4);
    assert_eq!(log.matches("queued").count(), QUEUE_CAP);
    assert!(!log.contains('\x1b'));
}

#[test]
fn timed_out_error_is_delivered_once_when_worker_resumes() {
    let dir = Scratch::new("log-timeout");
    let path = dir.0.join("log");
    let (writer, gate) = stalled(&path);
    let queue = writer.queue.clone().unwrap();
    let (done, ready) = mpsc::channel();
    let stderr = io::stderr().lock();
    let producer = thread::spawn(move || {
        writer.submit(b"\x1b[31mpending error\x1b[0m\n".to_vec(), true);
        let _ = done.send(());
    });
    let result = ready.recv_timeout(Duration::from_secs(2));
    drop(stderr);
    let before_drain = fs::read_to_string(&path);
    gate.wait();
    producer.join().unwrap();
    result.unwrap();
    assert!(before_drain.unwrap().contains("\npending error\n"));
    assert!(queue.flush(LONG));
    assert!(queue.wait_drained(Duration::ZERO));
    assert_eq!(
        fs::read_to_string(path)
            .unwrap()
            .matches("pending error")
            .count(),
        1
    );
}

#[test]
fn flush_behind_an_urgent_error_in_the_same_batch_is_acked() {
    struct FlushProbe<'a> {
        ack: Receiver<()>,
        ack_seen: &'a mut Vec<bool>,
        output: &'a mut Vec<u8>,
    }

    impl Write for FlushProbe<'_> {
        fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
            self.output.write(bytes)
        }

        fn flush(&mut self) -> io::Result<()> {
            self.ack_seen.push(self.ack.try_recv().is_ok());
            Ok(())
        }
    }

    let (tx, rx) = mpsc::channel();
    let (ack, done) = mpsc::sync_channel(1);
    tx.send(LogMsg::Error(Arc::new(Mutex::new(Some(b"urgent error\n".to_vec()))))).unwrap();
    tx.send(LogMsg::Line(b"tail\n".to_vec())).unwrap();
    tx.send(LogMsg::Flush(ack)).unwrap();
    drop(tx);

    let mut ack_seen = Vec::new();
    let mut output = Vec::new();
    drain(
        rx,
        &AtomicU64::new(1),
        &AtomicU64::new(0),
        FlushProbe { ack: done, ack_seen: &mut ack_seen, output: &mut output },
        None,
    );
    // The drain sends the ack after flushing stderr. The next flush is
    // the closing pass, so it must already be able to receive the ack.
    assert_eq!(ack_seen, [false, true]);
    assert_eq!(output, b"urgent error\ntail\n[logging: dropped 1 events while output was slow]\n");
}

#[test]
fn shutdown_counts_in_flight_reservations_and_rejects_new_ones() {
    let queue = Queue::start(io::sink(), None).unwrap();
    assert!(queue.reserve());
    queue.shutdown(Duration::ZERO);
    assert!(!DIRECT_STDERR.get());
    assert!(!queue.reserve());
    queue.enqueue_line(b"reserved\n".to_vec());
    assert!(queue.wait_drained(LONG));
    queue.shutdown(LONG);
    assert!(!DIRECT_STDERR.get());
}

#[test]
fn stalled_shutdown_is_bounded_and_bypasses_stderr_and_queue() {
    let dir = Scratch::new("log-shutdown");
    let path = dir.0.join("log");
    let (writer, gate) = stalled(&path);
    let queue = writer.queue.clone().unwrap();
    let (done, ready) = mpsc::channel();
    let stderr = io::stderr().lock();
    let producer = thread::spawn(move || {
        let queue = writer.queue.as_ref().unwrap();
        let drained = queue.wait_drained(Duration::from_millis(10));
        queue.shutdown(FLUSH_TIMEOUT);
        queue.shutdown(FLUSH_TIMEOUT);
        writer.submit(b"after shutdown\n".to_vec(), false);
        writer.submit(b"urgent after shutdown\n".to_vec(), true);
        let _ = done.send(drained);
    });
    let result = ready.recv_timeout(Duration::from_secs(2));
    drop(stderr);
    let before_drain = fs::read_to_string(&path);
    gate.wait();
    producer.join().unwrap();
    assert!(!result.unwrap());
    assert_eq!(queue.submitted.load(Ordering::Relaxed), DIRECT_MODE | 1);
    assert_eq!(
        before_drain.unwrap(),
        "stall\nafter shutdown\nurgent after shutdown\n"
    );
    assert!(queue.wait_drained(LONG));
}

#[test]
fn ansi_strip_preserves_plain_text_file() {
    let dir = Scratch::new("log-ansi");
    let path = dir.0.join("log");
    let queue = Queue::start(io::sink(), Some(Arc::new(open_log(&path).unwrap()))).unwrap();
    for line in [
        "\x1b[1;31mcaf\u{e9}\x1b[m\n",
        "\x1b[38:5:4m\u{4e16}\u{754c}\x1b[0m\n",
        "plain\n",
    ] {
        assert!(queue.reserve());
        queue.enqueue_line(line.as_bytes().to_vec());
    }
    drop(queue);
    assert_eq!(
        fs::read_to_string(path).unwrap(),
        "caf\u{e9}\n\u{4e16}\u{754c}\nplain\n"
    );
}

#[test]
fn flush_drains_active_subscriber_before_exit() {
    // Isolate the process-wide subscriber and its environment from parallel tests.
    const CHILD: &str = "LARP_TEST_LOG_FLUSH";
    if let Some(path) = std::env::var_os(CHILD) {
        flush();
        wait_drained_lockfree(150);
        shutdown();
        init();
        assert_eq!(
            ACTIVE_TX.get().is_none(),
            crate::switch::on("LARP_SYNC_LOG")
        );
        tracing::info!("before error");
        tracing::error!("urgent");
        let log = fs::read_to_string(&path).unwrap();
        assert!(log.contains("before error"));
        assert!(log.contains("urgent"));
        tracing::warn!("before flush");
        flush();
        assert!(fs::read_to_string(&path).unwrap().contains("before flush"));
        tracing::info!("before native crash");
        wait_drained_lockfree(150);
        assert!(
            fs::read_to_string(&path)
                .unwrap()
                .contains("before native crash")
        );
        tracing::info!("before shutdown");
        shutdown();
        shutdown();
        assert!(
            fs::read_to_string(&path)
                .unwrap()
                .contains("before shutdown")
        );
        let submitted = ACTIVE_TX.get().map(|queue| {
            assert!(DIRECT_STDERR.get());
            assert_ne!(worker_thread_id().unwrap(), 0);
            queue.submitted.load(Ordering::Relaxed)
        });
        tracing::warn!("after shutdown");
        assert!(fs::read_to_string(path).unwrap().contains("after shutdown"));
        assert_eq!(
            submitted,
            ACTIVE_TX.get().map(|q| q.submitted.load(Ordering::Relaxed))
        );
        return;
    }
    let dir = Scratch::new("log-flush");
    let path = dir.0.join("log");
    for sync in ["0", "1"] {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "logging::tests::flush_drains_active_subscriber_before_exit",
            ])
            .env(CHILD, &path)
            .env("LARP_LOG_FILE", &path)
            .env("LARP_LOG", "info")
            .env("LARP_SYNC_LOG", sync)
            .status()
            .unwrap();
        assert!(status.success());
        assert!(fs::read_to_string(&path).unwrap().contains("before flush"));
    }
}
