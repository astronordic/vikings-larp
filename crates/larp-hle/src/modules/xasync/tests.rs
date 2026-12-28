use super::*;
use std::sync::Barrier;

mod monitors;
mod provider_lifetime;
mod text_entry;

#[test]
fn pool_launch_is_unlocked_and_rolls_back_on_failure_or_termination() {
    let pool = Pool::new();
    let owner = QueueAccounting::new();
    let task = || ScheduledTask {
        task: Task { context: 0, callback: TaskCallback::Background(Box::new(|| {})) },
        work: owner.try_acquire_work().unwrap(),
    };
    let result = pool.submit_with(task(), || {
        assert_eq!(pool.state.try_lock().unwrap().spawning, 1);
        false
    });
    assert!(result.is_err());
    drop(result);
    assert_eq!(lock(&pool.state).spawning, 0);
    assert!(lock(&pool.state).tasks.is_empty());
    assert_eq!(lock(&pool.state).reserved, 0);
    let result = pool.submit_with(task(), || {
        // Simulate a worker arriving before spawn returns.
        let mut state = lock(&pool.state);
        state.spawning -= 1;
        state.idle += 1;
        drop(state);
        assert!(pool.drain_for(&owner).is_empty());
        owner.terminated.store(true, Ordering::Release);
        true
    });
    assert!(result.is_err());
    drop(result);
    assert_eq!(lock(&pool.state).spawning, 0);
    assert_eq!(lock(&pool.state).reserved, 0);
    assert!(lock(&pool.state).tasks.is_empty());
    assert_eq!(lock(&owner.term).outstanding, 0);
}

#[test]
fn unmonitored_delivery_skips_the_monitor_lock() {
    extern "system" fn noop(_: *mut c_void, _: bool) {}
    extern "system" fn monitor(_: *mut c_void, _: *const Queue, _: u32) {}
    let q = Queue::new([Port::new(Mode::Immediate), Port::new(Mode::Manual)]);
    let handle = Arc::as_ptr(&q);
    let mut tokens = [0; 2];
    for token in &mut tokens {
        assert_eq!(XTaskQueueRegisterMonitor(handle, std::ptr::null_mut(), Some(monitor), token), S_OK);
    }
    assert_eq!(q.monitor_count.load(Ordering::Acquire), 2);
    XTaskQueueUnregisterMonitor(handle, tokens[0]);
    XTaskQueueUnregisterMonitor(handle, tokens[0]);
    assert_eq!(q.monitor_count.load(Ordering::Acquire), 1);
    XTaskQueueUnregisterMonitor(handle, tokens[1]);
    let _guard = lock(&q.monitors);
    assert_eq!(q.monitor_count.load(Ordering::Acquire), 0);
    assert_eq!(q.submit(WORK, 0, Task::new(std::ptr::null_mut(), noop)), S_OK);
}

#[test]
fn a_delay_without_a_thread_is_refused_and_leaves_no_work() {
    extern "system" fn never(_: *mut c_void, _: bool) {
        panic!("a refused callback ran");
    }
    let q = Queue::new([Port::new(Mode::Immediate), Port::new(Mode::Manual)]);
    let task = Task::new(std::ptr::null_mut(), never);
    assert_eq!(q.submit_with(WORK, 1, task, |_| false), E_ABORT);
    assert_eq!(lock(&q.accounting.term).outstanding, 0);
}

fn manual_queue() -> *const Queue {
    let mut q = std::ptr::null();
    assert_eq!(XTaskQueueCreate(0, 0, &mut q), S_OK);
    q
}

#[derive(Default)]
struct WorkCounts {
    runs: AtomicUsize,
    cleanups: AtomicUsize,
}

impl WorkCounts {
    fn begin(&self, block: *mut AsyncBlock) {
        extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
            // SAFETY: each test keeps the counters alive through cleanup and dispatch.
            let counts = unsafe { &*(*data).context.cast::<WorkCounts>() };
            match op {
                OP_DO_WORK => counts.runs.fetch_add(1, Ordering::Relaxed),
                OP_CLEANUP => counts.cleanups.fetch_add(1, Ordering::Relaxed),
                _ => return S_OK,
            };
            S_OK
        }
        let context = std::ptr::from_ref(self).cast_mut().cast();
        assert_eq!(
            XAsyncBegin(
                block,
                context,
                std::ptr::null(),
                std::ptr::null(),
                Some(provider),
            ),
            S_OK
        );
    }

    fn check(&self, runs: usize, cleanups: usize) {
        assert_eq!(self.runs.load(Ordering::Relaxed), runs);
        assert_eq!(self.cleanups.load(Ordering::Relaxed), cleanups);
    }
}

fn manual_block() -> AsyncBlock {
    AsyncBlock {
        queue: manual_queue(),
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    }
}

struct StatusProbe {
    queue: std::sync::Weak<Queue>,
    // Status and whether termination still counts the callback.
    completions: Mutex<Vec<(HRESULT, bool)>>,
}

impl StatusProbe {
    fn attach(block: &mut AsyncBlock) -> Box<Self> {
        extern "system" fn completed(block: *mut AsyncBlock) {
            // SAFETY: the test keeps the probe and block through dispatch.
            let probe = unsafe { &*(*block).context.cast::<StatusProbe>() };
            let counted = probe
                .queue
                .upgrade()
                .is_some_and(|q| lock(&q.accounting.term).outstanding > 0);
            lock(&probe.completions).push((XAsyncGetStatus(block, false), counted));
        }
        let probe = Box::new(Self {
            queue: Arc::downgrade(&queue(block.queue).unwrap()),
            completions: Mutex::default(),
        });
        block.context = std::ptr::from_ref(&*probe).cast_mut().cast();
        block.callback = Some(completed);
        probe
    }
}

#[test]
fn pending_status_termination_waits_through_refused_manual_completion() {
    let mut block = manual_block();
    let probe = StatusProbe::attach(&mut block);
    let accounting = queue(block.queue).unwrap().accounting.clone();
    let finish = pending_status(&mut block, std::ptr::null()).unwrap();
    let handle = block.queue as usize;
    let waiter = std::thread::spawn(move || {
        let q = handle as *const Queue;
        let hr = XTaskQueueTerminate(q, true, std::ptr::null_mut(), None);
        XTaskQueueCloseHandle(q);
        hr
    });

    // Synchronize on termination itself, before allowing the disk result.
    let (term, _) = accounting
        .term_cv
        .wait_timeout_while(lock(&accounting.term), Duration::from_secs(5), |t| {
            !t.terminated
        })
        .unwrap_or_else(|e| e.into_inner());
    assert!(term.terminated);
    assert_eq!(term.outstanding, 1);
    drop(term);
    assert!(!waiter.is_finished());
    assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
    let deliver = finish(S_OK).unwrap();
    assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
    assert!(!waiter.is_finished());
    deliver();
    assert_eq!(waiter.join().unwrap(), S_OK);
    assert_eq!(*lock(&probe.completions), [(S_OK, true)]);
    assert!(probe.queue.upgrade().is_none());
}

#[test]
fn pending_status_keeps_last_closed_handle_alive_through_immediate_callback() {
    let mut block = AsyncBlock {
        queue: std::ptr::null(),
        context: std::ptr::null_mut(),
        callback: None,
        internal: [0; 4],
    };
    assert_eq!(XTaskQueueCreate(3, 3, &mut block.queue), S_OK);
    let probe = StatusProbe::attach(&mut block);
    let finish = pending_status(&mut block, std::ptr::null()).unwrap();
    XTaskQueueCloseHandle(block.queue);
    assert!(probe.queue.upgrade().is_some());
    let deliver = finish(S_OK).unwrap();
    assert!(probe.queue.upgrade().is_some());
    deliver();
    assert_eq!(*lock(&probe.completions), [(S_OK, true)]);
    assert!(probe.queue.upgrade().is_none());
}

#[test]
fn pending_status_cancel_hands_off_to_manual_dispatch_before_block_reuse() {
    let mut block = manual_block();
    let probe = StatusProbe::attach(&mut block);
    let accounting = queue(block.queue).unwrap().accounting.clone();
    let late = pending_status(&mut block, std::ptr::null()).unwrap();
    assert!(matches!(
        pending_status(&mut block, std::ptr::null()),
        Err(E_INVALIDARG)
    ));
    XAsyncCancel(&mut block);
    assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
    assert!(lock(&probe.completions).is_empty());
    assert_eq!(lock(&accounting.term).outstanding, 1);
    assert!(XTaskQueueDispatch(block.queue, COMPLETION, 0));
    assert_eq!(*lock(&probe.completions), [(E_ABORT, true)]);
    assert_eq!(lock(&accounting.term).outstanding, 0);
    XTaskQueueCloseHandle(block.queue);
    assert!(probe.queue.upgrade().is_none());

    block.queue = manual_queue();
    block.callback = None;
    let replacement = pending_status(&mut block, std::ptr::null()).unwrap();
    let accounting = queue(block.queue).unwrap().accounting.clone();
    assert!(late(S_OK).is_none());
    assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
    assert_eq!(lock(&accounting.term).outstanding, 1);
    assert!(replacement(E_INVALIDARG).is_none());
    assert_eq!(XAsyncGetStatus(&mut block, false), E_INVALIDARG);
    assert_eq!(lock(&accounting.term).outstanding, 0);
    assert!(!XTaskQueueDispatch(block.queue, COMPLETION, 0));
    XTaskQueueCloseHandle(block.queue);
}

#[test]
fn pending_status_refuses_terminated_queue_without_publication_or_callback() {
    let mut block = manual_block();
    let probe = StatusProbe::attach(&mut block);
    block.internal = [1, 2, 3, 4];
    assert_eq!(
        XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None),
        S_OK
    );
    assert!(matches!(
        pending_status(&mut block, std::ptr::null()),
        Err(E_ABORT)
    ));
    assert!(call(&mut block).is_none());
    assert_eq!(block.internal, [1, 2, 3, 4]);
    assert!(lock(&probe.completions).is_empty());
    XTaskQueueCloseHandle(block.queue);
    assert!(probe.queue.upgrade().is_none());
}

fn reuse_before_work(delay: u32, terminate: bool) {
    let mut block = manual_block();
    let first = WorkCounts::default();
    let second = WorkCounts::default();
    first.begin(&mut block);
    assert_eq!(XAsyncSchedule(&mut block, delay), S_OK);
    XAsyncCancel(&mut block);
    assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);

    second.begin(&mut block);
    if terminate {
        assert_eq!(
            XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None),
            S_OK
        );
    } else {
        assert!(XTaskQueueDispatch(block.queue, WORK, 2_000));
    }
    first.check(0, 1);
    second.check(0, 0);
    assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
    XAsyncComplete(&mut block, S_OK, 0);
    assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
    second.check(0, 1);
    XTaskQueueCloseHandle(block.queue);
}

#[test]
fn scheduled_work_skips_reused_block_on_delayed_dispatch() {
    reuse_before_work(1, false);
}

#[test]
fn scheduled_work_skips_reused_block_on_termination() {
    reuse_before_work(0, true);
    reuse_before_work(5_000, true);
}

#[test]
fn scheduled_work_runs_once_and_releases_its_call_on_refusal() {
    let mut block = manual_block();
    let counts = WorkCounts::default();
    counts.begin(&mut block);
    assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
    assert!(XTaskQueueDispatch(block.queue, WORK, 0));
    assert_eq!(XAsyncGetStatus(&mut block, false), S_OK);
    counts.check(1, 1);

    assert_eq!(
        XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None),
        S_OK
    );
    counts.begin(&mut block);
    let weak = Arc::downgrade(&call(&mut block).unwrap());
    assert_eq!(XAsyncSchedule(&mut block, 0), E_ABORT);
    assert_eq!(XAsyncGetStatus(&mut block, false), E_PENDING);
    XAsyncCancel(&mut block);
    assert!(weak.upgrade().is_none());
    counts.check(1, 2);
    XTaskQueueCloseHandle(block.queue);
}

#[test]
fn scheduled_work_skips_a_call_with_an_unread_result() {
    let mut block = manual_block();
    let counts = WorkCounts::default();
    counts.begin(&mut block);
    assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
    XAsyncComplete(&mut block, S_OK, 1);
    assert!(XTaskQueueDispatch(block.queue, WORK, 0));
    counts.check(0, 0);
    let mut byte = 0u8;
    assert_eq!(result(&mut block, std::ptr::null(), &mut byte), S_OK);
    counts.check(0, 1);
    XTaskQueueCloseHandle(block.queue);
}

#[test]
fn refused_begin_schedule_still_runs_the_completion_routine_once() {
    extern "system" fn work(_: *mut AsyncBlock) -> HRESULT {
        S_OK
    }
    extern "system" fn completed(block: *mut AsyncBlock) {
        // SAFETY: the counter lives until the synchronous fallback returns.
        let count = unsafe { &*(*block).context.cast::<AtomicUsize>() };
        count.fetch_add(1, Ordering::Relaxed);
    }
    let mut block = manual_block();
    let count = AtomicUsize::new(0);
    block.context = std::ptr::from_ref(&count).cast_mut().cast();
    block.callback = Some(completed);
    assert_eq!(
        XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None),
        S_OK
    );
    assert_eq!(XAsyncRun(&mut block, Some(work)), S_OK);
    assert_eq!(XAsyncGetStatus(&mut block, false), E_ABORT);
    assert_eq!(count.load(Ordering::Relaxed), 1);
    XTaskQueueCloseHandle(block.queue);
}

#[test]
fn inline_completion_keeps_the_queue_alive_through_cleanup() {
    struct Probe {
        queue: std::sync::Weak<Queue>,
        alive: AtomicUsize,
    }
    extern "system" fn provider(op: u32, data: *const ProviderData) -> HRESULT {
        if op == OP_CLEANUP {
            // SAFETY: the caller owns the manual queue handle until this cleanup.
            XTaskQueueCloseHandle(unsafe { (*(*data).block).queue });
        }
        S_OK
    }
    extern "system" fn completed(block: *mut AsyncBlock) {
        // SAFETY: the probe outlives this synchronous completion.
        let probe = unsafe { &*(*block).context.cast::<Probe>() };
        if probe.queue.upgrade().is_some() {
            probe.alive.fetch_add(1, Ordering::Relaxed);
        }
    }
    let mut block = manual_block();
    let probe = Probe {
        queue: Arc::downgrade(&queue(block.queue).unwrap()),
        alive: AtomicUsize::new(0),
    };
    block.context = std::ptr::from_ref(&probe).cast_mut().cast();
    block.callback = Some(completed);
    let null = std::ptr::null();
    assert_eq!(XTaskQueueTerminate(block.queue, true, std::ptr::null_mut(), None), S_OK);
    assert_eq!(XAsyncBegin(&mut block, std::ptr::null_mut(), null, null.cast(), Some(provider)), S_OK);
    XAsyncComplete(&mut block, S_OK, 0);
    assert_eq!(probe.alive.load(Ordering::Relaxed), 1);
    assert!(probe.queue.upgrade().is_none());
}

#[test]
fn scheduled_work_releases_canceled_call_when_manual_queue_is_dropped() {
    let mut block = manual_block();
    let counts = WorkCounts::default();
    counts.begin(&mut block);
    let weak = Arc::downgrade(&call(&mut block).unwrap());
    assert_eq!(XAsyncSchedule(&mut block, 0), S_OK);
    XAsyncCancel(&mut block);
    assert!(weak.upgrade().is_some());
    XTaskQueueCloseHandle(block.queue);
    assert!(weak.upgrade().is_none());
    counts.check(0, 1);
}

#[test]
fn a_serialized_worker_stays_for_a_task_that_came_before_its_queue_closed() {
    extern "system" fn ignore(_: *mut c_void, _: bool) {}
    // Without the worker of `Port::new`: this test takes its place.
    let port = Arc::new(Port {
        mode: Mode::Serialized,
        tasks: Mutex::default(),
        ready: Condvar::new(),
    });
    let queue = Queue::new([port.clone(), port.clone()]);
    assert!(port.take(0, || false).is_none());
    assert!(!port.finished(), "the queue is open");
    assert_eq!(queue.submit(WORK, 0, Task::new(std::ptr::null_mut(), ignore)), S_OK);
    drop(queue);
    assert!(!port.finished(), "a task is left");
    port.take(0, || false).unwrap().run(false);
    assert!(port.finished());
}

#[test]
fn terminate_wait_true_cancels_long_delayed_callback_before_termination_callback() {
    struct Ctx {
        events: Mutex<Vec<&'static str>>,
    }
    extern "system" fn delayed_cb(ctx: *mut c_void, canceled: bool) {
        // SAFETY: `Ctx` outlives `XTaskQueueTerminate(wait=true)`.
        let ctx = unsafe { &*ctx.cast::<Ctx>() };
        lock(&ctx.events).push(if canceled { "delayed_canceled" } else { "delayed_ran" });
    }
    extern "system" fn term_cb(ctx: *mut c_void) {
        // SAFETY: `Ctx` outlives `XTaskQueueTerminate(wait=true)`.
        let ctx = unsafe { &*ctx.cast::<Ctx>() };
        lock(&ctx.events).push("terminated");
    }

    let q = manual_queue();
    let ctx = Box::new(Ctx {
        events: Mutex::new(Vec::new()),
    });
    let raw_ctx = (&*ctx as *const Ctx).cast_mut().cast();

    // A multi-second delay must be woken promptly on termination rather than
    // blocking for the full delay duration.
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(q, WORK, 5_000, raw_ctx, Some(delayed_cb)),
        S_OK
    );
    let started = Instant::now();
    assert_eq!(XTaskQueueTerminate(q, true, raw_ctx, Some(term_cb)), S_OK);
    assert!(
        started.elapsed() < Duration::from_secs(2),
        "termination should wake delayed submissions promptly, took {:?}",
        started.elapsed()
    );
    assert_eq!(*lock(&ctx.events), vec!["delayed_canceled", "terminated"]);
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(q, WORK, 0, raw_ctx, Some(delayed_cb)),
        E_ABORT
    );
    XTaskQueueCloseHandle(q);
}

#[test]
fn get_status_wait_never_returns_e_pending_during_cleanup_window_and_allows_reuse() {
    struct CleanupGate {
        in_cleanup_tx: Mutex<Option<std::sync::mpsc::Sender<()>>>,
        release_rx: Mutex<Option<std::sync::mpsc::Receiver<()>>>,
        saw_status_in_cleanup: AtomicUsize,
    }
    extern "system" fn gated_provider(op: u32, data: *const ProviderData) -> HRESULT {
        // SAFETY: valid provider data; context points to `CleanupGate` kept alive for the test.
        let data = unsafe { &*data };
        if op == OP_CLEANUP {
            let gate = unsafe { &*data.context.cast::<CleanupGate>() };
            // Re-entrantly querying status and attempting completion inside OP_CLEANUP
            // must neither deadlock nor observe a prematurely published terminal status.
            let st = XAsyncGetStatus(data.block, false);
            gate.saw_status_in_cleanup.store(st as u32 as usize, Ordering::Release);
            XAsyncComplete(data.block, E_INVALIDARG, 0);
            if let Some(tx) = lock(&gate.in_cleanup_tx).take() {
                let _ = tx.send(());
            }
            if let Some(rx) = lock(&gate.release_rx).take() {
                let _ = rx.recv();
            }
        }
        S_OK
    }
    extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
        S_OK
    }

    let q = manual_queue();
    // Exercise both zero-size success (`S_OK`, 0) and failure (`E_ABORT`, 0) paths.
    for terminal in [S_OK, E_ABORT] {
        let mut block = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        let (in_cleanup_tx, in_cleanup_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let gate = Box::new(CleanupGate {
            in_cleanup_tx: Mutex::new(Some(in_cleanup_tx)),
            release_rx: Mutex::new(Some(release_rx)),
            saw_status_in_cleanup: AtomicUsize::new(0),
        });
        let raw_gate = (&*gate as *const CleanupGate).cast_mut().cast();

        assert_eq!(
            XAsyncBegin(&mut *block, raw_gate, std::ptr::null(), std::ptr::null(), Some(gated_provider)),
            S_OK
        );

        let block_addr = (&mut *block as *mut AsyncBlock) as usize;
        let completer = std::thread::spawn(move || {
            XAsyncComplete(block_addr as *mut AsyncBlock, terminal, 0);
        });
        in_cleanup_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(
            gate.saw_status_in_cleanup.load(Ordering::Acquire) as u32 as i32,
            E_PENDING,
            "status must stay E_PENDING while OP_CLEANUP runs"
        );
        assert_eq!(XAsyncGetStatus(&mut *block, false), E_PENDING);

        let (waiter_tx, waiter_rx) = std::sync::mpsc::channel();
        let waiter = std::thread::spawn(move || {
            let hr = XAsyncGetStatus(block_addr as *mut AsyncBlock, true);
            let _ = waiter_tx.send(hr);
        });
        assert!(
            waiter_rx.recv_timeout(Duration::from_millis(50)).is_err(),
            "XAsyncGetStatus(wait=true) must block during OP_CLEANUP instead of returning E_PENDING"
        );

        release_tx.send(()).unwrap();
        let got = waiter_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert_eq!(got, terminal, "wait=true must observe exact terminal status");
        waiter.join().unwrap();
        completer.join().unwrap();

        // Immediately reusing the same AsyncBlock address after wait=true returns must succeed.
        assert_eq!(
            XAsyncBegin(&mut *block, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), Some(noop_provider)),
            S_OK
        );
        XAsyncComplete(&mut *block, S_OK, 0);
        assert_eq!(XAsyncGetStatus(&mut *block, true), S_OK);
    }
    XTaskQueueCloseHandle(q);
}

#[test]
fn get_status_wait_concurrent_stress_never_returns_e_pending() {
    extern "system" fn noop_provider(_op: u32, _data: *const ProviderData) -> HRESULT {
        S_OK
    }

    let q = manual_queue();
    for round in 0..128usize {
        let terminal = if round % 2 == 0 { S_OK } else { E_ABORT };
        let mut block = Box::new(AsyncBlock {
            queue: q,
            context: std::ptr::null_mut(),
            callback: None,
            internal: [0; 4],
        });
        assert_eq!(
            XAsyncBegin(&mut *block, std::ptr::null_mut(), std::ptr::null(), std::ptr::null(), Some(noop_provider)),
            S_OK
        );

        let block_addr = (&mut *block as *mut AsyncBlock) as usize;
        let barrier = Arc::new(Barrier::new(2));
        let b1 = Arc::clone(&barrier);
        let completer = std::thread::spawn(move || {
            b1.wait();
            XAsyncComplete(block_addr as *mut AsyncBlock, terminal, 0);
        });
        barrier.wait();
        let hr = XAsyncGetStatus(&mut *block, true);
        completer.join().unwrap();
        assert_eq!(hr, terminal, "round {round}: wait=true must never return E_PENDING");
    }
    XTaskQueueCloseHandle(q);
}

#[test]
fn get_port_rejects_null_queue_handle_and_works_with_owned_handles() {
    extern "system" fn run_cb(ctx: *mut c_void, canceled: bool) {
        assert!(!canceled);
        // SAFETY: `AtomicUsize` outlives synchronous dispatch.
        let count = unsafe { &*ctx.cast::<AtomicUsize>() };
        count.fetch_add(1, Ordering::Relaxed);
    }

    let sentinel = 0x1234usize as *const c_void;

    // A null queue handle owns no reference to keep the returned Port alive.
    for port in [WORK, COMPLETION, COMPLETION + 1] {
        let mut out = sentinel;
        assert_eq!(XTaskQueueGetPort(std::ptr::null(), port, &mut out), E_INVALIDARG);
        assert_eq!(out, sentinel, "out must remain untouched on error");
    }
    assert_eq!(
        XTaskQueueGetPort(std::ptr::null(), WORK, std::ptr::null_mut()),
        E_INVALIDARG
    );

    // Negative control: obtaining an owned process-queue handle (without
    // mutating global PROCESS_QUEUE, which parallel tests share) succeeds.
    let mut owned = std::ptr::null();
    assert!(XTaskQueueGetCurrentProcessTaskQueue(&mut owned));
    assert!(!owned.is_null());

    let mut bad_out = sentinel;
    assert_eq!(XTaskQueueGetPort(owned, COMPLETION + 1, &mut bad_out), E_INVALIDARG);
    assert_eq!(bad_out, sentinel);
    assert_eq!(XTaskQueueGetPort(owned, WORK, std::ptr::null_mut()), E_INVALIDARG);

    let mut work_port = std::ptr::null();
    let mut comp_port = std::ptr::null();
    assert_eq!(XTaskQueueGetPort(owned, WORK, &mut work_port), S_OK);
    assert_eq!(XTaskQueueGetPort(owned, COMPLETION, &mut comp_port), S_OK);
    assert!(!work_port.is_null());
    assert!(!comp_port.is_null());

    let mut composite = std::ptr::null();
    assert_eq!(
        XTaskQueueCreateComposite(work_port, comp_port, &mut composite),
        S_OK
    );
    assert!(!composite.is_null());

    // Close `owned` now that `composite` holds its own Arc<Port> clones,
    // and verify querying a port from the live `composite` handle works.
    XTaskQueueCloseHandle(owned);
    let mut live_comp_port = std::ptr::null();
    assert_eq!(XTaskQueueGetPort(composite, COMPLETION, &mut live_comp_port), S_OK);
    assert_eq!(live_comp_port, comp_port);

    // Verify an explicit manual queue's port survives into a composite queue
    // and runs dispatched callbacks after the source manual queue handle closes.
    let manual = manual_queue();
    let mut manual_work = std::ptr::null();
    assert_eq!(XTaskQueueGetPort(manual, WORK, &mut manual_work), S_OK);
    let mut manual_comp = std::ptr::null();
    assert_eq!(
        XTaskQueueCreateComposite(manual_work, live_comp_port, &mut manual_comp),
        S_OK
    );
    XTaskQueueCloseHandle(manual);

    let ran = AtomicUsize::new(0);
    assert_eq!(
        XTaskQueueSubmitDelayedCallback(
            manual_comp,
            WORK,
            0,
            std::ptr::from_ref(&ran).cast_mut().cast(),
            Some(run_cb),
        ),
        S_OK
    );
    assert!(XTaskQueueDispatch(manual_comp, WORK, 0));
    assert_eq!(ran.load(Ordering::Relaxed), 1);

    XTaskQueueCloseHandle(manual_comp);
    XTaskQueueCloseHandle(composite);
}
