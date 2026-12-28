use super::*;
use std::sync::atomic::{AtomicU32, AtomicU64};
use std::sync::{Arc, Barrier, Mutex};

/// Tests that move the process-global table state take turns.
static GLOBALS: Mutex<()> = Mutex::new(());

fn globals() -> std::sync::MutexGuard<'static, ()> {
    GLOBALS.lock().unwrap_or_else(|e| e.into_inner())
}

// ---- switches ----

#[test]
fn every_wave6i_switch_is_default_on_with_the_usual_opt_outs() {
    let switches: [fn(Option<&str>) -> bool; 4] = [
        ttas_spinfix_requested,
        job_futex_requested,
        range_patch_requested,
        crate::thread_policy::parse_default_on,
    ];
    for switch in switches {
        for raw in [None, Some(""), Some("1"), Some("on"), Some(" yes "), Some("typo")] {
            assert!(switch(raw), "{raw:?}");
        }
        for raw in ["0", " off ", "FALSE", "No"] {
            assert!(!switch(Some(raw)), "{raw}");
        }
    }
}

// ---- TTAS lock, MPMC pop, frame heap ----

#[repr(C, align(8))]
struct MockCritSec {
    owner: AtomicU64,
    wait_sema: u64,
    recursion: u32,
    pad: [u32; 2],
    spin_cap: u32,
}

#[test]
fn ttas_critical_section_recursion_and_slow_wait() {
    let mut cs = MockCritSec { owner: AtomicU64::new(CS_FREE_OWNER), wait_sema: 0, recursion: 0, pad: [0; 2], spin_cap: 16 };
    let addr = (&raw mut cs) as usize;
    acquire_critical_section_ttas(addr, 42, |_, _, _| unreachable!());
    assert_eq!(cs.owner.load(Ordering::Relaxed), (42u64 << 32) | 1);
    assert_eq!(cs.recursion, 1);
    acquire_critical_section_ttas(addr, 42, |_, _, _| unreachable!());
    assert_eq!(cs.recursion, 2, "recursive entry only counts");

    let mut held = MockCritSec { owner: AtomicU64::new((99u64 << 32) | 1), wait_sema: 0, recursion: 1, pad: [0; 2], spin_cap: 4 };
    let at = (&raw mut held) as usize;
    let mut slow_calls = 0u32;
    acquire_critical_section_ttas(at, 77, |lock, tid, observed| {
        slow_calls += 1;
        assert_eq!(observed, (99u64 << 32) | 1);
        // SAFETY: the mock section above.
        unsafe {
            (*(lock as *const AtomicU64)).store((u64::from(tid) << 32) | 1, Ordering::Release);
            *((lock + 0x10) as *mut u32) = 1;
        }
        1
    });
    assert_eq!(slow_calls, 1, "the title's slow waiter after the spin budget");
    assert_eq!(held.owner.load(Ordering::Relaxed), (77u64 << 32) | 1);
}

#[test]
fn ttas_lock_is_taken_by_a_spinner_when_the_owner_lets_go() {
    let cs = Arc::new(MockCritSec { owner: AtomicU64::new((5u64 << 32) | 1), wait_sema: 0, recursion: 1, pad: [0; 2], spin_cap: 1024 });
    let at = Arc::as_ptr(&cs) as usize;
    let releaser = {
        let cs = Arc::clone(&cs);
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(1));
            cs.owner.store(CS_FREE_OWNER, Ordering::Release);
        })
    };
    // A slow waiter that just yields and reports "not taken".
    acquire_critical_section_ttas(at, 6, |_, _, _| {
        std::thread::yield_now();
        0
    });
    releaser.join().unwrap();
    assert_eq!(cs.owner.load(Ordering::Relaxed), (6u64 << 32) | 1);
}

#[test]
fn frameheap_padding_matches_wrapping_round_up() {
    for align in [1u64, 2, 3, 16, 48, 96, 192, 256, 1 << 63, u64::MAX] {
        for off in [0u64, 1, 47, 128, u32::MAX as u64, u64::MAX] {
            for sum in [0u64, 1, align - 1, align, u64::MAX - align, u64::MAX - (align - 1), u64::MAX] {
                let delta = sum.wrapping_sub(off);
                let expected = if sum % align == 0 {
                    off
                } else {
                    off.wrapping_add(align - 1).wrapping_sub(sum.wrapping_add(align - 1) % align)
                };
                assert_eq!(frameheap_align_up_exact(off, delta, align), expected);
            }
        }
    }
}

#[test]
fn frameheap_lcm_and_bump_cas_match_exact() {
    assert_eq!(frameheap_lcm_exact(0x10, 0x100), Some(0x100));
    assert_eq!(frameheap_lcm_exact(0x30, 0x10), Some(0x30));
    assert_eq!(frameheap_lcm_exact(0x30, 0x20), Some(0x60));
    assert_eq!(frameheap_lcm_exact(0x30, 0x40), Some(0xC0));
    assert_eq!(frameheap_lcm_exact(0x18, 0x10), Some(0x30), "the general GCD path");
    assert_eq!(frameheap_lcm_exact(0, 0x10), None);
    assert_eq!(frameheap_lcm_exact(0x10, 0), None);
    for (a, b) in [(0x30u64, 0x8u64), (0x18, 0x20), (0x60, 0x40), (7, 5)] {
        let lcm = frameheap_lcm_exact(a, b).unwrap();
        assert!(lcm.is_multiple_of(a) && lcm.is_multiple_of(b), "{a:#x} {b:#x}");
    }

    let slot = AtomicU64::new((4096u64 << 32) | 0x10);
    assert_eq!(frameheap_bump_cas(&slot, 0x40, false, 0, 0x100), Some(0x100));
    assert_eq!(slot.load(Ordering::Relaxed) as u32, 0x140);
    assert_eq!(frameheap_bump_cas(&slot, 8192, false, 0, 0x100), None, "full");
    // From the back: the top moves down, aligned.
    let slot = AtomicU64::new((0x1000u64 << 32) | 0x10);
    let at = frameheap_bump_cas(&slot, 0x40, true, 0, 0x100).unwrap();
    assert_eq!(at, 0xF00);
    assert_eq!((slot.load(Ordering::Relaxed) >> 32) as u32, 0xF00);
    // As an address: on the base that stands after the exchange.
    let (base, slot) = (AtomicU64::new(0x7_0000_0000), AtomicU64::new((4096u64 << 32) | 0x10));
    assert_eq!(frameheap_take(&base, &slot, 0x40, false, 0, 0x100), Some(0x7_0000_0100));
    assert_eq!(frameheap_take(&base, &slot, 8192, false, 0, 0x100), None, "full");
    // A bias moves the alignment (address = offset + delta).
    assert_eq!(frameheap_align_up_exact(0x10, 0x8, 0x10), 0x18);
    assert_eq!(frameheap_align_down_exact(0x40, 0x8, 0x30), 0x40 - (0x48 % 0x30));
}

#[test]
fn mpmc_pop_hook_drains_and_returns_zero_when_empty() {
    #[repr(C)]
    struct MockQueue {
        enqueue_pos: AtomicU32,
        dequeue_pos: AtomicU32,
        seqs: [AtomicU32; 2048],
        items: [u64; 2048],
    }
    let mut q = Box::new(MockQueue {
        enqueue_pos: AtomicU32::new(1),
        dequeue_pos: AtomicU32::new(0),
        seqs: std::array::from_fn(|i| AtomicU32::new(i as u32)),
        items: [0u64; 2048],
    });
    assert_eq!(std::mem::offset_of!(MockQueue, items), 0x2008);
    q.items[0] = 0xDEAD_BEEF;
    q.seqs[0].store(1, Ordering::Release);
    let at = (&raw mut *q) as usize;
    assert_eq!(mpmc_pop_hook(at), 0xDEAD_BEEF);
    assert_eq!(q.seqs[0].load(Ordering::Acquire), MPMC_RING_STRIDE);
    assert_eq!(mpmc_pop_hook(at), 0, "empty");
}

#[test]
fn spin_sites_skip_only_the_mismatched_prologue() {
    let mut fixes = larp_game::hooks::hooks(RETAIL_BUILD).unwrap().spin_fixes.unwrap();
    fixes.critical_lock.rva = 0x100;
    fixes.mpmc_pop.rva = 0x200;
    fixes.frameheap_alloc.rva = 0x300;
    let sites = [fixes.critical_lock, fixes.mpmc_pop, fixes.frameheap_alloc];
    for bad in sites {
        // A page of its own each round, never executed and never freed.
        let page: &'static mut [u8] = vec![0u8; 0x2000].leak();
        let base = page.as_mut_ptr() as usize;
        for site in sites {
            page[site.rva..site.rva + site.entry.len()].copy_from_slice(site.entry);
        }
        page[bad.rva + bad.entry.len() - 1] ^= 1;
        let original = AtomicUsize::new(0);
        // SAFETY: synthetic sites in our own buffer; nothing runs them.
        let results = unsafe { install_spin_sites(base, &fixes, &original) };
        // SAFETY: re-borrow the buffer the loader wrote through `base`.
        let page = unsafe { std::slice::from_raw_parts(base as *const u8, 0x2000) };
        for (site, result) in sites.into_iter().zip(results) {
            if site.rva == bad.rva {
                assert!(matches!(result, Err(larp_loader::DetourError::OtherCode(_))), "{result:?}");
                assert_eq!(page[site.rva], site.entry[0], "left as it was");
            } else {
                result.unwrap();
                assert_eq!(page[site.rva], 0xE9, "a jump to the host version");
            }
        }
        assert_eq!(original.load(Ordering::Acquire) != 0, bad.rva != fixes.frameheap_alloc.rva);
    }
}

#[test]
fn missing_title_tls_uses_the_thread_id_thunk() {
    extern "system" fn get_tid() -> u32 {
        731
    }
    let fixes = larp_game::hooks::hooks(RETAIL_BUILD).unwrap().spin_fixes.unwrap();
    let base = get_tid as *const () as usize - fixes.get_current_tid;
    assert_eq!(resolve_title_tid(&SpinFixState { fixes, base, tls_index: None }), 731);
}

// ---- SysDependency futex ----

#[test]
fn sysdep_sites_are_the_ones_larp_more_better_verified() {
    // The wait's call is to the title's WaitForSingleObject thunk.
    assert_eq!(SYSDEP_WAIT_OLD[..4], [0x48, 0x8B, 0x4E, 0x18], "mov rcx, [rsi+18h]");
    assert_eq!(SYSDEP_WAIT_OLD[4], 0xE8);
    let rel = i32::from_le_bytes(SYSDEP_WAIT_OLD[5..].try_into().unwrap());
    assert_eq!((SYSDEP_WAIT as i64 + 9 + i64::from(rel)) as usize, SYSDEP_WAIT_THUNK);
    // The wake's prologue reads the worker count the replacement reads.
    assert_eq!(SYSDEP_WAKE_ENTRY[10..13], [0x8B, 0x71, 0x14], "mov esi, [rcx+14h]");
    // The stub: mov rcx, rsi; jmp [rip+0]; the wait's address.
    let stub = sysdep_wait_stub(0x1122_3344_5566_7788);
    assert_eq!(stub[..9], [0x48, 0x89, 0xF1, 0xFF, 0x25, 0, 0, 0, 0]);
    assert_eq!(u64::from_le_bytes(stub[9..].try_into().unwrap()), 0x1122_3344_5566_7788);
    assert_eq!(stub.len(), 17);
}

#[test]
fn futex_wake_claims_sleepers_and_wakes_them_once() {
    if !job_futex_enabled() {
        return;
    }
    #[repr(C, align(64))]
    struct Slot {
        pad: [u32; 4],
        awake: AtomicU32,
        rest: [u32; 11],
    }
    let slots: Vec<Slot> = [1u32, 0, 0, 1, 0]
        .iter()
        .map(|&a| Slot { pad: [0; 4], awake: AtomicU32::new(a), rest: [0; 11] })
        .collect();
    assert_eq!(std::mem::size_of::<Slot>(), SYSDEP_SLOT_STRIDE);
    #[repr(C)]
    struct Pool {
        slots: usize,
        pad: [u32; 3],
        n: u32,
    }
    let pool = Pool { slots: slots.as_ptr() as usize, pad: [0; 3], n: slots.len() as u32 };
    assert_eq!(std::mem::offset_of!(Pool, n), 0x14);
    SYSDEP_FUTEX_READY.store(true, Ordering::Release);
    // Ask for 4: two are awake, so two sleepers are claimed.
    sysdep_wake_workers(&raw const pool as usize, 4);
    let awake: Vec<u32> = slots.iter().map(|s| s.awake.load(Ordering::SeqCst)).collect();
    assert_eq!(awake.iter().sum::<u32>(), 4, "{awake:?}");
    // Ask for 2 with four awake: nobody more.
    sysdep_wake_workers(&raw const pool as usize, 2);
    assert_eq!(slots.iter().map(|s| s.awake.load(Ordering::SeqCst)).sum::<u32>(), 4);
    // A single request must notice an awake worker even at the tail.
    for slot in &slots {
        slot.awake.store(0, Ordering::SeqCst);
    }
    slots[4].awake.store(1, Ordering::SeqCst);
    sysdep_wake_workers(&raw const pool as usize, 1);
    assert_eq!(slots.iter().map(|s| s.awake.load(Ordering::SeqCst)).sum::<u32>(), 1);
    slots[4].awake.store(0, Ordering::SeqCst);
    sysdep_wake_workers(&raw const pool as usize, 1);
    assert_eq!(slots[0].awake.load(Ordering::SeqCst), 1);
    assert_eq!(slots.iter().map(|s| s.awake.load(Ordering::SeqCst)).sum::<u32>(), 1);
    SYSDEP_FUTEX_READY.store(false, Ordering::Release);
}

mod linked_recheck {
    use super::super::{job_futex_enabled, sysdep_worker_wait};
    use crate::thread_policy::linked_recheck_enabled;
    use crate::thread_policy::sysdep_fake::{Pool, Worker};

    fn sleeper(linked: &Pool) -> Option<(Pool, Worker)> {
        if !(job_futex_enabled() && linked_recheck_enabled()) {
            return None;
        }
        let local = Pool::new(1);
        local.link_to(Some(linked));
        let worker = Worker::of(Some(&local));
        worker.set_awake(0);
        Some((local, worker))
    }

    #[test]
    fn a_worker_about_to_sleep_stays_awake_for_a_published_linked_job() {
        let linked = Pool::new(1);
        let Some((_local, worker)) = sleeper(&linked) else { return };
        linked.push(1, 0xABC);
        sysdep_worker_wait(worker.at());
        assert_eq!(worker.awake(), 1);
        assert_eq!(linked.pop(1), Some(0xABC));
    }

    #[test]
    fn a_worker_with_only_an_unpublished_linked_slot_goes_to_sleep() {
        let linked = Pool::new(1);
        let Some((_local, worker)) = sleeper(&linked) else { return };
        let _pos = linked.reserve(0);
        // Sleeps until the backstop timeout: nobody wakes it.
        sysdep_worker_wait(worker.at());
        assert_eq!(worker.awake(), 0);
    }

    #[test]
    fn a_worker_whose_pool_is_unlinked_goes_to_sleep() {
        let linked = Pool::new(1);
        let Some((local, worker)) = sleeper(&linked) else { return };
        linked.push(0, 1);
        local.link_to(None);
        sysdep_worker_wait(worker.at());
        assert_eq!(worker.awake(), 0);
    }
}

// ---- global tables ----

#[test]
fn lock_shard_is_default_on_with_the_usual_opt_outs() {
    assert!(lock_shard_requested(None));
    for on in ["1", "on", "yes", "", " true "] {
        assert!(lock_shard_requested(Some(on)), "{on:?}");
    }
    for off in ["0", "off", "FALSE", " no "] {
        assert!(!lock_shard_requested(Some(off)), "{off:?}");
    }
    assert_eq!(global_table_stripe(true, 61), 61);
    assert_eq!(global_table_stripe(false, 61), 0);
}

#[test]
fn six_binders_publish_once_per_reset_even_when_the_byte_repeats() {
    let gate = GlobalTableGate::new();
    let barrier = Barrier::new(6);
    let written = AtomicBool::new(false);
    let payload = AtomicUsize::new(0);
    let drains = AtomicUsize::new(0);
    let failures = AtomicUsize::new(0);
    let run = |worker| {
        for frame in 1..=128 {
            barrier.wait();
            if worker == 0 {
                written.store(false, Ordering::Relaxed);
                payload.store(0, Ordering::Relaxed);
            }
            barrier.wait();
            let seen = gate.bind(
                61,
                || written.load(Ordering::Relaxed),
                || drains.fetch_add(1, Ordering::Relaxed),
                || {
                    if !written.load(Ordering::Relaxed) {
                        written.store(true, Ordering::Relaxed);
                        std::thread::yield_now();
                        payload.store(frame, Ordering::Relaxed);
                    }
                    payload.load(Ordering::Relaxed)
                },
            );
            if seen != frame {
                failures.fetch_add(1, Ordering::Relaxed);
            }
        }
    };
    std::thread::scope(|scope| {
        for worker in 0..6 {
            scope.spawn(move || run(worker));
        }
    });
    assert_eq!(failures.load(Ordering::Relaxed), 0);
    assert_eq!(drains.load(Ordering::Relaxed), 128);
}

#[test]
fn nested_rewrite_covers_both_stripes_and_leaves_other_blocks_available() {
    let gate = GlobalTableGate::new();
    let never_drain = || panic!("unexpected second drain");
    gate.bind(1, || false, || (), || {
        gate.bind(2, || false, never_drain, || {
            assert!(gate.blocks[1].lock.try_read().is_err());
            assert!(gate.blocks[2].lock.try_read().is_err());
            gate.bind(1, || panic!("already held"), never_drain, || ());
            std::thread::scope(|scope| {
                scope.spawn(|| {
                    gate.bind(3, || true, never_drain, || {
                        assert!(gate.writer.try_lock().is_err());
                        assert!(gate.blocks[3].lock.try_write().is_ok());
                    })
                });
            });
        });
    });
    assert_eq!(GLOBAL_TABLE_INSIDE.get(), 0);
    assert!(gate.writer.try_lock().is_ok());
}

#[test]
fn losing_binder_rechecks_and_runs_address_only_bind_outside_writer() {
    let gate = GlobalTableGate::new();
    let probes = AtomicUsize::new(0);
    gate.bind(
        5,
        || probes.fetch_add(1, Ordering::Relaxed) != 0,
        || panic!("completed block drained twice"),
        || assert!(gate.writer.try_lock().is_ok()),
    );
    assert_eq!(probes.load(Ordering::Relaxed), 2);
}

/// A bind of a block being rewritten waits for the rewrite (no null
/// entry), while binds of other, written blocks go through meanwhile.
#[test]
fn a_bind_waits_for_its_blocks_rewrite_but_not_for_other_blocks() {
    let gate = GlobalTableGate::new();
    let written = [AtomicBool::new(false), AtomicBool::new(true)];
    let entry = AtomicUsize::new(0);
    let (started, finish) = (Barrier::new(2), Barrier::new(2));
    std::thread::scope(|scope| {
        scope.spawn(|| {
            gate.bind(7, || written[0].load(Ordering::Relaxed), || (), || {
                // The title's rewrite: null entry first, then the view.
                entry.store(0, Ordering::Relaxed);
                written[0].store(true, Ordering::Relaxed);
                started.wait();
                finish.wait();
                entry.store(0xABC, Ordering::Relaxed);
            })
        });
        started.wait();
        // Another block's bind is not held up by block 7's rewrite.
        assert_eq!(gate.bind(8, || written[1].load(Ordering::Relaxed), || (), || 8), 8);
        let reader = scope.spawn(|| gate.bind(7, || written[0].load(Ordering::Relaxed), || (), || entry.load(Ordering::Relaxed)));
        std::thread::sleep(std::time::Duration::from_millis(20));
        finish.wait();
        assert_eq!(reader.join().unwrap(), 0xABC, "read the entry mid-rewrite");
    });
}

#[test]
fn global_table_fast_path_recovers_seq_on_panic_and_never_tears_under_churn() {
    let gate = GlobalTableGate::new();
    // Verify SeqGuard and InsideGuard restore state even if a rewrite panics.
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        gate.bind(4, || false, || (), || panic!("synthetic rewrite panic"));
    }));
    assert!(panicked.is_err());
    assert_eq!(GLOBAL_TABLE_INSIDE.get(), 0);
    assert_eq!(gate.blocks[4].seq.load(Ordering::Acquire) & 1, 0);
    // After panic, `lock` is poisoned (not held) and readers on the fast
    // path still skip the RwLock cleanly (`Poisoned`, never `WouldBlock`).
    gate.bind(4, || true, || panic!("no drain"), || {
        assert!(matches!(
            gate.blocks[4].lock.try_write(),
            Err(std::sync::TryLockError::Poisoned(_))
        ));
    });
    // On a healthy rewritten stripe, the fast path leaves the lock free.
    gate.bind(5, || false, || (), || ());
    gate.bind(5, || true, || panic!("no drain"), || {
        assert!(gate.blocks[5].lock.try_write().is_ok());
    });

    // Hammer concurrent resets and reads across 6 threads on one hot stripe.
    // Between frames the barrier models the title's recording drain before
    // clearing `written`; during each frame, 5 readers race the writer
    // setting `written = true` mid-rewrite and then hammer the lock-free
    // fast path after the writer publishes.
    let barrier = Barrier::new(6);
    let written = AtomicBool::new(false);
    let entry = AtomicUsize::new(0);
    let torn = AtomicUsize::new(0);
    let gate_ref = &gate;
    let barrier_ref = &barrier;
    let written_ref = &written;
    let entry_ref = &entry;
    let torn_ref = &torn;
    std::thread::scope(|scope| {
        for worker in 0..6usize {
            scope.spawn(move || {
                for frame in 1..=256usize {
                    barrier_ref.wait();
                    if worker == 0 {
                        written_ref.store(false, Ordering::Release);
                        entry_ref.store(0, Ordering::Relaxed);
                    }
                    barrier_ref.wait();
                    if worker == 0 {
                        gate_ref.bind(9, || written_ref.load(Ordering::Relaxed), || (), || {
                            if !written_ref.load(Ordering::Relaxed) {
                                entry_ref.store(0, Ordering::Relaxed);
                                written_ref.store(true, Ordering::Release);
                                std::thread::yield_now();
                                entry_ref.store(frame, Ordering::Release);
                            }
                        });
                    } else {
                        let observed = gate_ref.bind(
                            9,
                            || written_ref.load(Ordering::Relaxed),
                            || (),
                            || {
                                if !written_ref.load(Ordering::Relaxed) {
                                    entry_ref.store(0, Ordering::Relaxed);
                                    written_ref.store(true, Ordering::Release);
                                    std::thread::yield_now();
                                    entry_ref.store(frame, Ordering::Release);
                                }
                                entry_ref.load(Ordering::Acquire)
                            },
                        );
                        if observed != frame {
                            torn_ref.fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    barrier_ref.wait();
                    // Post-publish fast path: every reader must see `frame` without draining or locking.
                    let observed = gate_ref.bind(
                        9,
                        || written_ref.load(Ordering::Relaxed),
                        || panic!("unexpected drain on written block"),
                        || entry_ref.load(Ordering::Acquire),
                    );
                    if observed != frame {
                        torn_ref.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    assert_eq!(torn.load(Ordering::Relaxed), 0);
    assert_eq!(gate.blocks[9].seq.load(Ordering::Acquire) & 1, 0);
}

#[test]
fn for_each_physical_chunk_skips_virtuals_and_matches_all_counts() {
    for (virtuals, physicals) in [(0usize, 0usize), (2, 1), (3, STACK_PHYSICAL_CHUNKS), (1, STACK_PHYSICAL_CHUNKS + 1)] {
        let total = virtuals + physicals;
        let mut map = vec![0u8; 16 + 24 * total];
        map[0] = virtuals as u8;
        map[1] = physicals as u8;
        for i in 0..total {
            let off = 16 + 24 * i;
            map[off + 8..off + 16].copy_from_slice(&(0x1000u64 + i as u64 * 0x100).to_le_bytes());
            map[off + 16..off + 24].copy_from_slice(&(0x10u64 + i as u64).to_le_bytes());
        }
        let mut got = Vec::new();
        // SAFETY: synthetic map owns all header and chunk bytes for the call.
        unsafe {
            for_each_physical_chunk(map.as_ptr(), |dest, size| got.push((dest, size)));
        }
        let expected: Vec<_> = (virtuals..total)
            .map(|i| (0x1000 + i * 0x100, 0x10 + i))
            .collect();
        assert_eq!(got, expected);
    }
}

#[test]
fn a_written_block_binds_without_the_writer() {
    let _g = globals();
    let bytes = Box::new([0u8; 128]);
    GLOBAL_TABLE_WRITTEN[0].store(bytes.as_ptr() as usize, Ordering::Relaxed);
    GLOBAL_TABLE_WRITTEN[1].store(62, Ordering::Release);
    let bytes = Box::into_raw(bytes);
    // SAFETY: the test's own array of block bytes.
    unsafe { (*bytes)[9] = 1 };
    assert!(global_block_written(9));
    assert!(!global_block_written(10));
    assert!(!global_block_written(100), "past the build's blocks");
    let writer = GLOBAL_TABLE_GATE.writer.lock().unwrap();
    let bound = GLOBAL_TABLE_GATE.bind(9, || global_block_written(9), || panic!("drained"), || 9);
    assert_eq!(bound, 9);
    drop(writer);
    GLOBAL_TABLE_WRITTEN[1].store(0, Ordering::Release);
    GLOBAL_TABLE_WRITTEN[0].store(0, Ordering::Relaxed);
    // SAFETY: from `Box::into_raw` above; nothing reads it any more.
    drop(unsafe { Box::from_raw(bytes) });
}

// ---- range patch, mip clamp ----

#[test]
fn range_init_heads_store_capacity_minus_two_and_one_into_the_heads() {
    let r = larp_game::hooks::hooks(RETAIL_BUILD).unwrap().range_allocator.unwrap();
    let disp = |at: usize| i32::from_le_bytes(RANGE_INIT_HEADS_CODE[at..at + 4].try_into().unwrap()) as isize;
    // mov ecx, [rip+d] (6 bytes): the capacity.
    assert_eq!(RANGE_INIT_HEADS_CODE[..2], [0x8B, 0x0D]);
    assert_eq!((RANGE_INIT_HEADS + 6).wrapping_add_signed(disp(2)), r.capacity);
    // lea edx, [rcx-2]; dec ecx.
    assert_eq!(RANGE_INIT_HEADS_CODE[6..11], [0x8D, 0x51, 0xFE, 0xFF, 0xC9]);
    // mov [rip+d], dx (ends at 18): head_a; mov [rip+d], cx (ends at 25): head_b.
    assert_eq!(RANGE_INIT_HEADS_CODE[11..14], [0x66, 0x89, 0x15]);
    assert_eq!((RANGE_INIT_HEADS + 18).wrapping_add_signed(disp(14)), r.head_a);
    assert_eq!(RANGE_INIT_HEADS_CODE[18..21], [0x66, 0x89, 0x0D]);
    assert_eq!((RANGE_INIT_HEADS + 25).wrapping_add_signed(disp(21)), r.head_b);
    // The patched byte is LMB's `title+0xAD52E2`.
    let p = r.is_free_node_head;
    assert_eq!(p.rva + p.old.len() - 2, 0xAD_52E2);
}

#[test]
fn mip_job_clamp_passes_through_until_the_pool_is_unlocked() {
    static SEEN: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    extern "system" fn original(a: u64, b: u64, c: u64, d: u64) -> usize {
        for (s, v) in SEEN.iter().zip([a, b, c, d]) {
            s.store(v, Ordering::SeqCst);
        }
        0x77
    }
    let seen = || SEEN.each_ref().map(|s| s.load(Ordering::SeqCst));
    MIP_JOB_ALLOC_ORIG.store(original as *const () as usize, Ordering::Release);
    let huge = 6u64 << 30;
    assert_eq!(mip_job_alloc_clamped(huge, 1, 2, 3), 0x77);
    assert_eq!(seen(), [huge, 1, 2, 3], "untouched before the unlock");
    // The pager's own unlock, on a pool of the test's: what a card of 14 GB or more gets.
    let mut budget = 3u64 << 30;
    // SAFETY: the test's budget; no category budgets.
    unsafe { larp_gpu::pager::raise_stream_pool(&raw mut budget as usize, 0, 3 << 30, 8 << 30) };
    assert_eq!(budget, 8 << 30);
    assert_eq!(mip_job_alloc_clamped(huge, 4, 5, 6), 0x77);
    assert_eq!(seen(), [0x7FFF << 16, 4, 5, 6], "clamped, the rest untouched");
    assert_eq!(mip_job_alloc_clamped(0x2_0000, 7, 8, 9), 0x77);
    assert_eq!(seen()[0], 0x2_0000, "small values pass");
    MIP_JOB_ALLOC_ORIG.store(0, Ordering::Release);
}
