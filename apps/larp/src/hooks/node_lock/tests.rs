use super::*;

const FREE: u64 = 0x1_0000_007f;
const TAKEN: u64 = 0x7f;

/// `+0x62d0` for one permit: with more sleepers than permits the slot
/// stays, else the lock is free of it.
unsafe extern "system" fn wake(lock: *const AtomicU64, n: u32, seen: *mut u64) -> u8 {
    // SAFETY: the test's own lock and copy.
    let (lock, seen) = unsafe { (&*lock, &mut *seen) };
    let next = if count(*seen).unsigned_abs() > n {
        seen.wrapping_add(u64::from(n) << 32)
    } else {
        u64::from((count(*seen) + n as i32) as u32) << 32 | *seen & 0x7fff_ff80 | 0x7f
    };
    match lock.compare_exchange(*seen, next, Ordering::AcqRel, Ordering::Acquire) {
        Ok(_) => 1,
        Err(now) => {
            *seen = now;
            0
        }
    }
}

/// The title's halves around the question.
fn first_half(held: &Held, lock: &AtomicU64, step: Step, skip: bool) {
    begins(held, 0x1000, step, skip);
    if !skip {
        assert!(take(lock, Duration::ZERO));
    }
}

fn second_half(held: &Held, lock: &AtomicU64, step: Step, skip: bool) -> Done {
    let done = ends(held, 0x1000, lock, step, skip, wake, Duration::from_millis(5));
    if !skip && done != Done::LeftOut {
        lock.fetch_add(ONE, Ordering::AcqRel);
    }
    done
}

fn open(held: &Held) -> usize {
    held.0.iter().map(|s| s.lock().unwrap().len()).sum()
}

#[test]
fn the_calls_name_the_question() {
    for (rva, bytes) in [DRIVER, TIMED, UNTIMED] {
        let to = i32::from_le_bytes(bytes[1..].try_into().unwrap());
        assert_eq!((rva + 5).wrapping_add_signed(to as isize), ASK);
    }
}

#[test]
fn a_step_that_runs_to_its_end_is_left_to_the_title() {
    let (held, lock) = (Held::new(), AtomicU64::new(FREE));
    for step in [Step::Timed, Step::Untimed] {
        first_half(&held, &lock, step, false);
        assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
        assert_eq!(second_half(&held, &lock, step, false), Done::Nothing);
        // Left out from its start to its end: no lock at all.
        first_half(&held, &lock, step, true);
        assert_eq!(second_half(&held, &lock, step, true), Done::Nothing);
        assert_eq!((lock.load(Ordering::Relaxed), open(&held)), (FREE, 0));
    }
}

#[test]
fn a_waiting_step_that_is_left_out_does_not_keep_the_lock() {
    let (held, lock) = (Held::new(), AtomicU64::new(FREE));
    let turn = |step: Step, state: u8, skip| {
        turn(&held, 0x1000, &lock, step, step.waits(state), skip, wake)
    };
    first_half(&held, &lock, Step::Timed, false);
    // It asked for another turn (bit 0 clear), and the task still counts.
    assert_eq!(turn(Step::Timed, 2, false), Done::Nothing);
    assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
    // Another kind of step of the task that does not wait: not its lock.
    assert_eq!(turn(Step::Untimed, 2, true), Done::Nothing);
    assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
    // Left out in its next turn: this is where the lock stayed taken.
    assert_eq!(turn(Step::Timed, 2, true), Done::GivenBack);
    assert_eq!(lock.load(Ordering::Relaxed), FREE);
    assert_eq!(turn(Step::Timed, 2, true), Done::Nothing);
    assert_eq!(lock.load(Ordering::Relaxed), FREE);
    // It counts again: its second half runs with the lock, once.
    assert_eq!(turn(Step::Timed, 2, false), Done::Nothing);
    assert_eq!(second_half(&held, &lock, Step::Timed, false), Done::Taken);
    assert_eq!((lock.load(Ordering::Relaxed), open(&held)), (FREE, 0));
}

#[test]
fn a_sleeper_gets_the_lock_of_a_step_that_is_left_out() {
    let (held, lock) = (Held::new(), AtomicU64::new(FREE));
    first_half(&held, &lock, Step::Untimed, false);
    // Two threads sleep on slot 5, after 0x20 spins each.
    lock.store((-2i32 as u32 as u64) << 32 | 0x20 << 7 | 5, Ordering::Relaxed);
    assert_eq!(second_half(&held, &lock, Step::Untimed, true), Done::GivenBack);
    assert_eq!(count(lock.load(Ordering::Relaxed)), -1);
    assert_eq!(lock.load(Ordering::Relaxed) as u32, 0x20 << 7 | 5);
    assert!(give_back(&lock, wake));
    assert_eq!(lock.load(Ordering::Relaxed), 0x20 << 7 | 0x7f);
}

#[test]
fn a_second_half_without_its_first_does_not_make_a_second_permit() {
    let (held, lock) = (Held::new(), AtomicU64::new(FREE));
    first_half(&held, &lock, Step::Timed, true);
    assert_eq!(second_half(&held, &lock, Step::Timed, false), Done::Taken);
    assert_eq!(lock.load(Ordering::Relaxed), FREE);
    // Somebody else has it and keeps it: no wait without end.
    lock.store(TAKEN, Ordering::Relaxed);
    assert_eq!(second_half(&held, &lock, Step::Timed, false), Done::LeftOut);
    assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
}

#[test]
fn a_note_of_a_node_that_is_gone_frees_nothing() {
    let (held, lock) = (Held::new(), AtomicU64::new(FREE));
    first_half(&held, &lock, Step::Timed, false);
    // Its place holds a new node with a free lock.
    lock.store(FREE, Ordering::Relaxed);
    assert_eq!(turn(&held, 0x1000, &lock, Step::Timed, true, true, wake), Done::Nothing);
    assert_eq!(lock.load(Ordering::Relaxed), FREE);
    held.note(0x1000, Step::Timed);
    assert_eq!(second_half(&held, &lock, Step::Timed, false), Done::Taken);
    assert_eq!((lock.load(Ordering::Relaxed), open(&held)), (FREE, 0));
}

/// Calls `asks` with the title's registers at its three calls.
#[unsafe(naked)]
unsafe extern "system" fn with_registers(
    asks: usize,
    network: usize,
    rdi: usize,
    rsi: usize,
    ebx: u32,
    r15d: u32,
) -> u8 {
    core::arch::naked_asm!(
        "push rdi",
        "push rsi",
        "push rbx",
        "push r15",
        "sub rsp, 40",
        "mov rax, rcx",
        "mov rcx, rdx",
        "xor edx, edx",
        "mov rdi, r8",
        "mov rsi, r9",
        "mov ebx, [rsp + 112]",
        "mov r15d, [rsp + 120]",
        "call rax",
        "add rsp, 40",
        "pop r15",
        "pop rbx",
        "pop rsi",
        "pop rdi",
        "ret",
    )
}

#[test]
fn the_stubs_hand_on_the_titles_registers() {
    /// Its first argument is the answer.
    unsafe extern "system" fn ask(answer: usize, _: usize) -> u8 {
        answer as u8
    }
    assert!(TITLE.set(Title { base: 0, ask, wake }).is_ok());
    ON.store(true, Ordering::Release);
    let node = [const { AtomicU64::new(0) }; 16];
    let lock = &node[1];
    lock.store(FREE, Ordering::Relaxed);
    let mut task = [0u64; 16];
    let at = node.as_ptr() as usize;
    task[TASK_NODE / 8] = at as u64;
    // The upper bytes of a flag are not the title's to clear.
    let (yes, no) = (0xcafe_0001u32, 0xcafe_0000u32);
    let half = |step: Step, skip: usize, first: u32| {
        let (asks, rdi, rsi) = match step {
            Step::Timed => (timed_asks as *const () as usize, at, 0),
            Step::Untimed => (untimed_asks as *const () as usize, 0, at),
        };
        // SAFETY: the stub, with the registers it reads and a node of ours.
        unsafe { with_registers(asks, skip, rdi, rsi, first, 7) }
    };
    for (step, flag, waits) in [(Step::Timed, yes, 2u64), (Step::Untimed, no, 1)] {
        assert_eq!(half(step, 0, yes), 0);
        lock.fetch_sub(ONE, Ordering::Relaxed); // the half takes it
        task[TASK_STATE / 8] = 0xab00 | waits;
        let driver = driver_asks as *const () as usize;
        let task = task.as_ptr() as usize;
        // SAFETY: as above, with a task of ours.
        assert_eq!(unsafe { with_registers(driver, 0, 0, task, 7, flag) }, 0);
        assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
        // SAFETY: as above.
        assert_eq!(unsafe { with_registers(driver, 1, 0, task, 7, flag) }, 1);
        assert_eq!(lock.load(Ordering::Relaxed), FREE);
        // Its second half, once the task counts again.
        assert_eq!(half(step, 0, no), 0);
        assert_eq!(lock.load(Ordering::Relaxed), TAKEN);
        lock.fetch_add(ONE, Ordering::Relaxed); // the half gives it back
        assert_eq!(open(&HELD), 0);
    }
}
