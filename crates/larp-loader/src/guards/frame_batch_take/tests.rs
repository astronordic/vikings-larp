use super::*;
use std::sync::{Mutex, MutexGuard};

/// The tests share [`TITLE_BASE`] and the counts.
static ONE: Mutex<()> = Mutex::new(());

fn one() -> MutexGuard<'static, ()> {
    ONE.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn the_checked_code_reads_the_pool_and_branches_to_the_breakpoint() {
    let displacement =
        |at: usize| i32::from_le_bytes(RETEST_CODE[at..at + 4].try_into().unwrap()) as isize;
    assert_eq!(
        (RETEST_RVA + 7).wrapping_add_signed(displacement(3)),
        POOL_POINTER
    );
    assert_eq!(RETEST_CODE[10] as usize, FREE_HEAD);
    assert_eq!(displacement(12) as u32, FREE_NONE);
    assert_eq!(
        (RETEST_RVA + RETEST_CODE.len()).wrapping_add_signed(displacement(18)),
        BREAK_RVA
    );
}

#[test]
fn only_the_take_from_the_empty_pool_goes_on() {
    let _one = one();
    let mut image = vec![0u8; POOL_POINTER + size_of::<usize>()];
    let base = image.as_mut_ptr() as usize;
    image[RETEST_RVA..RETEST_RVA + RETEST_CODE.len()].copy_from_slice(&RETEST_CODE);
    assert!(!enable_frame_batch_take(TITLE_HASH, base)); // no int3 there
    image[BREAK_RVA] = 0xcc;
    image[RETEST_RVA] ^= 1;
    assert!(!enable_frame_batch_take(TITLE_HASH, base));
    image[RETEST_RVA] ^= 1;
    assert!(!enable_frame_batch_take("another build", base));
    assert!(!enable_frame_batch_take(TITLE_HASH, usize::MAX));
    assert!(enable_frame_batch_take(TITLE_HASH, base));

    // SAFETY: the Windows records contain only integers, pointers and byte arrays.
    let (mut ctx, mut fault): (CONTEXT, EXCEPTION_RECORD) = unsafe { std::mem::zeroed() };
    let pc = base + BREAK_RVA;
    ctx.Rip = pc as u64;
    ctx.Rax = 0x1234_5678_0000_0000 | u64::from(FREE_NONE);
    ctx.Rsi = EMPTY_RSI;
    fault.ExceptionCode = EXCEPTION_BREAKPOINT;
    fault.ExceptionAddress = pc as *mut _;
    let no_wait = || panic!("waited");
    assert!(!recover_within(base, &fault, &mut ctx, WAIT_MOST, no_wait)); // no pool yet
    // A pool that cannot be read: no wait, and the last error is kept.
    image[POOL_POINTER..].copy_from_slice(&1usize.to_le_bytes());
    // SAFETY: this thread's last error only, here and below.
    unsafe { SetLastError(42) };
    assert!(!recover_within(base, &fault, &mut ctx, WAIT_MOST, no_wait));
    assert_eq!(unsafe { GetLastError() }, 42);

    let mut pool = [0u64; FREE_HEAD / 8 + 1];
    image[POOL_POINTER..].copy_from_slice(&(pool.as_mut_ptr() as usize).to_le_bytes());
    let head = &mut pool[FREE_HEAD / 8];
    *head = 0x1234_0000_0000 | u64::from(FREE_NONE);
    assert!(!recover_within(
        base,
        &fault,
        &mut ctx,
        Duration::ZERO,
        no_wait
    )); // still empty
    assert_eq!(ctx.Rip, pc as u64);

    // A context comes back during the first pause.
    unsafe { SetLastError(0x1234_5678) };
    let before = frame_batch_waits();
    assert!(recover_within(base, &fault, &mut ctx, WAIT_MOST, || {
        assert_eq!(*head as u32, FREE_NONE);
        *head = 2;
        unsafe { SetLastError(0xdead_beef) };
    }));
    assert_eq!(unsafe { GetLastError() }, 0x1234_5678);
    assert_eq!(ctx.Rip, (base + RETEST_RVA) as u64);
    assert_eq!(frame_batch_waits().0, before.0 + 1);

    // A free context excuses nothing else that ends at the same place.
    ctx.Rip = (pc + 1) as u64;
    fault.ExceptionFlags = 1;
    assert!(!recover(&fault, &mut ctx));
    fault.ExceptionFlags = 0;
    fault.ExceptionAddress = (pc - 1) as *mut _;
    assert!(!recover(&fault, &mut ctx));
    fault.ExceptionAddress = (pc + 1) as *mut _;
    ctx.Rsi = 0; // the pool has no storage
    assert!(!recover(&fault, &mut ctx));
    ctx.Rsi = EMPTY_RSI;
    ctx.Rax = u64::from(FREE_NONE | 0x2_0000);
    assert!(!recover(&fault, &mut ctx));
    ctx.Rax = u64::from(FREE_NONE);
    image[BREAK_RVA] = 0x90;
    assert!(!recover(&fault, &mut ctx));
    image[BREAK_RVA] = 0xcc;
    assert_eq!(ctx.Rip, (pc + 1) as u64);
    assert!(recover(&fault, &mut ctx));
    assert_eq!(ctx.Rip, (base + RETEST_RVA) as u64);
    assert!(!recover(&fault, &mut ctx)); // no longer at the int3
    assert!(!enable_frame_batch_take("another build", base));
    ctx.Rip = pc as u64;
    assert!(!recover(&fault, &mut ctx));
}

/// The title's own load, test and jump, run into a real `int3`: Windows,
/// our handler, the wait and the way back.
#[test]
fn a_real_breakpoint_waits_for_the_context_another_thread_gives_back() {
    use std::ptr::null;
    use std::sync::atomic::AtomicU64;
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, RemoveVectoredExceptionHandler,
    };
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_EXECUTE_READWRITE, PAGE_NOACCESS,
        PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 0x1000;

    let _one = one();
    let pool: [AtomicU64; FREE_HEAD / 8 + 1] =
        [const { AtomicU64::new(7 << 32 | FREE_NONE as u64) }; FREE_HEAD / 8 + 1];
    // SAFETY: an address range of our own with two pages in it: the
    // take's code with its `int3`, and the pointer to the pool.
    let image = unsafe {
        let image =
            VirtualAlloc(null(), POOL_POINTER + PAGE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
        assert!(!image.is_null());
        for (at, protection) in [
            (RETEST_RVA, PAGE_EXECUTE_READWRITE),
            (POOL_POINTER, PAGE_READWRITE),
        ] {
            let page = image.add(at & !(PAGE - 1));
            assert!(!VirtualAlloc(page.cast(), PAGE, MEM_COMMIT, protection).is_null());
        }
        let code = image.add(RETEST_RVA);
        std::ptr::copy_nonoverlapping(RETEST_CODE.as_ptr(), code, RETEST_CODE.len());
        code.add(RETEST_CODE.len()).write(0xc3); // the title's cmpxchg follows here
        image.add(BREAK_RVA).write(0xcc);
        image
            .add(POOL_POINTER)
            .cast::<usize>()
            .write(pool.as_ptr() as usize);
        image
    };
    assert!(enable_frame_batch_take(TITLE_HASH, image as usize));
    // SAFETY: the handler the runtime installs, taken out again below.
    let handler = unsafe { AddVectoredExceptionHandler(0, Some(crate::crash::handler)) };
    assert!(!handler.is_null());

    let before = frame_batch_waits();
    let given_back = 8 << 32 | 5;
    let head = std::thread::scope(|scope| {
        scope.spawn(|| {
            while frame_batch_waits().0 == before.0 {
                std::thread::yield_now();
            }
            std::thread::sleep(Duration::from_millis(5));
            pool[FREE_HEAD / 8].store(given_back, Ordering::Release);
        });
        let head: u64;
        // SAFETY: the code above: it reads the pool, and returns with the
        // head in `rax` or stops at the `int3`; `rsi` as the take has it.
        unsafe {
            std::arch::asm!(
                "call {take}",
                take = in(reg) image.add(RETEST_RVA),
                inout("rsi") EMPTY_RSI => _,
                out("rax") head,
                clobber_abi("system"),
            );
        }
        head
    });
    let after = frame_batch_waits();
    assert!(!enable_frame_batch_take("", 0));
    // SAFETY: the handler and the range from above, both out of use.
    unsafe {
        RemoveVectoredExceptionHandler(handler);
        VirtualFree(image.cast(), 0, MEM_RELEASE);
    }
    assert_eq!(head, given_back);
    assert_eq!(after.0, before.0 + 1);
    assert!(
        after.1 - before.1 >= 1_000,
        "waited {} µs",
        after.1 - before.1
    );
}
