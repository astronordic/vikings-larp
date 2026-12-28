//! A batch of the frame task graph that finds every context of its pool taken
//! waits for one, where the title asserts and the process ends.
//!
//! The take (title+0x8f65b0) jumps to an `int3` when the pool's free list is
//! empty. The vectored handler then waits until another thread has given a
//! context back, and lets the take go on at its own load of the list's head.
//! Takes that wait side by side still settle it with the title's
//! `lock cmpxchg`: nothing is taken, changed or skipped here. After
//! [`WAIT_MOST`] the crash is reported as before.
//!
//! The interrupted thread can hold any lock, the allocator's and the log's
//! too, so the handler only sleeps and reads the pool through the kernel. How
//! often it waited is for others to say ([`frame_batch_waits`]).
// Adapted from VODKA v0.9.0 (d0f2baa81, by @switchboy and @BigBungus1234), GPL-3.0-or-later.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use windows_sys::Win32::Foundation::{EXCEPTION_BREAKPOINT, GetLastError, SetLastError};
use windows_sys::Win32::System::Diagnostics::Debug::{CONTEXT, EXCEPTION_RECORD};
use windows_sys::Win32::System::Threading::Sleep;

use crate::crash::diagnostic_bytes;

/// The image this is written for.
const TITLE_HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

/// The image's pointer to the pool, and in the pool the free list's head: the
/// first free context's index in the low half ([`FREE_NONE`]: none is free),
/// a count of the changes in the high half.
const POOL_POINTER: usize = 0x99a_ad38;
const FREE_HEAD: usize = 0x20;
const FREE_NONE: u32 = 0x1_fffe;

/// The take's load and test of the head, and the `int3` it jumps to when no
/// context is free. The code between them changes only registers that the load
/// and what follows set again.
const RETEST_RVA: usize = 0x8f_6607;
const RETEST_CODE: [u8; 22] = [
    0x48, 0x8b, 0x0d, 0x2a, 0x47, 0x0b, 0x09, 0x48, 0x8b, 0x41, 0x20, 0x3d, 0xfe, 0xff, 0x01, 0x00,
    0x0f, 0x84, 0xca, 0x01, 0x00, 0x00,
];
const BREAK_RVA: usize = 0x8f_67e7;

/// `rsi` on the way from the test (set at title+0x8f65d6). The take's other
/// jump to the same `int3`, for a pool without storage after a context was
/// taken, comes with 0 and is left alone.
const EMPTY_RSI: u64 = 0xffff_ffff_0000_0000;

/// A pool that stays empty this long is stuck, and the crash is reported.
const WAIT_MOST: Duration = Duration::from_secs(5);

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static EMPTY_TAKES: AtomicU64 = AtomicU64::new(0);
static WAITED_US: AtomicU64 = AtomicU64::new(0);

/// Turns the wait on for one mapped image. Call before running title code,
/// with the original title hash and the mapped base.
pub fn enable_frame_batch_take(hash: &str, base: usize) -> bool {
    let enabled = hash == TITLE_HASH && matches_image(base);
    TITLE_BASE.store(if enabled { base } else { 0 }, Ordering::Relaxed);
    enabled
}

/// The takes so far that found every context taken, and the µs they waited
/// in all (a wait is added when it ends, with 1 at least).
pub fn frame_batch_waits() -> (u64, u64) {
    (
        EMPTY_TAKES.load(Ordering::Relaxed),
        WAITED_US.load(Ordering::Relaxed),
    )
}

fn matches_image(base: usize) -> bool {
    base != 0
        && base.checked_add(RETEST_RVA).and_then(diagnostic_bytes) == Some(RETEST_CODE)
        && base.checked_add(BREAK_RVA).and_then(diagnostic_bytes) == Some([0xcc])
}

/// Whether the title's test of the head would pass now; `None` without a pool.
fn free(base: usize) -> Option<bool> {
    let pool = usize::from_le_bytes(diagnostic_bytes(base.checked_add(POOL_POINTER)?)?);
    if pool == 0 {
        return None;
    }
    let head = u32::from_le_bytes(diagnostic_bytes(pool.checked_add(FREE_HEAD)?)?);
    Some(head != FREE_NONE)
}

pub(crate) fn recover(fault: &EXCEPTION_RECORD, ctx: &mut CONTEXT) -> bool {
    let base = TITLE_BASE.load(Ordering::Relaxed);
    base != 0
        && recover_within(base, fault, ctx, WAIT_MOST, || {
            // SAFETY: a time in milliseconds, no pointers.
            unsafe { Sleep(1) };
        })
}

fn recover_within(
    base: usize,
    fault: &EXCEPTION_RECORD,
    ctx: &mut CONTEXT,
    most: Duration,
    mut pause: impl FnMut(),
) -> bool {
    // Windows can report the `int3` itself or the byte after it.
    let at_break = |pc: usize| pc == base + BREAK_RVA || pc == base + BREAK_RVA + 1;
    if fault.ExceptionCode != EXCEPTION_BREAKPOINT
        || fault.ExceptionFlags != 0
        || !at_break(fault.ExceptionAddress as usize)
        || !at_break(ctx.Rip as usize)
        || ctx.Rax as u32 != FREE_NONE
        || ctx.Rsi != EMPTY_RSI
    {
        return false;
    }
    // The title's code goes on as if nothing had happened: its last error too.
    // SAFETY: this thread's last error only.
    let last = unsafe { GetLastError() };
    let retry = matches_image(base) && {
        EMPTY_TAKES.fetch_add(1, Ordering::Relaxed);
        let start = Instant::now();
        let given_back = loop {
            match free(base) {
                Some(true) => break true,
                Some(false) if start.elapsed() < most => pause(),
                _ => break false,
            }
        };
        WAITED_US.fetch_add(
            (start.elapsed().as_micros() as u64).max(1),
            Ordering::Relaxed,
        );
        given_back
    };
    // SAFETY: as above.
    unsafe { SetLastError(last) };
    if retry {
        ctx.Rip = (base + RETEST_RVA) as u64;
    }
    retry
}

#[cfg(test)]
mod tests;
