//! Native priority scan for the retail scheduler at `0x4d9d9f0`
//! (`LARP_FAST_SCAN_4D9D9F0=1`, default off).
//!
//! Adapted from larp-more-better v0.6.3 (`apps/larp/src/title_opt/priority_scan.rs`),
//! GPL-3.0-or-later.

use std::sync::atomic::{AtomicI32, AtomicPtr, AtomicU32, AtomicU64, Ordering};

pub(super) const SCAN_RVA: usize = 0x04d9_d9f0;
pub(super) const CODE_LEN: usize = 0xb1;
const CODE_HASH: &str = "5fd5946abf7dbcfac8fa8852f32a30c7d95d1f8e935c24c7063a1118203da160";
const ENTRY_LEN: usize = 16;
const RING_SIZE: usize = 2048;
const QUEUE_SIZE: usize = 8 + RING_SIZE * (size_of::<u32>() + size_of::<u64>());
const VALUE_OFFSET: usize = 8 + RING_SIZE * size_of::<u32>();

/// The signed top priority and the queue array come from the verified guest
/// scheduler. Each queue owns two cursors, one sequence and one value per
/// slot. The producer publishes the value before the sequence; the winner
/// of the read-cursor CAS returns the value before releasing the slot.
unsafe extern "win64" fn scan(scheduler: *mut u8) -> u64 {
    // SAFETY: the guest passes an aligned scheduler with queues through top.
    // The array stays live for the duration of the call. All concurrently
    // accessed queue words are naturally aligned and use matching x64 widths.
    unsafe {
        let top = AtomicI32::from_ptr(scheduler.add(0x18).cast()).load(Ordering::Relaxed);
        if top < 0 {
            return 0;
        }
        let queues = AtomicPtr::<u8>::from_ptr(scheduler.add(8).cast());
        for priority in (0..=top as usize).rev() {
            let offset = priority * QUEUE_SIZE;
            let queue = queues.load(Ordering::Relaxed).add(offset);
            let write = AtomicU32::from_ptr(queue.cast());
            let read = AtomicU32::from_ptr(queue.add(4).cast());
            if write.load(Ordering::Acquire) == read.load(Ordering::Relaxed) {
                continue;
            }

            // The retail entry reloads the array pointer before dequeueing.
            let queue = queues.load(Ordering::Relaxed).add(offset);
            let read = AtomicU32::from_ptr(queue.add(4).cast());
            let mut cursor = read.load(Ordering::Relaxed);
            loop {
                let index = cursor as usize & (RING_SIZE - 1);
                let slot = AtomicU32::from_ptr(queue.add(8 + index * size_of::<u32>()).cast());
                let sequence = slot.load(Ordering::Acquire);
                let next = cursor.wrapping_add(1);
                if sequence == next {
                    match read.compare_exchange(cursor, next, Ordering::SeqCst, Ordering::Relaxed) {
                        Ok(_) => {
                            let value = AtomicU64::from_ptr(
                                queue.add(VALUE_OFFSET + index * size_of::<u64>()).cast(),
                            )
                            .load(Ordering::Relaxed);
                            slot.store(cursor.wrapping_add(RING_SIZE as u32), Ordering::Release);
                            if value != 0 {
                                return value;
                            }
                            break;
                        }
                        Err(_) => {
                            #[cfg(test)]
                            CAS_RETRIES.fetch_add(1, Ordering::Relaxed);
                            // Other consumers can advance again during PAUSE.
                            // Refresh before touching another slot or retrying CAS.
                            std::hint::spin_loop();
                            cursor = read.load(Ordering::Relaxed);
                        }
                    }
                } else if (sequence.wrapping_sub(next) as i32) < 0 {
                    break;
                } else {
                    #[cfg(test)]
                    AHEAD_RETRIES.fetch_add(1, Ordering::Relaxed);
                    std::hint::spin_loop();
                    cursor = read.load(Ordering::Relaxed);
                }
            }
        }
    }
    0
}

#[cfg(test)]
static CAS_RETRIES: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
static AHEAD_RETRIES: AtomicU64 = AtomicU64::new(0);

pub(super) fn code_matches(code: &[u8]) -> bool {
    code.len() == CODE_LEN && blake3::hash(code).to_hex().as_str() == CODE_HASH
}

pub(super) fn install(base: usize, info: &larp_pe::ImageInfo) {
    let end = SCAN_RVA + CODE_LEN;
    let mapped_code = end <= info.size_of_image as usize
        && info.sections.iter().any(|s| {
            let start = s.rva as usize;
            s.characteristics & 0x2000_0000 != 0
                && start <= SCAN_RVA
                && end - start <= (s.virtual_size.min(s.file_size) as usize)
        });
    if !mapped_code {
        tracing::warn!("priority scan skipped: missing executable image range");
        return;
    }
    // SAFETY: the caller verified the retail file hash and owns the mapped
    // image before any title threads start. The range is in executable code.
    let target = base + SCAN_RVA;
    // The whole 0xb1-byte scan and its helpers are compared by hash before
    // the 16-byte entry is replaced.
    let code = unsafe { std::slice::from_raw_parts(target as *const u8, CODE_LEN) };
    if !code_matches(code) {
        tracing::warn!("priority scan skipped: scan or helper bytes differ");
        return;
    }
    let original: [u8; ENTRY_LEN] = code[..ENTRY_LEN].try_into().unwrap();
    // SAFETY: the verified image is not running yet.
    match unsafe { replace(target, &original) } {
        Ok(()) => tracing::info!("native priority scan installed (LARP_FAST_SCAN_4D9D9F0=1)"),
        Err(err) => tracing::warn!("priority scan skipped: {err}"),
    }
}

/// Redirects a verified retail entry before it starts executing.
unsafe fn replace(
    target: usize,
    original: &[u8; ENTRY_LEN],
) -> Result<(), larp_loader::DetourError> {
    // jmp [rip+0], the native Win64 entry address, and two padding bytes.
    // The displaced range consists of complete instructions and is never run.
    let mut jump = [0x90; ENTRY_LEN];
    jump[..6].copy_from_slice(&[0xff, 0x25, 0, 0, 0, 0]);
    jump[6..14].copy_from_slice(&(scan as *const () as u64).to_le_bytes());
    unsafe { larp_loader::patch(target, original, &jump) }
}

#[cfg(test)]
mod tests;
