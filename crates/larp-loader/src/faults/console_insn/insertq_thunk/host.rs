use super::{Layout, SITES, SLOT, SWITCH, layout, site_bytes, span};
use std::sync::atomic::{
    AtomicBool, AtomicU64,
    Ordering::{Acquire, Relaxed, Release},
};
use windows_sys::Win32::System::Diagnostics::Debug::{
    FlushInstructionCache, IMAGE_RUNTIME_FUNCTION_ENTRY, IMAGE_RUNTIME_FUNCTION_ENTRY_0,
    RtlAddFunctionTable,
};
use windows_sys::Win32::System::Memory::{
    MEM_IMAGE, MEM_RELEASE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
    PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, VirtualFree, VirtualProtect, VirtualQuery,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// Current thunk page and the bytes taken from it (mutated only while
/// `REPLACING` is held).
pub(super) struct Pool {
    pub(super) page: AtomicU64,
    pub(super) used: AtomicU64,
}

impl Pool {
    pub(super) const fn new() -> Self {
        Self {
            page: AtomicU64::new(0),
            used: AtomicU64::new(0),
        }
    }

    /// Writes `slot` into a thunk page within `rel32` reach of `at`, and
    /// registers its two functions' unwind data. Returns the thunk's address.
    ///
    /// # Safety
    /// The caller serializes mutations to this pool (e.g. holds `REPLACING`).
    pub(super) unsafe fn place(&self, at: u64, slot: &Layout) -> Result<u64, &'static str> {
        let reach = |page: u64| page.abs_diff(at) < (1u64 << 31) - 4096;
        let mut page = self.page.load(Relaxed);
        let mut used = self.used.load(Relaxed) as usize;
        let fresh_page = page == 0 || !reach(page) || used + SLOT > 4096;
        if fresh_page {
            let fresh = crate::tls::near_block(at as usize & !0xFFFF, 0x1_0000, 4096)
                .map_err(|_| "no free page near it")?;
            page = fresh as u64;
            used = 0;
        }
        let thunk = page + used as u64;
        let rva = |offset: usize| (thunk - page) as u32 + offset as u32;
        let entry = |begin: usize, end: usize, unwind: usize| IMAGE_RUNTIME_FUNCTION_ENTRY {
            BeginAddress: rva(begin),
            EndAddress: rva(end),
            Anonymous: IMAGE_RUNTIME_FUNCTION_ENTRY_0 {
                UnwindInfoAddress: rva(unwind),
            },
        };
        let table = [
            entry(0, slot.ret, slot.unwind),
            entry(slot.ret, slot.ret + 1, slot.unwind_ret),
        ];
        // The entries live in the slot, as long as the code they describe
        // (the page is never freed: the title calls into it to the end).
        let functions = (thunk + slot.functions as u64) as *mut IMAGE_RUNTIME_FUNCTION_ENTRY;
        let mut was = 0;
        // SAFETY: our page; the slot from `used` on is unused, and
        // `functions` is 4-aligned within it. Existing pages already hold
        // live thunks that other threads may be executing, so keep execute
        // permission while writing (`PAGE_EXECUTE_READWRITE`); fresh pages
        // from `near_block` are already `PAGE_READWRITE` and unreachable.
        unsafe {
            if !fresh_page
                && VirtualProtect(page as _, 4096, PAGE_EXECUTE_READWRITE, &mut was) == 0
            {
                return Err("its thunk page cannot be written");
            }
            std::ptr::copy_nonoverlapping(
                slot.bytes.as_ptr(),
                thunk as *mut u8,
                slot.bytes.len(),
            );
            std::ptr::copy_nonoverlapping(table.as_ptr(), functions, 2);
            if VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut was) == 0
                || FlushInstructionCache(GetCurrentProcess(), thunk as _, SLOT) == 0
            {
                // Older slots on a reused page may already be running.
                if fresh_page {
                    VirtualFree(page as _, 0, MEM_RELEASE);
                }
                return Err("its thunk cannot be published");
            }
        }
        if fresh_page {
            self.page.store(page, Relaxed);
        }
        self.used.store((used + SLOT) as u64, Relaxed);
        // SAFETY: the entries stay in the page, which holds their code.
        if !unsafe { RtlAddFunctionTable(functions, 2, page) } {
            return Err("its unwind data was refused");
        }
        Ok(thunk)
    }
}

pub(super) struct State<'a> {
    pub(super) pool: &'a Pool,
    pub(super) tried: &'a [AtomicU64],
}

/// Whether sites are patched (read once, before the title runs).
static ON: AtomicBool = AtomicBool::new(false);
/// Sites tried: the address shifted left by one, the low bit set when
/// its bytes are (being) replaced by the call; 0 when free.
static TRIED: [AtomicU64; SITES] = [const { AtomicU64::new(0) }; SITES];
/// The thunk page in use, and the bytes of it taken (only the thread
/// holding `REPLACING` touches them).
static POOL: Pool = Pool::new();

/// Reads [`SWITCH`] once: on unless it says off.
pub(in super::super) fn configure() {
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| {
        let on = std::env::var_os(SWITCH).is_none() || larp_core::switch::on(SWITCH);
        ON.store(on, Relaxed);
    });
}

pub(super) fn tried_in(table: &[AtomicU64], at: u64) -> Option<bool> {
    if at == 0 {
        return None;
    }
    table
        .iter()
        .map(|s| s.load(Acquire))
        .find(|&v| v != 0 && v >> 1 == at)
        .map(|v| v & 1 == 1)
}

pub(super) fn has_free_slot_in(table: &[AtomicU64]) -> bool {
    table.iter().any(|s| s.load(Acquire) == 0)
}

/// Records `at`'s outcome, updating an existing entry in place so a
/// rolled-back site never claims a second slot. Caller holds `REPLACING`.
pub(super) fn remember_in(table: &[AtomicU64], at: u64, patched: bool) -> bool {
    if at == 0 {
        return false;
    }
    let value = at << 1 | u64::from(patched);
    let mut free: Option<&AtomicU64> = None;
    for slot in table {
        let cur = slot.load(Acquire);
        if cur == 0 {
            if free.is_none() {
                free = Some(slot);
            }
        } else if cur >> 1 == at {
            slot.store(value, Release);
            return true;
        }
    }
    let Some(slot) = free else {
        return false;
    };
    slot.store(value, Release);
    true
}

pub(super) fn forget_patch_in(table: &[AtomicU64], at: u64) {
    if at == 0 {
        return;
    }
    for s in table {
        let _ = s.compare_exchange(at << 1 | 1, at << 1, Release, Relaxed);
    }
}

/// Whether the undecodable instruction at `at` is a site this module
/// patched: a thread that faulted on its `insertq` and read the bytes
/// after they changed runs the call by resuming there.
pub(in super::super) fn resumes(at: u64) -> bool {
    ON.load(Relaxed) && tried_in(&TRIED, at) == Some(true)
}

/// Replaces the `insertq xmm<dst>, xmm<src>, len, index` at `at`, ending
/// at `next`, with a call to its thunk ([`layout`]). Tried once per site.
///
/// # Safety
/// `at` is the address of an instruction the processor ran, `next` the
/// address after it.
pub(in super::super) unsafe fn patch(
    at: u64,
    next: u64,
    dst: usize,
    src: usize,
    len: u8,
    index: u8,
) {
    if !ON.load(Relaxed) || tried_in(&TRIED, at).is_some() || !has_free_slot_in(&TRIED) {
        return;
    }
    if super::super::REPLACING.swap(true, Acquire) {
        return;
    }
    if tried_in(&TRIED, at).is_none() && has_free_slot_in(&TRIED) {
        let state = State {
            pool: &POOL,
            tried: &TRIED,
        };
        // SAFETY: forwarded from the caller; this thread holds `REPLACING`.
        match unsafe { replace_with(&state, at, next, dst, src, len, index) } {
            Ok(()) => tracing::debug!(
                at = format_args!("{at:#x}"),
                "console instruction: insertq calls a native thunk"
            ),
            Err(why) => {
                remember_in(&TRIED, at, false);
                tracing::debug!(
                    at = format_args!("{at:#x}"),
                    "console instruction: insertq left to emulation: {why}"
                );
            }
        }
    }
    super::super::REPLACING.store(false, Release);
}

/// [`patch`]'s work against explicit pool/table state, `REPLACING` held.
pub(super) unsafe fn replace_with(
    state: &State<'_>,
    at: u64,
    next: u64,
    dst: usize,
    src: usize,
    len: u8,
    index: u8,
) -> Result<(), &'static str> {
    let n = next.wrapping_sub(at) as usize;
    if !matches!(n, 6 | 7) {
        return Err("not 6 or 7 bytes");
    }
    let (start, width) = span(at, n).ok_or("its bytes cross a 16-byte boundary")?;
    if width == 16 && !std::arch::is_x86_feature_detected!("cmpxchg16b") {
        return Err("no 16-byte compare-exchange");
    }
    if !in_image_code(at) {
        return Err("not code of a mapped image");
    }
    let slot = layout(dst, src, len, index).ok_or("a field past bit 63")?;
    if !has_free_slot_in(state.tried) {
        return Err("no slot left to remember it");
    }
    // Recheck the instruction under the writer lock. A modified site
    // must not be overwritten using a stale exception's operands.
    let mut old = [0u8; 8];
    // SAFETY: the whole aligned span lies on the executable image page.
    unsafe { std::ptr::copy_nonoverlapping(at as *const u8, old.as_mut_ptr(), n) };
    let decoded = super::super::classify(&old[..n], at);
    let field = super::super::Field::Immediate { len, index };
    if decoded.next != next || decoded.op != Some(super::super::Op::Insertq { dst, src, field })
    {
        return Err("the instruction changed");
    }
    // SAFETY: this thread holds `REPLACING`.
    let thunk = unsafe { state.pool.place(at, &slot) }?;
    let rel =
        i32::try_from(thunk as i64 - (at as i64 + 5)).map_err(|_| "its thunk out of reach")?;
    let new = site_bytes(rel, n).ok_or("not 6 or 7 bytes")?;
    // Remembered before the bytes change, so that a thread reading them
    // after resumes ([`resumes`]).
    if !remember_in(state.tried, at, true) {
        return Err("no slot left to remember it");
    }
    // SAFETY: `start..start + width` holds the site, in an image's code.
    let written =
        unsafe { exchange(start, width, (at - start) as usize, &old[..n], &new[..n]) };
    if written.is_err() {
        forget_patch_in(state.tried, at);
    }
    written
}

fn in_image_code(at: u64) -> bool {
    // SAFETY: MEMORY_BASIC_INFORMATION is plain data.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a writable MEMORY_BASIC_INFORMATION.
    let got = unsafe {
        VirtualQuery(
            at as *const _,
            &mut info,
            size_of::<MEMORY_BASIC_INFORMATION>(),
        )
    };
    got != 0
        && info.Type == MEM_IMAGE
        && matches!(
            info.Protect & 0xFF,
            PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
        )
}

/// Replaces `old` with `new` at `offset` in the aligned `width` bytes at
/// `start`, in one compare-exchange.
///
/// # Safety
/// `start..start + width` is code of the process.
unsafe fn exchange(
    start: u64,
    width: usize,
    offset: usize,
    old: &[u8],
    new: &[u8],
) -> Result<(), &'static str> {
    use std::sync::atomic::Ordering::SeqCst;
    let word = start as *mut u8;
    let mut was = 0;
    // SAFETY: code of the process (whole pages are protected).
    if unsafe { VirtualProtect(word.cast(), width, PAGE_EXECUTE_READWRITE, &mut was) } == 0 {
        return Err("its protection cannot be changed");
    }
    let swap = |now: u128, next: u128| -> u128 {
        if width == 8 {
            // SAFETY: aligned, mapped and now writable.
            let cell = unsafe { AtomicU64::from_ptr(word.cast()) };
            u128::from(
                cell.compare_exchange(now as u64, next as u64, SeqCst, SeqCst)
                    .unwrap_or_else(|v| v),
            )
        } else {
            // SAFETY: as above, aligned to 16.
            unsafe { std::arch::x86_64::cmpxchg16b(word.cast(), now, next, SeqCst, SeqCst) }
        }
    };
    // Exchanging 0 for 0 reads the span whole.
    let now = swap(0, 0);
    let mut bytes = now.to_le_bytes();
    let result = if bytes[offset..offset + old.len()] != *old {
        Err("its bytes are not the instruction's")
    } else {
        bytes[offset..offset + new.len()].copy_from_slice(new);
        if swap(now, u128::from_le_bytes(bytes)) == now {
            Ok(())
        } else {
            Err("its bytes changed meanwhile")
        }
    };
    // SAFETY: restoring the protection found; flushing what changed.
    unsafe {
        VirtualProtect(word.cast(), width, was, &mut was);
        FlushInstructionCache(GetCurrentProcess(), word.cast(), width);
    }
    result
}
