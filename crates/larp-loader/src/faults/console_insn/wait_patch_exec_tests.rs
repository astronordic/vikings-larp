use super::*;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE_READ,
    VirtualAlloc, VirtualFree,
};

struct PatchWaitsGuard(bool);

impl PatchWaitsGuard {
    fn set(on: bool) -> Self {
        let prev = PATCH_WAITS.swap(on, Relaxed);
        Self(prev)
    }
}

impl Drop for PatchWaitsGuard {
    fn drop(&mut self) {
        PATCH_WAITS.store(self.0, Relaxed);
    }
}

/// Taken by every test that patches code: [`REPLACING`] is a try-lock, and
/// a patch that finds it held leaves the instruction to emulation.
pub(super) fn waits_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

fn alloc_code_page() -> *mut u8 {
    // SAFETY: allocates a private RW page to populate with test code.
    let page = unsafe {
        VirtualAlloc(std::ptr::null(), 4096, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)
    } as *mut u8;
    assert!(!page.is_null());
    page
}

fn protect_rx(page: *mut u8) {
    let mut old = 0;
    // SAFETY: `page` is our 4096-byte test allocation.
    assert_ne!(unsafe { VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut old) }, 0);
    // SAFETY: flush instructions just written to our page.
    unsafe { FlushInstructionCache(GetCurrentProcess(), page as _, 4096) };
}

fn read_bytes<const N: usize>(at: u64) -> [u8; N] {
    // SAFETY: `at` lies within the live test allocation.
    unsafe { (at as *const [u8; N]).read_unaligned() }
}

fn page_protect(at: u64) -> u32 {
    // SAFETY: plain data struct filled by VirtualQuery.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    assert_ne!(
        unsafe {
            VirtualQuery(
                at as *const _,
                &mut info,
                std::mem::size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        },
        0
    );
    info.Protect
}

#[test]
fn a_refused_take_leaves_the_lock_with_its_holder() {
    let _lock = waits_lock();
    let held = Replacing::take().expect("nothing patches here");
    for _ in 0..2 {
        assert!(Replacing::take().is_none());
    }
    drop(held);
    assert!(Replacing::take().is_some());
}

#[test]
fn rewrites_land_whole_at_every_offset_and_never_across_a_fetch_block() {
    let _lock = waits_lock();
    let page = alloc_code_page();
    let line = page as u64 + 0x400;
    let pattern: [u8; 192] = std::array::from_fn(|i| i as u8 ^ 0x5a);
    for len in [2usize, 3, 5] {
        for offset in 0..64u64 {
            // SAFETY: inside our 4096-byte test page.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    pattern.as_ptr(),
                    (line - 64) as *mut u8,
                    pattern.len(),
                );
            }
            let at = line + offset;
            let was: Vec<u8> = read_bytes::<8>(at)[..len].to_vec();
            let new: Vec<u8> = (0..len).map(|i| 0xe0 + i as u8).collect();
            let wrong: Vec<u8> = was.iter().map(|b| b ^ 1).collect();
            let refused = unsafe { rewrite(at, &wrong, &new) };
            let result = unsafe { rewrite(at, &was, &new) };
            let mut expected = pattern;
            if offset % 16 + len as u64 > 16 {
                assert_eq!(refused, Err(R_CROSSES));
                assert_eq!(result, Err(R_CROSSES), "{len} at {offset}");
            } else {
                assert_eq!(refused, Err(R_CHANGED));
                assert_eq!(result, Ok(()), "{len} at {offset}");
                let start = 64 + offset as usize;
                expected[start..start + len].copy_from_slice(&new);
            }
            assert_eq!(read_bytes::<192>(line - 64), expected, "{len} at {offset}");
        }
    }
    unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
}

#[test]
fn monitorx_and_mwaitx_patch_in_place_restore_rx_and_execute_cleanly() {
    let _lock = waits_lock();
    let _guard = PatchWaitsGuard::set(true);
    let page = alloc_code_page();
    let monitorx = [0x0f, 0x01, 0xfa];
    let mwaitx = [0x0f, 0x01, 0xfb];
    let prefixed = [0x67, 0x0f, 0x01, 0xfa];

    let mon_at = page as u64 + 0x106; // straddles 8-byte boundary inside 16-byte fetch block
    let mwait_at = page as u64 + 0x12d; // offset 13 in block: fits exactly (13 + 3 == 16)
    let cross_at = page as u64 + 0x14e; // offset 14 in block: crosses 16-byte boundary
    let pref_at = page as u64 + 0x160; // 4-byte prefixed monitorxd: stays emulated

    unsafe {
        std::ptr::write_bytes(page, 0x90, 4096);
        std::ptr::copy_nonoverlapping(monitorx.as_ptr(), mon_at as *mut u8, 3);
        *(mon_at as *mut u8).add(3) = 0xc3;
        std::ptr::copy_nonoverlapping(mwaitx.as_ptr(), mwait_at as *mut u8, 3);
        *(mwait_at as *mut u8).add(3) = 0xc3;
        std::ptr::copy_nonoverlapping(monitorx.as_ptr(), cross_at as *mut u8, 3);
        std::ptr::copy_nonoverlapping(prefixed.as_ptr(), pref_at as *mut u8, 4);
    }
    protect_rx(page);

    // First fault on `monitorx` patches in-place and restores PAGE_EXECUTE_READ.
    let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
    ctx.Rip = mon_at;
    assert_eq!(unsafe { emulate(&mut ctx) }, -1);
    assert_eq!(ctx.Rip, mon_at + 3);
    assert_eq!(read_bytes::<3>(mon_at), [0x0f, 0x1f, 0x00]);
    assert_eq!(page_protect(mon_at), PAGE_EXECUTE_READ);

    // First fault on `mwaitx` patches in-place and restores PAGE_EXECUTE_READ.
    ctx.Rip = mwait_at;
    assert_eq!(unsafe { emulate(&mut ctx) }, -1);
    assert_eq!(ctx.Rip, mwait_at + 3);
    assert_eq!(read_bytes::<3>(mwait_at), [0xf3, 0x90, 0x90]);
    assert_eq!(page_protect(mwait_at), PAGE_EXECUTE_READ);

    // Execute both patched sites directly with RAX = 0 to prove `nop [rax]` never faults.
    for site in [mon_at, mwait_at] {
        let mut out_rax: u64 = 0;
        let mut out_flags: u64 = 0x246;
        unsafe {
            std::arch::asm!(
                "push {flags}",
                "popfq",
                "call {site}",
                "pushfq",
                "pop {flags}",
                site = in(reg) site,
                inout("rax") 0u64 => out_rax,
                flags = inout(reg) out_flags,
            );
        }
        assert_eq!(out_rax, 0);
        assert_eq!(out_flags & (ARITHMETIC as u64), (ZF | PF) as u64);
    }

    // Racing thread that sees already-patched NOP / pause resumes at the same RIP.
    for site in [mon_at, mwait_at] {
        ctx.Rip = site;
        assert_eq!(unsafe { emulate(&mut ctx) }, -1);
        assert_eq!(ctx.Rip, site);
    }

    // Crossing a 16-byte fetch boundary or having a prefix stays emulated without patching.
    ctx.Rip = cross_at;
    assert_eq!(unsafe { emulate(&mut ctx) }, -1);
    assert_eq!(ctx.Rip, cross_at + 3);
    assert_eq!(read_bytes::<3>(cross_at), monitorx);

    ctx.Rip = pref_at;
    assert_eq!(unsafe { emulate(&mut ctx) }, -1);
    assert_eq!(ctx.Rip, pref_at + 4);
    assert_eq!(read_bytes::<4>(pref_at), prefixed);

    unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
}

#[test]
fn waits_stay_untouched_when_patch_waits_disabled() {
    let _lock = waits_lock();
    let _guard = PatchWaitsGuard::set(false);
    let page = alloc_code_page();
    let monitorx = [0x0f, 0x01, 0xfa];
    let mwaitx = [0x0f, 0x01, 0xfb];
    let mon_at = page as u64 + 0x100;
    let mwait_at = page as u64 + 0x120;
    let nop3_at = page as u64 + 0x140;
    let pause_at = page as u64 + 0x160;
    unsafe {
        std::ptr::write_bytes(page, 0xcc, 4096);
        std::ptr::copy_nonoverlapping(monitorx.as_ptr(), mon_at as *mut u8, 3);
        std::ptr::copy_nonoverlapping(mwaitx.as_ptr(), mwait_at as *mut u8, 3);
        std::ptr::copy_nonoverlapping([0x0f, 0x1f, 0x00].as_ptr(), nop3_at as *mut u8, 3);
        std::ptr::copy_nonoverlapping([0xf3, 0x90].as_ptr(), pause_at as *mut u8, 2);
    }
    protect_rx(page);

    let mut ctx: CONTEXT = unsafe { std::mem::zeroed() };
    ctx.Rip = mon_at;
    assert_eq!(unsafe { emulate(&mut ctx) }, -1);
    assert_eq!(ctx.Rip, mon_at + 3);
    assert_eq!(read_bytes::<3>(mon_at), monitorx);

    ctx.Rip = mwait_at;
    assert_eq!(unsafe { emulate(&mut ctx) }, -1);
    assert_eq!(ctx.Rip, mwait_at + 3);
    assert_eq!(read_bytes::<3>(mwait_at), mwaitx);

    // With patching disabled, unrelated 3-byte NOP / pause are not claimed as Replaced.
    for site in [nop3_at, pause_at] {
        ctx.Rip = site;
        assert_eq!(unsafe { emulate(&mut ctx) }, 0);
        assert_eq!(ctx.Rip, site);
    }

    unsafe { VirtualFree(page as _, 0, MEM_RELEASE) };
}
