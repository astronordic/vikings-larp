use super::*;
use std::ffi::c_void;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(at: *const c_void, bytes: usize, how: u32, protect: u32) -> *mut c_void;
    fn VirtualFree(at: *mut c_void, bytes: usize, how: u32) -> i32;
    fn FlushInstructionCache(process: *mut c_void, at: *const c_void, bytes: usize) -> i32;
    fn GetCurrentProcess() -> *mut c_void;
}

const HASH: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

fn list() -> InstanceList {
    larp_game::hooks::hooks(HASH).unwrap().instance_list.unwrap()
}

#[test]
fn the_limits_leave_room_for_threads_that_compared_together() {
    let l = list();
    let base = 0x1_4000_0000;
    let (end, batches) = limits(&l, base).unwrap();
    assert_eq!((base + l.end_at - end) / l.entry, 8 * 320);
    assert_eq!((end - base - l.first) / l.entry, 44_940);
    assert_eq!(batches, 5_492);
    assert!(limits(&InstanceList { first: l.end_at, ..l }, base).is_none());
    assert!(limits(&InstanceList { batches: 8, ..l }, base).is_none());
}

/// Appenders as the title's: the first bytes of each, then `lock xadd` of
/// what the call appends, with no compare.
#[test]
fn appends_stop_at_the_limit_and_pass_their_arguments_under_it() {
    const SIZE: usize = 0x10_0000;
    let real = list();
    let l = InstanceList {
        one: Function { rva: 0x100, ..real.one },
        many: Function { rva: 0x200, ..real.many },
        first: 0x1000,
        end_at: 0x1000 + 4000 * 32,
        batches_at: 0x8_0000,
        batches: 20,
        ..real
    };
    // SAFETY: this test owns the memory, writes whole functions into it
    // and calls them on this thread only; the appends stay inside it.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
        assert_ne!(base, 0);
        let write = |rva: usize, code: &[u8]| std::ptr::copy_nonoverlapping(code.as_ptr(), (base + rva) as *mut u8, code.len());
        let end = (base + l.end_at) as *mut usize;
        let count = (base + l.batches_at) as *mut u32;
        let seen = (base + 0x9_0000) as *mut usize;
        // The appenders return nothing, so each stores its RCX in `seen`.
        let store = |code: &mut Vec<u8>| {
            // mov rax, seen; mov [rax], rcx.
            code.extend([0x48, 0xB8]);
            code.extend((seen as usize).to_le_bytes());
            code.extend([0x48, 0x89, 0x08]);
        };
        // push rsi, rdi, rbx; mov eax, 32; then mov rdx, end; lock xadd [rdx], rax; the store.
        let mut code = l.one.entry.to_vec();
        code.extend([0x48, 0xBA]);
        code.extend((end as usize).to_le_bytes());
        code.extend([0xF0, 0x48, 0x0F, 0xC1, 0x02]);
        store(&mut code);
        code.extend([0x5B, 0x5F, 0x5E, 0xC3]);
        write(l.one.rva, &code);
        // push rsi, rdi, rbx; sub rsp, 32; then mov rax, rdx; shl rax, 5;
        // mov r8, end; lock xadd [r8], rax; mov r8, count; lock inc dword [r8]; the store.
        let mut code = l.many.entry.to_vec();
        code.extend([0x48, 0x89, 0xD0, 0x48, 0xC1, 0xE0, 0x05, 0x49, 0xB8]);
        code.extend((end as usize).to_le_bytes());
        code.extend([0xF0, 0x49, 0x0F, 0xC1, 0x00, 0x49, 0xB8]);
        code.extend((count as usize).to_le_bytes());
        code.extend([0xF0, 0x41, 0xFF, 0x00]);
        store(&mut code);
        code.extend([0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5F, 0x5E, 0xC3]);
        write(l.many.rva, &code);
        *end = base + l.first;

        assert!(place(&l, base, l.end_at).is_err(), "the end is past the image");
        place(&l, base, SIZE).unwrap();
        FlushInstructionCache(GetCurrentProcess(), base as *const _, SIZE);
        let one: extern "system" fn(usize) = std::mem::transmute(base + l.one.rva);
        let many: extern "system" fn(usize, usize) = std::mem::transmute(base + l.many.rva);
        let entries = move || (*end - base - l.first) / 32;

        // 4000 entries less 8 threads of 320: 1440.
        one(41);
        assert_eq!(*seen, 41);
        many(42, 320);
        assert_eq!(*seen, 42);
        assert_eq!((entries(), *count), (321, 1));
        for _ in 0..5_000 {
            one(41);
        }
        assert_eq!(entries(), 1440);
        assert_eq!(REFUSED.load(Ordering::Relaxed), 5_000 - (1440 - 321));
        one(43);
        many(44, 320);
        assert_eq!(*seen, 41, "neither appender ran");
        assert_eq!((entries(), *count), (1440, 1));
        // The next frame starts over; now the batches run out first.
        *end = base + l.first;
        for _ in 0..50 {
            many(42, 1);
        }
        assert_eq!((entries(), *count), (11, 12));
        one(45);
        assert_eq!(*seen, 45, "one object needs no batch");
        assert_ne!(VirtualFree(base as *mut _, 0, MEM_RELEASE), 0);
    }
}

/// Two functions on memory of this test's own, the second of which cannot
/// be hooked: its displacement lies outside its bytes. Returns the error
/// and whether each function has its old bytes.
fn second_hook_fails(undo: Patch) -> (NotPlaced, [bool; 2]) {
    const SIZE: usize = 0x1000;
    let real = list();
    let first = Function { rva: 0x100, ..real.one };
    let second = Function { rva: 0x200, rip_relative: &[4], ..real.many };
    // SAFETY: this test owns the memory and never runs what is in it.
    unsafe {
        let base = VirtualAlloc(std::ptr::null(), SIZE, MEM_COMMIT | MEM_RESERVE, PAGE_EXECUTE_READWRITE) as usize;
        assert_ne!(base, 0);
        let code = |f: &Function| std::slice::from_raw_parts_mut((base + f.rva) as *mut u8, f.entry.len());
        for f in [&first, &second] {
            code(f).copy_from_slice(f.entry);
        }
        let originals = [const { AtomicUsize::new(0) }; 2];
        let hook = one as *const () as usize;
        let e = both(base, [(&first, hook, &originals[0]), (&second, hook, &originals[1])], undo).unwrap_err();
        assert_ne!(originals[0].load(Ordering::Relaxed), 0, "the first hook was placed");
        let old = [&first, &second].map(|f| code(f) == f.entry);
        assert_ne!(VirtualFree(base as *mut _, 0, MEM_RELEASE), 0);
        (e, old)
    }
}

/// The bytes the undo compares must not be the ones it writes.
#[test]
fn the_undo_is_given_a_copy_of_the_hooked_bytes() {
    unsafe fn apart(at: usize, old: &[u8], new: &[u8]) -> Result<(), DetourError> {
        assert!(!(at..at + old.len()).contains(&(old.as_ptr() as usize)));
        // SAFETY: by the caller's contract.
        unsafe { larp_loader::patch(at, old, new) }
    }
    let (e, old) = second_hook_fails(apart);
    assert!(matches!(e, NotPlaced::None(_)));
    assert_eq!(old, [true, true]);
}

#[test]
fn a_second_hook_that_fails_takes_the_first_away() {
    let (e, old) = second_hook_fails(larp_loader::patch);
    assert!(matches!(e, NotPlaced::None(_)), "{e}");
    assert!(e.to_string().starts_with("no guard ("), "{e}");
    assert_eq!(old, [true, true]);
}

#[test]
fn a_first_hook_that_cannot_be_taken_away_is_reported_as_placed() {
    unsafe fn fails(at: usize, _: &[u8], _: &[u8]) -> Result<(), DetourError> {
        Err(DetourError::Protect(at))
    }
    let (e, old) = second_hook_fails(fails);
    let NotPlaced::FirstOnly { second, undo } = &e else { panic!("{e}") };
    assert!(matches!((second, undo), (DetourError::Displacement(4), DetourError::Protect(_))));
    assert!(e.to_string().starts_with("guard on the first appender only ("), "{e}");
    assert_eq!(old, [false, true]);
}
