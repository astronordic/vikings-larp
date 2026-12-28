use super::*;
use std::ffi::c_void;

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(
        address: *const c_void,
        size: usize,
        kind: u32,
        protect: u32,
    ) -> *mut c_void;
    fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
}

/// The pool header the take reads, as words: storage, stride and
/// count, elements in use, a word the take does not read, the head,
/// the links, the in-use mask, and `built`, which the fixture's
/// element-making tail sets.
#[repr(C)]
struct Pool([u64; 8]);

impl Pool {
    fn in_use(&self) -> u32 {
        self.0[2] as u32
    }
    fn head(&self) -> u64 {
        self.0[4]
    }
    fn built(&self) -> u64 {
        self.0[7]
    }
    fn unbuild(&mut self) {
        self.0[7] = 0;
    }
}

const WINDOW: usize = 0x5F;
const BUILT: usize = 0x69;
const DONE: usize = 0x10C;

/// A take in the shape of the title's, `take(pool) -> element or 0`:
/// the same free-list pop and the same two branches to the trap
/// (empty list, no storage), the table's ten bytes at [`WINDOW`],
/// an element-making tail just after them that marks `built`, and
/// the epilogue where the window's `jmp rel32` lands.
fn fixture(window: &[u8]) -> Vec<u8> {
    let mut code = vec![0xCCu8; DONE + 5];
    let head: &[u8] = &[
        0x57, 0x31, 0xFF, 0x48, 0x8B, 0x41, 0x20, 0x3D, 0xFE, 0xFF, 0x01, 0x00, 0x74, 0x58,
        0x4C, 0x8B, 0x59, 0x28, 0x41, 0x89, 0xC1, 0x49, 0x89, 0xC2, 0x89, 0xC2, 0x49, 0xB8,
        0x00, 0x00, 0x00, 0x00, 0xFF, 0xFF, 0xFF, 0xFF, 0x4D, 0x21, 0xC2, 0x47, 0x8B, 0x1C,
        0x8B, 0x41, 0x81, 0xE3, 0xFF, 0xFF, 0x01, 0x00, 0x4D, 0x09, 0xD3, 0xF0, 0x4C, 0x0F,
        0xB1, 0x59, 0x20, 0x75, 0xCA, 0xF0, 0xFF, 0x41, 0x10, 0x8B, 0x41, 0x30, 0x4C, 0x8B,
        0x41, 0x28, 0x43, 0x09, 0x04, 0x88, 0x48, 0x8B, 0x39, 0x48, 0x85, 0xFF, 0x74, 0x12,
        0x8B, 0x41, 0x08, 0x0F, 0xAF, 0xC2, 0x48, 0x01, 0xC7, 0xEB, 0x0A,
    ];
    assert_eq!(head.len(), WINDOW);
    code[..WINDOW].copy_from_slice(head);
    code[WINDOW..WINDOW + window.len()].copy_from_slice(window);
    let tail: &[u8] = &[
        0x48, 0xC7, 0x41, 0x38, 0x01, 0x00, 0x00, 0x00, 0xE9, 0x96, 0x00, 0x00, 0x00,
    ];
    code[BUILT..BUILT + tail.len()].copy_from_slice(tail);
    code[DONE..].copy_from_slice(&[0x48, 0x89, 0xF8, 0x5F, 0xC3]);
    code
}

/// Runs the fixture with the table's window turned by
/// `larp_loader::patch` (the call `install` makes), on `pool`.
fn take_turned(p: &PoolFull, pool: &mut Pool) -> usize {
    let code = fixture(p.trap.old);
    let page = unsafe {
        VirtualAlloc(
            std::ptr::null(),
            4096,
            MEM_COMMIT | MEM_RESERVE,
            PAGE_EXECUTE_READWRITE,
        )
    } as *mut u8;
    assert!(!page.is_null());
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len()) };
    let window = page as usize + WINDOW;
    unsafe { larp_loader::patch(window, p.trap.old, p.trap.new) }
        .expect("the window holds the table's old bytes");
    let run: extern "system" fn(*mut Pool) -> usize = unsafe { std::mem::transmute(page) };
    let got = run(pool);
    unsafe { VirtualFree(page.cast(), 0, MEM_RELEASE) };
    got
}

fn links(count: u32) -> Vec<u32> {
    (0..count)
        .map(|i| {
            if i + 1 == count {
                0x3_FFFE
            } else {
                (i + 1) | 0x2_0000
            }
        })
        .collect()
}

fn pool(storage: &mut [u8], links: &mut [u32], head: u64) -> Pool {
    let storage = if storage.is_empty() {
        0
    } else {
        storage.as_mut_ptr() as u64
    };
    Pool([
        storage,
        0x130 | (links.len() as u64) << 32,
        0,
        0,
        head,
        links.as_mut_ptr() as u64,
        0x1_FFFF,
        0,
    ])
}

#[test]
fn the_unturned_window_still_holds_the_trap() {
    let p = table();
    let code = fixture(p.trap.old);
    assert_eq!(code[WINDOW + 7], 0xCC);
    assert_eq!(
        code[0x0E + 0x58],
        0xCC,
        "the empty-list branch lands on the trap"
    );
    assert_eq!(
        code[0x54 + 0x12],
        0xCC,
        "the no-storage branch lands on the trap"
    );
    assert_eq!(
        WINDOW + 7 + 0xA6,
        DONE,
        "the empty return's jmp lands on the epilogue"
    );
}

#[test]
fn a_free_element_is_taken_and_made() {
    let p = table();
    let mut storage = vec![0u8; 0x130 * 4];
    let mut l = links(4);
    let mut pool = pool(&mut storage, &mut l, 0);
    let got = take_turned(&p, &mut pool);
    assert_eq!(got, storage.as_ptr() as usize);
    assert_eq!(pool.head() as u32, 1);
    assert_eq!(pool.in_use(), 1);
    assert_eq!(pool.built(), 1);
    assert_eq!(l[0] & 0x1_FFFF, 0x1_FFFF);

    let mut pool2 = self::pool(&mut storage, &mut l, 2);
    assert_eq!(
        take_turned(&p, &mut pool2),
        storage.as_ptr() as usize + 2 * 0x130
    );
    assert_eq!(pool2.head() as u32, 3);
}

#[test]
fn an_empty_free_list_returns_zero_and_makes_nothing() {
    let p = table();
    let mut storage = vec![0u8; 0x130 * 2];
    let mut l = links(2);
    let mut pool = pool(&mut storage, &mut l, 0x1_FFFE);
    assert_eq!(take_turned(&p, &mut pool), 0);
    assert_eq!(pool.built(), 0);
    assert_eq!(pool.in_use(), 0);
    assert_eq!(pool.head(), 0x1_FFFE);
}

#[test]
fn a_pool_without_storage_returns_zero_and_makes_nothing() {
    let p = table();
    let mut l = links(3);
    let mut pool = pool(&mut [], &mut l, 0);
    assert_eq!(take_turned(&p, &mut pool), 0);
    assert_eq!(pool.built(), 0);
    assert_eq!(pool.in_use(), 1, "the title had already popped the slot");
}

#[test]
fn taking_every_element_then_one_more_returns_zero() {
    let p = table();
    let mut storage = vec![0u8; 0x130 * 3];
    let mut l = links(3);
    let mut pool = pool(&mut storage, &mut l, 0);
    let mut got = Vec::new();
    for _ in 0..4 {
        pool.unbuild();
        got.push(take_turned(&p, &mut pool));
    }
    let base = storage.as_ptr() as usize;
    assert_eq!(got, [base, base + 0x130, base + 0x260, 0]);
    assert_eq!(pool.in_use(), 3);
    assert_eq!(pool.built(), 0);
}
