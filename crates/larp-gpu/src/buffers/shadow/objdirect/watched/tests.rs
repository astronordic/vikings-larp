use super::super::LARGE;
use super::*;
use windows_sys::Win32::System::Memory::{
    GetWriteWatch, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    VirtualProtect,
};

/// Title memory: write-watched like the runtime's reservations, or not.
struct Title(usize);

impl Title {
    fn new(len: usize, watched: bool) -> Title {
        let kind = MEM_RESERVE | MEM_COMMIT | if watched { 0x20_0000 } else { 0 };
        // SAFETY: a reservation of its own, released with it.
        let base = unsafe { VirtualAlloc(std::ptr::null(), len, kind, PAGE_READWRITE) };
        assert!(!base.is_null());
        Title(base as usize)
    }

    fn write(&self, at: usize, bytes: &[u8]) {
        // SAFETY: inside the reservation, which only this test uses.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), (self.0 + at) as *mut u8, bytes.len()) };
    }

    /// A write whose page the journal never hears of.
    fn write_untold(&self, at: usize, bytes: &[u8]) {
        self.write(at, bytes);
        let (mut page, mut count, mut unit) = (std::ptr::null_mut(), 1, 0);
        let from = (self.0 + at / PAGE * PAGE) as *const _;
        // SAFETY: one page of the reservation, room for one answer.
        assert_eq!(unsafe { GetWriteWatch(1, from, PAGE, &mut page, &mut count, &mut unit) }, 0);
        assert_eq!(count, 1);
    }

    fn protect(&self, at: usize, len: usize, protection: u32) {
        let mut old = 0;
        // SAFETY: whole pages of the reservation.
        assert_ne!(unsafe { VirtualProtect((self.0 + at) as *const _, len, protection, &mut old) }, 0);
    }
}

impl Drop for Title {
    fn drop(&mut self) {
        // SAFETY: the whole reservation.
        unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
    }
}

fn object(title: &Title, at: usize, len: usize) -> std::sync::Arc<Object> {
    Object::new(title.0 + at, len, 0, 0, crate::bufobj::Heap::Coherent, false, false)
}

fn previous(staged: &Staged) -> &[u8] {
    &staged.snapshots.as_ref().unwrap().previous
}

/// Whatever is written, whoever else asks in between, and with closes in
/// between: the copy gets every byte.
#[test]
fn no_write_is_missed() {
    // The object neither starts nor ends with a page.
    let (at, n) = (3 * PAGE + 256, LARGE as usize + 5000);
    for watched in [true, false] {
        let title = Title::new(at + n + (128 << 10), watched);
        let object = object(&title, at, n);
        let mut staged = Staged::default();
        assert!(staged.cache(n as u64));
        crate::bufobj::lock_opened(&object);
        let (mut now, mut card) = (vec![0u8; n], vec![0xee; n]);
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut random = |below: usize| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed % below as u64) as usize
        };
        for turn in 0..500 {
            for _ in 0..random(4) {
                let len = 1 + random(if turn % 9 == 0 { n / 2 } else { 6000 });
                let from = random(n - len);
                now[from..from + len].fill(random(256) as u8);
                title.write(at + from, &now[from..from + len]);
                if random(3) == 0 {
                    // Another copy's asking resets the pages.
                    let from = title.0 + random(n);
                    crate::watch::written_since(from, from + 70_000, 0, &mut Vec::new());
                }
            }
            let close = turn % 13 == 12;
            if close {
                assert!(crate::bufobj::lock_closing(&object));
            }
            staged.misses = 0;
            let end = staged.capture_written(&object, Sent::Close, turn % 2 == 0);
            card[..end].copy_from_slice(&previous(&staged)[..end]);
            assert!(*previous(&staged) == *now && card == now, "turn {turn}, watched {watched}");
            assert_eq!(staged.asked == UNWATCHED, !watched && turn > 0);
            if close {
                crate::bufobj::lock_opened(&object);
            }
        }
    }
}

/// Pages that were not written are not touched while the lock is open:
/// here they cannot be read. A close reads them.
#[test]
fn only_written_pages_are_read_under_an_open_lock() {
    let n = LARGE as usize;
    let title = Title::new(n, true);
    title.write(0, &vec![7; n]);
    let object = object(&title, 0, n);
    let mut staged = Staged::default();
    assert!(staged.cache(n as u64));
    crate::bufobj::lock_opened(&object);
    assert_eq!(staged.capture_written(&object, Sent::Close, false), n);
    assert_eq!(staged.capture_written(&object, Sent::Close, false), 0);
    title.write(9 * PAGE - 1, &[1, 2]);
    title.protect(10 * PAGE, n - 10 * PAGE, PAGE_NOACCESS);
    assert_eq!(staged.capture_written(&object, Sent::Close, false), 10 * PAGE);
    assert_eq!(previous(&staged)[9 * PAGE - 1..9 * PAGE + 2], [1, 2, 7]);
    assert_eq!(previous(&staged)[n - 1], 7);
    // The same bytes written again: read, and nothing to send.
    title.write(5, &[7]);
    assert_eq!(staged.capture_written(&object, Sent::Close, false), 0);
    title.protect(10 * PAGE, n - 10 * PAGE, PAGE_READWRITE);
    assert!(crate::bufobj::lock_closing(&object));
    title.write(n - 1, &[9]);
    assert_eq!(staged.capture_written(&object, Sent::Close, false), n);
    assert_eq!(previous(&staged)[n - 1], 9);
}

/// A written page the watch does not name: the check finds it and has
/// the object go up whole. The lock's close finds it without the check.
#[test]
fn the_check_and_the_close_find_a_write_that_is_not_named() {
    let n = LARGE as usize;
    let title = Title::new(n, true);
    title.write(0, &vec![7; n]);
    let object = object(&title, 0, n);
    let mut staged = Staged::default();
    assert!(staged.cache(n as u64));
    crate::bufobj::lock_opened(&object);
    assert_eq!(staged.capture_written(&object, Sent::Close, true), n);
    assert_eq!(staged.capture_written(&object, Sent::Close, true), 0);
    title.write_untold(3 * PAGE, &[1]);
    title.write(30 * PAGE, &[1]);
    assert_eq!(staged.capture_written(&object, Sent::Close, true), n);
    assert_eq!([3, 30].map(|page| previous(&staged)[page * PAGE]), [1, 1]);
    title.write_untold(5 * PAGE, &[1]);
    assert_eq!(staged.capture_written(&object, Sent::Close, false), 0);
    assert!(crate::bufobj::lock_closing(&object));
    assert_eq!(staged.capture_written(&object, Sent::Close, false), 6 * PAGE);
    assert_eq!(previous(&staged)[5 * PAGE], 1);
}

/// A written page that cannot be read: the object is zeros and goes up
/// whole, also the pages already taken into the snapshot.
#[test]
fn an_unreadable_page_sends_the_object_whole() {
    let n = LARGE as usize;
    let title = Title::new(n, true);
    title.write(0, &vec![7; n]);
    let object = object(&title, 0, n);
    let mut staged = Staged::default();
    assert!(staged.cache(n as u64));
    crate::bufobj::lock_opened(&object);
    assert_eq!(staged.capture_written(&object, Sent::Close, false), n);
    title.write(3 * PAGE, &[1]);
    title.write(30 * PAGE, &[1]);
    title.protect(30 * PAGE, PAGE, PAGE_NOACCESS);
    assert_eq!(staged.capture_written(&object, Sent::Close, false), n);
    assert!(previous(&staged).iter().all(|&b| b == 0));
}
