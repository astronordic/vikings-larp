use super::*;

fn source(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i ^ (i >> 8) ^ 0x5a) as u8).collect()
}

#[test]
fn a_system_copy_in_the_arena_is_copied_where_it_is_and_the_kernel_is_not_asked() {
    let src = source(5000);
    let mut into = vec![0xccu8; src.len()];
    let how = read_system_with(
        src.as_ptr() as usize,
        &mut into,
        true,
        |from, to, len| {
            assert_eq!((from, len), (src.as_ptr(), src.len()));
            // SAFETY: the test's buffers, `len` bytes each.
            unsafe { std::ptr::copy_nonoverlapping(from, to, len) };
            true
        },
        |_, _| panic!("the guarded reader was asked for a copy read in place"),
    );
    assert_eq!(how, (true, SystemRead::InPlace));
    assert_eq!(into, src);
}

#[test]
fn a_fault_in_place_asks_the_guarded_reader_which_writes_every_byte_again() {
    let src = source(5000);
    let mut into = vec![0xccu8; src.len()];
    let how = read_system_with(
        src.as_ptr() as usize,
        &mut into,
        true,
        |_, to, len| {
            // Part of the destination is written before the fault.
            // SAFETY: the test's destination, `len` bytes.
            unsafe { std::ptr::write_bytes(to, 0xee, len / 2) };
            false
        },
        |from, into| {
            // SAFETY: the test's source, as long as `into`.
            into.copy_from_slice(unsafe { std::slice::from_raw_parts(from, into.len()) });
            true
        },
    );
    assert_eq!(how, (true, SystemRead::Faulted));
    assert_eq!(into, src, "bytes written before the fault are left in the upload");
}

/// A copy that faults in place after part of it is written, with the
/// guarded reader failing too after part of it: nothing of either part
/// and nothing the upload memory held before is left, and the upload
/// of the piece, still live, is published with zeros.
#[test]
fn a_copy_neither_reader_can_read_goes_up_as_zeros_for_a_piece_still_live() {
    let src = source(5000);
    // Upload memory used before.
    let mut into = vec![0xddu8; src.len()];
    let pending = Mutex::new(PendingUploads::<u64, ()>::new());
    let drained = Condvar::new();
    let mut reservation = reserve(&pending, &drained, src.len() as u64, || unreachable!());
    let how = read_system_with(
        src.as_ptr() as usize,
        &mut into,
        true,
        |from, to, len| {
            // SAFETY: the test's buffers, `len` bytes each.
            unsafe { std::ptr::copy_nonoverlapping(from, to, len / 2) };
            false
        },
        |_, into| {
            let part = into.len() / 4;
            into[..part].fill(0xee);
            false
        },
    );
    assert_eq!(how, (false, SystemRead::Faulted));
    assert_eq!(into, vec![0u8; src.len()], "part of a copy, or bytes of an earlier upload, would go up");
    // The piece is still live: its upload is published, as `go_up` does.
    let copy = crate::host::CopyUp { class: crate::host::CopyClass::Pieces, to: 42, from: 7, offset: 0, at: 0, len: src.len() as u64 };
    reservation.publish(copy, None);
    drop(reservation);
    let (mut copies, mut holds) = (Vec::new(), Vec::new());
    drain_into(&Mutex::new(None), &pending, &drained, &mut copies, &mut holds);
    assert_eq!(copies.iter().map(|c| (c.to, c.from, c.len)).collect::<Vec<_>>(), [(42, 7, src.len() as u64)]);
    assert_eq!(into, vec![0u8; src.len()]);
    // The guarded reader alone, failing after part of it: zeros too.
    into.fill(0xdd);
    let how = read_system_with(
        src.as_ptr() as usize,
        &mut into,
        false,
        |_, _, _| panic!("read in place outside the arena"),
        |_, into| {
            into[..100].fill(0xee);
            false
        },
    );
    assert_eq!(how, (false, SystemRead::Guarded));
    assert_eq!(into, vec![0u8; src.len()]);
}

#[test]
fn outside_the_arena_or_switched_off_only_the_guarded_reader_reads() {
    let src = source(300);
    let mut into = vec![0u8; src.len()];
    for readable in [true, false] {
        let how = read_system_with(
            src.as_ptr() as usize,
            &mut into,
            false,
            |_, _, _| panic!("read in place outside the arena"),
            |from, into| {
                assert_eq!(from, src.as_ptr());
                into.copy_from_slice(&src);
                readable
            },
        );
        assert_eq!(how, (readable, SystemRead::Guarded));
        // Readable: the bytes. Not: zeros, whatever the reader left.
        assert_eq!(into, if readable { src.clone() } else { vec![0u8; src.len()] });
    }
    // (No arena is open in a test process: the real reader goes the
    // same way.)
    into.fill(0);
    assert_eq!(read_system(src.as_ptr() as usize, &mut into), (true, SystemRead::Guarded));
    assert_eq!(into, src);
}

/// With the real copies on real pages, as the pager leaves them: read
/// in place while committed; a page decommitted under the copy faults
/// into the kernel's read, which fails without a crash; committed
/// again, the next read is in place again.
#[test]
fn decommitted_pages_fault_into_the_kernels_read_and_the_next_copy_is_in_place_again() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_DECOMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc, VirtualFree,
    };
    const PAGE: usize = 4096;
    let real = |system: usize, into: &mut [u8]| {
        read_system_with(system, into, true, crate::safecopy::copy_known, crate::host::read_title)
    };
    // SAFETY: three pages of our own, reserved and committed.
    let base = unsafe { VirtualAlloc(std::ptr::null(), 3 * PAGE, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    let src = source(3 * PAGE);
    // SAFETY: the pages just committed.
    unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), base, src.len()) };
    let mut into = vec![0xccu8; 3 * PAGE];
    assert_eq!(real(base as usize, &mut into), (true, SystemRead::InPlace));
    assert_eq!(into, src);
    // An unaligned part that ends inside the last page.
    let mut part = vec![0u8; PAGE + 123];
    assert_eq!(real(base as usize + 1000, &mut part), (true, SystemRead::InPlace));
    assert_eq!(part, src[1000..1000 + PAGE + 123]);

    // The pager takes the middle page back.
    // SAFETY: a page of our allocation.
    assert_ne!(unsafe { VirtualFree(base.add(PAGE).cast(), PAGE, MEM_DECOMMIT) }, 0);
    assert_eq!(real(base as usize, &mut into), (false, SystemRead::Faulted));
    assert_eq!(into, vec![0u8; 3 * PAGE], "the page read before the fault is left in the upload");
    // What lies before the page is still read in place.
    let mut first = vec![0u8; PAGE];
    assert_eq!(real(base as usize, &mut first), (true, SystemRead::InPlace));
    assert_eq!(first, src[..PAGE]);

    // Committed again (zeros): readable in place.
    // SAFETY: the page decommitted above, inside our reservation.
    assert!(!unsafe { VirtualAlloc(base.add(PAGE).cast(), PAGE, MEM_COMMIT, PAGE_READWRITE) }.is_null());
    assert_eq!(real(base as usize, &mut into), (true, SystemRead::InPlace));
    assert_eq!(into[..PAGE], src[..PAGE]);
    assert_eq!(into[PAGE..2 * PAGE], [0u8; PAGE]);
    assert_eq!(into[2 * PAGE..], src[2 * PAGE..]);
    // SAFETY: our whole allocation, released once.
    assert_ne!(unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) }, 0);
}
