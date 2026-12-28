use super::{
    RECORDS_SCRATCH, RECORDS_SCRATCH_KEEP, packed_indices, packed_indices_len, packed_len_read, read_records,
    read_records_with, with_records_scratch,
};
use super::{
    GatherBarriers, IRRADIANCE_GATHER_WITH_FAR, PRIMARY_GATHER_WITH_FAR, gather_barriers_asked, gather_barriers_with,
};
use std::ffi::OsStr;

const AROUND: GatherBarriers = GatherBarriers { before: true, after: true };
const NONE: GatherBarriers = GatherBarriers { before: false, after: false };

#[test]
fn gather_barriers_are_off_unless_asked_for() {
    for on in ["1", "on", "ON", "true", "yes", " on\r\n"] {
        assert!(gather_barriers_asked(Some(OsStr::new(on))), "{on:?}");
    }
    for off in [None, Some(""), Some("auto"), Some("maybe"), Some("0"), Some("off"), Some("no")] {
        assert!(!gather_barriers_asked(off.map(OsStr::new)), "{off:?}");
    }
}

#[test]
fn both_far_gathers_that_trace_get_a_barrier_before_and_after() {
    assert_eq!(gather_barriers_with(PRIMARY_GATHER_WITH_FAR, true, true), AROUND);
    assert_eq!(gather_barriers_with(IRRADIANCE_GATHER_WITH_FAR, true, true), AROUND);
}

#[test]
fn no_gather_barrier_when_switched_off_not_tracing_or_another_program() {
    for hash in [PRIMARY_GATHER_WITH_FAR, IRRADIANCE_GATHER_WITH_FAR] {
        assert_eq!(gather_barriers_with(hash, true, false), NONE);
        assert_eq!(gather_barriers_with(hash, false, true), NONE);
    }
    for other in ["36f04a4ed0ad1d9b", "6d7fe7745ab9c6d8", "f607780aa8e502d0", "214cae4f6e1ef745", ""] {
        assert_eq!(gather_barriers_with(other, true, true), NONE, "{other}");
    }
}

/// A 16-byte block record: `x` and `y` as the loaders read them.
fn record(x: u32, y: u32) -> [u8; 16] {
    let mut r = [0u8; 16];
    r[0..4].copy_from_slice(&x.to_le_bytes());
    r[4..8].copy_from_slice(&y.to_le_bytes());
    r
}

/// Within the old 4096-record window the length is what it was.
#[test]
fn packed_indices_len_preserved_within_old_cap() {
    let (blocks, d1) = (100u32, 50u32);
    let mut records = Vec::new();
    for i in 0..blocks {
        records.extend_from_slice(&record(0, if i == 30 { 0x1234 } else { 0 }));
    }
    let expected = 12 + 16 * u64::from(blocks) + 4 * u64::from(d1) + 2 * 0x1234 + 256 + 4;
    assert_eq!(packed_indices_len(blocks, d1, &records), expected);
}

/// The furthest placement in record 4500, past the old window: the
/// capped scan gave 120272, under-sizing the host copy (#2282).
#[test]
fn packed_indices_len_scans_past_4096_records() {
    let (blocks, d1) = (5000u32, 10000u32);
    let mut records = Vec::new();
    for i in 0..blocks {
        records.extend_from_slice(&record(0, if i == 4500 { 0xFFFF } else { 0 }));
    }
    let expected = 12 + 16 * u64::from(blocks) + 4 * u64::from(d1) + 2 * 0xFFFF + 256 + 4;
    assert_eq!(expected, 251342);
    assert_eq!(packed_indices_len(blocks, d1, &records), expected);
}

/// Records that cannot be read (or none): the format's furthest.
#[test]
fn packed_indices_len_falls_back_without_records() {
    assert_eq!(packed_indices_len(3, 2, &[]), 12 + 16 * 3 + 4 * 2 + 2 * 0x1FFFF + 256 + 4);
    assert_eq!(packed_len_read(0, 2, |_, _| panic!("empty read")), packed_indices_len(0, 2, &[]));
}

#[test]
fn large_scan_reuses_one_chunk_and_includes_the_partial_tail() {
    let chunk = RECORDS_SCRATCH_KEEP;
    let blocks = (2 * chunk / 16 + 1) as u32;
    for peak in [0, chunk - 16, chunk, 2 * chunk] {
        let mut seen = 0;
        let mut buffer = None;
        let len = packed_len_read(blocks, 17, |offset, bytes| {
            assert_eq!(offset, seen);
            assert_eq!(bytes.len(), if offset == 2 * chunk { 16 } else { chunk });
            assert_eq!(*buffer.get_or_insert(bytes.as_ptr()), bytes.as_ptr());
            bytes.fill(0);
            if (offset..offset + bytes.len()).contains(&peak) {
                bytes[peak - offset..][..16].copy_from_slice(&record(1 << 14, 7));
            }
            seen += bytes.len();
            true
        });
        assert_eq!(seen, blocks as usize * 16);
        assert_eq!(len, 12 + seen as u64 + 4 * 17 + 2 * 0x10007 + 260);
    }
    let failed = packed_len_read(blocks, 17, |offset, bytes| {
        bytes.fill(0);
        offset == 0
    });
    assert_eq!(failed, packed_indices_len(blocks, 17, &[]));
}

/// The thread's scratch is reused across calls: same allocation, no
/// fresh `Vec` per packed-index geometry.
#[test]
fn records_scratch_reuses_one_buffer_per_thread() {
    std::thread::spawn(|| {
        let first = with_records_scratch(4096, |r| r.as_ptr() as usize);
        let second = with_records_scratch(1024, |r| {
            assert_eq!(r.len(), 1024);
            r.as_ptr() as usize
        });
        assert_eq!(first, second);
        RECORDS_SCRATCH.with(|c| assert!(c.borrow().capacity() >= 4096));
    })
    .join()
    .unwrap();
}

/// An outlier (up to 2 MiB of records) is served whole, and the
/// retained capacity is trimmed back afterwards.
#[test]
fn records_scratch_trims_outliers() {
    std::thread::spawn(|| {
        let big = 2 << 20;
        assert_eq!(with_records_scratch(big, |r| r.len()), big);
        RECORDS_SCRATCH.with(|c| assert!(c.borrow().capacity() <= RECORDS_SCRATCH_KEEP));
        assert_eq!(with_records_scratch(16, |r| r.len()), 16);
    })
    .join()
    .unwrap();
}

/// A nested call (the scratch already borrowed) gets its own buffer.
#[test]
fn records_scratch_nested_call_gets_its_own_buffer() {
    with_records_scratch(64, |outer| {
        outer.fill(0xAB);
        with_records_scratch(64, |inner| {
            assert_ne!(inner.as_ptr(), outer.as_ptr());
            inner.fill(0);
        });
        assert!(outer.iter().all(|&b| b == 0xAB));
    });
}

/// Records read through the scratch (in place, then kernel fallback)
/// give the same length as a fresh read, and stale bytes from a longer
/// earlier call never reach a shorter one.
#[test]
fn packed_records_through_scratch_match_fresh_read() {
    std::thread::spawn(|| {
        let mut big = Vec::new();
        for i in 0..300u32 {
            big.extend_from_slice(&record(0, if i == 299 { 0xFFFF } else { 0 }));
        }
        let mut small = Vec::new();
        for i in 0..8u32 {
            small.extend_from_slice(&record(0, if i == 3 { 0x40 } else { 0 }));
        }
        let len_of = |src: &[u8], blocks: u32| {
            with_records_scratch(src.len(), |r| {
                assert!(read_records(src.as_ptr(), r));
                packed_indices_len(blocks, 7, r)
            })
        };
        assert_eq!(len_of(&big, 300), packed_indices_len(300, 7, &big));
        assert_eq!(len_of(&small, 8), packed_indices_len(8, 7, &small));
    })
    .join()
    .unwrap();
}

/// The in-place copy cannot serve the read (it faults part way, having
/// written some bytes): the kernel reads the whole range again, and the
/// records are the source's exactly.
#[test]
fn records_fall_back_to_the_kernel_when_the_in_place_copy_fails() {
    let mut src = Vec::new();
    for i in 0..6u32 {
        src.extend_from_slice(&record(0, if i == 4 { 0x300 } else { 0 }));
    }
    let mut dst = vec![0u8; src.len()];
    let mut kernel_called = false;
    let ok = read_records_with(
        src.as_ptr(),
        &mut dst,
        |_, dst, len| {
            // SAFETY: `dst` is `len` writable bytes: a partial, wrong copy.
            unsafe { std::ptr::write_bytes(dst, 0xEE, len / 2) };
            false
        },
        |src, dst| {
            kernel_called = true;
            // SAFETY: `src` is `dst.len()` readable bytes (the test's own).
            unsafe { std::ptr::copy_nonoverlapping(src, dst.as_mut_ptr(), dst.len()) };
            true
        },
    );
    assert!(ok && kernel_called);
    assert_eq!(dst, src);
    // The in-place copy served: the kernel is not asked.
    let ok = read_records_with(src.as_ptr(), &mut dst, |_, _, _| true, |_, _| panic!("kernel read"));
    assert!(ok);
}

/// Both readers fail after writing part of the scratch: none of those
/// bytes is used (the format's furthest), and the next call, which reads
/// all its records, sees only its own.
#[test]
fn failed_record_reads_discard_partial_bytes() {
    std::thread::spawn(|| {
        let (d0, d1) = (8u32, 5u32);
        let fallback = packed_indices_len(d0, d1, &[]);
        let len = packed_len_read(d0, d1, |_, records| {
            read_records_with(
                std::ptr::null(),
                records,
                |_, dst, len| {
                    // SAFETY: `dst` is `len` writable bytes.
                    unsafe { std::ptr::write_bytes(dst, 0xFF, len) };
                    false
                },
                |_, dst| {
                    dst[..16].copy_from_slice(&record(0, 0xFFFF));
                    false
                },
            )
        });
        assert_eq!(len, fallback);
        let mut good = Vec::new();
        for i in 0..8u32 {
            good.extend_from_slice(&record(0, if i == 2 { 0x10 } else { 0 }));
        }
        let read = packed_len_read(d0, d1, |_, records| read_records(good.as_ptr(), records));
        assert_eq!(read, packed_indices_len(d0, d1, &good));
        assert!(read < fallback);
    })
    .join()
    .unwrap();
}

/// Through real memory: records that end in a page with no access fail
/// both readers (the in-place copy faults, the kernel reads part) and the
/// length is the format's furthest; the same records within the readable
/// page give their own length.
#[test]
fn packed_indices_over_an_unreadable_page_takes_the_format_furthest() {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
    };
    const PAGE: usize = 4096;
    // SAFETY: two committed pages of ours; the second made inaccessible.
    let base = unsafe { VirtualAlloc(std::ptr::null(), 2 * PAGE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE) }.cast::<u8>();
    assert!(!base.is_null());
    let mut old = 0;
    // SAFETY: the second page of the allocation above.
    assert_ne!(unsafe { VirtualProtect(base.add(PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old) }, 0);
    let (blocks, d1) = (8u32, 5u32);
    let header = |at: *mut u8| {
        // SAFETY: 12 writable bytes at `at` in the first page.
        unsafe {
            std::ptr::copy_nonoverlapping(blocks.to_le_bytes().as_ptr(), at, 4);
            std::ptr::copy_nonoverlapping(d1.to_le_bytes().as_ptr(), at.add(4), 4);
        }
    };
    let mut records = Vec::new();
    for i in 0..blocks {
        records.extend_from_slice(&record(0, if i == 1 { 0x20 } else { 0 }));
    }
    // Header readable, records run 64 bytes into the inaccessible page.
    let cut = PAGE - 12 - (records.len() - 64);
    // SAFETY: the header and the records' readable part, in the first page.
    let ib = unsafe { base.add(cut) };
    header(ib);
    // SAFETY: as above.
    unsafe { std::ptr::copy_nonoverlapping(records.as_ptr(), ib.add(12), records.len() - 64) };
    assert_eq!(packed_indices(ib as u64), packed_indices_len(blocks, d1, &[]));
    // Wholly readable: the records' own length.
    // SAFETY: well inside the first page.
    let ib = unsafe { base.add(256) };
    header(ib);
    // SAFETY: as above.
    unsafe { std::ptr::copy_nonoverlapping(records.as_ptr(), ib.add(12), records.len()) };
    assert_eq!(packed_indices(ib as u64), packed_indices_len(blocks, d1, &records));
    // SAFETY: the allocation above, released whole.
    unsafe { VirtualFree(base.cast(), 0, MEM_RELEASE) };
}
