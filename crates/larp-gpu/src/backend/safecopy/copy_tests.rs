use super::*;
const PAGE: usize = 4096;

struct Fenced {
    base: *mut u8,
    pages: usize,
}

impl Fenced {
    fn new(pages: usize) -> Self {
        Self::with_flags(pages, 0)
    }

    fn with_flags(pages: usize, flags: u32) -> Self {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualProtect,
        };
        let all = (pages + 1) * PAGE;
        // SAFETY: request a fresh mapping with a final page for the fault tests.
        let base = unsafe { VirtualAlloc(std::ptr::null(), all, MEM_RESERVE | MEM_COMMIT | flags, PAGE_READWRITE) } as *mut u8;
        assert!(!base.is_null());
        let mut old = 0;
        // SAFETY: the final page lies within this allocation.
        assert!(unsafe { VirtualProtect(base.add(pages * PAGE).cast(), PAGE, PAGE_NOACCESS, &mut old) } != 0);
        Self { base, pages }
    }

    fn ending(&self, len: usize) -> *mut u8 {
        self.base.wrapping_add(self.pages * PAGE - len)
    }

    fn open(&mut self) -> &mut [u8] {
        // SAFETY: the mapping is exclusively borrowed and excludes the inaccessible page.
        unsafe { std::slice::from_raw_parts_mut(self.base, self.pages * PAGE) }
    }
}

impl Drop for Fenced {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: this object owns the entire allocation.
        unsafe { VirtualFree(self.base.cast(), 0, MEM_RELEASE) };
    }
}

fn pattern(n: usize) -> Vec<u8> {
    (0..n).map(|i| (i.wrapping_mul(131) >> 3) as u8 ^ 0x5C).collect()
}

fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx2")
}

#[test]
fn adjacent_private_runs_require_complete_coverage() {
    RUNS.set([(100, 120), (120, 140), (140, 160), (161, 180)]);
    assert_eq!(cached_limit(99), None);
    assert_eq!(cached_limit(120), Some(140));
    assert_eq!(cached_limit(160), None);
    let before = PRIVATE_QUERIES.get();
    assert!(private_graphics_heap(105, 160));
    assert_eq!(PRIVATE_QUERIES.get(), before);
    assert!(!private_graphics_heap(105, 170));
    assert_eq!(PRIVATE_QUERIES.get(), before + 1);
    RUNS.set([(0, 0); 4]);
}

#[test]
fn overlapping_heap_reads_reuse_one_protection_query() {
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    let mut heap = Fenced::with_flags(16, MEM_WRITE_WATCH);
    let at = heap.base as usize;
    let registered = |start, end| at <= start && end <= at + 16 * PAGE;
    let source = pattern(16 * PAGE);
    heap.open().copy_from_slice(&source);
    let mut bytes = vec![0; 25_100];
    let before = PRIVATE_QUERIES.get();
    for i in 0..506 {
        let offset = i * 79;
        let src = heap.base.wrapping_add(offset);
        assert!(read_with_heap(src, bytes.as_mut_ptr(), bytes.len(), registered));
        assert_eq!(bytes, &source[offset..offset + bytes.len()]);
    }
    assert_eq!(PRIVATE_QUERIES.get() - before, 1);
}

#[test]
fn private_heap_reads_preserve_write_watch_and_fail_closed_at_boundaries() {
    use windows_sys::Win32::System::Memory::{
        GetWriteWatch, MEM_DECOMMIT, MEMORY_BASIC_INFORMATION, PAGE_GUARD, PAGE_READWRITE, ResetWriteWatch,
        VirtualFree, VirtualProtect, VirtualQuery,
    };
    const MEM_WRITE_WATCH: u32 = 0x20_0000;
    let heap = Fenced::with_flags(4, MEM_WRITE_WATCH);
    let at = heap.base as usize;
    // Model a run-long registration without leaving a test address in REGIONS.
    let registered = |start, end| at <= start && end <= at + 5 * PAGE;
    let guard = heap.base.wrapping_add(3 * PAGE);
    let mut old = 0;
    // SAFETY: the fourth page belongs to this allocation. Nothing touches it.
    assert_ne!(unsafe { VirtualProtect(guard.cast(), PAGE, PAGE_GUARD | PAGE_READWRITE, &mut old) }, 0);
    // A first read of a demand-zero page can itself show up in the
    // kernel's answer. Establish a resident, clean test prefix first.
    // SAFETY: only the first three RW pages, before any other reader.
    unsafe {
        heap.base.write_bytes(0, 3 * PAGE);
        assert_eq!(ResetWriteWatch(heap.base.cast(), 3 * PAGE), 0);
    }
    // SAFETY: both bytes lie in private committed read-write pages.
    unsafe {
        heap.base.add(7).write_volatile(41);
        heap.base.add(2 * PAGE + 7).write_volatile(42);
    }
    let mut bytes = vec![0; 3 * PAGE];
    let dst = bytes.as_mut_ptr();
    assert!(!read(heap.base, dst, 64)); // no registration
    let step = step();
    assert!(read_with_heap(heap.base, dst, 3 * PAGE, registered));
    #[cfg(feature = "diagnostics")]
    assert_eq!(step.how(), how::PRIVATE);
    drop(step);
    assert_eq!((bytes[7], bytes[2 * PAGE + 7]), (41, 42));
    assert!(read_with_heap(heap.base.wrapping_add(7), dst, 257, registered));
    assert!(!read_with_heap(heap.base, dst, 257, |_, _| false));
    assert!(!read_with_heap(guard.wrapping_sub(16), dst, 32, registered));
    assert!(!read_with_heap(guard, dst, 1, registered));
    assert!(!read_with_heap(heap.ending(0), dst, 1, registered));
    assert!(!read_with_heap(usize::MAX as *const u8, dst, 2, registered));
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: metadata query only, including the guard bit.
    assert_ne!(unsafe { VirtualQuery(guard.cast(), &mut info, size_of_val(&info)) }, 0);
    assert_ne!(info.Protect & PAGE_GUARD, 0);
    let mut found = [0usize; 3];
    let mut count = found.len();
    let mut gran = 0;
    // SAFETY: room for every page in the queried prefix.
    assert_eq!(unsafe {
        GetWriteWatch(0, heap.base.cast(), 3 * PAGE, found.as_mut_ptr().cast(), &mut count, &mut gran)
    }, 0);
    found[..count].sort_unstable();
    assert_eq!(&found[..count], &[at, at + 2 * PAGE]);
    let changing = crate::watch::title_memory_remapping(at, PAGE);
    assert!(!read_with_heap(heap.base, dst, 64, registered));
    drop(changing);
    // Deliberately break the lifetime assumption after the cache hits.
    // SAFETY: decommit a single owned page. The reservation remains live.
    assert_ne!(unsafe { VirtualFree(heap.base.wrapping_add(PAGE).cast(), PAGE, MEM_DECOMMIT) }, 0);
    assert!(!read_with_heap(heap.base, dst, PAGE + 1, registered));
    assert!(read_with_heap(heap.base, dst, PAGE, registered));
}

#[test]
fn vex128_small_copy_defaults_off_and_parses_on_spellings() {
    assert!(!parse_vex128(None));
    for value in ["1", " on ", "TRUE", "\tYes\n"] {
        assert!(parse_vex128(Some(value)), "{value:?}");
    }
    for value in ["", "0", "off", "false", "no", "2", "enabled"] {
        assert!(!parse_vex128(Some(value)), "{value:?}");
    }
}

#[test]
fn prefetch_range_never_faults_on_inaccessible_or_unmapped_pages() {
    let fenced = Fenced::new(1);
    for len in [0, 1, 64, 65, 128, 129, 4096, 8192] {
        prefetch_range(fenced.ending(1), len);
        prefetch_range(fenced.ending(0), len);
    }
    prefetch_range(std::ptr::null(), 4096);
}

#[test]
fn avx2_cutoff_preserves_a_complete_vector() {
    assert_eq!(sse2_cutoff(None), 256);
    assert_eq!(sse2_cutoff(Some("invalid")), 256);
    assert_eq!(sse2_cutoff(Some(" 64 ")), 64);
    assert_eq!(sse2_cutoff(Some("0")), 64);
    assert_eq!(sse2_cutoff(Some("513")), 513);
}

type CopyFn = unsafe extern "C" fn(*mut u8, *const u8, usize) -> u32;

fn paths(len: usize) -> impl Iterator<Item = (&'static str, CopyFn)> {
    let vector = if !has_avx2() {
        None
    } else if len < SMALL_COPY_BELOW {
        Some(("VEX small", larp_read_in_place_small as CopyFn))
    } else {
        Some(("AVX2", larp_read_in_place_avx2 as CopyFn))
    };
    std::iter::once(("SSE2", larp_read_in_place as CopyFn)).chain(vector)
}

#[test]
fn all_copy_paths_respect_unaligned_ranges_and_tails() {
    assert!(install());
    let source = pattern(2 * PAGE);
    for len in (0..=700).chain([1023, 1024, 1025, PAGE - 1, PAGE, PAGE + 1, 6000]) {
        for (name, copy) in paths(len) {
            for dst_at in 0..40 {
                let src_at = (dst_at * 5 + len) % 37;
                let mut got = vec![0xEEu8; len + 96];
                let mut want = got.clone();
                want[dst_at..dst_at + len].copy_from_slice(&source[src_at..src_at + len]);
                // SAFETY: paths checks the ISA and length. Both buffers hold the complete range.
                let failed = unsafe { copy(got[dst_at..].as_mut_ptr(), source[src_at..].as_ptr(), len) };
                assert_eq!(failed, 0);
                assert!(got == want, "{name} len {len} dst {dst_at} src {src_at}");
            }
        }
    }
}

#[test]
fn compare_in_place_sees_every_byte_and_none_beside() {
    if !has_avx2() {
        return;
    }
    let ours = pattern(700);
    for len in (32..=300).chain([383, 384, 385, 512, 600]) {
        for src_at in [0, 1, 17, 31] {
            let mut title = vec![0xEEu8; len + 64];
            title[src_at..src_at + len].copy_from_slice(&ours[5..5 + len]);
            let mut same = |change: Option<usize>| {
                if let Some(at) = change {
                    title[at] ^= 0x10;
                }
                let same = same_known(title[src_at..].as_ptr(), &ours[5..5 + len]);
                if let Some(at) = change {
                    title[at] ^= 0x10;
                }
                same
            };
            assert_eq!(same(None), Some(true), "len {len} src {src_at}");
            for at in 0..len {
                assert_eq!(same(Some(src_at + at)), Some(false), "len {len} src {src_at} byte {at}");
            }
            assert_eq!(same(Some(src_at + len)), Some(true), "len {len} src {src_at}");
            assert_eq!(src_at.checked_sub(1).map(|at| same(Some(at))), (src_at > 0).then_some(Some(true)));
        }
    }
    // Too short for a vector, and memory no heap is known to hold.
    assert_eq!(same_known(ours.as_ptr(), &ours[..31]), None);
    assert!(!super::same(ours.as_ptr(), &ours));
}

#[test]
fn compare_in_place_stops_at_protected_pages() {
    if !has_avx2() {
        return;
    }
    let mut title = Fenced::new(2);
    let ours = pattern(2 * PAGE);
    title.open().copy_from_slice(&ours);
    for len in (32..=512).chain([1024, PAGE - 1, PAGE, PAGE + 1, 2 * PAGE]) {
        let ours = &ours[2 * PAGE - len..];
        assert_eq!(same_known(title.ending(len), ours), Some(true), "len {len}");
        assert_eq!(same_known(title.ending(0), ours), None, "len {len}");
        if len < 2 * PAGE {
            // The same bytes, but the last one lies on the closed page.
            let shifted: Vec<u8> = ours[1..].iter().copied().chain([0]).collect();
            assert_eq!(same_known(title.ending(len - 1), &shifted), None, "len {len}");
        }
    }
}

#[test]
fn all_copy_paths_stop_at_protected_pages_and_recover_after_faults() {
    assert!(install());
    let mut from = Fenced::new(2);
    let mut to = Fenced::new(2);
    let bytes = pattern(2 * PAGE);
    from.open().copy_from_slice(&bytes);
    for len in (1..=512).chain([1024, PAGE - 1, PAGE, PAGE + 1, 8000]) {
        for (name, copy) in paths(len) {
            let src = from.ending(len);
            let dst = to.ending(len);
            // SAFETY: only these assembly paths touch the protected page.
            // The installed handler directs faults to each path's failure return.
            unsafe {
                assert_eq!(copy(dst, src.add(1), len), 1, "{name} read {len}");
                assert_eq!(copy(dst.add(1), src, len), 1, "{name} write {len}");
                to.open().fill(0xEE);
                assert_eq!(copy(dst, src, len), 0, "{name} retry {len}");
            }
            let written = to.open();
            let at = bytes.len() - len;
            assert_eq!(&written[at..], &bytes[at..], "{name} len {len}");
            assert!(written[..at].iter().all(|&b| b == 0xEE), "{name} len {len}");
        }
    }
}
