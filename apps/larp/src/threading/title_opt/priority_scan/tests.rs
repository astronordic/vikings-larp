use super::*;
use super::super::win32::{
    FlushInstructionCache, GetCurrentProcess, MEM_COMMIT, MEM_RELEASE, MEM_RESERVE,
    PAGE_EXECUTE_READ, PAGE_READWRITE, VirtualAlloc, VirtualFree, VirtualProtect,
};
use std::{ffi::c_void, ptr::null};

type Scan = unsafe extern "win64" fn(*mut u8) -> u64;

struct RetailCode(*mut c_void);

impl RetailCode {
    fn new(code: &[u8]) -> Self {
        // SAFETY: private page; the scan and both of its relative call
        // targets are copied together and I-cache is synced before use.
        unsafe {
            let page =
                VirtualAlloc(null(), code.len(), MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            assert!(!page.is_null());
            let page = Self(page);
            std::ptr::copy_nonoverlapping(code.as_ptr(), page.0.cast(), code.len());
            let mut old = 0;
            assert_ne!(
                VirtualProtect(page.0, code.len(), PAGE_EXECUTE_READ, &mut old),
                0
            );
            assert_ne!(
                FlushInstructionCache(GetCurrentProcess(), page.0, code.len()),
                0
            );
            page
        }
    }

    fn scan(&self) -> Scan {
        // SAFETY: this page starts with verified Win64 code for this ABI.
        unsafe { std::mem::transmute(self.0) }
    }
}

impl Drop for RetailCode {
    fn drop(&mut self) {
        // SAFETY: the private allocation has no outstanding callers.
        unsafe { VirtualFree(self.0, 0, MEM_RELEASE) };
    }
}

#[repr(C)]
struct Scheduler {
    unused: u64,
    queues: *mut u64,
    unused2: u64,
    top: i32,
}

#[test]
#[ignore = "requires LARP_PRIORITY_SCAN_TEST_IMAGE pointing at the retail image"]
fn priority_scan_matches_retail() {
    let path = std::env::var_os("LARP_PRIORITY_SCAN_TEST_IMAGE").expect("retail image path");
    let image = std::fs::read(path).expect("read retail image");
    assert_eq!(
        blake3::hash(&image).to_hex().as_str(),
        super::super::TITLE_IMAGE_BLAKE3
    );
    let info = larp_pe::ImageInfo::parse(&image).unwrap();
    let section = info
        .sections
        .iter()
        .find(|s| {
            s.rva as usize <= SCAN_RVA && SCAN_RVA + CODE_LEN <= (s.rva + s.file_size) as usize
        })
        .unwrap();
    let at = section.file_offset as usize + SCAN_RVA - section.rva as usize;
    let code = &image[at..at + CODE_LEN];
    assert!(code_matches(code));
    let mut bad = code.to_vec();
    bad[0x60] ^= 1;
    assert!(!code_matches(&bad));
    let retail = RetailCode::new(code);
    let patched = RetailCode::new(code);
    // SAFETY: the copied entry has been verified and is not executing.
    unsafe { replace(patched.0 as usize, code[..ENTRY_LEN].try_into().unwrap()).unwrap() };

    const QUEUES: usize = 16;
    let mut want = vec![0u64; QUEUES * QUEUE_SIZE / 8];
    let mut got = want.clone();
    let mut seed = 0x4d9d_9f00_3261_fd0u64;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    const CASES: usize = 12_000;
    let mut consumed = 0;
    let mut empty = 0;
    for case in 0..CASES {
        want.fill(0);
        let top = (random() % (QUEUES as u64 + 4)) as i32 - 4;
        for (priority, queue) in want.chunks_exact_mut(QUEUE_SIZE / 8).enumerate() {
            let cursor = match (case + priority) % 7 {
                0 => u32::MAX,
                1 => i32::MAX as u32,
                2 => i32::MIN as u32,
                3 => RING_SIZE as u32 - 1,
                _ => random() as u32,
            };
            let mode = random() % 5;
            let written = cursor.wrapping_add(match mode {
                0 => 0,
                2 => 2,
                _ => 1,
            });
            queue[0] = u64::from(written) | (u64::from(cursor) << 32);
            let sequence = if mode == 1 {
                cursor.wrapping_sub(11)
            } else {
                cursor.wrapping_add(1)
            };
            publish_fixture(
                queue,
                cursor,
                sequence,
                if mode == 2 { 0 } else { random() },
            );
            if mode == 2 {
                // A second ready entry must stay queued when the first
                // is zero and the scan descends to the lower priority.
                publish_fixture(queue, cursor.wrapping_add(1), written, random() | 1);
            }
        }
        got.copy_from_slice(&want);
        let mut want_arg = Scheduler {
            unused: 0,
            queues: want.as_mut_ptr(),
            unused2: 0,
            top,
        };
        let mut got_arg = Scheduler {
            queues: got.as_mut_ptr(),
            ..want_arg
        };
        // SAFETY: both arguments point to independent, aligned scheduler
        // fixtures with valid cursor and slot storage at every priority.
        let (expected, actual) = unsafe {
            (
                retail.scan()((&raw mut want_arg).cast()),
                patched.scan()((&raw mut got_arg).cast()),
            )
        };
        assert_eq!(actual, expected, "return value at case {case}");
        assert!(want == got, "queue mutation at case {case}");
        consumed += usize::from(actual != 0);
        empty += usize::from(actual == 0);
    }
    assert!(consumed > 1000 && empty > 1000);
    let retail_state = concurrent_ring(retail.scan());
    let native_state = concurrent_ring(patched.scan());
    assert!(
        retail_state == native_state,
        "final ring state differs under contention"
    );
    let cas_retries = CAS_RETRIES.load(Ordering::Relaxed);
    let ahead_retries = AHEAD_RETRIES.load(Ordering::Relaxed);
    assert!(
        cas_retries > 0 && ahead_retries > 0,
        "queue retry paths were not exercised"
    );
    println!(
        "concurrent retail/native cases: 65536 queue entries per arm, CAS retries={cas_retries}, ahead retries={ahead_retries}, mismatches=0"
    );
    println!(
        "priority_scan retail parity cases={CASES} consumed={consumed} empty={empty} mismatches=0"
    );
}

fn publish_fixture(queue: &mut [u64], cursor: u32, sequence: u32, value: u64) {
    let i = cursor as usize & (RING_SIZE - 1);
    queue[1 + i / 2] |= u64::from(sequence) << ((i % 2) * 32);
    queue[VALUE_OFFSET / 8 + i] = value;
}

#[test]
fn native_scan_drains_wrapped_ring_once_per_item() {
    let ring = concurrent_ring(scan);
    let end = (u32::MAX - 617).wrapping_add(65_536);
    assert_eq!(ring[0], u64::from(end) | (u64::from(end) << 32));
}

fn concurrent_ring(scan: Scan) -> Vec<u64> {
    use std::sync::Barrier;
    use std::time::{Duration, Instant};

    const ITEMS: u64 = 65_536;
    const FIRST: u32 = u32::MAX - 617;
    let mut buffer = vec![0u64; QUEUE_SIZE / 8];
    buffer[0] = u64::from(FIRST) | (u64::from(FIRST) << 32);
    for n in 0..RING_SIZE {
        let cursor = FIRST.wrapping_add(n as u32);
        publish_fixture(&mut buffer, cursor, cursor, 0);
    }
    let base = buffer.as_mut_ptr() as usize;
    let left = AtomicU64::new(ITEMS);
    let consumed = (0..ITEMS).map(|_| AtomicU32::new(0)).collect::<Vec<_>>();
    let deadline = Instant::now() + Duration::from_secs(20);
    let start = Barrier::new(5);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            let (start, consumed, left) = (&start, &consumed, &left);
            scope.spawn(move || {
                let mut scheduler = Scheduler {
                    unused: 0,
                    queues: base as *mut u64,
                    unused2: 0,
                    top: 0,
                };
                start.wait();
                while left.load(Ordering::Acquire) > 0 {
                    assert!(Instant::now() < deadline, "ring did not drain");
                    // SAFETY: the producer and consumers use the guest's
                    // atomic slot protocol and the allocation stays live.
                    let value = unsafe { scan((&raw mut scheduler).cast()) };
                    if value != 0 {
                        consumed[(value - 1) as usize].fetch_add(1, Ordering::Relaxed);
                        left.fetch_sub(1, Ordering::Release);
                    }
                }
            });
        }
        start.wait();
        let queue = base as *mut u8;
        // SAFETY: the producer owns the write counter and each slot's
        // value until it publishes the sequence. Consumers release the
        // slot before the producer uses it again.
        unsafe {
            let write = AtomicU32::from_ptr(queue.cast());
            for n in 0..ITEMS {
                let cursor = FIRST.wrapping_add(n as u32);
                let index = cursor as usize & (RING_SIZE - 1);
                let seq = AtomicU32::from_ptr(queue.add(8 + index * size_of::<u32>()).cast());
                while seq.load(Ordering::Acquire) != cursor {
                    assert!(Instant::now() < deadline, "ring did not free a slot");
                    std::hint::spin_loop();
                }
                write.store(cursor.wrapping_add(1), Ordering::Relaxed);
                if n % 32 == 0 {
                    std::thread::yield_now();
                }
                AtomicU64::from_ptr(queue.add(VALUE_OFFSET + index * size_of::<u64>()).cast())
                    .store(n + 1, Ordering::Relaxed);
                seq.store(cursor.wrapping_add(1), Ordering::Release);
            }
        }
    });
    assert!(consumed.iter().all(|n| n.load(Ordering::Relaxed) == 1));
    buffer
}
