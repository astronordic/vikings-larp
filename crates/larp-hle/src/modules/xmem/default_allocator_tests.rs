use super::*;

// After a free the heap may immediately reuse that address in another test.
static ALLOC_TEST: Mutex<()> = Mutex::new(());

use larp_core::large_pages::{DEFAULT_LARGE_PAGE_BYTES, GuestPageFallback};

#[test]
fn guest_large_pages_live_probe_and_release() {
    let _guard = ALLOC_TEST.lock().unwrap();
    let size = DEFAULT_LARGE_PAGE_BYTES;
    let block = XMemAllocDefault(size, 0);
    assert!(!block.is_null());
    // SAFETY: the allocation holds the entire requested payload.
    unsafe {
        let user = block.cast::<u8>();
        user.add(size - 1).write(0xa5);
        assert_eq!(user.add(size - 1).read(), 0xa5);
    }
    let registry = registry_for(block as usize);
    let large = registry.lock().unwrap().get(&(block as usize)) == Some(&Block::GuestSlab);
    println!("guest slab: {}", if large { "2 MiB pages" } else { "standard fallback" });
    if large {
        assert!((block as usize).is_multiple_of(DEFAULT_LARGE_PAGE_BYTES));
    }
    XMemFreeDefault(block, 0);
    assert!(!registry.lock().unwrap().contains_key(&(block as usize)));
    if std::env::var("LARP_GUEST_LARGE_PAGES").as_deref() == Ok("0") {
        assert!(!large);
    }
}

#[test]
fn guest_large_pages_fall_back_to_the_regular_allocator() {
    let _guard = ALLOC_TEST.lock().unwrap();
    let size = DEFAULT_LARGE_PAGE_BYTES;
    let layout = layout(size, 0).unwrap();
    let block = alloc_default(
        size,
        0,
        |bytes| {
            assert_eq!(bytes, size);
            Err(GuestPageFallback::PrivilegeUnavailable(1300))
        },
        register_default,
    );
    assert!(!block.is_null());
    assert!((block as usize).is_multiple_of(layout.align()));
    // SAFETY: the block owns size bytes and the header directly before it.
    unsafe {
        let user = block.cast::<u8>();
        assert_eq!(user.sub(HEADER).cast::<usize>().read(), layout.size());
        user.write(0xa5);
        user.add(size - 1).write(0x5a);
        assert_eq!(user.read(), 0xa5);
        assert_eq!(user.add(size - 1).read(), 0x5a);
    }
    XMemFreeDefault(block, 0);
}

#[test]
fn guest_slab_registry_releases_only_the_exact_base() {
    let _guard = ALLOC_TEST.lock().unwrap();
    let size = DEFAULT_LARGE_PAGE_BYTES;
    // Exercise whole-reservation release even without lock-memory privilege.
    let block = alloc_default(
        size,
        0,
        |bytes| {
            // SAFETY: fresh whole reservation with the same release contract as a slab.
            let ptr = unsafe { VirtualAlloc(std::ptr::null(), bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            Ok((std::ptr::NonNull::new(ptr.cast()).unwrap(), bytes))
        },
        register_default,
    );
    assert!(!block.is_null());
    let registry = registry_for(block as usize);
    XMemFreeDefault(block.wrapping_byte_add(16), 0);
    assert_eq!(registry.lock().unwrap().get(&(block as usize)), Some(&Block::GuestSlab));
    XMemFreeDefault(block, 0);
    assert!(!registry.lock().unwrap().contains_key(&(block as usize)));
    XMemFreeDefault(block, 0);
}

#[test]
fn a_free_that_names_no_live_block_frees_nothing() {
    let _guard = ALLOC_TEST.lock().unwrap();
    let block = XMemAllocDefault(1000, 0);
    assert!(!block.is_null());
    assert!(registry_for(block as usize).lock().unwrap().contains_key(&(block as usize)));
    // Interior and foreign pointers free nothing and keep the live entry.
    XMemFreeDefault((block as *const u8).wrapping_add(8) as *mut _, 0);
    XMemFreeDefault(0x1_0000usize as *mut _, 0);
    assert!(registry_for(block as usize).lock().unwrap().contains_key(&(block as usize)));
    // The real free removes it; a second free is a no-op.
    XMemFreeDefault(block, 0);
    assert!(!registry_for(block as usize).lock().unwrap().contains_key(&(block as usize)));
    XMemFreeDefault(block, 0);
}

#[test]
fn a_forged_header_does_not_change_the_free() {
    let _guard = ALLOC_TEST.lock().unwrap();
    let block = XMemAllocDefault(1000, 0);
    assert!(!block.is_null());
    // SAFETY: this test owns the block and its two-word prefix.
    unsafe {
        (block as *mut u8)
            .sub(HEADER)
            .cast::<[usize; 2]>()
            .write([2048, 32]);
    }
    XMemFreeDefault(block, 0);
    assert!(!registry_for(block as usize).lock().unwrap().contains_key(&(block as usize)));
}

#[test]
fn aligned_blocks_in_one_shard_spread_across_buckets_and_tags() {
    use std::hash::BuildHasher;
    let map = BlockMap::default();
    for shift in [4, 12, 16, 21] {
        let mut buckets = [false; 128];
        let mut tags = [false; 128];
        for i in 1usize..=32768 {
            let address = i << shift;
            if std::ptr::eq(registry_for(address), registry_for(0)) {
                let hash = map.hasher().hash_one(address);
                buckets[hash as usize & 127] = true;
                tags[(hash >> 57) as usize] = true;
            }
        }
        for bits in [buckets, tags] {
            assert!(bits.into_iter().filter(|&used| used).count() >= 120, "stride 2^{shift}");
        }
    }
}

#[test]
fn registry_shards_mix_aligned_addresses_and_support_cross_thread_frees() {
    let _guard = ALLOC_TEST.lock().unwrap();
    for shift in [4, 6, 12, 14, 16, 21] {
        let shards: std::collections::HashSet<_> = (0..REGISTRY.len())
            .map(|i| std::ptr::from_ref(registry_for(i << shift)))
            .collect();
        assert_eq!(shards.len(), REGISTRY.len(), "stride 2^{shift}");
    }
    // Keep the blocks live until all producers finish, then free each
    // group on a different thread. No address can be reused during checks.
    let groups = std::thread::scope(|scope| {
        let workers = [(); 4].map(|_| {
            scope.spawn(|| {
                let mut group = Vec::new();
                for n in 1..=64 {
                    let user = XMemAllocDefault(n * 64, 0) as usize;
                    assert_ne!(user, 0);
                    assert!(registry_for(user).lock().unwrap().contains_key(&user));
                    group.push(user);
                }
                group
            })
        });
        workers.map(|worker| worker.join().unwrap())
    });
    std::thread::scope(|scope| {
        for group in groups {
            scope.spawn(move || {
                for user in group {
                    XMemFreeDefault(user as *mut _, 0);
                    assert!(!registry_for(user).lock().unwrap().contains_key(&user));
                }
            });
        }
    });
}

#[test]
fn a_failed_registry_reserve_records_nothing() {
    let registry = Mutex::new(BlockMap::default());
    let layout = layout(1000, 0).expect("a plain block's layout");
    let failed = register_block(&registry, 42, Block::Heap(layout), |map| map.try_reserve(usize::MAX));
    assert!(!failed, "an impossible reserve fails");
    assert!(registry.lock().unwrap().is_empty(), "nothing is recorded on failure");
    let recorded = register_block(&registry, 42, Block::Heap(layout), |map| map.try_reserve(1));
    assert!(recorded);
    assert_eq!(registry.lock().unwrap().get(&42), Some(&Block::Heap(layout)));
}

#[test]
fn an_allocation_whose_registration_fails_is_null() {
    let block = alloc_default(1000, 0, |_| panic!("small block requested a slab"), |_, _| false);
    assert!(block.is_null());
}
