use super::*;

mod remap_sentinel;

/// A reservation of `PAGES` placeholder pages cut at `cuts` (pages from
/// its start), with the placeholders `known` (start and length in
/// pages) believed, and a view mapped in place of the placeholder that
/// starts at page `view`: its base and the beliefs.
pub(super) fn placeholders_cut(cuts: &[usize], known: &[(usize, usize)], view: Option<usize>) -> (usize, Physical) {
    // SAFETY: reserves a placeholder of our own.
    let base = unsafe {
        VirtualAlloc2(
            std::ptr::null_mut(),
            std::ptr::null(),
            PAGES * PAGE,
            MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS,
            std::ptr::null_mut(),
            0,
        )
    } as usize;
    assert_ne!(base, 0);
    let mut from = 0;
    for &cut in cuts {
        // SAFETY: splits `[from, cut)` out of the placeholder that is the reservation's rest.
        let split = unsafe {
            VirtualFree((base + from * PAGE) as *mut c_void, (cut - from) * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER)
        };
        assert_ne!(split, 0);
        if view == Some(from) {
            let len = (cut - from) * PAGE;
            // SAFETY: a section of our own, mapped in place of the
            // placeholder just split out; the view keeps the section.
            let mapped = unsafe {
                let section =
                    CreateFileMappingW(INVALID_HANDLE_VALUE, std::ptr::null(), PAGE_READWRITE | SEC_RESERVE, 0, len as u32, std::ptr::null());
                assert!(!section.is_null());
                let mapped = MapViewOfFile3(
                    section,
                    GetCurrentProcess(),
                    (base + from * PAGE) as *const c_void,
                    0,
                    len,
                    MEM_REPLACE_PLACEHOLDER,
                    PAGE_READWRITE,
                    std::ptr::null_mut(),
                    0,
                );
                windows_sys::Win32::Foundation::CloseHandle(section);
                mapped
            };
            assert_eq!(mapped.Value as usize, base + from * PAGE);
        }
        from = cut;
    }
    let mut physical = Physical::default();
    for &(at, len) in known {
        physical.placeholders.0.insert(base + at * PAGE, len * PAGE);
    }
    (base, physical)
}
pub(super) const PAGES: usize = 16;

/// The placeholders (and a view in place of one) the system has over the
/// reservation at `base` (start and length in pages), which are then
/// released.
fn placeholders_there(base: usize) -> Vec<(usize, usize)> {
    let (mut there, mut at) = (Vec::new(), base);
    while at < base + PAGES * PAGE {
        // SAFETY: a plain query of our own reservation.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let got = unsafe { VirtualQueryEx(GetCurrentProcess(), at as *const c_void, &mut info, size_of::<MEMORY_BASIC_INFORMATION>()) };
        assert_ne!(got, 0);
        assert_eq!(info.AllocationBase as usize, at, "a placeholder starts where the one before ends");
        there.push(((at - base) / PAGE, info.RegionSize / PAGE));
        // SAFETY: releases a placeholder of our own, or takes our view away.
        let released = unsafe {
            if info.Type == windows_sys::Win32::System::Memory::MEM_MAPPED {
                UnmapViewOfFile2(GetCurrentProcess(), MEMORY_MAPPED_VIEW_ADDRESS { Value: at as *mut c_void }, 0)
            } else {
                VirtualFree(at as *mut c_void, 0, MEM_RELEASE)
            }
        };
        assert_ne!(released, 0);
        at += info.RegionSize;
    }
    there
}

pub(super) fn section(pages: usize) -> Arc<Section> {
    use std::sync::atomic::AtomicU64;
    let size = pages * PAGE;
    // SAFETY: unnamed pagefile section, owned and closed by Section.
    let handle = unsafe {
        CreateFileMappingW(
            INVALID_HANDLE_VALUE,
            std::ptr::null(),
            PAGE_READWRITE | SEC_COMMIT,
            0,
            size as u32,
            std::ptr::null(),
        )
    };
    assert!(!handle.is_null());
    // SAFETY: this test owns the newly created mapping.
    let handle = unsafe { OwnedHandle::from_raw_handle(handle) };
    let committed = Box::new([AtomicU64::new(u64::MAX)]);
    Arc::new(Section(handle, committed, size, Mutex::default(), false))
}

#[test]
fn fallback_placement_skips_full_words_without_missing_holes() {
    let section = section(131);
    let mut places = Places::default();
    for i in (1..131).rev().filter(|&i| i != 127 && i != 129) {
        assert_eq!(section.take(&mut places, Some(i)), i);
    }
    assert_eq!(section.take(&mut places, None), 0);
    assert_eq!(section.take(&mut places, Some(3)), 127);
    assert_eq!(section.take(&mut places, Some(131)), 129);
}

#[test]
fn batch_places_preserve_offsets_duplicates_and_section_boundaries() {
    let mut state = Physical::default();
    let a = section(4);
    let b = section(2);
    for (id, section) in [(1, &a), (2, &a), (3, &b), (4, &a)] {
        state.pages.insert(id, Page { section: section.clone(), place: None });
    }
    state.place(&[1, 1, 2, 99, 3, 4], Some(1));
    assert_eq!([1, 2, 3, 4].map(|id| state.placed(id).unwrap().1), [1, 3, 0, 0]);
    state.place(&[4, 3, 2, 1], None);
    assert_eq!([1, 2, 3, 4].map(|id| state.placed(id).unwrap().1), [1, 3, 0, 0]);
}

#[test]
fn reservation_reuse_prunes_both_edges_and_preserves_adjacent_ranges() {
    let mut state = Physical::default();
    for (base, pages) in [(1, 1), (2, 3), (5, 1), (6, 2), (8, 2)] {
        state.insert_reservation(base * PAGE, pages * PAGE);
    }
    for page in [1, 2, 5, 7, 8] {
        state.placeholders.one(page * PAGE, PAGE);
    }
    state.insert_reservation(3 * PAGE, 4 * PAGE);
    // The end splits of both replaced reservations lay outside the
    // newly allocated range. Adjacent reservations remain intact.
    assert_eq!(state.placeholders.0.keys().copied().collect::<Vec<_>>(), [PAGE, 8 * PAGE]);
    assert_eq!(state.wanted(7 * PAGE), None);
    state.insert_reservation(3 * PAGE, 5 * PAGE);
    assert_eq!(state.reservations.len(), 3);
    assert_eq!(state.wanted(PAGE), Some(0));
    assert_eq!(state.wanted(2 * PAGE), None);
    assert_eq!(state.wanted(7 * PAGE), Some(4));
    assert_eq!(state.wanted(8 * PAGE), Some(0));
    assert!(!state.placeholders.starts(5 * PAGE));
    state.insert_reservation(3 * PAGE, PAGE);
    assert_eq!(state.wanted(4 * PAGE), None);
}

#[test]
fn successful_virtual_free_removes_reservation_and_cached_splits() {
    let (base, _) = placeholders_cut(&[], &[], None);
    let len = PAGES * PAGE;
    {
        let mut state = physical();
        state.insert_reservation(base, len);
        state.placeholders.one(base, len);
    }
    XMemFreeDefault(base as *mut c_void, ALLOC_32BIT);
    let state = physical();
    assert_eq!(state.wanted(base), None);
    assert!(!state.placeholders.starts(base));
}

#[test]
fn failed_virtual_free_preserves_reservation_metadata() {
    // MEM_RELEASE requires the allocation base. Simulate a stale record
    // for an interior address without touching any other allocation.
    let base = host_alloc(std::ptr::null_mut(), 2 * PAGE, MEM_RESERVE, PAGE_NOACCESS, 0, 0).unwrap();
    let interior = base as usize + PAGE;
    physical().insert_reservation(interior, PAGE);
    XMemFreeDefault(interior as *mut c_void, ALLOC_32BIT);
    let mut state = physical();
    let wanted = state.wanted(interior);
    state.remove_reservation(interior);
    drop(state);
    XMemFreeDefault(base, ALLOC_32BIT);
    assert_eq!(wanted, Some(0));
}

#[test]
fn shown_runs_check_offsets_across_views_and_stop_at_gaps() {
    let mut state = Physical::default();
    let section = section(5);
    for (index, number) in [1, 2, 3, 4, 5].into_iter().enumerate() {
        state.pages.insert(number, Page { section: section.clone(), place: Some(index) });
    }
    state.views.insert(PAGE, (3 * PAGE, Slice { section: section.clone(), index: 0 }));
    state.views.insert(4 * PAGE, (2 * PAGE, Slice { section, index: 3 }));
    assert!(shown_already(&state, 2 * PAGE, &[2, 3, 4, 5]));
    assert!(!shown_already(&state, 2 * PAGE, &[2, 3, 5, 4]));
    assert!(!shown_already(&state, 2 * PAGE, &[2, 3, 4, 6]));
    state.views.get_mut(&PAGE).unwrap().0 = 2 * PAGE;
    assert!(!shown_already(&state, 2 * PAGE, &[2, 3, 4, 5]));
}

#[test]
fn commitment_masks_cover_only_the_requested_pages() {
    for first in 0..128 {
        for count in 1..=130 {
            let mut expected = [0u64; 5];
            for page in first..first + count {
                expected[page / 64] |= 1 << (page % 64);
            }
            let mut actual = [0u64; 5];
            for (word, mask) in commit_masks(first, count) {
                assert_eq!(actual[word], 0);
                actual[word] = mask;
            }
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn fresh_placeholder_is_known_before_the_first_mapping() {
    let len = 3 * PAGE;
    let at = XMemVirtualAlloc(std::ptr::null_mut(), len, MEM_RESERVE | PAGES_64K, GRAPHICS, PAGE_NOACCESS);
    assert!(!at.is_null());
    let known = physical().placeholders.exact(at as usize, len);
    XMemFreeDefault(at, ALLOC_32BIT);
    assert!(known);
}

#[test]
fn lazy_by_default_with_explicit_eager_opt_out() {
    assert!(lazy_commit(None));
    assert!(lazy_commit(Some("1")));
    assert!(!lazy_commit(Some("0")));
    assert!(!lazy_commit(Some(" Off ")));
}

#[test]
fn eager_allocation_is_committed_whole_and_released_without_mapping() {
    let mut pages = [0; 2];
    let mut count = pages.len();
    assert_eq!(allocate_physical(0, &mut count, pages.as_mut_ptr(), false), 1);
    let section = physical().pages[&pages[0]].section.clone();
    assert!(!section.4);
    assert_eq!(section.1[0].load(Ordering::Acquire), u64::MAX);
    assert_eq!(XMemFreePhysicalPages(count, pages.as_ptr()), 1);
    assert_eq!(Arc::strong_count(&section), 1);
}

#[test]
fn reserved_pages_commit_on_first_mapping_and_survive_aliases_and_partial_free() {
    let (base, _) = placeholders_cut(&[], &[], None);
    let at = |i: usize| (base + i * PAGE) as *mut c_void;
    let mut pages = [0; 70];
    let mut count = pages.len();
    assert_eq!(allocate_physical(0, &mut count, pages.as_mut_ptr(), true), 1);
    let section = physical().pages[&pages[0]].section.clone();
    assert!(section.4);
    let bits = || section.1[0].load(Ordering::Acquire);
    assert_eq!(bits(), 0);
    let check = |i| {
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: query the mapping in our private reservation before dereferencing it.
        unsafe {
            assert_ne!(VirtualQueryEx(GetCurrentProcess(), at(i), &mut info, size_of::<MEMORY_BASIC_INFORMATION>()), 0);
        }
        assert_eq!(info.State, MEM_COMMIT);
        assert_eq!(info.Protect, PAGE_READWRITE);
        assert!(info.RegionSize >= PAGE);
    };
    assert_eq!(XMemMapPhysicalPages(at(0), 3, pages.as_ptr()), at(0));
    assert_eq!(bits(), 0b111);
    for i in 0..3 {
        check(i);
    }
    // SAFETY: committed views above, private to this test.
    unsafe { at(1).cast::<u64>().write(0x1234) };
    let aliases = [at(6), at(8)];
    assert_eq!(XMemMapPhysicalPagesScatter(aliases.as_ptr(), 2, [pages[1], pages[3]].as_ptr()), 1);
    assert_eq!(bits(), 0b1111);
    assert_eq!(section.1[1].load(Ordering::Acquire), 0);
    check(6);
    check(8);
    // SAFETY: aliases of the same committed section, accessed sequentially.
    unsafe {
        assert_eq!(at(6).cast::<u64>().read(), 0x1234);
        at(6).cast::<u64>().write(0x5678);
        assert_eq!(at(1).cast::<u64>().read(), 0x5678);
    }
    assert_eq!(XMemMapPhysicalPages(at(1), 1, std::ptr::null()), at(1));
    check(0);
    check(2);
    assert_eq!(XMemMapPhysicalPages(at(1), 1, pages[1..].as_ptr()), at(1));
    check(1);
    // SAFETY: a rejoined committed view of the same page.
    unsafe { assert_eq!(at(1).cast::<u64>().read(), 0x5678) };
    assert_eq!(XMemMapPhysicalPages(at(0), 3, std::ptr::null()), at(0));
    assert_eq!(XMemMapPhysicalPages(at(8), 1, std::ptr::null()), at(8));
    assert_eq!(XMemFreePhysicalPages(4, pages.as_ptr()), 1);
    assert!(physical().placed(pages[1]).is_none());
    check(6);
    // SAFETY: free retired the page number but this alias still owns its view.
    unsafe { assert_eq!(at(6).cast::<u64>().read(), 0x5678) };
    let weak = Arc::downgrade(&section);
    drop(section);
    assert_eq!(XMemFreePhysicalPages(count - 4, pages[4..].as_ptr()), 1);
    assert!(weak.upgrade().is_some());
    assert_eq!(XMemMapPhysicalPagesScatter(aliases.as_ptr(), 1, std::ptr::null()), 1);
    assert!(weak.upgrade().is_none());
    physical().placeholders.forget(base, PAGES * PAGE);
    placeholders_there(base);
}

#[test]
fn an_alias_target_mapped_whole_shows_what_it_shows_page_by_page() {
    // Two targets, the second after the first in memory. It takes pages
    // of the first again and leaves some out, as the title's placer does.
    let first: Vec<usize> = (40..60).collect();
    let second: Vec<usize> = (0..70).chain(200..260).chain(90..110).collect();
    let len = first.len() + second.len();
    let map = |target: &dyn Fn(usize, &[usize], &[usize])| {
        // SAFETY: reserves a placeholder of our own.
        let base = unsafe {
            VirtualAlloc2(
                std::ptr::null_mut(),
                std::ptr::null(),
                len * PAGE,
                MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS,
                std::ptr::null_mut(),
                0,
            )
        } as usize;
        assert_ne!(base, 0);
        let mut pages = vec![0; 260];
        let mut count = pages.len();
        assert_eq!(allocate_physical(0, &mut count, pages.as_mut_ptr(), true), 1);
        target(base, &first, &pages);
        target(base + first.len() * PAGE, &second, &pages);
        let mut shown = Vec::new();
        while !mapped_pages(base, base + len * PAGE, &mut shown) {
            std::thread::yield_now();
        }
        // SAFETY: a page of the first target and the same one in the second, both committed.
        unsafe {
            (base as *mut u64).write(0x1234);
            assert_eq!(((base + (first.len() + 40) * PAGE) as *const u64).read(), 0x1234);
        }
        assert!(physical().views.range(base..base + len * PAGE).all(|(_, (len, _))| *len <= VIEW_MOST));
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, len, std::ptr::null()) as usize, base);
        assert_eq!(XMemFreePhysicalPages(pages.len(), pages.as_ptr()), 1);
        let mut table = physical();
        assert!(join(&mut table, base, len * PAGE));
        table.placeholders.forget(base, len * PAGE);
        // SAFETY: releases the one placeholder of our own that is left.
        assert_ne!(unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) }, 0);
        shown.into_iter().map(|(at, [_, place])| ((at - base) / PAGE, place)).collect::<Vec<_>>()
    };
    let apart = map(&|at, indexes, pages| {
        for (i, &index) in indexes.iter().enumerate() {
            let at = (at + i * PAGE) as *mut c_void;
            assert_eq!(XMemMapPhysicalPages(at, 1, &pages[index]), at);
        }
    });
    assert_eq!(apart.len(), len);
    let whole = map(&|at, indexes, pages| {
        map_alias_target(at, indexes.len(), |i| pages[indexes[i]], |_, _| panic!("these can be mapped together"));
    });
    assert_eq!(whole, apart);
}

#[test]
fn an_alias_target_with_a_page_unknown_goes_page_by_page() {
    let (base, _) = placeholders_cut(&[], &[], None);
    let mut pages = [0; 3];
    let mut count = pages.len();
    assert_eq!(allocate_physical(0, &mut count, pages.as_mut_ptr(), true), 1);
    // No page has the number 1.
    let numbers = [pages[0], 1, pages[2]];
    let tried = std::cell::RefCell::new(Vec::new());
    map_alias_target(
        base,
        3,
        |i| numbers[i],
        |at, page| {
            let mapped = !XMemMapPhysicalPages(at as *mut c_void, 1, &page).is_null();
            tried.borrow_mut().push(((at - base) / PAGE, page, mapped));
        },
    );
    assert_eq!(*tried.borrow(), [(0, pages[0], true), (1, 1, false), (2, pages[2], true)]);
    assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 3, std::ptr::null()) as usize, base);
    assert_eq!(XMemFreePhysicalPages(3, pages.as_ptr()), 1);
    physical().placeholders.forget(base, PAGES * PAGE);
    placeholders_there(base);
}

#[test]
fn mixed_scatter_preserves_order_aliases_and_partial_failure() {
    let (base, mut state) = placeholders_cut(&[], &[], None);
    let section = section(4);
    for i in 0..4 {
        state.pages.insert((i + 1) * FRAMES, Page { section: section.clone(), place: Some(i) });
    }
    let table = Mutex::new(state);
    let at = |i: usize| (base + i * PAGE) as *mut c_void;
    let scatter = |addresses: &[*mut c_void], pages: &[usize]| {
        Scatter { addresses, pages: Some(pages) }.map(&table, larp_gpu::title_memory_remapping)
    };
    let [a, b, c, d] = [1, 2, 3, 4].map(|i| i * FRAMES);
    assert!(scatter(&[at(0), at(1), at(2), at(5)], &[a, b, c, b]));
    // SAFETY: committed views of our private section, no concurrent accesses.
    unsafe { at(1).cast::<u32>().write(0xabc) };
    // The final request for b must not be skipped based on the initial view.
    assert!(scatter(&[at(0), at(1), at(2), at(1)], &[a, d, 0, b]));
    {
        let state = table.lock().unwrap();
        assert!(shown_already(&state, base, &[a, b]));
        assert!(!shown_already(&state, base + 2 * PAGE, &[c]));
    }
    // SAFETY: both views of b remain mapped and committed.
    unsafe {
        assert_eq!(at(1).cast::<u32>().read(), 0xabc);
        assert_eq!(at(5).cast::<u32>().read(), 0xabc);
    }
    assert!(!scatter(&[at(3), at(5), at(0)], &[d, 999, 0]));
    let state = table.lock().unwrap();
    assert!(shown_already(&state, base + 3 * PAGE, &[d]));
    assert!(shown_already(&state, base, &[a]));
    assert!(!shown_already(&state, base + 5 * PAGE, &[b]));
    drop(state);
    let _changing = larp_gpu::title_memory_remapping(base, PAGES * PAGE);
    larp_gpu::title_memory_view_again(base, PAGES * PAGE);
    placeholders_there(base);
}

#[test]
fn failed_join_restores_only_missing_neighbour_pages() {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;

    struct Reservation(usize);
    impl Drop for Reservation {
        fn drop(&mut self) {
            // Forget all views before another test can reuse any address,
            // even on assertion failure. Release actual views and holes.
            larp_gpu::title_memory_view_again(self.0, PAGES * PAGE);
            let _ = placeholders_there(self.0);
        }
    }

    // Two old pages, two requested pages, three old pages. A separate
    // view blocks the first request page so fallback maps the left
    // neighbour page by page and stops before reaching the right one.
    let (base, mut physical) = placeholders_cut(&[2, 3, 4, 7], &[], None);
    let _changing = larp_gpu::title_memory_remapping(base, PAGES * PAGE);
    let _reservation = Reservation(base);
    let old = section(10);
    let blocker = section(1);
    let at = |page: usize| base + page * PAGE;
    let original = |page: usize| Slice { section: old.clone(), index: 3 + page };
    for (start, end, slice) in [
        (0, 2, original(0)),
        (2, 3, Slice { section: blocker.clone(), index: 0 }),
        (4, 7, original(4)),
    ] {
        map(&mut physical, at(start), at(end) - at(start), slice, (at(start), at(end))).unwrap();
        for page in start..end {
            // SAFETY: our newly mapped, committed, writable section.
            unsafe { (at(page) as *mut u8).write(0xa0 + page as u8) };
        }
    }

    assert_eq!(physical.views[&base].0, 2 * PAGE);
    assert_eq!(physical.views[&at(4)].0, 3 * PAGE);
    assert!(map_joined(&mut physical, at(2), 2 * PAGE, original(2)).is_err());
    assert_eq!(physical.views[&base].0, PAGE, "fallback split the original left view");
    for page in 0..7 {
        let address = at(page);
        let view = physical
            .views
            .range(..=address)
            .next_back()
            .filter(|(start, (len, _))| **start + len > address);
        let mut byte = 0u8;
        // SAFETY: Windows checks the source even if recovery left a hole.
        let read = unsafe {
            ReadProcessMemory(
                GetCurrentProcess(),
                address as *const _,
                (&raw mut byte).cast(),
                1,
                std::ptr::null_mut(),
            )
        };
        if page == 3 {
            assert!(view.is_none());
            assert_eq!(read, 0, "the remaining requested page must stay empty");
            continue;
        }
        let (&start, (_, shown)) = view.unwrap();
        let (section, index) = if page == 2 { (&blocker, 0) } else { (&old, 3 + page) };
        assert!(Arc::ptr_eq(&shown.section, section));
        assert_eq!(shown.index + (address - start) / PAGE, index);
        assert_ne!(read, 0, "page {page} is missing");
        assert_eq!(byte, 0xa0 + page as u8, "page {page} changed");
    }
}

/// `join` leaves what it left when it split both ends out every time
/// (`join_split` with nothing spared, which is the body it had): the same
/// answer, the same placeholders in the system and the same beliefs,
/// whether the ends are known, unknown or wrongly believed, and where
/// the range cannot be joined (it lies over a mapped view).
#[test]
fn a_join_that_spares_known_ends_leaves_what_both_splits_left() {
    type Case = (&'static str, &'static [usize], &'static [(usize, usize)], (usize, usize), Option<usize>);
    let cases: [Case; 10] = [
        ("a page joins the view lifted before it", &[2, 6], &[(2, 4)], (2, 5), None),
        ("a page joins the view lifted after it", &[7, 11], &[(7, 4)], (6, 5), None),
        ("a page between two views lifted", &[2, 6, 7, 10], &[(2, 4), (7, 3)], (2, 8), None),
        ("nothing known", &[], &[], (3, 5), None),
        ("pages taken away one by one", &[4, 5, 6, 7, 8], &[(4, 1), (5, 1), (6, 1), (7, 1)], (4, 4), None),
        ("a start wrongly believed", &[], &[(3, 2)], (3, 5), None),
        ("an end wrongly believed", &[2], &[(2, 6)], (2, 5), None),
        ("both ends wrongly believed", &[], &[(3, 2), (6, 2)], (3, 5), None),
        ("a view after the view lifted", &[2, 6, 8], &[(2, 4)], (2, 5), Some(6)),
        ("a view in a range with nothing known", &[4, 6], &[], (3, 5), Some(4)),
    ];
    for (what, cuts, known, (at, len), view) in cases {
        let after = |spare: bool| {
            let (base, mut physical) = placeholders_cut(cuts, known, view);
            let joined = if spare {
                join(&mut physical, base + at * PAGE, len * PAGE)
            } else {
                join_split(&mut physical, base + at * PAGE, len * PAGE, [false; 2])
            };
            let believed: Vec<(usize, usize)> =
                physical.placeholders.0.iter().map(|(&start, &len)| ((start - base) / PAGE, len / PAGE)).collect();
            (joined, placeholders_there(base), believed)
        };
        let (spared, both) = (after(true), after(false));
        assert_eq!(spared, both, "{what}");
        assert_eq!(spared.0, view.is_none(), "{what}");
        // Joined: one placeholder of exactly the range, and known to be.
        assert_eq!(spared.1.contains(&(at, len)), spared.0, "{what}: the system's, {:?}", spared.1);
        assert_eq!(spared.2.contains(&(at, len)), spared.0, "{what}: believed, {:?}", spared.2);
    }
}

/// What `Placeholders::starts` and `ends` say of the placeholders known.
#[test]
fn placeholders_known_to_start_and_end() {
    let mut known = Placeholders::default();
    known.one(4 * PAGE, 2 * PAGE);
    assert!(known.starts(4 * PAGE) && known.ends(6 * PAGE));
    assert!(!known.starts(5 * PAGE) && !known.starts(6 * PAGE));
    assert!(!known.ends(4 * PAGE) && !known.ends(5 * PAGE) && !known.ends(7 * PAGE));
    known.one(6 * PAGE, PAGE);
    assert!(known.starts(6 * PAGE) && known.ends(6 * PAGE) && known.ends(7 * PAGE));
}
