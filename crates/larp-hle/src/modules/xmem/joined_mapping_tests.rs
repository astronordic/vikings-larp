use super::*;
use super::placeholder_tests::section;

#[test]
fn remap_wait_releases_table_and_retries_union_after_a_larger_view_arrives() {
    let table = Mutex::new(Physical::default());
    let slice = Slice { section: section(32), index: 0 };
    table.lock().unwrap().views.insert(PAGE, (3 * PAGE, slice.clone()));
    let mut waits = Vec::new();
    let span = Mutex::new(());
    assert!(remap(
        &table,
        |from, len| {
            let guard = span.try_lock().expect("previous guard released before retry");
            waits.push((from, len));
            let mut state = table.try_lock().expect("table unlocked while waiting");
            if waits.len() == 1 {
                state.views.clear();
                state.views.insert(3 * PAGE, (4 * PAGE, slice.clone()));
                state.views.insert(7 * PAGE, (PAGE, slice.clone()));
                state.revision += 1;
            }
            guard
        },
        |state| Some(Plan::new(state, 3 * PAGE, PAGE, true, 0)),
        |state, _| {
            assert!(span.try_lock().is_err());
            assert_eq!(state.views.len(), 2);
            Ok(())
        },
    ));
    assert_eq!(waits, [(PAGE, 3 * PAGE), (PAGE, 7 * PAGE)]);
}

#[test]
fn scatter_rechecks_a_changed_plan_and_skips_newly_shown_pages() {
    let table = Mutex::new(Physical::default());
    let section = section(2);
    let addresses = [PAGE as *mut c_void, (3 * PAGE) as *mut c_void];
    let request = Scatter { addresses: &addresses, pages: Some(&[16, 32]) };
    let mut waits = 0;
    assert!(request.map(&table, |from, len| {
        waits += 1;
        assert_eq!((from, len), (PAGE, 3 * PAGE));
        let mut state = table.try_lock().unwrap();
        for (index, at) in addresses.iter().enumerate() {
            let page = Page { section: section.clone(), place: Some(index) };
            state.pages.insert(16 * (index + 1), page);
            let slice = Slice { section: section.clone(), index };
            state.views.insert(*at as usize, (PAGE, slice));
        }
        state.revision += 1;
    }));
    assert_eq!(waits, 1);
    assert!(request.map(&table, |_, _| panic!("fully shown batch waited for readers")));
}

#[test]
fn scattered_clears_share_a_guard_but_distant_ranges_stay_independent() {
    let table = Mutex::new(Physical::default());
    let mut addresses: Vec<_> =
        (1..=200).rev().map(|i| (i * 2 * PAGE) as *mut c_void).collect();
    addresses.push((2 * SCATTER_WINDOW) as *mut c_void);
    let request = Scatter { addresses: &addresses, pages: None };
    let mut waits = Vec::new();
    assert!(request.map(&table, |from, len| waits.push((from, len))));
    assert_eq!(waits, [(2 * PAGE, 399 * PAGE), (2 * SCATTER_WINDOW, PAGE)]);
}

// Three old pages, two requested pages and three old pages. Simulate
// the views left by the first attempt, then record each repair in pages.
fn simulate(
    original: Result<(), u32>,
    existing: &[(usize, usize)],
    fail_restore: Option<usize>,
) -> Vec<(usize, usize)> {
    const BASE: usize = 11 * PAGE;
    const INDEX: usize = 17;
    let section = section(32);
    let fresh = (BASE + 3 * PAGE, BASE + 5 * PAGE);
    let mut physical = Physical::default();
    let mut attempts = Vec::new();
    let mut first = true;
    let result = map_lifted(
        &mut physical,
        BASE,
        8 * PAGE,
        Slice { section: Arc::clone(&section), index: INDEX },
        fresh,
        |physical, at, len, slice, new| {
            let page = (at - BASE) / PAGE;
            assert!(Arc::ptr_eq(&slice.section, &section));
            assert_eq!(slice.index, INDEX + page);
            if first {
                first = false;
                assert_eq!((at, len, new), (BASE, 8 * PAGE, fresh));
                for &(start, size) in existing {
                    let shown = Slice { section: Arc::clone(&section), index: INDEX + start };
                    physical.views.insert(BASE + start * PAGE, (size * PAGE, shown));
                }
                return original;
            }
            assert_eq!(new, (at, at), "recovery must never request fresh contents");
            assert!(len > 0 && len.is_multiple_of(PAGE));
            assert!(at + len <= fresh.0 || at >= fresh.1);
            assert!(physical.views.iter().all(|(&start, &(size, _))| {
                start + size <= at || start >= at + len
            }));
            attempts.push((page, len / PAGE));
            if fail_restore == Some(page) {
                return Err(ERROR_OUTOFMEMORY);
            }
            physical.views.insert(at, (len, slice));
            Ok(())
        },
    );
    assert!(!first);
    assert_eq!(result, original);
    for &(start, size) in existing {
        let (len, shown) = &physical.views[&(BASE + start * PAGE)];
        assert_eq!((*len, shown.index), (size * PAGE, INDEX + start));
    }
    attempts
}

#[test]
fn middle_failure_after_left_fallback_restores_right() {
    let left = [(0, 1), (1, 1), (2, 1)];
    assert_eq!(simulate(Err(ERROR_NOT_ENOUGH_MEMORY), &left, None), [(5, 3)]);
    let partial_request = [(0, 3), (3, 1)];
    assert_eq!(
        simulate(Err(ERROR_NOT_ENOUGH_MEMORY), &partial_request, None),
        [(5, 3)]
    );
}

#[test]
fn partial_neighbours_resume_at_the_missing_section_offset() {
    let failed = Err(ERROR_NOT_ENOUGH_MEMORY);
    assert_eq!(simulate(failed, &[(0, 1)], None), [(1, 2), (5, 3)]);
    // A later failure leaves the requested pages mapped too.
    assert_eq!(simulate(failed, &[(0, 3), (3, 2), (5, 1)], None), [(6, 2)]);
}

#[test]
fn recovery_preserves_views_inside_and_across_the_edges_of_a_gap() {
    let existing = [(1, 1), (3, 3), (7, 1)];
    assert_eq!(
        simulate(Err(ERROR_NOT_ENOUGH_MEMORY), &existing, None),
        [(0, 1), (2, 1), (6, 1)]
    );
}

#[test]
fn failed_commit_restores_both_neighbours_and_leaves_the_request_empty() {
    assert_eq!(simulate(Err(ERROR_COMMITMENT_LIMIT), &[], None), [(0, 3), (5, 3)]);
}

#[test]
fn a_failed_repair_keeps_the_original_error_and_still_attempts_the_other_side() {
    assert_eq!(simulate(Err(ERROR_COMMITMENT_LIMIT), &[], Some(0)), [(0, 3), (5, 3)]);
}

#[test]
fn successful_join_needs_no_repair() {
    assert!(simulate(Ok(()), &[(0, 8)], None).is_empty());
}
