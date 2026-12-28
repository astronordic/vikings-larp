use super::*;

fn table() -> PoolFull {
    TABLE
}

#[test]
fn pool_full_can_be_disabled() {
    assert!(enabled(None));
    assert!(enabled(Some("on")));
    for off in ["0", " Off ", "no", "false", ""] {
        assert!(!enabled(Some(off)));
    }
}

#[test]
fn the_empty_takes_said_are_the_powers_of_two() {
    let said_at: Vec<u64> = (1..=100).filter(|&n| said(n)).collect();
    assert_eq!(said_at, [1, 2, 4, 8, 16, 32, 64]);
    assert!(!said(0));
}

#[test]
fn why_tells_a_full_pool_from_an_unbacked_one() {
    let h = Header {
        storage: 0x1000,
        count: 8,
        in_use: 8,
        head: 0x1_FFFE,
    };
    assert_eq!(
        Why::of(h, 0x1_FFFE),
        Some(Why::Full {
            count: 8,
            in_use: 8
        })
    );
    assert_eq!(
        Why::of(Header { storage: 0, ..h }, 0x1_FFFE),
        Some(Why::Unbacked { count: 8 })
    );
    assert_eq!(Why::of(Header { head: 3, ..h }, 0x1_FFFE), None);
    assert!(
        Why::Full {
            count: 8,
            in_use: 8
        }
        .text()
        .contains("8 in use of 8")
    );
}

#[test]
fn header_reads_the_pool_the_global_points_at() {
    let p = table();
    let mut pool = [0u64; 8];
    pool[0] = 0xABC0;
    pool[1] = 0x0000_0010_0000_0130;
    pool[2] = 7;
    pool[4] = 0x0004_0000_0001_FFFE;
    let global = pool.as_mut_ptr() as usize;
    let none = 0usize;
    let got = unsafe { header(&global as *const usize as usize, &p) };
    assert_eq!(
        got,
        Some(Header {
            storage: 0xABC0,
            count: 0x10,
            in_use: 7,
            head: 0x1_FFFE
        })
    );
    assert_eq!(unsafe { header(&none as *const usize as usize, &p) }, None);
}

#[test]
fn retail_bytes_place_both_in_order_and_publish_first() {
    let p = table();
    let steps = std::cell::RefCell::new(Vec::new());
    let placed = place(
        p.take.entry,
        p.trap.old,
        &p,
        || steps.borrow_mut().push("publish"),
        || {
            steps.borrow_mut().push("trap");
            Ok(())
        },
        || {
            steps.borrow_mut().push("detour");
            Ok(())
        },
    );
    assert_eq!(placed, Placed::TrapAndCount);
    assert_eq!(*steps.borrow(), ["publish", "trap", "detour"]);
}

#[test]
fn other_bytes_at_either_site_place_nothing() {
    let p = table();
    let mut take = p.take.entry.to_vec();
    take[0] ^= 1;
    let mut trap = p.trap.old.to_vec();
    trap[2] = 0x90;
    let already = p.trap.new;
    for (take_bytes, trap_bytes) in [
        (&take[..], p.trap.old),
        (p.take.entry, &trap[..]),
        (p.take.entry, already),
    ] {
        let steps = std::cell::RefCell::new(Vec::<&str>::new());
        let placed = place(
            take_bytes,
            trap_bytes,
            &p,
            || steps.borrow_mut().push("publish"),
            || {
                steps.borrow_mut().push("trap");
                Ok(())
            },
            || {
                steps.borrow_mut().push("detour");
                Ok(())
            },
        );
        assert!(matches!(placed, Placed::Nothing(_)), "{placed:?}");
        assert!(steps.borrow().is_empty());
    }
}

#[test]
fn a_failed_detour_keeps_the_turned_trap_and_a_failed_turn_stops_there() {
    let p = table();
    let placed = place(
        p.take.entry,
        p.trap.old,
        &p,
        || {},
        || Ok(()),
        || Err("no room".into()),
    );
    assert!(
        matches!(placed, Placed::TrapOnly(ref why) if why.contains("no room")),
        "{placed:?}"
    );
    let detoured = std::cell::Cell::new(false);
    let placed = place(
        p.take.entry,
        p.trap.old,
        &p,
        || {},
        || Err("protect".into()),
        || {
            detoured.set(true);
            Ok(())
        },
    );
    assert!(
        matches!(placed, Placed::Nothing(ref why) if why.contains("protect")),
        "{placed:?}"
    );
    assert!(!detoured.get());
}

mod run;
