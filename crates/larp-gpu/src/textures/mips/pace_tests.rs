use super::*;

const MB: u64 = 1 << 20;

fn upload(texture: usize, bytes: u64) -> Paced {
    Paced { textures: [texture, 0], handle: 0, bytes, must: false }
}

fn copy(from: usize, into: usize) -> Paced {
    Paced { textures: [into, from], handle: 0, bytes: 0, must: false }
}

fn shows(handle: u64, texture: usize) -> Paced {
    Paced { textures: [texture, 0], handle, bytes: 0, must: false }
}

fn must(mut p: Paced) -> Paced {
    p.must = true;
    p
}

#[test]
fn unpaced_publication_preserves_order_without_required_indices() {
    let mut pending = PendingOps::new();
    let changes = [7, 8].map(|handle| Op::Shows { handle, hosted: Hosted::for_compaction_test(0) });
    pending.extend(changes, false);
    assert_eq!(pending.required.capacity(), 0);
    assert!(matches!(drain(&mut pending, 0).as_slice(), [Op::Shows { handle: 7, .. }, Op::Shows { handle: 8, .. }]));
    assert!(pending.held.is_empty());
}

#[test]
fn fast_empty_drain_skips_idle_work_but_observes_registry_publication() {
    let queue = OpQueue::new();
    assert!(queue.take(true, || unreachable!()).is_empty());
    let checked = std::cell::Cell::new(false);
    assert!(queue.take(false, || { checked.set(true); 0 }).is_empty());
    assert!(checked.get());

    std::thread::scope(|scope| {
        let (published, ready) = mpsc::channel();
        let (resume, wait) = mpsc::channel();
        let producer = &queue;
        scope.spawn(move || {
            producer.publish(|queued| {
                published.send(()).unwrap();
                wait.recv().unwrap();
                queued.extend([Op::Shows { handle: 17, hosted: Hosted::for_compaction_test(0) }], false);
            });
        });
        ready.recv().unwrap();
        // Start the drain between publishing the handle and queuing its ops.
        // Dropping the callback also releases the publisher if the drain skips.
        let consumer = &queue;
        let ops = queue.take(true, move || {
            assert!(consumer.queued.try_lock().is_err());
            resume.send(()).unwrap();
            0
        });
        assert!(matches!(ops.as_slice(), [Op::Shows { handle: 17, .. }]));
    });
    assert!(queue.take(true, || unreachable!()).is_empty());
}

#[test]
fn fast_drain_sends_held_work_without_new_uploads() {
    let queue = OpQueue::new();
    queue.publish(|queued| {
        queued.held.push((Op::Shows { handle: 7, hosted: Hosted::for_compaction_test(0) }, 1));
    });
    assert!(matches!(queue.take(true, || MB).as_slice(), [Op::Shows { handle: 7, .. }]));
    assert!(queue.take(true, || unreachable!()).is_empty());
}

#[test]
fn under_the_budget_or_off_everything_goes() {
    let ops = [upload(1, 10 * MB), shows(100, 1), upload(2, 10 * MB), shows(200, 2)];
    assert_eq!(pace(&ops, 24 * MB), vec![true; 4]);
    assert_eq!(pace(&ops, 0), vec![true; 4]);
    let big = [upload(1, 100 * MB), upload(2, 100 * MB)];
    assert_eq!(pace(&big, 0), vec![true; 2], "a budget of 0 is the kill-switch");
}

#[test]
fn an_upload_and_its_exchange_are_held_or_sent_together() {
    // Texture 1's two reads and its exchange, then texture 2's.
    let ops = [upload(1, 12 * MB), upload(2, 12 * MB), upload(1, 12 * MB), shows(100, 1), upload(2, 4 * MB), shows(200, 2)];
    let go = pace(&ops, 24 * MB);
    // The oldest group goes (24 MB), the next is held whole.
    assert_eq!(go, vec![true, false, true, true, false, false]);
}

#[test]
fn copies_join_their_source_and_destination() {
    // 2 is made from 1's levels: 1's upload may not be held behind 2's copy.
    let ops = [upload(1, 20 * MB), shows(100, 1), upload(3, 20 * MB), copy(1, 2), upload(2, 1 * MB), shows(100, 2)];
    let go = pace(&ops, 24 * MB);
    assert_eq!(go[0], go[3], "the copy's source goes with its writes");
    assert_eq!(go[3], go[4]);
    assert_eq!(go, vec![true, true, false, true, true, true]);
}

#[test]
fn one_handles_exchanges_stay_in_order() {
    // Two textures for one handle: the handle joins them.
    let ops = [upload(1, 20 * MB), shows(7, 1), upload(2, 20 * MB), shows(7, 2), upload(3, 20 * MB), shows(8, 3)];
    let go = pace(&ops, 24 * MB);
    assert_eq!(go, vec![true, true, true, true, false, false]);
}

#[test]
fn groups_that_must_go_go_however_late_and_large() {
    let ops = [upload(1, 20 * MB), shows(1, 1), must(upload(2, 40 * MB)), must(shows(2, 2))];
    // The exposed texture's 40 MB fill the budget: the first group waits.
    assert_eq!(pace(&ops, 24 * MB), vec![false, false, true, true]);
    // An op that must go takes its whole group with it.
    let ops = [upload(1, 20 * MB), upload(3, 20 * MB), must(shows(1, 1))];
    assert_eq!(pace(&ops, 24 * MB), vec![true, false, true]);
}

#[test]
fn the_oldest_group_always_goes_and_free_groups_are_never_held() {
    let ops = [upload(1, 100 * MB), shows(1, 1), upload(2, 1 * MB), copy(5, 6), shows(3, 6)];
    assert_eq!(pace(&ops, 24 * MB), vec![true, true, false, true, true]);
}

#[test]
fn later_small_groups_fill_the_budget_left() {
    let ops = [upload(1, 20 * MB), upload(2, 20 * MB), upload(3, 4 * MB)];
    assert_eq!(pace(&ops, 24 * MB), vec![true, false, true]);
}

/// Whatever the queue, a texture's or a handle's ops are all sent or all
/// held, and every op that must go goes.
#[test]
fn groups_are_never_split() {
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut next = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for _ in 0..500 {
        let len = 1 + next(40) as usize;
        let ops: Vec<Paced> = (0..len)
            .map(|_| {
                let t = 1 + next(12) as usize;
                let mut p = match next(4) {
                    0 => copy(1 + next(12) as usize, t),
                    1 => shows(1 + next(6), t),
                    _ => upload(t, next(16) * MB),
                };
                p.must = next(10) == 0;
                p
            })
            .collect();
        let go = pace(&ops, 24 * MB);
        for (i, a) in ops.iter().enumerate() {
            if a.must {
                assert!(go[i]);
            }
            for (j, b) in ops.iter().enumerate() {
                let texture = a.textures.iter().any(|&t| t != 0 && b.textures.contains(&t));
                let handle = a.handle != 0 && a.handle == b.handle;
                if texture || handle {
                    assert_eq!(go[i], go[j], "ops {i} and {j} name something in common: {ops:?}");
                }
            }
        }
        // Progress: something with upload bytes goes when anything does.
        assert!(go.iter().zip(&ops).any(|(g, p)| *g && p.bytes > 0) || ops.iter().all(|p| p.bytes == 0) || go.iter().all(|g| *g));
    }
}

#[test]
fn first_visibility_beats_older_upgrades_even_before_its_exchange() {
    let key = [3, 0, 0, 0, 64, 0, 64, 0x10001, 28, 1, 0, 1, 0, 0];
    let shape = crate::texevents::handle_shape(&key, 0).unwrap();
    let old = Hosted::for_compaction_test(1);
    let shown = (2, shape, old.clone());
    assert!(!optional_upgrade(None, 0));
    assert!(!optional_upgrade(Some(&shown), 1));
    old.set_sent(1);
    assert!(!optional_upgrade(Some(&shown), 1));
    old.expose_for_test();
    assert!(optional_upgrade(Some(&shown), 1));
    assert!(!optional_upgrade(Some(&shown), 2));
    assert!(!optional_upgrade(Some(&shown), 3));

    let mut pending = PendingOps::new();
    let change = |handle| Op::Shows { handle, hosted: Hosted::for_compaction_test(handle) };
    pending.extend([change(1)], !optional_upgrade(Some(&shown), 1));
    pending.extend([change(2)], !optional_upgrade(None, 0));
    // Simulate one previously held op and a fresh first upload that
    // landed before its handle could publish Shows.
    let mut ops = [upload(3, MB), upload(1, MB), upload(2, 64 * MB)];
    pending.mark_required(&mut ops[1..]);
    assert!(pending.required.is_empty());
    assert_eq!(pace(&ops, 48 * MB), [false, false, true]);
}

/// G3 (VODKA v0.7.7 `c4a948a`): a loaded exchange pacing held back
/// keeps it and every later one out of the prefix [`sent`] publishes.
#[test]
fn a_held_loaded_exchange_bounds_the_taken_prefix() {
    let mut pending = PendingOps::new();
    let (a, b, c) = (Hosted::for_compaction_test(1), Hosted::for_compaction_test(2), Hosted::for_compaction_test(3));
    pending.loaded_show(10, &a);
    pending.loaded_show(20, &b);
    pending.loaded_show(30, &c);
    assert_eq!(pending.taken_prefix(), 3);
    // The second's Shows held: only the first counts as taken.
    pending.held.push((Op::Shows { handle: 20, hosted: b.clone() }, 0));
    assert_eq!(pending.taken_prefix(), 1);
    // A held Shows of another texture for the same handle is not that exchange.
    pending.held.clear();
    pending.held.push((Op::Shows { handle: 20, hosted: a.clone() }, 0));
    assert_eq!(pending.taken_prefix(), 3);
    // A non-loaded handle's held Shows does not bound the prefix.
    pending.held.push((Op::Shows { handle: 99, hosted: c.clone() }, 0));
    assert_eq!(pending.taken_prefix(), 3);
}

#[test]
fn tight_budget_sends_every_scratch_owner_and_its_dependencies() {
    for (tight, gpu) in [(true, true), (true, false), (false, true)] {
        let mut ops = [upload(1, 48 * MB), upload(2, 32 * MB), copy(2, 3), shows(4, 3)];
        ops[1].require_if_pinned(0, tight, gpu);
        let pinned = tight && gpu;
        assert_eq!(pace(&ops, 48 * MB), [!pinned, pinned, pinned, pinned]);
    }
}

#[test]
fn exposed_drained_or_long_held_textures_must_go() {
    let hidden = Hosted::for_compaction_test(0);
    let op = Op::Shows { handle: 0x10, hosted: hidden.clone() };
    let p = Paced::of(&op, 0, false);
    assert!(!p.must, "a texture nothing reads yet may wait");
    assert_eq!(p.handle, 0x10);
    assert_eq!(p.textures, [Arc::as_ptr(&hidden) as usize, 0]);
    assert!(Paced::of(&op, PACE_MOST_DRAINS, false).must, "no op waits more than {PACE_MOST_DRAINS} drains");
    let copy = Op::Copy { from: hidden.clone(), into: Hosted::for_compaction_test(0), subresources: vec![(0, 0)] };
    assert!(!Paced::of(&copy, 0, false).must, "reading a sent texture does not pin the copy");
    hidden.set_sent(1);
    assert!(Paced::of(&op, 0, false).must, "a texture a drain has sent may be read");
    let shown = Hosted::for_compaction_test(0);
    shown.expose_for_test();
    assert!(Paced::of(&Op::Shows { handle: 0x20, hosted: shown }, 0, false).must);
}

#[test]
fn budget_switch_and_footprint_bytes() {
    assert_eq!(budget_mb(None), 0);
    assert_eq!(budget_mb(Some("0")), 0);
    assert_eq!(budget_mb(Some(" off")), 0);
    assert_eq!(budget_mb(Some("48")), 48);
    assert_eq!(budget_mb(Some("junk")), PACE_BUDGET_MB);
    let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    f.Footprint.RowPitch = 1024;
    f.Footprint.Height = 256;
    f.Footprint.Depth = 1;
    f.Footprint.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R8G8B8A8_UNORM;
    assert_eq!(footprint_bytes(&f), 1024 * 256);
    f.Footprint.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC7_UNORM;
    assert_eq!(footprint_bytes(&f), 1024 * 64, "rows of 4x4 blocks");
    f.Footprint.Format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_BC1_UNORM;
    f.Footprint.Height = 2;
    assert_eq!(footprint_bytes(&f), 1024);
}
