use super::*;

fn heap_desc(mb: u64) -> D3D12_HEAP_DESC {
    D3D12_HEAP_DESC {
        SizeInBytes: mb << 20,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: PAGE as u64,
        Flags: D3D12_HEAP_FLAG_NONE,
    }
}

#[test]
fn a_heap_serves_a_layout_a_little_smaller() {
    let has = heap_desc(1000);
    for (mb, expected) in [(1000, true), (999, true), (800, true), (799, false), (1001, false)] {
        assert_eq!(serves(&has, &heap_desc(mb)), expected, "{mb} MB");
    }
    assert!(!serves(&has, &D3D12_HEAP_DESC { Alignment: 4 << 20, ..heap_desc(1000) }));
    assert!(serves(&D3D12_HEAP_DESC { Alignment: 4 << 20, ..has }, &heap_desc(1000)));
    assert!(!serves(&has, &D3D12_HEAP_DESC { Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS, ..heap_desc(1000) }));
}

#[test]
fn a_replaced_layouts_heap_waits_for_its_last_member_and_its_submissions() {
    let late = HashMap::from([((17, 0), 7)]);
    let at = |submission| LetGo { calls: 0, submission };
    assert!(!let_go_by(7, at(Some(4)), &late, 4), "the title still has a member of it");
    assert!(let_go_by(8, at(Some(4)), &late, 4));
    assert!(!let_go_by(8, at(Some(5)), &late, 4), "a submission that may use it runs");
    assert!(!let_go_by(8, at(None), &late, 4), "one that may use it has not started");
}

const BASE: usize = 0x2_4000_0000;
const HALF: usize = 32 << 20;
const COLOUR: usize = 16 << 20;

/// A pool whose second half shows the pages of its first. `false`
/// without a device, or on a card with room for a copy each.
fn pool() -> bool {
    crate::regions::mapped_pages_from(|from, to, out| {
        out.extend((from..to).step_by(PAGE).map(|at| (at, [1, (at - BASE) % HALF])));
        true
    });
    crate::host::host().is_some() && crate::cardmem::share_pool()
}

/// The title takes a new pool, with an object of `desc` over the first
/// `bytes` of each half.
fn place_pool(object: usize, bytes: usize, desc: D3D12_RESOURCE_DESC) {
    crate::regions::reserved(BASE, 2 * HALF, 0x2040_2000, 0x23, 0x2404, false);
    for n in 0..2 {
        let at = BASE + n * HALF;
        member(object + n, at, at + bytes, desc, Box::default());
    }
}

fn place_buffers(object: usize) {
    place_pool(object, HALF, buffer_desc(HALF as u64));
}

fn heap_of(place: Where) -> ID3D12Heap {
    match place {
        Where::Placed(heap, _) | Where::Tiled(heap, _) => heap,
    }
}

fn heap() -> ID3D12Heap {
    heap_of(buffer_where(BASE, HALF as u64).expect("laid out"))
}

fn let_go_of(object: usize) {
    (0..2).for_each(|n| gone(object + n, BASE + n * HALF));
}

/// The title's next pool, as after a change of a setting, takes the heap
/// of the one it let go of, though a view slot (here: this test) still
/// holds what lay in it. While the title has a member of the old one, the
/// next gets a heap of its own.
#[test]
fn the_next_pool_takes_the_heap_of_the_one_before() {
    if crate::texevents::registry_tests::run_isolated(
        "card_memory::poolheap::spare_tests::the_next_pool_takes_the_heap_of_the_one_before",
    ) || !pool()
    {
        return;
    }
    place_buffers(10);
    let first = heap();
    let_go_of(10);
    place_buffers(20);
    let second = heap();
    assert_eq!(first, second, "both pools' heaps on the card at once");
    assert_eq!(heap(), second);

    gone(20, BASE);
    place_buffers(30);
    assert_ne!(heap(), second, "the title still has a member of the old pool");
}

/// Only a call queued by the time the title let go of the old pool can
/// use it.
#[test]
fn a_call_queued_since_does_not_keep_a_heap() {
    if crate::texevents::registry_tests::run_isolated("card_memory::poolheap::spare_tests::a_call_queued_since_does_not_keep_a_heap")
        || !crate::submitahead::on()
        || !pool()
    {
        return;
    }
    place_buffers(10);
    let first = heap();
    let_go_of(10);
    let (run, wait) = std::sync::mpsc::channel::<()>();
    crate::submitahead::push_call(move || _ = wait.recv());
    place_buffers(20);
    let second = heap();
    assert_eq!(first, second, "the call was queued after the title let go");

    let_go_of(20);
    place_buffers(30);
    let third = heap();
    assert_ne!(second, third, "the call was queued before");

    let_go_of(30);
    drop(run);
    while crate::submitahead::busy() {
        std::thread::yield_now();
    }
    place_buffers(40);
    assert_eq!(heap(), third, "it has run");
}

/// On a card past its target a layout that takes the heap of the one
/// before keeps what is isolated in it: it takes no new memory. One that
/// has to make its own shares, and so does the one that takes that heap.
#[test]
fn a_layout_in_the_heap_before_stays_isolated_on_a_full_card() {
    if crate::texevents::registry_tests::run_isolated(
        "card_memory::poolheap::spare_tests::a_layout_in_the_heap_before_stays_isolated_on_a_full_card",
    ) || !pool()
    {
        return;
    }
    let colour = D3D12_RESOURCE_DESC {
        Dimension: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 2048,
        Height: 2048,
        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT,
        Layout: Default::default(),
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..buffer_desc(1)
    };
    let place_colours = |object| place_pool(object, COLOUR, colour);
    let place = |n: usize| texture(BASE + n * HALF, &colour).expect("laid out").0;
    let heap = || heap_of(place(0));
    let isolated = || match (place(0), place(1)) {
        (Where::Placed(_, a), Where::Placed(_, b)) => a.abs_diff(b) >= COLOUR as u64,
        (Where::Tiled(_, a), Where::Tiled(_, b)) => a.iter().all(|tile| !b.contains(tile)),
        _ => false,
    };
    place_colours(10);
    let first = heap();
    if !isolated() {
        return; // No room on the card to begin with.
    }
    // Another program takes the card.
    crate::cardmem::ask(Some(1 << 20));
    let_go_of(10);
    place_colours(20);
    let second = heap();
    assert_eq!(first, second);
    assert!(isolated(), "in the memory it had before");

    gone(20, BASE);
    place_colours(30);
    let third = heap();
    assert_ne!(second, third, "the title still has a member of the old pool");
    assert!(!isolated(), "no room for more");

    let_go_of(30);
    place_colours(40);
    assert_eq!(heap(), third, "a heap beside one that something still holds");
    assert!(!isolated());
}
