//! A placed texture's upload the host has no memory for: what the slots of the
//! texture show until a copy is sent, and what the drains do with the upload
//! (that part on the card: `crate::host::placed_drain_tests`).
//!
//! Adapted from LarpCity 98b6dca0a (gamingwithhomie and vanya890),
//! GPL-3.0-or-later.

use super::registry_tests::run_isolated;
use super::*;

/// A 2D texture, 256x256, one slice, one level, RGBA8, linear: its bytes lie in
/// title memory as they do in upload memory.
const KEY: [u32; 14] = [3, 0, 0, 0, 256, 0, 256, 0x1_0001, 28, 1, 0, 1, 0, 0];
pub(crate) const ROW: usize = 256 * 4;
pub(crate) const BYTES: usize = 256 * ROW;

/// While set, the host has no upload memory for this process: how often it was
/// asked for some. (Set only in a test's own process.)
static REFUSALS: Mutex<Option<u32>> = Mutex::new(None);

/// Whether the host refuses the upload memory it is asked for now.
pub(super) fn refused(arena: bool) -> bool {
    let mut refusals = lock(&REFUSALS);
    if let Some(n) = refusals.as_mut() {
        *n += u32::from(arena);
    }
    refusals.is_some()
}

/// The host has no upload memory from now on, or has it again; the drains ask
/// for it at once. How often it was asked meanwhile.
pub(crate) fn refuse_uploads(refuse: bool) -> u32 {
    SHORT_UNTIL.store(0, Relaxed);
    with_queue(|q| q.arena_refused = None);
    std::mem::replace(&mut *lock(&REFUSALS), refuse.then_some(0)).unwrap_or(0)
}

/// The upload memory made so far is gone: the next upload needs new. (Only when
/// nothing waits and the lists that copy from it have run.)
pub(crate) fn no_memory_left() {
    let old = with_queue(std::mem::take);
    assert!(old.uploads.is_empty(), "an upload waits");
}

thread_local! {
    /// What the submitting thread does while this one judges a texture: behind
    /// that many more of [`meanwhile`]'s calls.
    static MEANWHILE: std::cell::RefCell<Option<(u32, Arc<Hosted>)>> = const { std::cell::RefCell::new(None) };
}

/// [`Hosted::unfilled`] is between its two reads, or done with them.
pub(super) fn meanwhile() {
    let sent = MEANWHILE.with_borrow_mut(|m| match m {
        Some((0, _)) => m.take(),
        Some((more, _)) => {
            *more -= 1;
            None
        }
        None => None,
    });
    if let Some((_, hosted)) = sent {
        hosted.set_sent(1);
    }
}

/// The next judgement of a texture on this thread meets the drain that sends
/// the copy of `hosted`: between its two reads, or right after them.
fn sent_meanwhile(hosted: &Arc<Hosted>, after: bool) {
    MEANWHILE.set(Some((u32::from(after), hosted.clone())));
}

/// How many uploads wait for a drain.
pub(crate) fn waiting() -> usize {
    with_queue(|q| q.uploads.len())
}

/// The whole-level view of a texture of [`KEY`] placed at `address`.
pub(crate) fn view(address: u64) -> View {
    let mut desc = [0; 16];
    desc[..8].copy_from_slice(&[28, 4, 0x1688, 0, 0, 1, 0, 0]);
    (desc[10], desc[11]) = (address as u32, (address >> 32) as u32);
    View::Placed(false, KEY, desc)
}

/// The texture the registry has at `address`.
pub(crate) fn entry(address: u64) -> Option<Arc<Hosted>> {
    with_registry(|r| r.entries.get(&address).map(|e| e.hosted.clone()))
}

/// A texture an event placed at `address`, never drained.
fn place(address: u64) -> Arc<Hosted> {
    let shape = Arc::new(make_shape(&KEY, 0, false).expect("a plain texture has a layout"));
    let hosted = Arc::new(Hosted::described(Default::default(), KEY, NEW));
    hosted.enter();
    let entry = Entry {
        key: crate::resource::placed_desc_key(&KEY),
        first: 0,
        serial: SERIAL.fetch_add(1, Relaxed),
        kind: NEW,
        shape,
        hosted: hosted.clone(),
        hash: None,
        frame: 0,
        #[cfg(feature = "diagnostics")]
        chain: Default::default(),
    };
    if let Some(old) = with_registry(|r| r.entries.insert(address, entry)) {
        old.hosted.leave();
    }
    hosted
}

/// What a making of a slot does, as `HostHeap::make_from` goes by [`hold`]:
/// keeps what it shows (`Ok(None)`), shows a texture, or reads null.
fn make(slot: u64, key: u64, view: &View) -> Result<Option<Arc<Hosted>>, Miss> {
    match hold(slot, key, view, false) {
        Hold::Keep => Ok(None),
        Hold::Make(_, found) => match found.take() {
            Ok((hosted, _)) => Ok(Some(hosted)),
            Err(miss) => {
                unshown(slot);
                Err(miss)
            }
        },
    }
}

fn shows(made: &Result<Option<Arc<Hosted>>, Miss>, hosted: &Arc<Hosted>) -> bool {
    matches!(made, Ok(Some(shown)) if Arc::ptr_eq(shown, hosted))
}

/// The slot reads null and waits for the copy.
fn waits_null(slot: u64, key: u64, view: &View) -> bool {
    matches!(make(slot, key, view), Err(Miss::NotFilled)) && slots::get(slot) & (slots::HELD | slots::SHOWN) == slots::HELD
}

/// No slot shows a texture whose first copy could not be made: one that shows
/// the same texture at another residency keeps that, the others read null, and
/// all show it once a copy is sent.
#[test]
fn slots_wait_for_the_first_copy_of_a_texture_with_no_contents() {
    if run_isolated("textures::texevents::unfilled_tests::slots_wait_for_the_first_copy_of_a_texture_with_no_contents") {
        return;
    }
    const ADDRESS: u64 = 0x7e57_2200_0000;
    const OTHER: u64 = ADDRESS + 0x100_0000;
    let [empty, reused, own, next] = [0x7e57_2220u64, 0x7e57_2240, 0x7e57_2260, 0x7e57_2280];
    let (other, old) = (place(OTHER), place(ADDRESS));
    other.set_sent(1);
    old.set_sent(1);
    let view = view(ADDRESS);
    slot_writing(own, 1);
    assert!(shows(&make(own, 1, &view), &old));
    assert!(shows(&make(reused, 1, &self::view(OTHER)), &other));

    // The control: before its drain, slots are held on what they show, but for
    // one of another texture.
    let new = place(ADDRESS);
    slot_writing(own, 2);
    assert!(matches!(make(own, 2, &view), Ok(None)));
    assert!(matches!(make(empty, 2, &view), Ok(None)));
    assert!(shows(&make(reused, 2, &view), &new));

    new.drained();
    assert!(new.unfilled() && !new.copied_before_any_reader());
    assert_eq!(slots_unfilled(&[(ADDRESS, new.clone())]), [reused]);
    assert!(waits_null(reused, 2, &view));
    assert!(waits_null(next, 2, &view));
    assert!(matches!(lookup(&view), Err(Miss::NotFilled)), "nor does a list's own view");
    assert!(matches!(make(own, 2, &view), Ok(None)), "kept on the residency before");
    let still = with_registry(|r| r.by_address[&ADDRESS].iter().any(|(s, h)| *s == own && Arc::ptr_eq(h, &old)));
    assert!(still);
    assert!(matches!(make(reused, 2, &view), Ok(None)), "null until then");
    assert!(due().is_empty());

    new.set_sent(1);
    assert_eq!(due(), [empty, reused, own, next]);
    for slot in [empty, reused, own, next] {
        assert!(shows(&make(slot, 2, &view), &new), "{slot:#x}");
        assert_eq!(slots::get(slot) & slots::HELD, 0);
    }
    assert!(lookup(&view).is_ok());
}

/// A slot held on a texture until the copy of a newer one does not stay on it
/// if that texture turns out to have no contents; nor does one whose texture
/// was released before its copy.
#[test]
fn a_slot_does_not_stay_on_a_texture_with_no_contents() {
    if run_isolated("textures::texevents::unfilled_tests::a_slot_does_not_stay_on_a_texture_with_no_contents") {
        return;
    }
    const ADDRESS: u64 = 0x7e57_2400_0000;
    const OTHER: u64 = ADDRESS + 0x100_0000;
    let [slot, released, filled] = [0x7e57_2420u64, 0x7e57_2440, 0x7e57_2460];
    let other = place(OTHER);
    other.set_sent(1);
    let (view, others) = (view(ADDRESS), view(OTHER));
    for slot in [slot, released, filled] {
        assert!(shows(&make(slot, 1, &others), &other));
    }
    let first = place(ADDRESS);
    assert!(shows(&make(slot, 2, &view), &first));
    let second = place(ADDRESS);
    slot_writing(slot, 3);
    assert!(matches!(make(slot, 3, &view), Ok(None)), "held on the first");
    first.drained();
    assert_eq!(slots_unfilled(&[(ADDRESS, first)]), [slot]);
    assert!(waits_null(slot, 3, &view));
    second.set_sent(1);
    assert_eq!(due(), [slot]);
    assert!(shows(&make(slot, 3, &view), &second));

    let third = place(ADDRESS);
    assert!(shows(&make(released, 2, &view), &third));
    assert_eq!(release(ADDRESS, BYTES as u64, RELEASES), 1);
    assert_eq!(release(OTHER, BYTES as u64, RELEASES), 1);
    third.drained();
    assert_eq!(slots_unfilled(&[(ADDRESS, third)]), [released]);
    assert!(matches!(make(released, 2, &view), Err(Miss::NoEntry)));
    assert!(matches!(make(filled, 1, &others), Ok(None)), "a texture with contents still lingers");
}

/// A drain sends a texture's copy while another thread makes a view of it: the
/// texture has contents, whichever of the drain's two writes that thread sees.
#[test]
fn a_texture_sent_while_it_is_judged_is_not_one_with_no_contents() {
    if run_isolated("textures::texevents::unfilled_tests::a_texture_sent_while_it_is_judged_is_not_one_with_no_contents") {
        return;
    }
    const ADDRESS: u64 = 0x7e57_2600_0000;
    let view = view(ADDRESS);
    let staged = place(ADDRESS);
    sent_meanwhile(&staged, false);
    assert!(lookup(&view).is_ok(), "a list's own view");
    let shown = place(ADDRESS);
    sent_meanwhile(&shown, false);
    assert!(shows(&make(0x7e57_2620, 1, &view), &shown), "a slot");
}

/// A drain sends the copy a texture waited for while another thread makes a
/// slot of it, found to have no contents a moment before: the slot waits for
/// the next drain, and does not read null until the title writes it again.
#[test]
fn a_slot_made_while_the_late_copy_is_sent_does_not_stay_null() {
    if run_isolated("textures::texevents::unfilled_tests::a_slot_made_while_the_late_copy_is_sent_does_not_stay_null") {
        return;
    }
    const ADDRESS: u64 = 0x7e57_2800_0000;
    const OTHER: u64 = ADDRESS + 0x100_0000;
    let [reused, own] = [0x7e57_2820u64, 0x7e57_2840];
    let (other, old) = (place(OTHER), place(ADDRESS));
    other.set_sent(1);
    old.set_sent(1);
    let view = view(ADDRESS);
    assert!(shows(&make(reused, 1, &self::view(OTHER)), &other));
    slot_writing(own, 1);
    assert!(shows(&make(own, 1, &view), &old));

    let new = place(ADDRESS);
    new.drained();
    sent_meanwhile(&new, true);
    assert!(waits_null(reused, 2, &view));
    assert_eq!(due(), [reused]);
    assert!(shows(&make(reused, 2, &view), &new));

    let newer = place(ADDRESS);
    newer.drained();
    slot_writing(own, 2);
    sent_meanwhile(&newer, true);
    assert!(matches!(make(own, 2, &view), Ok(None)), "kept on the residency before");
    assert_eq!(due(), [own]);
    assert!(shows(&make(own, 2, &view), &newer));
}
