//! A copy refreshed on another thread at each point of a change of mapping
//! where nothing keeps it out: what it guards there must neither hide a
//! later write of the title's nor leave a page read-only for good.

use std::cell::RefCell;

use super::placeholder_tests::{PAGES, placeholders_cut, section};
use super::*;

/// The points of a change where a refresh can come in.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Step {
    /// A view's guards are given up; the view is still mapped.
    Unmapping,
    /// The new view is mapped and committed; the GPU side knows nothing.
    Mapped,
    /// Its new part is told; the view itself is not yet.
    Telling,
}

type Hook = Box<dyn FnMut(Step, usize, usize)>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// The change of mapping on this thread is at `step` of the view
/// `[at, at + len)`.
pub(super) fn reach(step: Step, at: usize, len: usize) {
    HOOK.with_borrow_mut(|hook| {
        if let Some(hook) = hook {
            hook(step, at, len);
        }
    });
}

/// Sixteen placeholder pages of our own, with a change of mapping around
/// each action on them as the title's calls have.
struct Place {
    base: usize,
    physical: Physical,
}

impl Place {
    fn new() -> Self {
        let (base, physical) = placeholders_cut(&[], &[], None);
        Self { base, physical }
    }

    fn at(&self, page: usize) -> usize {
        self.base + page * PAGE
    }

    fn change(&mut self, act: impl FnOnce(&mut Physical, usize)) {
        let _changing = larp_gpu::title_memory_remapping(self.base, PAGES * PAGE);
        act(&mut self.physical, self.base);
    }

    /// [`Place::change`] with a refresh of pages `[from, to)` on another
    /// thread each time it reaches `step`; how often it did.
    fn change_racing(
        &mut self,
        step: Step,
        (from, to): (usize, usize),
        act: impl FnOnce(&mut Physical, usize),
    ) -> usize {
        let times = std::rc::Rc::new(std::cell::Cell::new(0));
        let (at, end) = (self.at(from), self.at(to));
        let count = times.clone();
        HOOK.set(Some(Box::new(move |reached, _, _| {
            if reached == step {
                count.set(count.get() + 1);
                std::thread::spawn(move || refresh(at, end - at)).join().unwrap();
            }
        })));
        self.change(act);
        HOOK.set(None);
        times.get()
    }

    /// Whether the title can write page `page` without a fault now.
    fn writable(&self, page: usize) -> bool {
        // SAFETY: a plain query of our own reservation.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        // SAFETY: a valid out pointer of the right size.
        let got = unsafe {
            VirtualQueryEx(
                GetCurrentProcess(),
                self.at(page) as *const c_void,
                &mut info,
                size_of::<MEMORY_BASIC_INFORMATION>(),
            )
        };
        got != 0 && info.Protect == PAGE_READWRITE
    }

    /// The title writes page `page`; whether the next refresh of page
    /// `asked` copies it.
    fn write_seen(&self, page: usize, asked: usize) -> bool {
        // SAFETY: a mapped view of ours, read-write or guarded (the guards'
        // handler then opens it).
        unsafe { (self.at(page) as *mut u32).write_volatile(0xabc) };
        !refresh(self.at(asked), PAGE).is_empty()
    }
}

impl Drop for Place {
    fn drop(&mut self) {
        HOOK.set(None);
        let _changing = larp_gpu::title_memory_remapping(self.base, PAGES * PAGE);
        larp_gpu::title_memory_view_again(self.base, PAGES * PAGE);
        let mut at = self.base;
        while at < self.base + PAGES * PAGE {
            // SAFETY: a plain query of our own reservation.
            let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer; then takes a view of ours away
            // whole (its pages can differ in protection), or releases a
            // placeholder of ours.
            unsafe {
                VirtualQueryEx(
                    GetCurrentProcess(),
                    at as *const c_void,
                    &mut info,
                    size_of::<MEMORY_BASIC_INFORMATION>(),
                );
                if info.Type == windows_sys::Win32::System::Memory::MEM_MAPPED {
                    let view = MEMORY_MAPPED_VIEW_ADDRESS { Value: info.AllocationBase };
                    UnmapViewOfFile2(GetCurrentProcess(), view, 0);
                } else if !info.AllocationBase.is_null() {
                    VirtualFree(info.AllocationBase, 0, MEM_RELEASE);
                }
            }
            at += info.RegionSize.max(PAGE);
        }
    }
}

/// A copy of view memory is refreshed: the pages it copies anew.
fn refresh(at: usize, len: usize) -> Vec<usize> {
    larp_gpu::title_memory_refreshed(at, len).expect("view memory")
}

fn show(physical: &mut Physical, at: usize, pages: usize, slice: Slice) {
    map(physical, at, pages * PAGE, slice, (at, at + pages * PAGE)).unwrap();
}

/// The unmapping clears the guards, a refresh guards the view again, the
/// view is replaced: its notes must not outlive it.
#[test]
fn a_guard_armed_on_a_view_about_to_be_joined_does_not_outlive_it() {
    let old = section(4);
    let slice = |index| Slice { section: old.clone(), index };
    let mut place = Place::new();
    place.change(|p, base| show(p, base, 1, slice(0)));
    let raced = place.change_racing(Step::Unmapping, (0, 1), |p, base| {
        map_joined(p, base + PAGE, PAGE, slice(1)).unwrap();
    });
    assert_eq!(raced, 1);
    assert_eq!(place.physical.views[&place.base].0, 2 * PAGE);
    assert!(place.write_seen(0, 0), "a write into the joined part went unseen");
}

/// The same for both parts that stay of a view that is cut, and for the
/// page that goes.
#[test]
fn a_guard_armed_on_a_view_about_to_be_cut_does_not_outlive_it() {
    let old = section(4);
    let slice = |index| Slice { section: old.clone(), index };
    let mut place = Place::new();
    place.change(|p, base| show(p, base, 3, slice(0)));
    let raced = place.change_racing(Step::Unmapping, (0, 3), |p, base| unmap(p, base + PAGE, PAGE));
    assert_eq!(raced, 1);
    for page in [0, 2] {
        assert!(place.write_seen(page, page), "a write into page {page} went unseen");
    }
    place.change(|p, base| show(p, base + PAGE, 1, slice(3)));
    assert!(place.write_seen(1, 1));
}

/// A refresh guards the new page before the GPU side is told of it: the
/// page must be left writable, or the title's first write is a fault no
/// handler takes.
#[test]
fn a_guard_armed_on_a_page_just_mapped_leaves_it_writable() {
    let old = section(4);
    let slice = |index| Slice { section: old.clone(), index };
    let mut place = Place::new();
    let raced = place.change_racing(Step::Mapped, (0, 3), |p, base| show(p, base, 3, slice(0)));
    assert_eq!(raced, 1);
    for page in 0..3 {
        assert!(place.writable(page), "page {page} is read-only with no guard noted");
        assert!(place.write_seen(page, page));
    }
    // One page that replaces another, joined to the view before it.
    let raced = place.change_racing(Step::Mapped, (2, 3), |p, base| {
        unmap(p, base + 2 * PAGE, PAGE);
        map_joined(p, base + 2 * PAGE, PAGE, slice(2)).unwrap();
    });
    // The part that stays of the cut view, then the joined view.
    assert_eq!(raced, 2);
    assert!(place.writable(2), "the replaced page is read-only with no guard noted");
    assert!(place.write_seen(2, 2));
}

/// A refresh guards a page before the view is told: the page's other
/// addresses are not known then, and are guarded at its next refresh.
#[test]
fn a_guard_armed_before_the_view_is_told_still_sees_writes_through_another_view() {
    let old = section(4);
    let slice = |index| Slice { section: old.clone(), index };
    let mut place = Place::new();
    place.change(|p, base| show(p, base + 8 * PAGE, 1, slice(0)));
    let raced = place.change_racing(Step::Telling, (0, 1), |p, base| show(p, base, 1, slice(0)));
    assert_eq!(raced, 1);
    for round in 0..2 {
        assert!(place.write_seen(8, 0), "write {round} through the other view went unseen");
    }
    // The part that stays of a view cut has the same gap.
    place.change(|p, base| {
        unmap(p, base, PAGE);
        show(p, base, 2, slice(0));
    });
    let raced = place.change_racing(Step::Telling, (0, 1), |p, base| unmap(p, base + PAGE, PAGE));
    assert_eq!(raced, 1);
    for round in 0..2 {
        assert!(place.write_seen(8, 0), "write {round} beside the cut went unseen");
    }
}
