use super::{AtomicPair, MouseOwner, mouse_owner, rect_inside, registered_raw_devices, share_latched, window_class};

#[test]
fn slow_camera_ticks_still_receive_recent_motion() {
    let motion = super::LookMotion::new();
    let mut last = 1_000_000;
    // Frame intervals reported in #824, followed by an ordinary frame.
    for interval in [103_700, 109_300, 105_700, 110_800, 131_200, 33_300] {
        let now = last + interval;
        motion.add(2, -3, last + 1_000);
        motion.add(-7, 9, now - 2_500);
        assert_eq!(motion.take(last, now), Some((-5, 6)));
        assert_eq!(motion.take(now, now + 1), Some((0, 0)));
        last = now;
    }
}

#[test]
fn stale_motion_and_camera_transitions_do_not_jump() {
    let motion = super::LookMotion::new();
    motion.add(10, 30, 1_000);
    motion.add(0, 0, 115_000); // button-only report cannot refresh motion
    assert_eq!(motion.take(500, 120_000), None);
    motion.add(-1, 2, 130_000);
    assert_eq!(motion.take(120_000, 135_000), Some((-1, 2)));

    // Motion during a long cutscene must not leak into the next camera.
    let resume = 135_000 + super::MINIGAME_LOCK_US;
    motion.add(30, -7, resume - 1);
    assert_eq!(motion.take(135_000, resume), None);
    motion.add(5, 6, resume + 1);
    motion.clear();
    assert_eq!(motion.take(resume, resume + 40_000), Some((0, 0)));
}

#[test]
fn mouse_owner_tells_ours_from_another_window_or_none() {
    use windows_sys::Win32::UI::Input::RAWINPUTDEVICE;
    let dev = |usage: u16, hwnd: usize| RAWINPUTDEVICE {
        usUsagePage: 0x01,
        usUsage: usage,
        dwFlags: 0,
        hwndTarget: hwnd as *mut std::ffi::c_void,
    };
    let ours = 0x1230 as *mut std::ffi::c_void;
    assert_eq!(mouse_owner(&[], ours), MouseOwner::Unregistered);
    // Another device class (the keyboard, usage 6) elsewhere does not matter.
    assert_eq!(mouse_owner(&[dev(0x06, 0x9990), dev(0x02, 0x1230)], ours), MouseOwner::Ours);
    assert_eq!(mouse_owner(&[dev(0x06, 0x1230)], ours), MouseOwner::Unregistered);
    assert_eq!(mouse_owner(&[dev(0x02, 0x4560)], ours), MouseOwner::Other(0x4560));
    assert_eq!(mouse_owner(&[dev(0x02, 0)], ours), MouseOwner::Other(0));
}

/// Raw-input registration is process-wide: the live tests take turns.
static RAW_INPUT_SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// A message-only window of a system class (destroy with `DestroyWindow`).
fn message_window() -> *mut std::ffi::c_void {
    use windows_sys::Win32::UI::WindowsAndMessaging::{CreateWindowExW, HWND_MESSAGE};
    let class: Vec<u16> = "STATIC\0".encode_utf16().collect();
    // SAFETY: a NUL-terminated system class name; no parent but the message root.
    let hwnd = unsafe {
        CreateWindowExW(
            0,
            class.as_ptr(),
            std::ptr::null(),
            0,
            0,
            0,
            0,
            0,
            HWND_MESSAGE,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null(),
        )
    };
    assert!(!hwnd.is_null());
    hwnd
}

/// Registers (or with `RIDEV_REMOVE` and no window, removes) the mouse.
fn register_mouse(hwnd: *mut std::ffi::c_void, flags: u32) -> bool {
    use windows_sys::Win32::UI::Input::{RAWINPUTDEVICE, RegisterRawInputDevices};
    let rid = RAWINPUTDEVICE { usUsagePage: 0x01, usUsage: 0x02, dwFlags: flags, hwndTarget: hwnd };
    // SAFETY: one entry, for a window of this process (or none to remove).
    unsafe { RegisterRawInputDevices(&rid, 1, size_of::<RAWINPUTDEVICE>() as u32) != 0 }
}

/// The real API, as the raw-input thread sees it: the last registration of
/// the mouse wins and the process's registration list names the new target.
#[test]
fn raw_mouse_registration_follows_the_last_window() {
    use windows_sys::Win32::UI::Input::{RIDEV_INPUTSINK, RIDEV_REMOVE};
    use windows_sys::Win32::UI::WindowsAndMessaging::DestroyWindow;
    let _serial = RAW_INPUT_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (ours, theirs) = (message_window(), message_window());
    assert!(register_mouse(ours, RIDEV_INPUTSINK));
    assert_eq!(mouse_owner(&registered_raw_devices().unwrap(), ours), MouseOwner::Ours);
    assert!(register_mouse(theirs, RIDEV_INPUTSINK));
    assert_eq!(mouse_owner(&registered_raw_devices().unwrap(), ours), MouseOwner::Other(theirs as usize));
    assert!(window_class(theirs as usize).eq_ignore_ascii_case("static"));
    assert!(register_mouse(std::ptr::null_mut(), RIDEV_REMOVE));
    assert_eq!(mouse_owner(&registered_raw_devices().unwrap(), ours), MouseOwner::Unregistered);
    // SAFETY: the windows made above, on this thread.
    unsafe {
        DestroyWindow(ours);
        DestroyWindow(theirs);
    }
}

#[test]
fn the_mouse_is_taken_back_from_the_game_window_and_from_a_window_that_closed() {
    use super::{OwnerAction, RAW_OWNER_RECLAIMS_MOST, ReclaimState};
    let (game, overlay, second) = (0x2000usize, 0x9000usize, 0xA000usize);
    let mut state = ReclaimState::default();

    // The overlay has the focus: wait, and that costs no reclaim.
    for _ in 0..2 {
        assert_eq!(state.step(&MouseOwner::Other(game), game, false, |_| true), OwnerAction::Wait);
    }
    assert_eq!(state.streak, 0);
    // Focused again: taken back, and forgotten once it stayed ours.
    assert_eq!(state.step(&MouseOwner::Other(game), game, true, |_| true), OwnerAction::Reclaim);
    assert_eq!(state.streak, 1);
    assert_eq!(state.step(&MouseOwner::Ours, game, true, |_| true), OwnerAction::Keep);
    assert_eq!(state.streak, 1);
    assert_eq!(state.step(&MouseOwner::Ours, game, true, |_| true), OwnerAction::Keep);
    assert_eq!(state.streak, 0);

    // A window that exists keeps the mouse, also when the game window
    // registered itself in the meantime.
    let open = |h: usize| h == overlay;
    assert_eq!(state.step(&MouseOwner::Other(overlay), game, true, open), OwnerAction::Wait);
    assert_eq!(state.parked_foreign, Some(overlay));
    assert_eq!(state.step(&MouseOwner::Other(game), game, true, open), OwnerAction::Wait);
    // It closed: back once the game has the focus.
    assert_eq!(state.step(&MouseOwner::Unregistered, game, false, |_| false), OwnerAction::Wait);
    assert_eq!(state.parked_foreign, Some(overlay));
    assert_eq!(state.step(&MouseOwner::Unregistered, game, true, |_| false), OwnerAction::Reclaim);
    assert_eq!(state.parked_foreign, None);
    assert_eq!(state.streak, 1);
    assert_eq!(state.step(&MouseOwner::Ours, game, true, |_| false), OwnerAction::Keep);
    assert_eq!(state.step(&MouseOwner::Ours, game, true, |_| false), OwnerAction::Keep);
    assert_eq!(state.streak, 0);
    // It closed and another one opened.
    assert_eq!(state.step(&MouseOwner::Other(overlay), game, true, open), OwnerAction::Wait);
    assert_eq!(state.step(&MouseOwner::Other(second), game, true, |h| h == second), OwnerAction::Wait);
    assert_eq!(state.parked_foreign, Some(second));
    assert_eq!(state.streak, 0);

    // An overlay that lets the mouse go and keeps its window open.
    let mut kept_open = ReclaimState::default();
    assert_eq!(kept_open.step(&MouseOwner::Other(overlay), game, true, |_| true), OwnerAction::Wait);
    assert_eq!(kept_open.step(&MouseOwner::Unregistered, game, false, |_| true), OwnerAction::Wait);
    assert_eq!(kept_open.step(&MouseOwner::Unregistered, game, true, |_| true), OwnerAction::Reclaim);
    assert_eq!(kept_open.streak, 1);

    // A component that takes it back every time gets it in the end.
    let mut contested = ReclaimState::default();
    for reclaims in 1..=RAW_OWNER_RECLAIMS_MOST {
        assert_eq!(contested.step(&MouseOwner::Other(game), game, true, |_| false), OwnerAction::Reclaim);
        assert_eq!(contested.streak, reclaims);
    }
    assert_eq!(contested.step(&MouseOwner::Other(game), game, true, |_| false), OwnerAction::Yield);

    // For good at once: no target window, no known game window (or the
    // switch off), and a registration removed on purpose.
    let mut fresh = ReclaimState::default();
    assert_eq!(fresh.step(&MouseOwner::Other(0), game, true, |_| true), OwnerAction::Yield);
    assert_eq!(fresh.step(&MouseOwner::Other(overlay), 0, true, |_| true), OwnerAction::Yield);
    assert_eq!(fresh.step(&MouseOwner::Other(game), 0, false, |_| true), OwnerAction::Yield);
    assert_eq!(fresh.step(&MouseOwner::Unregistered, game, true, |_| true), OwnerAction::Yield);
    assert_eq!(fresh.step(&MouseOwner::Unregistered, 0, true, |_| true), OwnerAction::Yield);
    assert_eq!(fresh.step(&MouseOwner::Ours, 0, false, |_| true), OwnerAction::Keep);
}

/// The same with Windows' own registrations and windows.
#[test]
fn the_raw_thread_check_waits_for_an_open_window_and_then_takes_the_mouse_back() {
    use std::sync::atomic::Ordering;
    use windows_sys::Win32::UI::Input::{RIDEV_INPUTSINK, RIDEV_REMOVE};
    use windows_sys::Win32::UI::WindowsAndMessaging::DestroyWindow;
    let _serial = RAW_INPUT_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    let (ours, game, overlay) = (message_window(), message_window(), message_window());
    let mut state = super::ReclaimState::default();
    let mut check = |focused| super::check_raw_mouse_owner_for(ours, game as usize, focused, &mut state);
    let owner = || mouse_owner(&registered_raw_devices().unwrap(), ours);
    let active = || super::RAW_THREAD_ACTIVE.load(Ordering::Acquire);

    assert!(super::register_raw_thread(ours));
    super::RAW_THREAD_ACTIVE.store(true, Ordering::Release);
    assert!(check(true) && active());

    // Moved to the game window: left there without the focus.
    assert!(register_mouse(game, 0));
    assert!(check(false) && !active());
    assert_eq!(owner(), MouseOwner::Other(game as usize));
    assert!(check(true) && active());
    assert_eq!(owner(), MouseOwner::Ours);

    // Moved to a window that is open, then to the game window beside it.
    assert!(register_mouse(overlay, RIDEV_INPUTSINK));
    assert!(check(true) && !active());
    assert_eq!(owner(), MouseOwner::Other(overlay as usize));
    assert!(register_mouse(game, 0));
    assert!(check(true) && !active());
    assert_eq!(owner(), MouseOwner::Other(game as usize));
    // SAFETY: made above, on this thread, as the others below.
    unsafe { DestroyWindow(overlay) };
    assert!(check(true) && active());
    assert_eq!(owner(), MouseOwner::Ours);

    // Moved away and given back by the other component itself.
    assert!(register_mouse(game, 0));
    assert!(check(false) && !active());
    assert!(super::register_raw_thread(ours));
    assert!(check(false) && active());

    // Taken away on purpose: the thread ends.
    assert!(register_mouse(std::ptr::null_mut(), RIDEV_REMOVE));
    assert!(!check(true));

    super::RAW_WINDOW.store(0, Ordering::Relaxed);
    super::RAW_THREAD_ACTIVE.store(false, Ordering::Release);
    unsafe {
        DestroyWindow(ours);
        DestroyWindow(game);
    }
}

/// End to end: the real `vodka-raw-mouse` thread notices a later
/// registration of the mouse and clears `RAW_THREAD_ACTIVE` so the game
/// window path can take over.
#[test]
fn raw_thread_hands_over_when_another_component_takes_the_mouse() {
    use std::sync::atomic::Ordering;
    use windows_sys::Win32::UI::Input::{RIDEV_INPUTSINK, RIDEV_REMOVE};
    use windows_sys::Win32::UI::WindowsAndMessaging::DestroyWindow;
    if !super::raw_thread_enabled() {
        return;
    }
    let _serial = RAW_INPUT_SERIAL.lock().unwrap_or_else(|e| e.into_inner());
    super::start_raw_input_thread();
    assert!(super::RAW_THREAD_ACTIVE.load(Ordering::Acquire), "raw-input thread did not start");
    let theirs = message_window();
    assert!(register_mouse(theirs, RIDEV_INPUTSINK));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while super::RAW_THREAD_ACTIVE.load(Ordering::Acquire) {
        assert!(std::time::Instant::now() < deadline, "raw-input thread kept RAW_THREAD_ACTIVE");
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
    // It did not take the mouse back.
    std::thread::sleep(std::time::Duration::from_millis(1500));
    assert_eq!(mouse_owner(&registered_raw_devices().unwrap(), theirs), MouseOwner::Ours);
    assert!(!super::RAW_THREAD_ACTIVE.load(Ordering::Acquire));
    assert!(register_mouse(std::ptr::null_mut(), RIDEV_REMOVE));
    // SAFETY: the window made above, on this thread.
    unsafe { DestroyWindow(theirs) };
}

#[test]
fn rect_inside_clips_partially_scrolled_rows_with_slack() {
    let clip = Some([100.0, 200.0, 400.0, 300.0]);
    assert!(rect_inside([100.0, 200.0, 400.0, 40.0], clip));
    assert!(rect_inside([99.0, 198.5, 401.5, 40.0], clip)); // within 2 px slack
    assert!(!rect_inside([100.0, 190.0, 400.0, 40.0], clip)); // clipped at top edge
    assert!(!rect_inside([100.0, 470.0, 400.0, 40.0], clip)); // clipped at bottom edge
    assert!(rect_inside([100.0, 190.0, 400.0, 40.0], None));
}

#[test]
fn atomic_pair_accumulates_and_drains_signed_deltas_without_carry_leak() {
    let pair = AtomicPair::new();
    assert_eq!(pair.take(), (0, 0));
    // Negative dx must not borrow from dy, and negative dy must preserve sign.
    pair.add(-12, 7);
    pair.add(-3, -20);
    pair.add(5, 1);
    assert_eq!(pair.take(), (-10, -12));
    assert_eq!(pair.take(), (0, 0));
    pair.add(42, -99);
    pair.clear();
    assert_eq!(pair.take(), (0, 0));
}

#[test]
fn share_latched_shares_across_blending_cameras_in_same_engine_tick() {
    // Same block never reuses latch (next frame of same camera drains fresh delta).
    assert!(!share_latched(0x1000, 0x1000, 10_000, 10_500, 500, 500));
    // Different block within 1.5 ms shares even without engine_ms.
    assert!(share_latched(0x1000, 0x2000, 10_000, 11_000, 0, 0));
    // Different block > 1.5 ms later in the SAME engine tick shares.
    assert!(share_latched(0x1000, 0x2000, 10_000, 18_000, 500, 500));
    // Different block in a NEW engine tick (> 1.5 ms later) drains fresh delta.
    assert!(!share_latched(0x1000, 0x2000, 10_000, 43_333, 500, 533));
    // Stale (> 50 ms) never shares even if engine clock paused.
    assert!(!share_latched(0x1000, 0x2000, 10_000, 70_000, 500, 500));
}

#[test]
fn tick_lock_is_locked_only_when_every_block_of_a_tick_is() {
    // 30 fps ticks (33.333 ms) with the engine clock in step: (µs, ms).
    let tick = |n: u64| (10_000 + n * 33_333, 500 + (n as u32) * 33);
    for live_first in [true, false] {
        let mut lock = super::TickLock::NEW;
        for n in 0..6 {
            let (us, ms) = tick(n);
            // A live block and an idle (locked) second one, both orders:
            // never locked, so the mouse stays on the look.
            let order = if live_first { [false, true] } else { [true, false] };
            for (k, block_locked) in order.into_iter().enumerate() {
                let at = us + 2_000 * k as u64;
                assert!(!lock.record(at, ms, block_locked), "tick {n}, live first {live_first}");
            }
        }
    }

    let mut lock = super::TickLock::NEW;
    let (us, ms) = tick(0);
    assert!(!lock.record(us, ms, false));
    // Only locked blocks from here on: known once their first tick ends.
    let (us, ms) = tick(1);
    assert!(!lock.record(us, ms, true));
    assert!(!lock.record(us + 3_000, ms, true));
    for n in 2..5 {
        let (us, ms) = tick(n);
        assert!(lock.record(us, ms, true));
        assert!(lock.record(us + 3_000, ms, true));
    }
    // A block that takes the mouse again unlocks at once, in its tick.
    let (us, ms) = tick(5);
    assert!(lock.record(us, ms, true));
    assert!(!lock.record(us + 3_000, ms, false));
    let (us, ms) = tick(6);
    assert!(!lock.record(us, ms, true));
}

#[test]
fn tick_lock_handles_missing_and_paused_engine_clocks() {
    let mut lock = super::TickLock::NEW;
    assert!(!lock.record(1, 0, false));
    assert!(!lock.record(1_499, 0, true));
    assert!(!lock.record(2_000, 0, true));
    assert!(lock.record(4_000, 0, true));
    assert!(!lock.record(6_000, 42, false));
    assert!(!lock.record(10_000, 42, true));
    assert!(!lock.record(56_000, 42, true));
    assert!(lock.record(106_000, 42, true));
}
