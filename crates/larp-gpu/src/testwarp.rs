//! The software device (WARP), for tests that ask nothing of a card.

use std::sync::{Mutex, MutexGuard};

/// Held by a test that submits work to it, over all it makes there. With two
/// at once it crashed now and then, in the submission or in a thread of its
/// own, and took the whole test program with it (d3d10warp.dll
/// 10.0.26100.10248).
pub(crate) fn turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}
