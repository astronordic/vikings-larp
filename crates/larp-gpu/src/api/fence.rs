//! Fences: a 64-bit value and the events waiting for it. Nothing runs on a
//! GPU yet, so only signals (the title's, later our queues') move one.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use crate::object::{self, FENCE, HRESULT, Iid, Object, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

#[cfg(feature = "diagnostics")]
pub mod waits;

pub(crate) const FENCE_IIDS: [Iid; 4] = [
    guid(
        0x0a753dcf,
        0xc4d8,
        0x4b91,
        [0xad, 0xf6, 0xbe, 0x5a, 0x60, 0xd9, 0x5a, 0x76],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// Per-thread 64-byte-aligned slot recording the `Fence` address currently in
/// an unlocked Win32 `SetEvent` section (`0` when idle). Each thread writes
/// only its own slot, avoiding cross-core cache-line contention on the fast
/// path while letting rare rewinds (`set(new < prev)`) drain in-flight signals
/// targeting the same fence.
#[repr(align(64))]
struct ThreadSlot {
    active_fence: AtomicUsize,
}

/// Global registry of live thread slots. Strict leaf lock (`waiters -> SIGNAL_SLOTS`).
static SIGNAL_SLOTS: Mutex<Vec<Arc<ThreadSlot>>> = Mutex::new(Vec::new());

struct ThreadSlotHandle(Arc<ThreadSlot>);

impl ThreadSlotHandle {
    fn new() -> Self {
        let slot = Arc::new(ThreadSlot {
            active_fence: AtomicUsize::new(0),
        });
        SIGNAL_SLOTS
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .push(Arc::clone(&slot));
        Self(slot)
    }
}

impl Drop for ThreadSlotHandle {
    fn drop(&mut self) {
        self.0.active_fence.store(0, Ordering::Release);
        let mut slots = SIGNAL_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        slots.retain(|s| !Arc::ptr_eq(s, &self.0));
    }
}

thread_local! {
    static SIGNAL_SLOT: ThreadSlotHandle = ThreadSlotHandle::new();
}

/// Runs `f` while this thread's private `ThreadSlot` pins `fence`.
/// Returns `None` if thread-local storage is already tearing down, in which
/// case callers fall back to signaling under `Fence::waiters`.
#[inline]
fn with_signal_guard<R>(fence: &Fence, f: impl FnOnce() -> R) -> Option<R> {
    struct Reset<'a> {
        slot: &'a ThreadSlot,
        prev: usize,
    }
    impl Drop for Reset<'_> {
        #[inline]
        fn drop(&mut self) {
            self.slot.active_fence.store(self.prev, Ordering::Release);
        }
    }

    let fence_addr = std::ptr::from_ref(fence) as usize;
    SIGNAL_SLOT
        .try_with(|handle| {
            let slot: &ThreadSlot = &handle.0;
            let prev = slot.active_fence.swap(fence_addr, Ordering::SeqCst);
            let _reset = Reset { slot, prev };
            f()
        })
        .ok()
}

/// Panic-safe guard advancing `Fence::rewind_seq` from odd back to even before
/// `Fence::waiters` is unlocked.
struct RewindClearGuard<'a>(&'a AtomicU64);

impl Drop for RewindClearGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_add(1, Ordering::Release);
    }
}

/// Waits for every thread currently executing an unlocked `SetEvent` section
/// for `fence` to finish before a rewind lowers `Fence::value`.
#[cold]
#[inline(never)]
fn drain_active_signals(fence: &Fence) {
    let fence_addr = std::ptr::from_ref(fence) as usize;
    let slots: Vec<Arc<ThreadSlot>> = {
        let guard = SIGNAL_SLOTS.lock().unwrap_or_else(|e| e.into_inner());
        guard.clone()
    };
    for slot in &slots {
        let mut spins = 0u32;
        while slot.active_fence.load(Ordering::SeqCst) == fence_addr {
            #[cfg(test)]
            test_hooks::on_rewind_drain_wait();
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }
}

#[repr(C)]
struct Fence {
    object: Object,
    /// Titles also read it straight from memory, at the fence's GPU
    /// address.
    value: AtomicU64,
    flags: u32,
    /// Even during normal monotonic operation; odd while a rare D3D12 fence
    /// rewind (`set(new < prev)`) is draining in-flight signals under
    /// `waiters`. Monotonic `set()` calls never write to this field.
    rewind_seq: AtomicU64,
    /// Events to set once the value reaches theirs (handles as integers).
    /// Also serializes value publication with waiter selection so D3D12
    /// fence rewinds cannot wake a waiter registered after a rewind.
    /// Strict leaf lock with respect to Win32 `SetEvent` (which runs unlocked
    /// unless TLS is already tearing down).
    waiters: Mutex<smallvec::SmallVec<[(u64, usize); 2]>>,
    /// Signalled whenever [`set`] publishes a new fence value so null-event
    /// blocking callers of `SetEventOnCompletion` wake without lost signals.
    changed: Condvar,
    /// The highest value a queue `Signal` of the title's asked this fence for
    /// ([`asked`]), lowered by a rewind. A null-event wait for a value at or
    /// below it is met by that signal's [`set`] (the relay sets it once the
    /// flights before it have landed), so it need not settle every flight.
    asked: AtomicU64,
}

fn fence<'a>(this: This) -> &'a Fence {
    // SAFETY: called from fence methods only.
    unsafe { &*this.cast::<Fence>() }
}

pub(crate) extern "system" fn create(
    _: This,
    initial: u64,
    flags: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    tracing::debug!(initial, flags, "fence: made");
    let fence = Box::new(Fence {
        object: Object::new(&FUNCTIONS),
        value: AtomicU64::new(initial),
        flags,
        rewind_seq: AtomicU64::new(0),
        waiters: Mutex::default(),
        changed: Condvar::new(),
        asked: AtomicU64::new(0),
    });
    object::hand_out(FENCE, fence, iid, &FENCE_IIDS, out)
}

fn set_event(event: usize) {
    // SAFETY: the title passed an event handle.
    unsafe { windows_sys::Win32::System::Threading::SetEvent(event as *mut c_void) };
}

type WakeAddress = unsafe extern "system" fn(*const c_void);
type WaitAddress = unsafe extern "system" fn(*const c_void, *const c_void, usize, u32) -> i32;

struct AddressWait {
    wake: Option<WakeAddress>,
    wait: Option<WaitAddress>,
}

fn address_wait() -> &'static AddressWait {
    use windows_sys::Win32::System::LibraryLoader::{GetModuleHandleW, GetProcAddress, LoadLibraryW};

    static API: std::sync::OnceLock<AddressWait> = std::sync::OnceLock::new();
    API.get_or_init(|| {
        let name = windows::core::w!("api-ms-win-core-synch-l1-2-0.dll");
        // SAFETY: NUL-terminated library and procedure names. A loaded
        // API set remains available for the life of the process.
        unsafe {
            let mut module = GetModuleHandleW(name.as_ptr());
            if module.is_null() {
                module = LoadLibraryW(name.as_ptr());
            }
            if module.is_null() {
                return AddressWait { wake: None, wait: None };
            }
            type Procedure = unsafe extern "system" fn() -> isize;
            AddressWait {
                wake: GetProcAddress(module, c"WakeByAddressAll".as_ptr().cast())
                    .map(|proc| std::mem::transmute::<Procedure, WakeAddress>(proc)),
                wait: GetProcAddress(module, c"WaitOnAddress".as_ptr().cast())
                    .map(|proc| std::mem::transmute::<Procedure, WaitAddress>(proc)),
            }
        }
    })
}

pub(crate) fn wake_address(addr: *const c_void) {
    if let Some(wake) = address_wait().wake {
        // SAFETY: the live address is a key for waking blocked threads.
        unsafe { wake(addr) };
    }
}

/// Wait for a value change, or the timeout if address waits are unavailable.
///
/// # Safety
///
/// `addr` and `cmp` must be valid, readable, and properly aligned for `size`
/// bytes for the full duration of the call, and `size` must be one of the
/// widths accepted by `WaitOnAddress` (1, 2, 4, or 8 bytes).
pub unsafe fn wait_on_address(addr: *const c_void, cmp: *const c_void, size: usize, timeout_ms: u32) -> bool {
    if let Some(wait) = address_wait().wait {
        // SAFETY: the caller passes live equally sized values.
        unsafe { wait(addr, cmp, size, timeout_ms) != 0 }
    } else {
        std::thread::sleep(std::time::Duration::from_millis(u64::from(timeout_ms)));
        false
    }
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        FENCE,
        iid,
        object::is(iid, &FENCE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Fence>(this)
}

/// Owned COM reference to a [`Fence`], preventing use-after-free when a queue
/// holds a `Wait` or `Signal` after the title releases its own reference (#3033).
pub(crate) struct FenceRef(usize);

impl FenceRef {
    pub(crate) fn retain(this: This) -> Self {
        object::add_ref(this);
        Self(this as usize)
    }

    pub(crate) fn as_this(&self) -> This {
        self.0 as This
    }

    pub(crate) fn addr(&self) -> usize {
        self.0
    }
}

impl Drop for FenceRef {
    fn drop(&mut self) {
        release(self.as_this());
    }
}
/// A queue of the title's was asked to signal `this` to `value`
/// (`crate::framewaits::signalled`, before the call may be held, sent ahead
/// or put behind flights): whatever happens to it, it reaches [`set`].
pub(crate) fn asked(this: This, value: u64) {
    fence(this).asked.fetch_max(value, Ordering::AcqRel);
}

/// Whether a queue signal asked for covers `value` (tests elsewhere).
#[cfg(test)]
pub(crate) fn covers(this: This, value: u64) -> bool {
    fence(this).signal_coming(value)
}

/// How long a null-event wait spins on the value before it settles or
/// sleeps: a readback whose copy is about to land costs no sleep and wake.
const NULL_EVENT_SPIN: std::time::Duration = std::time::Duration::from_micros(20);

/// How often a sleeping null-event wait looks again whether a queue signal
/// still covers its value ([`Fence::signal_coming`]); a rewind that dropped
/// it settles the flights as before.
const NULL_EVENT_SLICE: std::time::Duration = std::time::Duration::from_millis(2);

/// Spins with `PAUSE` until `ready` holds or `budget` has passed; whether
/// it held. Short card and fence waits end here without an OS wait (and
/// the timer quantum a waking thread can lose).
pub(crate) fn spin_until(mut ready: impl FnMut() -> bool, budget: std::time::Duration) -> bool {
    let start = std::time::Instant::now();
    loop {
        if ready() {
            return true;
        }
        if start.elapsed() >= budget {
            return false;
        }
        for _ in 0..32 {
            std::hint::spin_loop();
        }
    }
}

/// The title's call: the value.
extern "system" fn completed(this: This) -> u64 {
    let _zone = larp_tracy::zone_fine!("fence: completed value");
    fence(this).value.load(Ordering::Acquire)
}
/// The value, for the layer's own looks.
pub(crate) fn value(this: This) -> u64 {
    fence(this).value.load(Ordering::Acquire)
}
impl Fence {
    /// Whether the value is at least `value` with no rewind under way across
    /// the look.
    fn reached(&self, value: u64) -> bool {
        let seq0 = self.rewind_seq.load(Ordering::Acquire);
        (seq0 & 1) == 0
            && self.value.load(Ordering::Acquire) >= value
            && self.rewind_seq.load(Ordering::Acquire) == seq0
    }

    /// Whether a queue signal of the title's already covers `value`: its
    /// [`set`] wakes the waiter without anything else in the air settled.
    fn signal_coming(&self, value: u64) -> bool {
        self.asked.load(Ordering::Acquire) >= value
    }

    /// Blocks until `self.value` reaches at least `value` (`SetEventOnCompletion`
    /// with a null event handle). Uses the lock-free `rewind_seq` + `value` fast
    /// path when already reached and quiescent. A covering queue signal
    /// progresses independently on the submit worker and relay. Draining
    /// the worker here would also wait for unrelated calls queued after it.
    /// Keep the drain and settle for a value with no covering signal,
    /// including a signal invalidated by a rewind while asleep.
    /// Neither closure runs holding `self.waiters`; the wait is on
    /// `self.changed` under `self.waiters` so signals from [`set`] cannot be
    /// lost, in slices that look again whether the signal still covers it.
    fn wait_null_event_with(&self, value: u64, drain: impl FnOnce(), settle: impl FnOnce()) -> HRESULT {
        let seq0 = self.rewind_seq.load(Ordering::Acquire);
        if (seq0 & 1) == 0 && self.value.load(Ordering::Acquire) >= value {
            #[cfg(test)]
            test_hooks::after_fast_load();
            if self.rewind_seq.load(Ordering::Acquire) == seq0
                && self.value.load(Ordering::Acquire) >= value
            {
                return S_OK;
            }
        }
        // If a rewind was observed (odd `seq0` or `rewind_seq` changed across
        // the fast-path check), re-check under `waiters` before calling
        // `settle` so a rewind that still leaves `value` reached (e.g. `9 -> 3`
        // while waiting for `2`) returns `S_OK` without needlessly settling.
        if (seq0 & 1) != 0 || self.rewind_seq.load(Ordering::Acquire) != seq0 {
            let waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            if self.value.load(Ordering::Acquire) >= value {
                return S_OK;
            }
            drop(waiters);
        }
        if spin_until(|| self.reached(value), NULL_EVENT_SPIN) {
            return S_OK;
        }
        let mut drain = Some(drain);
        let mut settle = Some(settle);
        let mut settle_unless_coming = || {
            if self.signal_coming(value) || self.reached(value) {
                return;
            }
            if let Some(drain) = drain.take() {
                drain();
            }
            // A signal can be posted or land while the worker drains.
            if !self.reached(value) && !self.signal_coming(value)
                && let Some(settle) = settle.take()
            {
                settle();
            }
        };
        settle_unless_coming();
        #[cfg(feature = "diagnostics")]
        let mut timer = waits::NullEvent::new();
        let mut waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
        loop {
            let (guard, slept) = self
                .changed
                .wait_timeout_while(waiters, NULL_EVENT_SLICE, |_| {
                    let pending = self.value.load(Ordering::Acquire) < value;
                    #[cfg(feature = "diagnostics")]
                    timer.observe(pending);
                    pending
                })
                .unwrap_or_else(|e| e.into_inner());
            waiters = guard;
            if !slept.timed_out() {
                break;
            }
            if !self.signal_coming(value) {
                // A rewind lowered the signal that covered it: settle as a
                // wait no signal covers does, without holding `waiters`.
                drop(waiters);
                settle_unless_coming();
                waiters = self.waiters.lock().unwrap_or_else(|e| e.into_inner());
            }
        }
        drop(waiters);
        #[cfg(feature = "diagnostics")]
        timer.finish();
        S_OK
    }
}

extern "system" fn set_event_on_completion(this: This, value: u64, event: *mut c_void) -> HRESULT {
    let _zone = larp_tracy::zone!("fence: SetEventOnCompletion");
    let fence = fence(this);
    if event.is_null() {
        // With submissions sent to the card and not waited for
        // (`crate::host::late`) the signal may still be queued ahead or
        // behind flights. In either case the worker runs without a drain
        // and only the actual fence value can satisfy this wait.
        let late = crate::host::late();
        return fence.wait_null_event_with(
            value,
            || {
                if late {
                    crate::submitahead::drain(crate::submitahead::Drain::Fence);
                }
            },
            || {
                if late {
                    crate::host::settle_for_fence(|| fence.reached(value));
                }
            },
        );
    }
    // Lock-free fast path when no rewind is in progress and `fence.value` has
    // already reached `value`. Read-only pre-screen avoids touching TLS when
    // unreached; non-null events pin this thread's private `ThreadSlot` and
    // re-validate `rewind_seq` (`SeqCst`) + `value` (`Acquire`) before calling
    // `SetEvent`, so a concurrent rewind either drains our in-flight `SetEvent`
    // before lowering `value` or forces us onto the mutex slow path.
    let seq0 = fence.rewind_seq.load(Ordering::Acquire);
    if (seq0 & 1) == 0 && fence.value.load(Ordering::Acquire) >= value {
        #[cfg(test)]
        test_hooks::after_fast_load();
        let signaled = with_signal_guard(fence, || {
            let seq1 = fence.rewind_seq.load(Ordering::SeqCst);
            if (seq1 & 1) == 0 && fence.value.load(Ordering::Acquire) >= value {
                #[cfg(test)]
                test_hooks::before_fast_set_event();
                set_event(event as usize);
                true
            } else {
                false
            }
        });
        if signaled == Some(true) {
            return S_OK;
        }
    }
    let mut waiters = Some(fence.waiters.lock().unwrap_or_else(|e| e.into_inner()));
    if fence.value.load(Ordering::Acquire) >= value {
        let signaled_unlocked = with_signal_guard(fence, || {
            drop(waiters.take());
            set_event(event as usize);
        })
        .is_some();
        if !signaled_unlocked {
            // Thread-local storage is tearing down; `waiters` is still held.
            set_event(event as usize);
        }
        return S_OK;
    }
    waiters.as_mut().unwrap().push((value, event as usize));
    #[cfg(feature = "diagnostics")]
    crate::copystat::fence_asked(event as usize);
    S_OK
}
/// Moves the fence to `value` and sets the events that waited for it.
pub(crate) fn set(this: This, value: u64) {
    let fence = fence(this);
    let mut inline = [0usize; 8];
    let mut inline_len = 0usize;
    let mut overflow: Vec<usize> = Vec::new();
    {
        let mut waiters = Some(fence.waiters.lock().unwrap_or_else(|e| e.into_inner()));
        let prev = fence.value.load(Ordering::Relaxed);
        let clear_rewind = if value < prev {
            // Rewind (`new < prev`): bump `rewind_seq` to odd and drain every
            // in-flight unlocked `SetEvent` targeting this fence before
            // lowering `value`.
            fence.rewind_seq.fetch_add(1, Ordering::SeqCst);
            let guard = RewindClearGuard(&fence.rewind_seq);
            // A signal asked for before the rewind no longer says the value
            // will come: waits above it settle again.
            fence.asked.fetch_min(value, Ordering::AcqRel);
            drain_active_signals(fence);
            Some(guard)
        } else {
            None
        };
        // Publish `value` and select reached waiters under the same lock so a
        // concurrent D3D12 fence rewind can never let an older signal wake a
        // waiter registered after the rewind.
        fence.value.store(value, Ordering::Release);
        wake_address((&raw const fence.value).cast());
        {
            let list = waiters.as_mut().unwrap();
            if !list.is_empty() {
                list.retain(|&mut (wanted, event)| {
                    let reached = wanted <= value;
                    if reached {
                        if inline_len < inline.len() {
                            inline[inline_len] = event;
                            inline_len += 1;
                        } else {
                            overflow.push(event);
                        }
                    }
                    !reached
                });
            }
        }
        // Advance `rewind_seq` back to even while `waiters` is still held.
        drop(clear_rewind);
        if inline_len > 0 {
            let signaled_unlocked = with_signal_guard(fence, || {
                drop(waiters.take());
                #[cfg(test)]
                test_hooks::before_unlocked_set_signal();
                for &event in inline[..inline_len].iter().chain(overflow.iter()) {
                    set_event(event);
                }
            })
            .is_some();
            if !signaled_unlocked {
                // Thread-local storage is tearing down; `waiters` is still held.
                for &event in inline[..inline_len].iter().chain(overflow.iter()) {
                    set_event(event);
                }
            }
        }
        drop(waiters);
    }
    // Wake blocking null-event waiters and run post-signal hooks strictly after
    // `with_signal_guard` and `waiters` have both been released so no lock is
    // acquired while pinned.
    fence.changed.notify_all();
    crate::framewaits::reached(this as usize, value);
    #[cfg(feature = "diagnostics")]
    for &event in inline[..inline_len].iter().chain(overflow.iter()) {
        crate::copystat::fence_set(event);
    }
}
pub(crate) extern "system" fn signal(this: This, value: u64) -> HRESULT {
    set(this, value);
    // A queue may have waited for it: what it held runs now.
    crate::queue::release_held(false, crate::queue::Releaser::Fence);
    S_OK
}

extern "system" fn creation_flags(this: This) -> u32 {
    fence(this).flags
}
/// Where the value lives (GPU addresses are CPU addresses).
extern "system" fn gpu_address(this: This) -> u64 {
    (&raw const fence(this).value) as u64
}

/// IUnknown 3, object 4, device child 1, fence 3, fence 1 (2, a console
/// one among them).
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<FENCE, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = completed as *const (); // 0x40
    f[9] = set_event_on_completion as *const (); // 0x48
    f[10] = signal as *const (); // 0x50
    f[11] = creation_flags as *const (); // 0x58
    f[12] = gpu_address as *const (); // 0x60
    Table(f)
};

#[cfg(test)]
mod test_hooks {
    use std::cell::RefCell;
    use std::thread::LocalKey;

    type Hook = Box<dyn FnMut()>;

    thread_local! {
        static AFTER_FAST_LOAD: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_FAST_SET_EVENT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static ON_REWIND_DRAIN_WAIT: RefCell<Option<Hook>> = const { RefCell::new(None) };
        static BEFORE_UNLOCKED_SET_SIGNAL: RefCell<Option<Hook>> = const { RefCell::new(None) };
    }

    pub(super) struct ScopedHook(&'static LocalKey<RefCell<Option<Hook>>>);

    impl Drop for ScopedHook {
        fn drop(&mut self) {
            let _ = self.0.try_with(|cell| {
                *cell.borrow_mut() = None;
            });
        }
    }

    fn install(key: &'static LocalKey<RefCell<Option<Hook>>>, f: impl FnMut() + 'static) -> ScopedHook {
        key.with(|cell| {
            *cell.borrow_mut() = Some(Box::new(f));
        });
        ScopedHook(key)
    }

    fn fire(key: &'static LocalKey<RefCell<Option<Hook>>>) {
        let _ = key.try_with(|cell| {
            let hook = cell.borrow_mut().take();
            if let Some(mut f) = hook {
                f();
                let mut slot = cell.borrow_mut();
                if slot.is_none() {
                    *slot = Some(f);
                }
            }
        });
    }

    pub(super) fn on_after_fast_load(f: impl FnMut() + 'static) -> ScopedHook {
        install(&AFTER_FAST_LOAD, f)
    }
    pub(super) fn on_before_fast_set_event(f: impl FnMut() + 'static) -> ScopedHook {
        install(&BEFORE_FAST_SET_EVENT, f)
    }
    pub(super) fn on_drain_wait(f: impl FnMut() + 'static) -> ScopedHook {
        install(&ON_REWIND_DRAIN_WAIT, f)
    }
    pub(super) fn on_before_unlocked_set_signal(f: impl FnMut() + 'static) -> ScopedHook {
        install(&BEFORE_UNLOCKED_SET_SIGNAL, f)
    }

    pub(super) fn after_fast_load() {
        fire(&AFTER_FAST_LOAD);
    }
    pub(super) fn before_fast_set_event() {
        fire(&BEFORE_FAST_SET_EVENT);
    }
    pub(super) fn on_rewind_drain_wait() {
        fire(&ON_REWIND_DRAIN_WAIT);
    }
    pub(super) fn before_unlocked_set_signal() {
        fire(&BEFORE_UNLOCKED_SET_SIGNAL);
    }
}

#[cfg(test)]
mod tests;
