//! A bound on the list of objects the title's visibility code fills each
//! frame. The list holds as many as the console needs. Its two appenders bump
//! the end with `lock xadd` and never compare it, and the end itself lies
//! right after the last entry: a frame that picks too many objects overwrites
//! it with an object pointer, and the sort that follows walks out of the list
//! and crashes. The bulk appender also claims a batch record in a table beside
//! it, and spins for good once that table is full.
//!
//! In front of both appenders, a hook compares the end and the count of
//! batches with a limit a little under the capacity. Under it the title's
//! own function runs; at it the append is left out for this frame, so the
//! objects past the limit are not drawn.
//!
//! The compare and the append are two steps, so threads that compared
//! together may all append: the room kept past the limit is for them.
//!
//! An append left out returns nothing, as the appenders do. The one for one
//! object (title+0x25E_6310) is called at +0x25E_6271 and +0x25E_62CA, and
//! both go on to a call of +0x4EF_D450, which sets RAX before it reads it.
//! The bulk one (+0x4F2_AAD0) does not set RAX for an empty batch. Its only
//! call is at +0x4F2_AA90, in a function that returns right after it, and
//! that one's only call, at +0x23E_01A9, is followed by `mov al, 1`. No
//! other call, jump or pointer to any of them is in the image. What else an
//! append left out skips is the object's flag for being picked this frame
//! (bit 1 of its byte +0x33), which is then rightly clear.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use larp_game::hooks::{Function, InstanceList};
use larp_loader::DetourError;

const SWITCH: &str = "LARP_INSTANCE_LIST_GUARD";

/// Threads that may append between one's compare and its append.
const THREADS: usize = 8;

/// The addresses and limits the hooks read, written before they are placed.
static END_AT: AtomicUsize = AtomicUsize::new(0);
static END_LIMIT: AtomicUsize = AtomicUsize::new(0);
static BATCHES_AT: AtomicUsize = AtomicUsize::new(0);
static BATCH_LIMIT: AtomicUsize = AtomicUsize::new(0);
/// The appenders as they were.
static ONE: AtomicUsize = AtomicUsize::new(0);
static MANY: AtomicUsize = AtomicUsize::new(0);

static REFUSED: AtomicU64 = AtomicU64::new(0);

/// The first address the end may not have reached for an append to go on, and
/// the count of batches likewise.
fn limits(list: &InstanceList, base: usize) -> Option<(usize, usize)> {
    let room = THREADS.checked_mul(list.most_at_once)?.checked_mul(list.entry)?;
    let end = list.end_at.checked_sub(room).filter(|&end| end > list.first)?;
    Some((base.checked_add(end)?, list.batches.checked_sub(THREADS).filter(|&n| n > 0)?))
}

/// Places the guard in the image of `size` bytes at `base`.
///
/// # Safety
/// The image is mapped and no title thread runs yet.
pub(crate) unsafe fn install(hash: &str, base: usize, size: usize) {
    const WITHOUT: &str = "a frame with too many objects may crash the title";
    if !crate::subrender::default_on_flag(std::env::var(SWITCH).ok().as_deref()) {
        tracing::info!("instance list: no guard ({SWITCH})");
        return;
    }
    let Some(list) = larp_game::hooks::hooks(hash).and_then(|h| h.instance_list) else {
        tracing::warn!("instance list: no guard for this build: {WITHOUT}");
        return;
    };
    // SAFETY: by the contract.
    match unsafe { place(&list, base, size) } {
        Ok(()) => tracing::info!("instance list: guard placed on both appenders"),
        Err(e) => tracing::warn!("instance list: {e}: {WITHOUT}"),
    }
}

/// What an attempt to place the guard left behind.
#[derive(Debug)]
enum NotPlaced {
    None(String),
    /// The first hook is in place and works by itself.
    FirstOnly { second: DetourError, undo: DetourError },
}

impl std::fmt::Display for NotPlaced {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::None(why) => write!(f, "no guard ({why})"),
            Self::FirstOnly { second, undo } => {
                write!(f, "guard on the first appender only (the second: {second}; undoing the first: {undo})")
            }
        }
    }
}

/// Both hooks or neither, unless [`NotPlaced::FirstOnly`] says otherwise.
///
/// # Safety
/// As [`install`].
unsafe fn place(list: &InstanceList, base: usize, size: usize) -> Result<(), NotPlaced> {
    // The detours compare the functions' first bytes themselves.
    let ends = [list.one.rva + list.one.entry.len(), list.many.rva + list.many.entry.len(), list.end_at + 8, list.batches_at + 8];
    if ends.into_iter().any(|end| end > size) {
        return Err(NotPlaced::None("the list or its functions are outside the image".into()));
    }
    let (end, batches) = limits(list, base).ok_or_else(|| NotPlaced::None("no room in the list".into()))?;
    END_AT.store(base + list.end_at, Ordering::Relaxed);
    END_LIMIT.store(end, Ordering::Relaxed);
    BATCHES_AT.store(base + list.batches_at, Ordering::Relaxed);
    BATCH_LIMIT.store(batches, Ordering::Relaxed);
    // SAFETY: both places were checked above, and no title thread runs yet.
    unsafe {
        both(
            base,
            [(&list.one, one as *const () as usize, &ONE), (&list.many, many as *const () as usize, &MANY)],
            larp_loader::patch,
        )
    }
}

/// Writes the second byte string over the first at an address.
type Patch = unsafe fn(usize, &[u8], &[u8]) -> Result<(), DetourError>;

/// Places two hooks, and takes the first away with `undo` if the second
/// fails.
///
/// # Safety
/// Each function starts with whole instructions as its `entry` says, its hook
/// keeps every argument and the stack and jumps on to it, and no thread runs
/// either yet.
unsafe fn both(base: usize, hooks: [(&Function, usize, &AtomicUsize); 2], undo: Patch) -> Result<(), NotPlaced> {
    let place = |(f, to, original): (&Function, usize, &AtomicUsize)| {
        // SAFETY: by the contract.
        unsafe { larp_loader::detour(base + f.rva, f.entry, f.rip_relative, to, original) }
    };
    let [first, second] = hooks;
    place(first).map_err(|e| NotPlaced::None(e.to_string()))?;
    let Err(e) = place(second) else { return Ok(()) };
    let (at, entry) = (base + first.0.rva, first.0.entry);
    // A copy: `undo` writes over the bytes themselves.
    // SAFETY: the bytes the hook was just written over, which were `entry`.
    let hooked = unsafe { std::slice::from_raw_parts(at as *const u8, entry.len()) }.to_vec();
    // SAFETY: as above.
    match unsafe { undo(at, &hooked, entry) } {
        Ok(()) => Err(NotPlaced::None(e.to_string())),
        Err(undo) => Err(NotPlaced::FirstOnly { second: e, undo }),
    }
}

/// In front of the appender of one object. Only RAX and the flags change,
/// which hold nothing at a function's entry, so its arguments need not be
/// known.
#[unsafe(naked)]
extern "system" fn one() {
    core::arch::naked_asm!(
        "mov rax, [rip + {end_at}]",
        "mov rax, [rax]",
        "cmp rax, [rip + {end_limit}]",
        "jae {full}",
        "jmp [rip + {original}]",
        end_at = sym END_AT,
        end_limit = sym END_LIMIT,
        full = sym full,
        original = sym ONE,
    )
}

/// In front of the appender of a batch, as [`one`].
#[unsafe(naked)]
extern "system" fn many() {
    core::arch::naked_asm!(
        "mov rax, [rip + {end_at}]",
        "mov rax, [rax]",
        "cmp rax, [rip + {end_limit}]",
        "jae {full}",
        "mov rax, [rip + {batches_at}]",
        "mov eax, [rax]",
        "cmp rax, [rip + {batch_limit}]",
        "jae {full}",
        "jmp [rip + {original}]",
        end_at = sym END_AT,
        end_limit = sym END_LIMIT,
        batches_at = sym BATCHES_AT,
        batch_limit = sym BATCH_LIMIT,
        full = sym full,
        original = sym MANY,
    )
}

/// An append left out: returns to the appender's caller.
extern "system" fn full() {
    static SAID: std::sync::Mutex<Option<Instant>> = std::sync::Mutex::new(None);
    let refused = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
    if let Ok(mut said) = SAID.try_lock()
        && said.is_none_or(|at| at.elapsed().as_secs() >= 60)
    {
        *said = Some(Instant::now());
        tracing::warn!(refused, "instance list: full, some objects are not drawn this frame");
    }
}

#[cfg(test)]
mod tests;
