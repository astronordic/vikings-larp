use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;
use windows::core::Interface;

use super::record::{Record, place};

/// What `crate::host`'s note of an object's end carries for this record.
pub(crate) const WHAT: &str = "an object a descriptor showed";

static RECORD: Mutex<Option<Record>> = Mutex::new(None);
/// The stale descriptors now ([`Record::stale`]'s length).
static STALE: AtomicUsize = AtomicUsize::new(0);
/// Since the start: objects destroyed while a descriptor showed them,
/// those descriptors, the ones written again since, binds whose list
/// named one, and lists' single-slot records ended by their lists'
/// completion ([`lists_done_with`]).
static N: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
const N_OBJECTS: usize = 0;
const N_SLOTS: usize = 1;
const N_REWRITTEN: usize = 2;
const N_LISTED: usize = 3;
const N_LISTS_DONE: usize = 4;
/// The lines said of each kind.
const SAID_MOST: u64 = 600;

fn record() -> std::sync::MutexGuard<'static, Option<Record>> {
    RECORD.lock().unwrap_or_else(|e| e.into_inner())
}

/// A host view heap was made: its first handle, the handles' step, and
/// the ends of its title slots, single slots and staged views.
/// The heap starts null: what the record has of handles in its range
/// (a heap made before in the same memory) is dropped.
pub(crate) fn heap(cpu: usize, step: u32, ends: [u32; 3]) {
    let mut guard = record();
    let stale = guard.get_or_insert_with(Default::default).heap(cpu, step, ends);
    STALE.store(stale, Relaxed);
}

pub(super) fn wrote(at: usize, object: Option<&ID3D12Resource>, by: &'static str) {
    let frame = crate::frame::current();
    let raw = object.map_or(0, |o| o.as_raw() as usize);
    let first = {
        let mut guard = record();
        let r = guard.get_or_insert_with(Default::default);
        let wrote = r.wrote(at, raw, by, frame);
        if wrote.rewrote_stale {
            STALE.store(r.stale.len(), Relaxed);
            N[N_REWRITTEN].fetch_add(1, Relaxed);
        }
        wrote.first
    };
    // The object's first descriptor: its end is told from here on. (The
    // caller holds the object, so it does not end before this.)
    if first && let Some(object) = object {
        // SAFETY: a plain query of a live object.
        let d = unsafe { object.GetDesc() };
        crate::host::watch_shown(
            object,
            format!(
                "{}x{}x{} levels={} format={} flags={:#x} dimension={}, object {raw:#x}",
                d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.Format.0, d.Flags.0, d.Dimension.0
            ),
        );
    }
}

/// See [`super::lists_done_with`].
pub(super) fn lists_done_with(object: &ID3D12Resource) {
    let raw = object.as_raw() as usize;
    let mut guard = record();
    let Some(r) = guard.as_mut() else { return };
    let ended = r.lists_done_with(raw);
    N[N_LISTS_DONE].fetch_add(ended as u64, Relaxed);
}

/// The host destroyed `object` (`shape`: what it was). Called from the
/// host's destruction of the object, on whatever thread let go of its
/// last reference: nothing of the layer's is locked here but the record.
pub(crate) fn gone(object: usize, shape: &str) {
    let frame = crate::frame::current();
    let mut said = {
        let mut guard = record();
        let Some(r) = guard.as_mut() else { return };
        let Some(said) = r.gone(object, shape, frame) else { return };
        STALE.store(r.stale.len(), Relaxed);
        said
    };
    N[N_OBJECTS].fetch_add(1, Relaxed);
    N[N_SLOTS].fetch_add(said.len() as u64, Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if SAID.fetch_add(1, Relaxed) < SAID_MOST {
        let n = said.len();
        said.truncate(12);
        tracing::error!(
            "descriptors of destroyed objects: the host destroyed {shape} in frame {frame} while {n} descriptor(s) showed \
             it: {}",
            said.join("; ")
        );
    }
}

/// Whether any descriptor shows a destroyed object now.
pub(crate) fn stale_any() -> bool {
    STALE.load(Relaxed) != 0
}

/// A bind of `program` reads the list of slots `words` (a word with its
/// top bit set is no slot); `cpu` gives a slot's handle. Said for each
/// stale descriptor a list names, once.
pub(crate) fn listed(words: &[u32], cpu: impl Fn(u32) -> usize, program: impl FnOnce() -> String) {
    if !stale_any() {
        return;
    }
    let frame = crate::frame::current();
    let mut said = Vec::new();
    let mut named = 0;
    {
        let mut guard = record();
        let Some(r) = guard.as_mut() else { return };
        for (k, &word) in words.iter().enumerate() {
            if word & (1 << 31) != 0 {
                continue;
            }
            let at = cpu(word);
            let Some(s) = r.stale.get_mut(&at) else { continue };
            named += 1;
            if !s.said {
                s.said = true;
                said.push(format!(
                    "entry {k}: {} shows {}, written {} in frame {}, destroyed in frame {}",
                    place(&r.heaps, at),
                    s.shape,
                    s.by,
                    s.frames[0],
                    s.frames[1]
                ));
            }
        }
    }
    if named == 0 {
        return;
    }
    N[N_LISTED].fetch_add(1, Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    if !said.is_empty() && SAID.fetch_add(1, Relaxed) < SAID_MOST {
        tracing::error!(
            "descriptors of destroyed objects: in frame {frame} a bind of program {} reads a list of slots that names \
             {named} of them (each said at its first bind): {}",
            program(),
            said.join("; ")
        );
    }
}

/// The report's line: the counts since the start and the stale
/// descriptors now, by where they are and what wrote them.
pub(crate) fn line() {
    let n: [u64; 5] = std::array::from_fn(|i| N[i].load(Relaxed));
    if n[N_OBJECTS] == 0 {
        return;
    }
    let (now, kinds) = {
        let guard = record();
        let Some(r) = guard.as_ref() else { return };
        let mut kinds: std::collections::BTreeMap<(String, &'static str), u32> = std::collections::BTreeMap::new();
        for (&at, s) in &r.stale {
            let place = place(&r.heaps, at);
            let region = place.split_once('(').map_or(place.as_str(), |p| p.1.trim_end_matches(')')).to_owned();
            *kinds.entry((region, s.by)).or_default() += 1;
        }
        (r.stale.len(), kinds)
    };
    let kinds: Vec<String> = kinds.into_iter().map(|((region, by), n)| format!("{n} {region} written {by}")).collect();
    tracing::debug!(
        "  descriptors of destroyed objects (must be 0): since the start {} objects destroyed while {} descriptors showed \
         them, {} of those written again since, {} binds whose list of slots named one; {} lists' single-slot records \
         ended with their lists; now {now}: {}",
        n[N_OBJECTS],
        n[N_SLOTS],
        n[N_REWRITTEN],
        n[N_LISTED],
        n[N_LISTS_DONE],
        if kinds.is_empty() { "none".to_owned() } else { kinds.join(", ") }
    );
}
