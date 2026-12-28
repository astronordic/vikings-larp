//! Copies let go when nothing has used them for a while.

use super::*;

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
pub(super) fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
pub(super) fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

/// Copies of windows outside buffers let go since the start, and their
/// bytes.
pub(super) static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// For the memory line: the windows let go since the start and their
/// bytes, and of the bytes of the windows alive, how many lie between the
/// lowest and the highest address ever asked for in each.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; and the windows
/// asked for without a length (root views) and their bytes.
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 7] {
    let mut out = [0u64; 7];
    let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let copied = s.copied.lock().unwrap_or_else(|e| e.into_inner());
        let pages = copied.iter().filter(|&&at| at != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if crate::host::references(&s.buffer) > 1 {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later. A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy holds its host buffer: no descriptor slot views it (a
///   slot keeps the buffer it views, `HostHeap::kept`), so no draw can read
///   it through a slot made earlier;
/// - nothing asked for it for the RAM-dependent timeout and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    let started = std::time::Instant::now();
    let sampled = std::cell::Cell::new(None);
    let card = crate::cardmem::figures();
    let pressure = crate::cardmem::pressure_level();
    let_go_idle_with(
        &LOOSE,
        &CARDED,
        |have_windows| {
            let available = crate::host::sample_shadow_ram(have_windows);
            sampled.set(available);
            available
        },
        |s, idle_ms| {
            // A window of memory the GPU owns holds its bytes alone: kept.
            !s.owned && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
        },
        |s, idle_ms| {
            !s.owned
                && crate::host::long_ago(s.used.load(Ordering::Relaxed), idle_ms, IDLE_FRAMES)
                && unreferenced(s)
        },
        retire_idle,
    );
    let windows = started.elapsed();
    let mirrors = std::time::Instant::now();
    let_go_idle_carded(sampled.get(), card, pressure);
    let mirrors = mirrors.elapsed();
    if (windows + mirrors).as_millis() >= 5 {
        tracing::info!(
            windows_us = windows.as_micros() as u64,
            mirrors_us = mirrors.as_micros() as u64,
            pressure,
            "slow shadow idle sweep"
        );
    }
}

/// The frames a window or carded copy goes unasked before it is let go
/// ([`let_go_idle`], [`unmapped`]).
pub(super) const IDLE_FRAMES: u64 = 4;

/// Only the copy holds its host buffer: no descriptor slot views it (a slot
/// keeps the buffer it views, `HostHeap::kept`), and none an alias of it.
pub(super) fn unreferenced(s: &Shadow) -> bool {
    crate::host::references(&s.buffer) == 1 + u32::from(s.copy_slab.is_some() && s.card.is_none())
        // An off-grid descriptor can keep just an alias alive.
        && s.lines.as_ref().is_none_or(|lines| {
            lines.made.try_lock().is_ok_and(|made| {
                made.iter().all(|(_, alias)| crate::host::references(alias) == 1)
            })
        })
}

/// How long a window goes unasked before [`let_go_idle`] lets it go: the
/// RAM-dependent time (`crate::host::ram_idle_ms`), shortened under VRAM use
/// or streaming pressure (`crate::cardmem`).
pub(super) fn idle_ms(available: Option<u64>) -> u64 {
    idle_ms_on_card_with_pressure(
        crate::host::ram_idle_ms(available),
        crate::cardmem::figures(),
        crate::cardmem::pressure_level(),
    )
}

/// See [`idle_ms`].
pub(super) const CARD_PRESSED_IDLE_MS: u64 = 3_000;
/// Budget ceiling at or below which idle carded copies are also reclaimed
/// before pressure starts (e.g. 12 GiB cards). Does not alter `SHARE_UNDER`.
pub(super) const CARD_LOW_BUDGET_BYTES: u64 = 12 << 30;
pub(super) const CARD_TIGHT_IDLE_MS: u64 = 2_000;
pub(super) const CARD_PRESSURE_IDLE_MS: u64 = 1_000;
pub(super) const CARD_HIGH_PRESSURE_IDLE_MS: u64 = 500;
pub(super) const CARD_CALM_LOW_BUDGET_IDLE_MS: u64 = 10_000;
/// Roomy, calm cards (budget above [`CARD_LOW_BUDGET_BYTES`], at most 60 %
/// used, no streaming pressure): carded mirrors untouched this long and for
/// [`CARD_CALM_ROOMY_IDLE_FRAMES`] frames are let go too. Before C-O12 such
/// cards never let one go, so `Pool::Copies` sat at its [`CARD_MOST`] cap
/// plus windows (1,500 MB in steady, drive and combat on 16 GB cards, 759 MB
/// in v0.4.0) with most of it unasked for minutes. Long enough that a
/// mirror in use, even every few seconds, never goes; the next read of a
/// copy let go makes it again.
pub(super) const CARD_CALM_ROOMY_IDLE_MS: u64 = 30_000;
pub(super) const CARD_CALM_ROOMY_IDLE_FRAMES: u64 = 600;

/// How long a carded mirror goes unasked, in milliseconds and in frames
/// (both), before [`let_go_idle_carded`] lets it go.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct CardIdle {
    pub(super) ms: u64,
    pub(super) frames: u64,
}

impl CardIdle {
    pub(super) const fn ms(ms: u64) -> CardIdle {
        CardIdle { ms, frames: IDLE_FRAMES }
    }
}

#[cfg(test)]
pub(super) fn idle_ms_on_card(idle_ms: u64, card: Option<crate::cardmem::Figures>) -> u64 {
    idle_ms_on_card_with_pressure(idle_ms, card, 0)
}

pub(super) fn idle_ms_on_card_with_pressure(
    idle_ms: u64,
    card: Option<crate::cardmem::Figures>,
    pressure: u32,
) -> u64 {
    let mut cap = idle_ms;
    if let Some(f) = card
        && f.budget != 0
    {
        if u128::from(f.used) * 10 > u128::from(f.budget) * 6 {
            cap = cap.min(CARD_PRESSED_IDLE_MS);
        }
        if f.budget <= CARD_LOW_BUDGET_BYTES && u128::from(f.used) * 10 > u128::from(f.budget) * 7 {
            cap = cap.min(CARD_TIGHT_IDLE_MS);
        }
    }
    if pressure >= 2 {
        cap = cap.min(CARD_HIGH_PRESSURE_IDLE_MS);
    } else if pressure == 1 {
        cap = cap.min(CARD_PRESSURE_IDLE_MS);
    }
    cap
}

/// Idle timeout for reclaiming unreferenced carded `BUFFERS` mirrors
/// (`card_for`): short under VRAM use or pressure, long
/// ([`CARD_CALM_ROOMY_IDLE_MS`]) when VRAM is roomy and calm; `None` with
/// no figures of the card to go by.
pub(super) fn carded_idle_ms(
    ram_idle_ms: u64,
    card: Option<crate::cardmem::Figures>,
    pressure: u32,
) -> Option<CardIdle> {
    let effective = idle_ms_on_card_with_pressure(ram_idle_ms, card, pressure);
    if pressure >= 1 {
        return Some(CardIdle::ms(effective));
    }
    let f = card?;
    if f.budget == 0 {
        return None;
    }
    if u128::from(f.used) * 10 > u128::from(f.budget) * 6 {
        return Some(CardIdle::ms(effective));
    }
    if f.budget <= CARD_LOW_BUDGET_BYTES {
        return Some(CardIdle::ms(effective.max(CARD_CALM_LOW_BUDGET_IDLE_MS)));
    }
    Some(CardIdle { ms: effective.max(CARD_CALM_ROOMY_IDLE_MS), frames: CARD_CALM_ROOMY_IDLE_FRAMES })
}

/// Pure eligibility predicate for evicting a carded mirrored copy in `BUFFERS`.
#[allow(clippy::too_many_arguments)]
pub(super) fn card_evictable_state(
    window: bool,
    owned: bool,
    fed: bool,
    uploaded: bool,
    pieces: bool,
    taken: bool,
    has_card: bool,
    has_pending: bool,
    has_dirty: bool,
    has_sent: bool,
    unreferenced: impl FnOnce() -> bool,
    idle: bool,
) -> bool {
    !window
        && !owned
        && !fed
        && !uploaded
        && !pieces
        && !taken
        && has_card
        && !has_pending
        && !has_dirty
        && !has_sent
        && idle
        && unreferenced()
}

pub(super) fn card_evictable(s: &Shadow, idle: CardIdle) -> bool {
    let Some(card) = &s.card else { return false };
    // Test the cheap hints first. Probing a D3D resource's references
    // takes a COM AddRef/Release pair, even for a mirror used this frame.
    card_evictable_state(
        s.window,
        s.owned,
        s.fed,
        s.uploaded.is_some(),
        s.pieces,
        s.taken,
        true,
        s.writes_pending(),
        card.has_dirty.load(Ordering::Acquire),
        card.has_sent.load(Ordering::Acquire),
        || unreferenced(s),
        crate::host::long_ago(s.used.load(Ordering::Relaxed), idle.ms, idle.frames),
    )
}

// The submit thread sweeps once a second. A level-load cohort may all
// cross the 30 s threshold on the same tick. Spread just this optional
// reclaim over successive ticks, without throttling pressure relief.
pub(super) const CALM_PROBES: usize = 256;
pub(super) const CALM_CANDIDATES: usize = 32;

pub(super) fn card_candidates<T, R>(
    cards: &[std::sync::Weak<T>], next: &AtomicUsize, idle: CardIdle,
    mut eligible: impl FnMut(&Arc<T>) -> Option<R>,
) -> Vec<(R, std::sync::Weak<T>)> {
    if cards.is_empty() {
        return Vec::new();
    }
    let calm = idle.frames == CARD_CALM_ROOMY_IDLE_FRAMES;
    let start = if calm { next.load(Ordering::Relaxed) % cards.len() } else { 0 };
    let probes = if calm { cards.len().min(CALM_PROBES) } else { cards.len() };
    let mut out = Vec::new();
    let mut cursor = start;
    for weak in cards[start..].iter().chain(&cards[..start]).take(probes) {
        cursor += 1;
        // Only BUFFERS and possibly the radix mirror may hold the copy.
        if weak.strong_count() <= 2 && let Some(copy) = weak.upgrade()
            && let Some(key) = eligible(&copy)
        {
            out.push((key, weak.clone()));
            if calm && out.len() == CALM_CANDIDATES {
                break;
            }
        }
    }
    next.store(cursor % cards.len(), Ordering::Relaxed);
    out
}

/// Reclaims idle, unreferenced, non-pending carded mirrored title buffers
/// (`card_for`, `Pool::Copies`) from `BUFFERS` behind the GPU fence.
pub(super) fn let_go_idle_carded(available: Option<u64>, card: Option<crate::cardmem::Figures>, pressure: u32) {
    let Some(card_idle) = carded_idle_ms(crate::host::ram_idle_ms(available), card, pressure) else {
        return;
    };
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let candidates = {
        let Ok(carded) = CARDED.try_lock() else { return };
        card_candidates(&carded, &NEXT, card_idle, |s| {
            card_evictable(s, card_idle).then_some((s.start, s.id))
        })
    };
    if candidates.is_empty() {
        return;
    }
    let gone: Vec<Arc<Shadow>> = {
        let mut map = if card_idle.frames == CARD_CALM_ROOMY_IDLE_FRAMES {
            let Ok(map) = BUFFERS.try_write() else { return };
            buffers_locked(map)
        } else {
            buffers_mut()
        };
        let radix_on = shadow_radix_enabled();
        let mut gone = Vec::new();
        for ((start, id), weak) in candidates {
            let target = weak.as_ptr();
            let evict_key = {
                let BuffersMut { map: map_guard, mirror, .. } = &mut map;
                let Some((&key, entry)) = map_guard
                    .range_mut((start, 0)..=(start, usize::MAX))
                    .find(|(_, entry)| {
                        entry
                            .shadow
                            .as_ref()
                            .is_some_and(|s| s.id == id && std::ptr::eq(Arc::as_ptr(s), target))
                    })
                else {
                    continue;
                };
                let Some(shadow) = entry.shadow.as_ref() else { continue };
                let radix_holds =
                    radix_on && mirror.handles.get(&key).is_some_and(radix::RadixHandle::has_shadow);
                let expected_refs = 1 + usize::from(radix_holds);
                if Arc::strong_count(shadow) != expected_refs || !card_evictable(shadow, card_idle) {
                    continue;
                }
                let end = entry.end;
                let old = entry.shadow.take();
                old.map(|old| (key, end, old))
            };
            if let Some((key, end, old)) = evict_key {
                map.radix_shadow(key);
                crate::descriptor::stage::changed(key.0, end);
                gone.push(old);
            }
        }
        gone
    };
    if gone.is_empty() {
        return;
    }
    let went = gone.len();
    let bytes: u64 = gone.iter().filter_map(|s| s.card.as_ref().map(|c| c.size)).sum();
    gone.iter().for_each(|s| crate::again::let_go(crate::again::What::Copy(s.start, s.len)));
    for shadow in gone {
        crate::host::retire(shadow);
    }
    tracing::info!(
        reclaimed = went,
        reclaimed_mb = bytes >> 20,
        pressure,
        idle_ms = card_idle.ms,
        idle_frames = card_idle.frames,
        carded_mb = CARD_BYTES[0].load(Ordering::Relaxed) >> 20,
        carded_hash_mb = CARD_BYTES[1].load(Ordering::Relaxed) >> 20,
        mapped_windows_mb = MAPPED[0].load(Ordering::Relaxed) >> 20,
        owned_mb = OWNED_LIVE[1].load(Ordering::Relaxed) >> 20,
        uploaded_mb = UPLOADED_LIVE[1].load(Ordering::Relaxed) >> 20,
        "sweep: reclaimed idle carded title buffer copies"
    );
}

/// Title memory `[at, at + len)` went back to the streaming allocator
/// (`crate::pager`, a release of GPU chunks; called once the allocator's
/// locks are let go). The loose windows over it copy memory nothing maps
/// any more, and the allocator's warm pool hands the freed addresses out
/// first, so they are let go now rather than after the idle timeout: those
/// within the range at once, those that only meet it once nothing asked for
/// them for [`IDLE_FRAMES`] frames. The rest of [`let_go_idle`]'s
/// conditions hold: only the table holds the copy (no list, pass or
/// submission), only the copy its buffer ([`unreferenced`]), and a window
/// of memory the GPU owns is kept. `LARP_SHADOW_UNMAP_DROP=0` turns it off.
pub(crate) fn unmapped(at: u64, len: u64) {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if len == 0 || !crate::perf_flags::env_bool(&ON, "LARP_SHADOW_UNMAP_DROP", "let go of loose windows over unmapped memory") {
        return;
    }
    let gone = take_unmapped(&LOOSE, &LONGEST_WINDOW, at, len, |s, within| {
        !s.owned
            && (within || crate::host::long_ago(s.used.load(Ordering::Relaxed), 0, IDLE_FRAMES))
            && unreferenced(s)
    });
    if !gone.is_empty() {
        retire_idle(gone);
    }
}

/// The windows of `loose` that meet `[at, at + len)` and `may_go` (told
/// whether the window lies within the range), held by the table alone:
/// taken out. Candidates are found under the shared lock and checked again
/// under the exclusive one, as in [`let_go_idle_with`].
pub(super) fn take_unmapped<T>(
    loose: &RwLock<BTreeMap<(u64, u64), Arc<T>>>,
    longest: &AtomicU64,
    at: u64,
    len: u64,
    may_go: impl Fn(&T, bool) -> bool,
) -> Vec<Arc<T>> {
    if len == 0 {
        return Vec::new();
    }
    let end = at.saturating_add(len);
    let within = |k: &(u64, u64)| k.0 >= at && k.0.saturating_add(k.1) <= end;
    let candidates: Vec<_> = {
        let map = loose.read().unwrap_or_else(|e| e.into_inner());
        overlapping_windows(&map, at, end, longest)
            .filter(|(k, s)| Arc::strong_count(s) == 1 && may_go(s, within(k)))
            .map(|(k, _)| *k)
            .collect()
    };
    if candidates.is_empty() {
        return Vec::new();
    }
    let mut map = loose.write().unwrap_or_else(|e| e.into_inner());
    candidates
        .into_iter()
        .filter_map(|k| {
            if map.get(&k).is_some_and(|s| Arc::strong_count(s) == 1 && may_go(s, within(&k))) {
                map.remove(&k)
            } else {
                None
            }
        })
        .collect()
}

// Adapted from ExzoTikStyle's LarpCity #6291, based on ZerefDragnee1l's #3987.
#[cfg(test)]
pub(super) fn let_go_idle_from<T>(
    loose: &RwLock<BTreeMap<(u64, u64), Arc<T>>>,
    carded: &Mutex<Vec<std::sync::Weak<T>>>,
    sample: impl FnOnce(bool) -> Option<u64>,
    idle: impl Fn(&T, u64) -> bool,
    retire: impl FnOnce(Vec<Arc<T>>),
) {
    let_go_idle_with(loose, carded, sample, |_, _| true, idle, retire);
}

pub(super) fn let_go_idle_with<T>(
    loose: &RwLock<BTreeMap<(u64, u64), Arc<T>>>,
    carded: &Mutex<Vec<std::sync::Weak<T>>>,
    sample: impl FnOnce(bool) -> Option<u64>,
    pre_idle: impl Fn(&T, u64) -> bool,
    idle: impl Fn(&T, u64) -> bool,
    retire: impl FnOnce(Vec<Arc<T>>),
) {
    // Only a hint for sampling. Even an empty sweep can reopen the optional
    // RAM floor gate. Never hold a window lock across the system query.
    let have_windows = !loose.read().unwrap_or_else(|e| e.into_inner()).is_empty();
    let available = sample(have_windows);
    let idle_ms = idle_ms(available);
    // Pre-filter under the shared read lock so active sweeps never stall
    // recording threads on `LOOSE.write()` when zero windows are eligible,
    // and only candidate keys are re-verified under the exclusive write lock.
    // Registered buffers also add weak entries to CARDED, so that is pruned
    // even when there is no loose window to look at.
    let candidates: Vec<_> = if have_windows {
        let map = loose.read().unwrap_or_else(|e| e.into_inner());
        map.iter()
            .filter(|(_, s)| Arc::strong_count(s) == 1 && pre_idle(s, idle_ms))
            .map(|(key, _)| *key)
            .collect()
    } else {
        Vec::new()
    };
    let gone: Vec<_> = if candidates.is_empty() {
        Vec::new()
    } else {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = loose.write().unwrap_or_else(|e| e.into_inner());
        candidates
            .into_iter()
            .filter_map(|key| {
                if map.get(&key).is_some_and(|s| Arc::strong_count(s) == 1 && idle(s, idle_ms)) {
                    map.remove(&key)
                } else {
                    None
                }
            })
            .collect()
    };
    if !gone.is_empty() {
        retire(gone);
    }
    // Periodically reap dropped Weak<Shadow> entries from CARDED even when
    // card_dirty takes its lock-free O(1) fast path (LarpCity #5646).
    if let Ok(mut carded) = carded.try_lock() {
        carded.retain(|weak| weak.strong_count() > 0);
    }
}

pub(super) fn retire_idle(gone: Vec<Arc<Shadow>>) {
    let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
    gone.iter().for_each(|s| crate::again::let_go(crate::again::What::Copy(s.start, s.len)));
    crate::host::trail(|| {
        format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
    });
    LET_GO[0].fetch_add(went as u64, Ordering::Relaxed);
    LET_GO[1].fetch_add(bytes, Ordering::Relaxed);
    crate::host::Host::retire_idle_shadows(gone);
}
