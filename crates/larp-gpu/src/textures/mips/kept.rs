//! Levels kept after the title let them go, and how many.

use super::*;

#[derive(Default)]
pub(super) struct PendingDrops {
    pub(super) batches: VecDeque<(u64, u64, u64)>,
    pub(super) bytes: u64,
}

impl PendingDrops {
    pub(super) fn record(&mut self, started: u64, frame: u64, bytes: u64) {
        self.bytes += bytes;
        if let Some((last, at, total)) = self.batches.back_mut()
            && (*last, *at) == (started, frame)
        {
            *total += bytes;
        } else {
            self.batches.push_back((started, frame, bytes));
        }
    }

    pub(super) fn expire(&mut self, finished: u64, frame: u64) {
        // Both counters advance monotonically and the handles lock orders all drops.
        while let Some(&(started, at, bytes)) = self.batches.front() {
            if finished < started || frame < at + GOING_FRAMES {
                break;
            }
            self.bytes -= bytes;
            self.batches.pop_front();
        }
    }
}

/// A texture of the store.
pub(super) struct Stored {
    pub(super) hosted: Arc<Hosted>,
    /// The description it is of: a name found with another is not taken.
    pub(super) key: [u32; 14],
    /// The handles that show it and the open changes that took it; none:
    /// kept, at `since` in [`Store::kept`], of `bytes`.
    pub(super) users: u32,
    pub(super) since: u64,
    /// Time and frame of the last transition to zero users. The LRU
    /// sequence alone cannot distinguish a quiet scene from a burst.
    pub(super) kept_at: u64,
    pub(super) bytes: u64,
    /// With [`kept_check`]: its pieces' hashes.
    pub(super) hashes: Option<Arc<Hashes>>,
}

/// Every complete mip texture on the card by its name (module comment,
/// "Kept textures"). Under the handles' lock.
#[derive(Default)]
pub(super) struct Store {
    pub(super) by_name: crate::host::FastMap<Name, Stored>,
    /// The kept side, least recently kept first: by when, the name.
    pub(super) kept: BTreeMap<u64, Name>,
    pub(super) tick: u64,
    pub(super) kept_bytes: u64,
    /// Bytes dropped that the system may still count.
    pub(super) going: PendingDrops,
    pub(super) guard: crate::keptagain::Guard,
    /// Frame, shared card sample id and RAM gate at the last completed trim.
    pub(super) looked: Option<(u64, u64, bool)>,
    /// The kept-side ceiling at that look (zero without a budget).
    pub(super) limit: u64,
    pub(super) cold_frame: Option<u64>,
}

#[test]
pub(super) fn dropped_mips_share_only_matching_retirement_points() {
    let mut store = Store::default();
    for _ in 0..1024 {
        store.note_drop(7, 10, 64);
    }
    store.note_drop(8, 10, 32);
    store.note_drop(8, 11, 16);
    assert_eq!(store.going.batches.len(), 3);
    for (finished, frame, expected) in [(6, 14, 65584), (7, 13, 48), (8, 13, 16), (8, 14, 0)] {
        let pending: u64 = store.going.batches.iter()
            .filter(|&&(started, at, _)| finished < started || frame < at + GOING_FRAMES)
            .map(|entry| entry.2).sum();
        assert_eq!(pending, expected);
    }
}

impl Store {
    // trim only needs the total bytes for each retirement point.
    #[cfg(test)]
    pub(super) fn note_drop(&mut self, started: u64, frame: u64, bytes: u64) {
        self.going.record(started, frame, bytes);
    }

    /// The texture of `name` for a change of a handle of description `key`
    /// (texinfo `texinfo`, for the premise), now one of its users, with its
    /// hashes; none: not on the card (counted).
    pub(super) fn find(&mut self, name: Name, key: &[u32; 14], texinfo: usize) -> Option<(Arc<Hosted>, Option<Arc<Hashes>>)> {
        let now = self.guard.active().then(crate::keptagain::now_ms);
        if let Some(now) = now {
            self.guard.asked((name.path, name.index, name.first), now, crate::keptagain::limit(self.kept.len()));
        }
        let Some(s) = self.by_name.get_mut(&name) else {
            add(NOT_FOUND, 1);
            return None;
        };
        if s.key != *key {
            let other = s.key;
            premise(KEPT_OTHER_DESC, || {
                format!("{name:?} (texinfo {texinfo:#x}) asked for with description {key:x?}; the store's is of {other:x?}")
            });
            add(NOT_FOUND, 1);
            return None;
        }
        if s.hosted.unmade() {
            add(NOT_FOUND, 1);
            return None;
        }
        if let Some(now) = now {
            self.guard.found((name.path, name.index, name.first), now);
        }
        if s.users == 0 {
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            add(FROM_KEPT, 1);
        } else {
            add(FROM_SHOWN, 1);
        }
        s.users += 1;
        Some((s.hosted.clone(), s.hashes.clone()))
    }

    /// `hosted`, a complete texture of `name` that a handle shows from now
    /// on, made by a change that was not found: the store's, with that
    /// handle its user, unless a texture of the name has users already (it
    /// was read again while another was on its way: shown, not indexed). A
    /// kept one of the name is dropped for it.
    pub(super) fn enter(&mut self, name: Name, key: [u32; 14], hosted: &Arc<Hosted>, hashes: Option<Arc<Hashes>>) -> bool {
        if self.guard.active() {
            self.guard.asked((name.path, name.index, name.first), crate::keptagain::now_ms(), crate::keptagain::limit(self.kept.len()));
        }
        let entry = self.by_name.entry(name);
        if let std::collections::hash_map::Entry::Occupied(existing) = &entry {
            let s = existing.get();
            if s.users > 0 {
                add(NOT_INDEXED, 1);
                return false;
            }
            self.kept.remove(&s.since);
            self.kept_bytes = self.kept_bytes.saturating_sub(s.bytes);
            add(SUPERSEDED, 1);
        }
        entry.insert_entry(Stored { hosted: hosted.clone(), key, users: 1, since: 0, kept_at: 0, bytes: 0, hashes });
        true
    }

    /// One user of `name`'s texture `hosted` lets it go (a handle released,
    /// another texture shown in its place, a found change discarded). With
    /// none left it is kept, if the host made it; else it leaves the store.
    pub(super) fn release(&mut self, name: Name, hosted: &Arc<Hosted>) {
        let Some(s) = self.by_name.get_mut(&name).filter(|s| Arc::ptr_eq(&s.hosted, hosted)) else { return };
        s.users = s.users.saturating_sub(1);
        if s.users > 0 {
            return;
        }
        let Some(bytes) = s.hosted.bytes() else {
            self.by_name.remove(&name);
            return;
        };
        self.tick += 1;
        (s.since, s.bytes) = (self.tick, bytes);
        s.kept_at = crate::host::moment();
        self.kept.insert(self.tick, name);
        self.kept_bytes += bytes;
        add(KEPT_ENTERED, 1);
        self.trim();
    }

    /// Drops kept textures, least recently kept first, until the host
    /// textures' heaps have the free space the card's budget asks for
    /// (module comment, "The limit"; the bytes dropped whose textures may
    /// not have gone yet count as free). With no budget reported, nothing
    /// is kept. Reuse the ceiling until the frame, shared sample or RAM
    /// tier changes. Enforce it on every keep, even within a long frame.
    pub(super) fn trim(&mut self) {
        self.trim_slice(usize::MAX);
    }

    // Bound submission work by actual evictions across both limits. If a
    // slice runs out, leave the pressure check open for the worker.
    pub(super) fn trim_slice(&mut self, remaining: usize) -> bool {
        if self.kept.is_empty() {
            return true;
        }
        self.trim_at(
            remaining,
            crate::frame::current(),
            crate::cardmem::sample_id(),
            KEPT_RAM_LIMITED.load(Acquire),
            crate::cardmem::shared_sample,
        )
    }

    pub(super) fn trim_at(
        &mut self,
        mut remaining: usize,
        frame: u64,
        sample: u64,
        ram_limited: bool,
        read: impl FnOnce() -> (u64, Option<crate::cardmem::Figures>),
    ) -> bool {
        let refresh = self.looked != Some((frame, sample, ram_limited));
        let (sample, figures) = if refresh {
            self.going.expire(crate::host::finished(), frame);
            // Reading the shared sample can itself advance its id.
            let (id, figures) = read();
            let figures = crate::cardmem::pressure_figures(figures);
            self.limit = kept_cap().gated_limit(figures, self.kept_bytes, self.limit, ram_limited);
            KEPT_LIMIT.store(self.limit, Relaxed);
            (id, figures)
        } else {
            (sample, None)
        };
        while !self.kept.is_empty() && (self.limit == 0 || self.kept_bytes > self.limit) {
            if remaining == 0 {
                return false;
            }
            if self.drop_oldest_with_guard(frame, self.limit != 0).is_none() {
                break;
            }
            remaining -= 1;
        }
        if !refresh {
            return true;
        }
        self.looked = Some((frame, sample, ram_limited));
        let Some(f) = figures else {
            premise(KEPT_NO_BUDGET, || "the system reports no budget for the card's memory: nothing is kept".into());
            return true;
        };
        let asked = asked_free(f);
        if self.kept.is_empty() || self.going.bytes >= asked {
            return true;
        }
        let dedicated = crate::cardmem::dedicated_bytes();
        let Some(holes) = free_block_bytes(credits_holes(dedicated), crate::texheap::bytes) else { return true };
        let mut short = kept_deficit(asked, self.going.bytes, holes);
        let floor = kept_floor().min(self.limit);
        while short > 0 && !self.kept.is_empty() && (floor == 0 || self.kept_bytes > floor) {
            if remaining == 0 {
                self.looked = None;
                return false;
            }
            let Some(bytes) = self.drop_oldest(frame) else { break };
            short = short.saturating_sub(bytes);
            remaining -= 1;
        }
        true
    }

    /// Take only the old, unused prefix. Stop on the first warm entry:
    /// neither a large store nor a recent traversal lengthens this pass.
    /// Keep the references until after the caller releases MIPS.
    pub(super) fn take_cold(&mut self, frame: u64, floor: u64, idle: impl Fn(u64) -> bool, gone: &mut Vec<Stored>) -> u64 {
        if self.cold_frame == Some(frame) || self.guard.active() {
            return 0;
        }
        self.cold_frame = Some(frame);
        let mut bytes = 0;
        for _ in 0..COLD_TEXTURES {
            let Some((&since, &name)) = self.kept.first_key_value() else { break };
            let std::collections::hash_map::Entry::Occupied(entry) = self.by_name.entry(name) else { break };
            let s = entry.get();
            if s.users != 0 || s.since != since || !idle(s.kept_at)
                || self.kept_bytes.saturating_sub(s.bytes) < floor
                || (bytes != 0 && bytes + s.bytes > COLD_BYTES)
            {
                break;
            }
            self.kept.pop_first();
            let stored = entry.remove();
            bytes += stored.evict(frame, &mut self.kept_bytes, &mut self.going);
            gone.push(stored);
        }
        bytes
    }

    /// Evict cold entries on sparse heaps first. A page can cover thousands
    /// of cached textures, only a few of whose heaps can drain this frame.
    /// Stop walking as soon as this pass is full. Budget trim is independent.
    /// The caller lets go of what is returned once it has released MIPS: a
    /// last reference can retire its resource there and then.
    /// Adapted from Vodka Continued 7b84270b (Ibn-batutta, GPL-3.0-or-later).
    pub(super) fn take_where(&mut self, frame: u64, which: impl Fn(&Stored) -> bool) -> Vec<Stored> {
        let mut gone = Vec::new();
        self.kept.extract_if(.., |_, name| {
            if let std::collections::hash_map::Entry::Occupied(entry) = self.by_name.entry(*name)
                && which(entry.get())
            {
                let stored = entry.remove();
                stored.evict(frame, &mut self.kept_bytes, &mut self.going);
                gone.push(stored);
                return true;
            }
            false
        }).take(SYNC_TRIM_EVICTIONS).for_each(drop);
        gone
    }

    pub(super) fn drop_oldest(&mut self, frame: u64) -> Option<u64> {
        self.drop_oldest_with_guard(frame, true)
    }

    pub(super) fn drop_oldest_with_guard(&mut self, frame: u64, protect: bool) -> Option<u64> {
        let now = (protect && self.guard.active()).then(crate::keptagain::now_ms);
        // Rotate protected entries directly to the back. Visit each at
        // most once even if every remaining name has a second chance.
        for _ in 0..self.kept.len() {
            let (_, name) = self.kept.pop_first()?;
            let std::collections::hash_map::Entry::Occupied(mut entry) = self.by_name.entry(name) else {
                continue;
            };
            if let Some(now) = now {
                let key = (name.path, name.index, name.first);
                if self.guard.pass_over(key, now) {
                    self.tick += 1;
                    entry.get_mut().since = self.tick;
                    self.kept.insert(self.tick, name);
                    continue;
                }
                self.guard.dropped(key, now);
            }
            return Some(entry.remove().evict(frame, &mut self.kept_bytes, &mut self.going));
        }
        None
    }
}

/// Cards with at least this much memory (16 GB parts, which report a little
/// under 16 GiB) credit the holes in the host textures' heaps as free when
/// over budget, as before; smaller ones do not.
pub(super) const HOLES_CREDIT_VRAM: u64 = 15 << 30;

/// Whether the holes in the host textures' heaps count as free space when
/// over budget. A hole in a heap that is still in use lowers no usage the
/// budget sees, so on a smaller card (8-12 GiB) crediting it left the card
/// over budget with kept textures still held. With no adapter size known,
/// the holes are credited, as before.
/// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later.
pub(super) fn credits_holes(dedicated: u64) -> bool {
    dedicated == 0 || dedicated >= HOLES_CREDIT_VRAM
}

/// The free bytes of the host textures' heaps credited against the budget:
/// their holes where [`credits_holes`], else none (only bytes on their way
/// out count). Adapted from larp-more-better v0.7.0, GPL-3.0-or-later.
pub(super) fn free_block_bytes(holes: bool, bytes: impl FnOnce() -> Option<[u64; 2]>) -> Option<u64> {
    if holes { bytes().map(|[heaps, taken]| heaps.saturating_sub(taken)) } else { Some(0) }
}

/// What the budget asks free in the host textures' heaps (module comment,
/// "The limit"). With the reserve on top, the kept textures of a card of 12 GB
/// or more still go before the use reaches the room for frame generation,
/// unless its holes ([`credits_holes`]) make up for it.
/// Adapted from VODKA v0.9.0 (efeaa2a53), GPL-3.0-or-later.
pub(super) fn asked_free(f: crate::cardmem::Figures) -> u64 {
    f.used.saturating_add(f.reserve()).saturating_sub(f.base_target())
}

/// The bytes still to drop when `asked` are over budget, `going` are on
/// their way out and `free` are credited free.
/// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later.
pub(super) fn kept_deficit(asked: u64, going: u64, free: u64) -> u64 {
    asked.saturating_sub(going.saturating_add(free))
}

#[cfg(test)]
pub(super) mod kept_deficit_tests {
    use super::*;

    #[test]
    fn mips_kept_deficit_saturates() {
        let asked = 64 << 20;
        assert_eq!(kept_deficit(asked, 0, 0), asked);
        assert_eq!(kept_deficit(asked, 16 << 20, 0), 48 << 20);
        assert_eq!(kept_deficit(asked, 16 << 20, 48 << 20), 0);
        assert_eq!(kept_deficit(asked, u64::MAX, 1), 0);
    }

    #[test]
    fn mips_holes_credited_only_on_large_or_unknown_cards() {
        let gib = 1u64 << 30;
        assert!(credits_holes(0));
        assert!(credits_holes(16 * gib - (8 << 20)));
        assert!(!credits_holes(12 * gib - (8 << 20)));
        assert!(!credits_holes(8 * gib));
        let heaps = || Some([512 << 20, 448 << 20]);
        assert_eq!(free_block_bytes(true, heaps), Some(64 << 20));
        assert_eq!(free_block_bytes(false, heaps), Some(0));
        assert_eq!(free_block_bytes(true, || None), None);
    }
}

impl Stored {
    pub(super) fn evict(&self, frame: u64, kept_bytes: &mut u64, going: &mut PendingDrops) -> u64 {
        *kept_bytes = kept_bytes.saturating_sub(self.bytes);
        going.record(crate::host::started(), frame, self.bytes);
        add(DROPPED, 1);
        add(DROPPED_BYTES, self.bytes);
        trace::evicted(self.bytes);
        crate::cardmem::add(crate::cardmem::KEPT_DROPPED, 1);
        crate::cardmem::add(crate::cardmem::KEPT_DROPPED_BYTES, self.bytes);
        self.bytes
    }
}

// LMB v0.8.0 (GPL-3.0-or-later) gates large-card caching on available
// RAM and commit. Leave Tequila's smaller-card defaults and overrides alone.
pub(super) static KEPT_RAM_LIMITED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) static KEPT_RAM_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

pub(super) fn kept_ram_gate_enabled() -> bool {
    static GATE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    crate::perf_flags::env_bool_default_on(&GATE, "LARP_KEPT_RAM_GATE", "gate the large kept mip cache on RAM and commit")
}

pub(super) fn kept_ram_hysteresis(was_healthy: bool, physical: u64, available: u64, commit: u64) -> bool {
    let (ram_floor, commit_floor) = if was_healthy { (6 << 30, 256 << 20) } else { (8 << 30, 512 << 20) };
    physical > 30 << 30 && available >= ram_floor && commit >= commit_floor
}

/// Samples outside MIPS. One caller owns the sample until publication.
pub(super) fn sample_kept_ram() {
    use std::sync::atomic::Ordering::{Acquire, Release};
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};

    static NEXT: AtomicU64 = AtomicU64::new(0);
    let now = crate::host::now_ms();
    let next = NEXT.load(Relaxed);
    if now < next || !matches!(kept_cap(), KeptCap::Default) || !kept_ram_gate_enabled()
        || NEXT.compare_exchange(next, u64::MAX, Acquire, Relaxed).is_err()
    {
        return;
    }
    if crate::cardmem::dedicated_bytes() < 19_968 << 20 {
        NEXT.store(now + 250, Release);
        return;
    }
    // SAFETY: zeroed status with the structure's length, filled by Windows.
    let mut memory = MEMORYSTATUSEX { dwLength: size_of::<MEMORYSTATUSEX>() as u32, ..Default::default() };
    let before = KEPT_RAM_OK.load(Relaxed);
    let ok = unsafe { GlobalMemoryStatusEx(&mut memory) } != 0
        && kept_ram_hysteresis(before, memory.ullTotalPhys, memory.ullAvailPhys, memory.ullAvailPageFile);
    KEPT_RAM_OK.store(ok, Release);
    KEPT_RAM_LIMITED.store(!ok, Release);
    NEXT.store(now + 250, Release);
    if before != ok {
        tracing::info!(
            large_kept_limit = ok, physical_mib = memory.ullTotalPhys >> 20,
            available_mib = memory.ullAvailPhys >> 20, commit_mib = memory.ullAvailPageFile >> 20,
            "kept mip levels: host memory tier changed"
        );
    }
}

/// Preserve cache headroom on small cards without churning evictions on
/// larger cards. Explicit launch limits take precedence in `KeptCap`.
pub(super) fn kept_limit(f: crate::cardmem::Figures) -> u64 {
    if f.budget == 0 || crate::texheap::tight_texture_budget(f.budget) {
        (f.base_target() / 48).clamp(128 << 20, 256 << 20)
    } else {
        512 << 20
    }
}

/// What the default kept-mip limit leaves free of the target with the
/// cache full ([`roomy_kept_limit`]).
pub(super) const KEPT_ROOMY_FREE: u64 = 3 << 29;
/// The most the default limit grows to on a card with room.
pub(super) const KEPT_ROOMY_MOST: u64 = 2 << 30;
/// The default limit moves in steps of this, and grows only by two of them
/// at once, so small swings of the card's use do not churn evictions.
pub(super) const KEPT_ROOMY_STEP: u64 = 128 << 20;

/// Tequila 0.3.0 feedback (ADS FOV-zoom mip thrashing): the default limit
/// scales with the card's free room instead of holding at
/// [`kept_limit`]'s 512 MiB on a 16 GB card. A zoom asks for finer levels
/// of everything in view and the zoom out drops them again; with 512 MiB the
/// same levels were evicted and streamed again on every zoom. With the cache
/// counted back in (`used` includes it), the limit is the room left above
/// [`KEPT_ROOMY_FREE`] of the target and the engine's reserves: 1.5 GiB at
/// 3 GiB free, at most [`KEPT_ROOMY_MOST`], never under [`kept_limit`]. A
/// drop applies at once (trim under pressure as before); a rise of less than
/// two steps keeps `previous`.
pub(super) fn roomy_kept_limit(f: crate::cardmem::Figures, kept: u64, previous: u64, reserve: u64) -> u64 {
    let base = kept_limit(f);
    if f.budget == 0 || crate::texheap::compact_budget(f.budget) {
        return base;
    }
    let room = f
        .base_target()
        .saturating_sub(f.used)
        .saturating_add(kept)
        .saturating_sub(f.reserve())
        .saturating_sub(reserve)
        .saturating_sub(KEPT_ROOMY_FREE);
    let next = (room / KEPT_ROOMY_STEP * KEPT_ROOMY_STEP).clamp(base, KEPT_ROOMY_MOST);
    if next > previous && previous >= base && next - previous < 2 * KEPT_ROOMY_STEP {
        previous
    } else {
        next
    }
}

#[derive(Clone, Copy)]
pub(super) enum KeptCap {
    Default,
    Manual(u64),
    Auto(u64),
    Vram,
}

impl KeptCap {
    pub(super) fn parse(manual_mb: Option<&str>, auto_gb: Option<&str>) -> Self {
        if let Some(bytes) = manual_mb
            .and_then(|v| v.trim().parse::<u64>().ok())
            .and_then(|mb| mb.checked_mul(1 << 20))
        {
            return Self::Manual(bytes);
        }
        match auto_gb.map(str::trim) {
            Some("2") => Self::Auto(2 << 30),
            Some("4") => Self::Auto(4 << 30),
            _ => Self::Default,
        }
    }

    pub(super) fn gated_limit(self, figures: Option<crate::cardmem::Figures>, kept: u64, previous: u64, ram_limited: bool) -> u64 {
        if ram_limited && matches!(self, Self::Default) {
            return crate::cardmem::pressure_figures(figures).map_or(0, kept_limit);
        }
        self.limit(figures, kept, previous)
    }

    pub(super) fn limit(self, figures: Option<crate::cardmem::Figures>, kept: u64, previous: u64) -> u64 {
        self.limit_with_reserve(figures, kept, previous, crate::cardmem::FG_RESERVE.load(Relaxed))
    }

    pub(super) fn limit_with_reserve(
        self,
        figures: Option<crate::cardmem::Figures>,
        kept: u64,
        previous: u64,
        reserve: u64,
    ) -> u64 {
        let Some(f) = crate::cardmem::pressure_figures(figures) else { return 0 };
        let base = kept_limit(f);
        let max = match self {
            Self::Default => return roomy_kept_limit(f, kept, previous, reserve),
            Self::Manual(bytes) => return bytes,
            Self::Auto(max) => max,
            Self::Vram => crate::texture_policy::kept_ceiling(f.budget, base),
        };
        // The card already counts kept textures. Limit growth to half the spare
        // space and let trim account for reusable heap space under pressure.
        let spare = f
            .base_target()
            .saturating_sub(f.used)
            .saturating_sub(f.reserve())
            .saturating_sub(reserve);
        let (ceiling, available) = if matches!(self, Self::Vram) {
            // `used` includes this cache. Add it back to find the cache's
            // current-free budget, then retain explicit driver/RT/swapchain
            // headroom and the existing engine reserves.
            let ceiling = max.min(f.budget.saturating_sub(crate::texture_policy::headroom(f.budget)));
            let available = f.budget.saturating_sub(f.used).saturating_add(kept)
                .saturating_sub(crate::texture_policy::headroom(f.budget))
                .saturating_sub(f.reserve()).saturating_sub(reserve);
            (ceiling, available)
        } else {
            (max.min(f.budget.saturating_sub(8 << 30) / 2), spare)
        };
        let next = if matches!(self, Self::Vram) {
            ceiling.min(available)
        } else {
            ceiling.min(kept.saturating_add(available / 2)).max(base)
        };
        if spare > 0 && next > base && previous > base && previous.abs_diff(next) < 256 << 20 {
            if matches!(self, Self::Vram) { previous.min(next) } else { previous.min(ceiling) }
        } else {
            next
        }
    }
}

pub(super) fn kept_cap() -> KeptCap {
    static CAP: OnceLock<KeptCap> = OnceLock::new();
    *CAP.get_or_init(|| {
        let explicit = KeptCap::parse(
            std::env::var("LARP_KEPT_MIPS_MB").ok().as_deref(),
            std::env::var("LARP_KEPT_MIPS_AUTO_GB").ok().as_deref(),
        );
        if matches!(explicit, KeptCap::Default) && crate::texture_policy::vram() {
            KeptCap::Vram
        } else {
            explicit
        }
    })
}

/// The kept textures' bytes left alone while the card is over its target
/// (`LARP_KEPT_FLOOR_MB`, read once; default `0`: none, so over-budget
/// eviction drains the store fully). A floor at or past the kept limit,
/// as a few hundred MiB is on 8-10 GB cards, would turn that eviction off
/// and leave kept levels thrashing in and out on every scope zoom.
/// Adapted from LMB (larp-more-better) v0.6.3 (GPL-3.0-or-later).
pub(super) fn kept_floor() -> u64 {
    static FLOOR: OnceLock<u64> = OnceLock::new();
    *FLOOR.get_or_init(|| {
        let bytes = kept_floor_of(std::env::var("LARP_KEPT_FLOOR_MB").ok().as_deref());
        if bytes > 0 {
            tracing::info!(mb = bytes >> 20, "kept mip levels: over-budget retention floor (LARP_KEPT_FLOOR_MB)");
        }
        bytes
    })
}

pub(super) fn kept_floor_of(asked: Option<&str>) -> u64 {
    asked.and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0).min(1 << 20) << 20
}

#[test]
pub(super) fn kept_floor_defaults_to_zero_so_over_budget_eviction_drains() {
    assert_eq!(kept_floor_of(None), 0);
    assert_eq!(kept_floor_of(Some("")), 0);
    assert_eq!(kept_floor_of(Some("0")), 0);
    assert_eq!(kept_floor_of(Some(" 256 ")), 256 << 20);
    assert_eq!(kept_floor_of(Some("junk")), 0);
    assert_eq!(kept_floor_of(Some("-5")), 0);
    assert_eq!(kept_floor_of(Some("99999999")), 1 << 40);
}

/// The bytes of the kept textures (`crate::hostmem`'s line), read lock-free.
pub(crate) fn kept_bytes() -> u64 {
    KEPT_BYTES.load(Relaxed)
}

// At most one slice per background tick and frame. A single texture
// larger than the byte slice may go alone so it cannot pin the LRU.
pub(super) const COLD_TEXTURES: usize = 16;
pub(super) const COLD_BYTES: u64 = 16 << 20;
pub(super) static COLD_DROPPED: AtomicU64 = AtomicU64::new(0);

/// Cumulative logical evictions. Physical bytes go back only when
/// the last resource on a heap has retired.
pub(crate) fn cold_dropped_bytes() -> u64 {
    COLD_DROPPED.load(Relaxed)
}

/// Force a fresh pressure check without waiting on a thread that may be
/// allocating inside MIPS. The independent query must not reset placement
/// accounting or be cached under the shared sample's id.
pub(crate) fn trim_emergency(figures: Option<crate::cardmem::Figures>) -> u64 {
    if let Ok(mut guard) = MIPS.try_write()
        && let Some(m) = guard.as_mut()
        && !m.store.kept.is_empty()
    {
        m.store.looked = None;
        m.store.trim_at(usize::MAX, crate::frame::current(), 0, KEPT_RAM_LIMITED.load(Acquire), || (0, figures));
        m.store.looked = None;
        sync_kept_bytes(m);
    }
    trim_read_pool(true)
}

/// Called only by the VRAM trim worker. Leave recent zooms and traversal
/// reversals cached, as well as the user's explicit retention policy.
pub(crate) fn trim_cold(f: crate::cardmem::Figures) {
    sample_kept_ram();
    let warm = if f.used >= f.target() / 10 * 9 { 128 << 20 } else { 256 << 20 };
    let floor = warm.max(kept_floor());
    if kept_bytes() <= floor || !matches!(kept_cap(), KeptCap::Default) {
        return;
    }
    let mut gone = Vec::with_capacity(COLD_TEXTURES);
    let Ok(mut guard) = MIPS.try_write() else { return };
    let Some(m) = guard.as_mut() else { return };
    let bytes = m.store.take_cold(crate::frame::current(), floor, |at| crate::host::long_ago(at, 12_000, 180), &mut gone);
    if bytes != 0 {
        sync_kept_bytes(m);
        COLD_DROPPED.fetch_add(bytes, Relaxed);
    }
    drop(guard);
    drop(gone);
}

/// The store's look at the card's memory once per frame (`Host::mips_send`,
/// larpcity #3035): avoids acquiring the global `MIPS` mutex on every split
/// submission within the same frame. Check the pools at most once a frame,
/// and only walk their heaps under memory pressure (LarpCity PR #5691).
///
/// NOTE: Do NOT call `ID3D12Device1::SetResidencyPriority` on `Hosted::made()`
/// resources. They are placed resources (`CreatePlacedResource` inside D3D12MA
/// heaps), and the D3D12 spec forbids `SetResidencyPriority` on placed resources
/// (triggers `DXGI_ERROR_INVALID_CALL` 0x887A0001 when VRAM crosses threshold).
pub(crate) fn submission() {
    sample_kept_ram();
    // Also service a pending prefix before maintenance if a background
    // worker could not be started, even on a submission without uploads.
    if SENT.load(Acquire) != APPLIED.load(Relaxed) {
        try_drain_sent();
    }
    SUBMITTING.set(true);
    maintenance::submit(crate::frame::current());
    SUBMITTING.set(false);
    trace::tick();
    // Before take() acquires OPS. Detiling or waiting with OPS held
    // would block the very publication this submission needs.
    NEEDED.land_needed();
}

// Even if the placement worker cannot start, its preventive scan must
// never take allocator locks in maintenance::submit's inline fallback.
thread_local! {
    pub(super) static SUBMITTING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(super) const SYNC_TRIM_EVICTIONS: usize = 32;

/// Never queue the submission behind a storage worker just to trim the
/// cache (the contention described in MrHumanRebel's VODKA #947). A split
/// submission can retry this frame. Store::release still enforces the cap
/// on every insertion, and taking the required upload ops is independent.
pub(super) fn try_trim(mips: &RwLock<Option<Mips>>, last: &AtomicU64, frame: u64) -> bool {
    if last.load(Relaxed) == frame {
        return false;
    }
    let mut guard = match mips.try_write() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return false,
    };
    if last.load(Relaxed) == frame {
        return false;
    }
    let mut complete = true;
    if let Some(m) = guard.as_mut() {
        complete = m.store.trim_slice(SYNC_TRIM_EVICTIONS);
        if std::ptr::eq(mips, &MIPS) {
            sync_kept_bytes(m);
        }
    }
    if complete {
        last.store(frame, Relaxed);
    }
    true
}

// ---------------------------------------------------------------------------
// Compaction. (LarpCity PR #5691.)
//
// A heap of the host textures' pools goes back to the system only when it is
// empty (`crate::texheap`), and the title's streamed textures come and go a
// few megabytes at a time: after a while of streaming most heaps hold a few
// textures each, and the free space between them is the card's memory held
// for nothing. So while the pools' free space is past their slack
// (`crate::texheap::compaction_wanted`), the textures of the heaps that hold
// least (normally at most half full, `crate::texheap::sparse`) are moved into
// the free space of fuller heaps, a few each frame: kept ones
// (`Store::kept`) are dropped, shown ones copied on the card into a texture
// placed there (`crate::texheap::relocate`, never a new heap) which the
// handles showing them show from then on, as a change's texture is (the
// copy and the exchange are one with a change's: [`exchange`],
// `Host::mips_send`). The texture left is retired as any texture a handle
// stops showing: the slots showing it keep it until their lists have
// finished. A heap whose textures are all gone is the allocator's to give
// back.
//
// What is moved: a handle's shown texture once its first drain's copy is
// behind every list (`Hosted::settled`), with no change of the handle open (a
// change copies from the texture shown at its completion), and every user of
// it a handle that shows it (the store's count): an open change of another
// handle that took it from the store would show it later. A loaded handle's
// texture is moved only while no resource object of the layer's holds it
// (`object_asked`: the object has the texture itself) and its upload has
// gone. Textures of several planes are left where they are.
//
// The worker checks fragmentation at placement pressure, or at 72%
// through 12 GiB if earlier. LARP_COMPACT_TEXTURES=sync always waits
// for placement pressure. Both publish on submit. 0 disables
// compaction, and always forces checks even without pressure.

/// The most bytes and textures moved at one look under VRAM pressure.
pub(super) const COMPACT_MOST_BYTES: u64 = 32 << 20;
