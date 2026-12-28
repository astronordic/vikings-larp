//! Restore missing free-roam rain on build 1.0.2.1.
//!
//! Adapted from @kGierek's rebase (#2326, originally #1652) of Enlil's
//! rain fix (GPL-3.0-or-later), based on KetcappDev's Larp Universal Rain Fix
//! (MIT, <https://github.com/KetcappDev/Larp-Universal-Rain-Fix>).
//!
//! Only the two records being blended can affect this update. Re-read both
//! after every dynamic update, including the first one after a save load.
//! This avoids keeping a table of stale pointers or hooking save loading.
//! F10 publishes a choice. Only the weather thread touches title memory.

use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use larp_game::hooks::{Weather, WeatherGlobals};

/// Executable BLAKE3 for the verified 1.0.2.1 layout.
const IMAGE: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const WEATHER_TYPE_COUNT: usize = 0x0AB4_5E80;
const WEATHER_TYPES_PTR: usize = 0x0AB4_5EB8;
const PREV_TYPE_IDX: usize = 0x0AB4_6190;
const NEXT_TYPE_IDX: usize = 0x0AB4_6194;
const INTERP: usize = 0x0AB4_6198;
/// Negative values let the game sample the weather at the camera.
const RAIN_FX_OVERRIDE: usize = 0x09E6_FFD0;

/// A weather type's record.
const TYPE_STRIDE: usize = 0x38;
/// The type's `ModAtmosphere` timecycle modifier hash (0 when it has none).
const TYPE_ATMOSPHERE: usize = 0x04;
const TYPE_PRESET: usize = 0x28;
const TYPE_KIND: usize = 0x30;
const PRESET_RAIN: usize = 0x18;
/// The cycle's types start here; below are the base types (by their own name).
const FIRST_CYCLE_TYPE: usize = 17;
const MAX_TYPES: u32 = 512;

const RAINY_BASE_TYPES: [usize; 5] = [7, 8, 10, 11, 12];

/// The base type that rains for a wet kind (its name hash), if it is one.
fn rainy_base(kind: u32) -> Option<usize> {
    Some(match kind {
        0x54A6_9840 => 8,  // rain -> rain
        0x7D71_0BF6 => 10, // heavyrain -> thunderstorm
        0xE726_79D5 => 12, // shower -> shower
        0x031E_5073 => 12, // showers -> shower
        0xE7CB_5783 => 10, // heavyshower -> thunderstorm
        0x995C_7F44 => 7,  // drizzle -> drizzle
        0x7C1C_4A13 => 10, // thunderstorm -> thunderstorm
        0x6515_D1FA => 11, // tropicalstorm -> hurricane
        0x320D_0951 => 11, // hurricane -> hurricane
        0xB677_829F => 8,  // thunder -> rain (the game's own thunder is dry)
        0x606D_FA69 => 10, // thunderlightning -> thunderstorm
        _ => return None,
    })
}

/// A `ModPrecipitation` modifier's family (`w_mod_precip_<strength>_<family>`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Precip {
    None,
    Drizzle,
    Rain,
    HeavyRain,
}

/// `ModPrecipitation` tags by name hash (`joaat("w_mod_precip_<n>_<family>")`):
/// family and the rain strength the tag names.
const PRECIPITATION_TAGS: [(u32, Precip, f32); 16] = [
    (0x03AB_85B6, Precip::None, 0.0), // w_mod_precip_0
    (0xCCF4_59BC, Precip::Drizzle, 0.2),
    (0x342D_C4B6, Precip::Drizzle, 0.4),
    (0x2C20_7B4E, Precip::Drizzle, 0.6),
    (0xCE5F_F86F, Precip::Drizzle, 0.8),
    (0x2ADD_2736, Precip::Drizzle, 1.0),
    (0x2F81_3006, Precip::Rain, 0.2),
    (0xDAB7_C79C, Precip::Rain, 0.4),
    (0x7534_96AE, Precip::Rain, 0.6),
    (0x341E_67D4, Precip::Rain, 0.8),
    (0x2045_4440, Precip::Rain, 1.0),
    (0xF959_E7D1, Precip::HeavyRain, 0.2),
    (0xE45B_8E26, Precip::HeavyRain, 0.4),
    (0xF10E_1333, Precip::HeavyRain, 0.6),
    (0x2574_1297, Precip::HeavyRain, 0.8),
    (0x60CE_51BB, Precip::HeavyRain, 1.0),
];

/// The family and rain strength a `ModPrecipitation` tag names, if it is one.
fn precipitation(tag: u32) -> Option<(Precip, f32)> {
    PRECIPITATION_TAGS
        .iter()
        .find(|&&(hash, ..)| hash == tag)
        .map(|&(_, family, strength)| (family, strength))
}

/// The rainy base type for a wet kind, using the type's `ModPrecipitation` tag
/// for showers so the visible rain matches the rain-audio modifier: rain at
/// 60% or more -> RAIN, 40% rain -> DRIZZLE, heavy rain below 60% -> RAIN and
/// from 60% -> THUNDERSTORM (lightning only where the tag asks for real force).
fn rainy_base_for(kind: u32, tag: Option<u32>) -> Option<usize> {
    let base = rainy_base(kind)?;
    if base != 12 {
        return Some(base);
    }
    Some(match tag.and_then(precipitation) {
        Some((Precip::HeavyRain, s)) if s >= 0.6 => 10,
        Some((Precip::HeavyRain, _)) => 8,
        Some((Precip::Rain, s)) if s >= 0.6 => 8,
        Some((Precip::Rain, s)) if s >= 0.4 => 7,
        _ => base,
    })
}

fn sanitize_interp(interp: f32) -> f32 {
    if interp.is_finite() {
        interp.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn blend_rain(prev: f32, next_idx: i32, next: f32, interp: f32) -> f32 {
    if next_idx < 0 {
        prev
    } else {
        prev * (1.0 - interp) + next * interp
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct MappedRegion {
    base: usize,
    end: usize,
    writable: bool,
}

impl MappedRegion {
    const EMPTY: Self = Self {
        base: 0,
        end: 0,
        writable: false,
    };
}

/// Small cache of committed Win32 virtual-memory regions verified via
/// `VirtualQuery`. Avoids calling `VirtualQuery` on every weather tick (which
/// contends on the process-wide Windows VAD lock with GPU page-watch/pager
/// `VirtualProtect`/`VirtualAlloc` calls and stalls the update thread).
/// Invalidated whenever the title's weather table or atmosphere manager root
/// pointer changes or becomes null.
struct MappedCache {
    entries: [MappedRegion; 16],
    len: usize,
    next: usize,
}

impl MappedCache {
    const fn new() -> Self {
        Self {
            entries: [MappedRegion::EMPTY; 16],
            len: 0,
            next: 0,
        }
    }

    fn clear(&mut self) {
        self.len = 0;
        self.next = 0;
    }

    fn record(&mut self, region: MappedRegion) {
        for slot in &mut self.entries[..self.len] {
            if slot.base == region.base && slot.end == region.end {
                slot.writable |= region.writable;
                return;
            }
        }
        if self.len < self.entries.len() {
            self.entries[self.len] = region;
            self.len += 1;
        } else {
            self.entries[self.next] = region;
            self.next = (self.next + 1) % self.entries.len();
        }
    }

    fn check(&mut self, addr: usize, len: usize, write: bool) -> bool {
        let Some(end) = addr.checked_add(len) else {
            return false;
        };
        if addr < 0x10000 || len == 0 {
            return false;
        }
        for entry in &self.entries[..self.len] {
            if entry.base <= addr && end <= entry.end && (!write || entry.writable) {
                return true;
            }
        }
        let Some(region) = query_mapped_region(addr, len, write) else {
            return false;
        };
        self.record(region);
        true
    }
}

impl Default for MappedCache {
    fn default() -> Self {
        Self::new()
    }
}

// Count even probes that bypass the cache, without counting parallel tests.
#[cfg(test)]
thread_local! {
    static REGION_PROBES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Check dynamic title pointers before forming references. The weather thread
// owns the lifetime of the active table and its records throughout this hook.
fn query_mapped_region(addr: usize, len: usize, write: bool) -> Option<MappedRegion> {
    #[repr(C)]
    struct MemoryBasicInformation {
        base_address: usize,
        allocation_base: usize,
        allocation_protect: u32,
        partition_id: u16,
        region_size: usize,
        state: u32,
        protect: u32,
        kind: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualQuery(
            address: *const core::ffi::c_void,
            buffer: *mut MemoryBasicInformation,
            length: usize,
        ) -> usize;
    }
    const MEM_COMMIT: u32 = 0x1000;
    const PAGE_GUARD: u32 = 0x100;
    const READ: u32 = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80;
    const WRITE: u32 = 0x04 | 0x08 | 0x40 | 0x80;
    let end = addr.checked_add(len)?;
    if addr < 0x10000 || len == 0 {
        return None;
    }
    let mut info = std::mem::MaybeUninit::<MemoryBasicInformation>::uninit();
    let size = size_of::<MemoryBasicInformation>();
    #[cfg(test)]
    REGION_PROBES.set(REGION_PROBES.get() + 1);
    // SAFETY: VirtualQuery only probes the address. The output has the Win64 layout.
    if unsafe { VirtualQuery(addr as *const _, info.as_mut_ptr(), size) } != size {
        return None;
    }
    // SAFETY: the complete structure was returned.
    let info = unsafe { info.assume_init() };
    let limit = info.base_address.checked_add(info.region_size)?;
    let writable = info.protect & WRITE != 0;
    let readable = info.protect & READ != 0;
    (info.state == MEM_COMMIT
        && info.protect & PAGE_GUARD == 0
        && if write { writable } else { readable }
        && info.base_address <= addr
        && end <= limit)
        .then_some(MappedRegion {
            base: info.base_address,
            end: limit,
            writable,
        })
}

fn mapped(addr: usize, len: usize, write: bool) -> bool {
    query_mapped_region(addr, len, write).is_some()
}

/// Read an aligned word from a live, checked title range.
///
/// # Safety
/// `addr` must be 4-byte aligned and readable for the duration of the call.
unsafe fn word(addr: usize) -> u32 {
    unsafe { (addr as *const u32).read_volatile() }
}

/// # Safety
/// `addr` must be pointer-aligned and readable for the duration of the call.
unsafe fn pointer(addr: usize) -> usize {
    unsafe { (addr as *const usize).read_volatile() }
}

/// # Safety
/// `addr` must be readable for the duration of the call.
unsafe fn byte(addr: usize) -> u8 {
    unsafe { (addr as *const u8).read_volatile() }
}

fn preset_rain_with(preset: usize, cache: &mut MappedCache) -> Option<f32> {
    if preset == 0 {
        return Some(0.0);
    }
    if !preset.is_multiple_of(4) || !cache.check(preset, PRESET_RAIN + 4, false) {
        return None;
    }
    // SAFETY: the weather update holds this preset live, checked through the rain field.
    let value = f32::from_bits(unsafe { word(preset + PRESET_RAIN) });
    value.is_finite().then(|| value.max(0.0))
}

#[cfg(test)]
fn preset_rain(preset: usize) -> Option<f32> {
    let mut cache = MappedCache::new();
    preset_rain_with(preset, &mut cache)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Types {
    table: usize,
    count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Patch {
    index: usize,
    kind: u32,
    original: usize,
    replacement: usize,
    /// The type's own `ModAtmosphere` modifier hash before we patched it.
    original_atmosphere: u32,
    /// The rainy base type's `ModAtmosphere` hash (0: no override).
    replacement_atmosphere: u32,
    /// The type's `ModPrecipitation` modifier hash, if it names one.
    precipitation: u32,
}

impl Types {
    fn checked_with(table: usize, count: u32, cache: &mut MappedCache) -> Option<Self> {
        let count = count as usize;
        if count <= FIRST_CYCLE_TYPE || count > MAX_TYPES as usize {
            return None;
        }
        (table.is_multiple_of(align_of::<AtomicUsize>())
            && cache.check(table, count * TYPE_STRIDE, true))
        .then_some(Self { table, count })
    }

    #[cfg(test)]
    fn checked(table: usize, count: u32) -> Option<Self> {
        let mut cache = MappedCache::new();
        Self::checked_with(table, count, &mut cache)
    }

    fn record(&self, index: usize) -> Option<usize> {
        (index < self.count).then(|| self.table + index * TYPE_STRIDE)
    }

    fn kind(&self, index: usize, cache: &mut MappedCache) -> Option<u32> {
        let record = self.record(index)?;
        // SAFETY: checked, aligned record within the current table.
        let named = unsafe { pointer(record + TYPE_KIND) };
        if named == 0 {
            return Some(if index < FIRST_CYCLE_TYPE {
                unsafe { word(record) }
            } else {
                0
            });
        }
        if !named.is_multiple_of(4) || !cache.check(named, 4, false) {
            return None;
        }
        // SAFETY: the kind's name hash is live and readable.
        Some(unsafe { word(named) })
    }

    fn slot(&self, index: usize) -> Option<&AtomicUsize> {
        let record = self.record(index)?;
        // SAFETY: checked for read/write, aligned, and never retained beyond this tick.
        Some(unsafe { AtomicUsize::from_ptr((record + TYPE_PRESET) as *mut usize) })
    }

    fn preset(&self, index: usize) -> Option<usize> {
        Some(self.slot(index)?.load(Ordering::Relaxed))
    }

    fn atmosphere_slot(&self, index: usize) -> Option<&AtomicU32> {
        let record = self.record(index)?;
        // SAFETY: checked, aligned record field within the current table.
        Some(unsafe { AtomicU32::from_ptr((record + TYPE_ATMOSPHERE) as *mut u32) })
    }

    fn atmosphere(&self, index: usize) -> Option<u32> {
        Some(self.atmosphere_slot(index)?.load(Ordering::Relaxed))
    }

    fn precipitation_tag(&self, index: usize) -> Option<u32> {
        let record = self.record(index)?;
        // The eight Mod* axes sit in the type record after its name hash; the
        // first is `ModAtmosphere`, which this hook may rewrite, so skip it.
        (1..8)
            // SAFETY: checked, aligned record fields within the current table.
            .map(|i| unsafe { word(record + TYPE_ATMOSPHERE + i * 4) })
            .find(|&v| precipitation(v).is_some())
    }

    // Compute both changes before writing either. If the weather table is
    // partially constructed, retry on the next tick without a partial patch.
    fn sample(
        &self,
        index: usize,
        old: &[Option<Patch>; 2],
        cache: &mut MappedCache,
    ) -> Option<(f32, Option<Patch>)> {
        let current = self.preset(index)?;
        let kind = self.kind(index, cache)?;
        let rain = preset_rain_with(current, cache)?;
        let tag = self.precipitation_tag(index);
        let Some(base) = rainy_base_for(kind, tag) else {
            return Some((rain, None));
        };
        // The game can restore just the preset mid-blend. Keep the original
        // atmosphere while our rainy one is still in the record.
        let ours = old.iter().flatten().find(|p| {
            p.index == index
                && p.kind == kind
                && (p.replacement == current
                    || (p.original == current
                        && self.atmosphere(index) == Some(p.replacement_atmosphere)))
        });
        let original = ours.map_or(current, |p| p.original);
        let original_rain = if original == current {
            rain
        } else {
            preset_rain_with(original, cache)?
        };
        // When the type's own data rains, keep it (the patch then only syncs
        // the atmosphere); otherwise borrow the rainy base type's data.
        let (replacement, amount) = if original_rain > 0.0 {
            (original, original_rain)
        } else {
            let replacement = self.preset(base)?;
            let amount = if replacement == current {
                rain
            } else {
                preset_rain_with(replacement, cache)?
            };
            (replacement, amount)
        };
        // The tag's strength is a floor: it never weakens the data's own rain.
        let amount = tag
            .and_then(precipitation)
            .map_or(amount, |(_, strength)| amount.max(strength));
        if amount <= 0.0 {
            return None;
        }
        // A wet type's own `ModAtmosphere` (clear, high pressure) would keep a
        // sunny sky over the rain, whether or not its data is swapped.
        let original_atmosphere = match ours {
            Some(p) => p.original_atmosphere,
            None => self.atmosphere(index)?,
        };
        let replacement_atmosphere = self.atmosphere(base)?;
        if replacement == original && replacement_atmosphere == original_atmosphere {
            return Some((amount, None));
        }
        Some((
            amount,
            Some(Patch {
                index,
                kind,
                original,
                replacement,
                original_atmosphere,
                replacement_atmosphere,
                precipitation: tag.unwrap_or(0),
            }),
        ))
    }

    fn has_missing_rain(&self, blend: Blend, cache: &mut MappedCache) -> bool {
        let mut wet_preset_rain = |index: i32| {
            let index = usize::try_from(index).ok()?;
            rainy_base(self.kind(index, cache)?)?;
            preset_rain_with(self.preset(index)?, cache)
        };
        let t = sanitize_interp(blend.interp);
        ((blend.next < 0 || t < 1.0) && wet_preset_rain(blend.prev) == Some(0.0))
            || (blend.next >= 0 && t > 0.0 && wet_preset_rain(blend.next) == Some(0.0))
    }

    fn plan(
        &self,
        blend: Blend,
        old: &[Option<Patch>; 2],
        cache: &mut MappedCache,
    ) -> Option<Plan> {
        let (prev, a) = self.sample(usize::try_from(blend.prev).ok()?, old, cache)?;
        let (next, b) = if blend.next == -1 || blend.next == blend.prev {
            (prev, None)
        } else {
            self.sample(usize::try_from(blend.next).ok()?, old, cache)?
        };
        let amount = blend_rain(prev, blend.next, next, sanitize_interp(blend.interp));
        if amount <= 0.0 {
            return None;
        }
        let patches = [a, b];
        if patches != *old && patches.iter().any(Option::is_some) {
            for base in RAINY_BASE_TYPES {
                if preset_rain_with(self.preset(base)?, cache)? <= 0.0 {
                    return None;
                }
            }
        }
        Some(Plan {
            patches,
            intensity: amount.min(1.0),
        })
    }

    fn restore(&self, patch: Patch, cache: &mut MappedCache) {
        // A load can rebuild a table in place. Never replace a different kind,
        // a new game-owned preset or a pointer whose old allocation is gone.
        if self.kind(patch.index, cache) != Some(patch.kind) {
            return;
        }
        let Some(slot) = self.slot(patch.index) else {
            return;
        };
        let preset = slot.load(Ordering::Relaxed);
        if patch.original != patch.replacement
            && preset == patch.replacement
            && preset_rain_with(patch.original, cache).is_some()
        {
            let _ = slot.compare_exchange(
                patch.replacement,
                patch.original,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
        // The atmosphere goes back on its own, also when the game already put
        // the preset back, but not into a record that now holds another preset.
        if patch.original_atmosphere != patch.replacement_atmosphere
            && (preset == patch.replacement || preset == patch.original)
            && let Some(atmosphere) = self.atmosphere_slot(patch.index)
        {
            let _ = atmosphere.compare_exchange(
                patch.replacement_atmosphere,
                patch.original_atmosphere,
                Ordering::Relaxed,
                Ordering::Relaxed,
            );
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Blend {
    prev: i32,
    next: i32,
    interp: f32,
}

struct Plan {
    patches: [Option<Patch>; 2],
    intensity: f32,
}

#[derive(Default)]
struct State {
    table: Option<Types>,
    patches: [Option<Patch>; 2],
    // Original and last written bits, so even a nonstandard override round-trips exactly.
    fx: Option<(u32, u32)>,
    // Last logged engagement state: Some((prev, next, patched_count)) when active, None when idle.
    logged_active: Option<(i32, i32, u8)>,
    logged_disabled_wet: bool,
    // Root pointers (`WEATHER_TYPES_PTR`, `atmos_preset_mgr_ptr`) for `mapped_cache` invalidation.
    last_roots: (usize, usize),
    mapped_cache: MappedCache,
}

impl State {
    fn release_fx(&mut self, fx: &AtomicU32) {
        if let Some((original, mine)) = self.fx.take() {
            let _ = fx.compare_exchange(mine, original, Ordering::Relaxed, Ordering::Relaxed);
        }
    }

    fn update(&mut self, types: Option<Types>, blend: Option<Blend>, fx: &AtomicU32) {
        let Some(types) = types else {
            // A transient invalid table or count drops our FX override but keeps
            // remembered preset patches so disabling later can still restore them
            // if the same table returns.
            self.release_fx(fx);
            return;
        };
        if self.table.is_some_and(|old| old.table != types.table) {
            self.release_fx(fx);
            self.patches = [None; 2];
        }
        self.table = Some(types);
        let plan = blend.and_then(|b| types.plan(b, &self.patches, &mut self.mapped_cache));
        let wanted = plan.as_ref().map_or([None; 2], |p| p.patches);
        let mut kept_unresolved = [None; 2];
        let mut unresolved_n = 0usize;
        for &patch in self.patches.iter().flatten() {
            if !wanted.contains(&Some(patch)) {
                if patch.index < types.count {
                    types.restore(patch, &mut self.mapped_cache);
                } else if unresolved_n < kept_unresolved.len() {
                    kept_unresolved[unresolved_n] = Some(patch);
                    unresolved_n += 1;
                }
            }
        }
        if unresolved_n != 0 {
            // A transiently shrunk count hid an owned patch at the same table
            // address. Restore any remaining owned patches that are still in
            // bounds, release FX, and keep only the unresolved patches until
            // the table count recovers so disabling/missions can still restore
            // every slot we touched.
            for &patch in self.patches.iter().flatten() {
                if wanted.contains(&Some(patch)) && patch.index < types.count {
                    types.restore(patch, &mut self.mapped_cache);
                }
            }
            self.patches = kept_unresolved;
            self.release_fx(fx);
            return;
        }
        for (i, change) in wanted.iter().enumerate() {
            let Some(patch) = *change else { continue };
            let Some(slot) = types.slot(patch.index) else {
                continue;
            };
            let owned_before = self.patches.contains(&Some(patch));
            let preset_mine = slot.load(Ordering::Relaxed) == patch.replacement;
            let atmosphere_slot = (patch.original_atmosphere != patch.replacement_atmosphere)
                .then(|| types.atmosphere_slot(patch.index))
                .flatten();
            let atmosphere_mine = atmosphere_slot
                .is_none_or(|a| a.load(Ordering::Relaxed) == patch.replacement_atmosphere);
            if owned_before && preset_mine && atmosphere_mine {
                continue;
            }
            let mut wrote_preset = false;
            if !preset_mine {
                if slot
                    .compare_exchange(
                        patch.original,
                        patch.replacement,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_err()
                {
                    // Roll back only slots we acquired or already owned. A game
                    // write that won this comparison must be left alone.
                    for &p in wanted[..i].iter().chain(&self.patches).flatten() {
                        types.restore(p, &mut self.mapped_cache);
                    }
                    self.patches = [None; 2];
                    self.release_fx(fx);
                    return;
                }
                wrote_preset = true;
            }
            if let Some(atmosphere) = atmosphere_slot
                && atmosphere.load(Ordering::Relaxed) != patch.replacement_atmosphere
                && atmosphere
                    .compare_exchange(
                        patch.original_atmosphere,
                        patch.replacement_atmosphere,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    )
                    .is_err()
            {
                if wrote_preset {
                    let _ = slot.compare_exchange(
                        patch.replacement,
                        patch.original,
                        Ordering::Relaxed,
                        Ordering::Relaxed,
                    );
                }
                for &p in wanted[..i].iter().chain(&self.patches).flatten() {
                    types.restore(p, &mut self.mapped_cache);
                }
                self.patches = [None; 2];
                self.release_fx(fx);
                return;
            }
        }
        self.patches = wanted;
        let Some(plan) = plan else {
            self.release_fx(fx);
            return;
        };
        let now = fx.load(Ordering::Relaxed);
        let owned = self.fx.filter(|&(_, mine)| mine == now);
        if owned.is_none() {
            self.fx = None;
            let current = f32::from_bits(now);
            // Acquire only from the game's finite negative inactive sentinel (e.g. -1.0).
            if !(current.is_finite() && current < 0.0) {
                return;
            }
        }
        let original = owned.map_or(now, |(saved, _)| saved);
        let mine = plan.intensity.to_bits();
        if self.fx == Some((original, mine)) && now == mine {
            return;
        }
        if fx
            .compare_exchange(now, mine, Ordering::Relaxed, Ordering::Relaxed)
            .is_ok()
        {
            self.fx = Some((original, mine));
        }
    }
}

struct Site {
    base: usize,
    globals: WeatherGlobals,
    default_on: bool,
}

static SITE: OnceLock<Site> = OnceLock::new();
static STATE: Mutex<State> = Mutex::new(State {
    table: None,
    patches: [None; 2],
    fx: None,
    logged_active: None,
    logged_disabled_wet: false,
    last_roots: (0, 0),
    mapped_cache: MappedCache::new(),
});
static ORIG_UPDATE_DYNAMIC: AtomicUsize = AtomicUsize::new(0);

fn supported(hash: &str) -> Option<Weather> {
    if hash != IMAGE {
        return None;
    }
    larp_game::hooks::hooks(hash)?.weather
}

fn valid_image(base: usize, size: usize, w: &Weather) -> bool {
    let g = &w.globals;
    let fields = [
        (WEATHER_TYPES_PTR, 8),
        (WEATHER_TYPE_COUNT, 4),
        (PREV_TYPE_IDX, 4),
        (NEXT_TYPE_IDX, 4),
        (INTERP, 4),
        (RAIN_FX_OVERRIDE, 4),
        (g.on_mission_flag, 1),
        (g.atmos_preset_mgr_ptr, 8),
        (g.force_type_idx, 4),
        (g.override_type_idx, 4),
    ];
    let f = w.update_dynamic;
    base >= 0x10000
        && base.checked_add(size).is_some()
        && f.rva
            .checked_add(f.entry.len())
            .is_some_and(|end| end <= size)
        && mapped(base + f.rva, f.entry.len(), false)
        && fields.into_iter().all(|(rva, len)| {
            rva.checked_add(len).is_some_and(|end| end <= size)
                && (base + rva).is_multiple_of(len)
                && mapped(base + rva, len, rva == RAIN_FX_OVERRIDE)
        })
}

impl Site {
    /// True only when a story mission or cutscene atmosphere manager owns weather.
    /// Free-roam weather locks (`force_type_idx`, `override_type_idx`, `over_type_idx`,
    /// `freeze_weather`) are intentionally allowed so player/trainer weather selection
    /// still receives working rain presets and falling drops.
    fn mission_or_cutscene_with(&self, cache: &mut MappedCache) -> bool {
        let g = &self.globals;
        // SAFETY: valid_image checked each fixed global before installation.
        unsafe {
            if byte(self.base + g.on_mission_flag) != 0 {
                return true;
            }
            let mgr = pointer(self.base + g.atmos_preset_mgr_ptr);
            mgr != 0
                && (!mgr.is_multiple_of(4) || !cache.check(mgr, 8, false) || word(mgr + 4) != 0)
        }
    }

    #[cfg(test)]
    fn mission_or_cutscene(&self) -> bool {
        let mut cache = MappedCache::new();
        self.mission_or_cutscene_with(&mut cache)
    }

    /// Resolve the active weather blend, honoring forced/overridden weather indices
    /// before falling back to the dynamic cycle's prev/next/interp fields.
    fn active_blend(&self) -> Blend {
        let g = &self.globals;
        // SAFETY: valid_image checked each fixed global before installation.
        unsafe {
            let override_idx = word(self.base + g.override_type_idx) as i32;
            if override_idx >= 0 {
                return Blend {
                    prev: override_idx,
                    next: -1,
                    interp: 0.0,
                };
            }
            let force_idx = word(self.base + g.force_type_idx) as i32;
            if force_idx >= 0 {
                return Blend {
                    prev: force_idx,
                    next: -1,
                    interp: 0.0,
                };
            }
            Blend {
                prev: word(self.base + PREV_TYPE_IDX) as i32,
                next: word(self.base + NEXT_TYPE_IDX) as i32,
                interp: f32::from_bits(word(self.base + INTERP)),
            }
        }
    }
}

/// # Safety
/// Call only synchronously on the title's weather thread immediately after the
/// dynamic weather update, while the title owns and keeps the active records live.
/// `STATE` serializes only Rust-side bookkeeping, not foreign game writers.
pub(crate) unsafe fn tick() {
    let Some(site) = SITE.get() else { return };
    let enabled = larp_hle::settings::rain_fix().unwrap_or(site.default_on);
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: SITE was validated at install and the caller keeps the records live.
    unsafe { tick_at(site, &mut state, enabled) }
}

// Same safety requirements as tick, with a validated site and exclusive state.
unsafe fn tick_at(site: &Site, state: &mut State, enabled: bool) {
    let check_disabled_rain =
        !enabled && !state.logged_disabled_wet && tracing::enabled!(tracing::Level::INFO);
    if !enabled && !check_disabled_rain && state.fx.is_none() && state.patches == [None; 2] {
        return;
    }
    // SAFETY: on the weather thread after its update. All globals were checked
    // at install. Only this tick holds references into the live weather table.
    unsafe {
        let base = site.base;
        let raw_table = pointer(base + WEATHER_TYPES_PTR);
        let raw_mgr = pointer(base + site.globals.atmos_preset_mgr_ptr);
        if raw_table == 0 || (raw_table, raw_mgr) != state.last_roots {
            state.mapped_cache.clear();
            state.last_roots = (raw_table, raw_mgr);
        }
        let types = Types::checked_with(
            raw_table,
            word(base + WEATHER_TYPE_COUNT),
            &mut state.mapped_cache,
        );
        let mission = site.mission_or_cutscene_with(&mut state.mapped_cache);
        let blend = (enabled && !mission).then(|| site.active_blend());
        let fx = AtomicU32::from_ptr((base + RAIN_FX_OVERRIDE) as *mut u32);
        state.update(types, blend, fx);
        // Inspect only contributing records, after restoring any live F10 patches.
        if check_disabled_rain
            && !mission
            && let Some(types) = types
            && types.has_missing_rain(site.active_blend(), &mut state.mapped_cache)
        {
            state.logged_disabled_wet = true;
            tracing::info!("rain fix: disabled, active wet weather has a dry preset");
        }
        let active_key = state.fx.map(|(_, mine)| {
            let b = blend.unwrap_or(Blend {
                prev: -1,
                next: -1,
                interp: 0.0,
            });
            let patched = state.patches.iter().flatten().count() as u8;
            (b.prev, b.next, patched, f32::from_bits(mine))
        });
        let compact = active_key.map(|(p, n, c, _)| (p, n, c));
        if compact != state.logged_active {
            state.logged_active = compact;
            if let Some((prev, next, patched, intensity)) = active_key {
                let atmosphere = state
                    .patches
                    .iter()
                    .flatten()
                    .find(|p| p.original_atmosphere != p.replacement_atmosphere)
                    .map(|p| {
                        format!(
                            "{:#010x}->{:#010x}",
                            p.original_atmosphere, p.replacement_atmosphere
                        )
                    })
                    .unwrap_or_default();
                let precipitation = state
                    .patches
                    .iter()
                    .flatten()
                    .map(|p| p.precipitation)
                    .find(|&p| p != 0)
                    .map(|p| format!("{p:#010x}"))
                    .unwrap_or_default();
                tracing::info!(
                    prev,
                    next,
                    patched,
                    intensity,
                    atmosphere = %atmosphere,
                    precipitation = %precipitation,
                    "rain fix: driving falling rain"
                );
            } else {
                let reason = if !enabled {
                    "disabled"
                } else if mission {
                    "mission_or_cutscene"
                } else {
                    "dry_or_external"
                };
                tracing::info!(reason, "rain fix: released");
            }
        }
    }
}

extern "system" fn hook_update_dynamic() {
    // SAFETY: detour publishes the trampoline before any title thread runs.
    let orig: extern "system" fn() =
        unsafe { std::mem::transmute(ORIG_UPDATE_DYNAMIC.load(Ordering::Acquire)) };
    orig();
    // SAFETY: this is the title thread immediately after the original update.
    unsafe { tick() };
}

fn rain_fix_default(value: Option<&str>) -> bool {
    !value.map(str::trim).is_some_and(|v| {
        v == "0" || v.eq_ignore_ascii_case("off") || v.eq_ignore_ascii_case("false")
    })
}

/// Install before the title starts, even when initially off, so F10 works
/// without restarting. Share the built-in weather hook if it was installed.
pub(crate) fn install(hash: &str, base: usize, size: usize, weather_hooked: bool) {
    let Some(w) = supported(hash) else { return };
    if !valid_image(base, size, &w) {
        tracing::warn!("rain fix: invalid weather image ranges");
        return;
    }
    if !weather_hooked {
        let f = w.update_dynamic;
        // SAFETY: exact build, mapped function bounds checked above. The
        // loader checks all displaced bytes before writing the detour.
        if let Err(e) = unsafe {
            larp_loader::detour(
                base + f.rva,
                f.entry,
                f.rip_relative,
                hook_update_dynamic as *const () as usize,
                &ORIG_UPDATE_DYNAMIC,
            )
        } {
            tracing::warn!("rain fix: weather update hook unavailable: {e}");
            return;
        }
    }
    let default_on = rain_fix_default(std::env::var("LARP_RAIN_FIX").ok().as_deref());
    let _ = SITE.set(Site {
        base,
        globals: w.globals,
        default_on,
    });
    larp_hle::settings::set_rain_hook_available();
    tracing::info!(
        enabled = larp_hle::settings::rain_fix().unwrap_or(default_on),
        "rain fix: live toggle available"
    );
}

#[cfg(test)]
mod tests;
