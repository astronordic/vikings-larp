//! Direct guest engine CPU micro-architectural optimizations.
//!
//! Adapted from larp-more-better v0.6.3 (`apps/larp/src/title_opt.rs`,
//! `title_opt/priority_scan.rs`, `title_opt/rt_collector.rs`),
//! GPL-3.0-or-later.
//!
//! Every lever here patches the retail Scarlett title image (`TITLE_IMAGE_BLAKE3`)
//! and does nothing on any other build. Each one compares the exact bytes it
//! replaces (prologues, whole instruction spans, full function bodies) before
//! writing a single byte, and leaves the code as it was on any mismatch.
//!
//! In Tequila, the **four proven bit-exact levers default ON** (`1`, each with
//! an independent `=0` opt-out); the remaining levers stay **default OFF** (`0`),
//! including **`LARP_FAST_TANF`** (not bit-exact):
//!
//! - `LARP_PSO_CACHE=0|1` (default `1`): per-thread 2-way 128-set (256-entry) L1
//!   cache over `0xb5a5d0` (`gfxPsoCache::Lookup`) paired with teardown generation
//!   tracking on `0x2482c70`, keyed on the exact 64-bit content hashes with
//!   proven Scarlett state-table slot bounds (`blend < 512`, `ds < 270`,
//!   `rs < 78`). `LARP_PSO_CACHE_VERIFY=1` (default `0`) additionally calls the
//!   original on every hit and counts/logs parity mismatches (diagnostic; slower).
//! - `LARP_CAS_TO_LOCK_ADD=0|1` (default `1`, alias `LARP_RAGE_REFCOUNT_PATCH`):
//!   exact byte-verified 44-site `[gfxContext + 0x12198]` CAS-loop replacement (`12`
//!   direct `LOCK ADD` on locally dead-output RVAs + `31` result-and-flag-
//!   preserving `LOCK XADD` sequences + `1` `LOCK XADD` without trailing `cmp`
//!   at `0x325b229`, where `0x325b257` overwrites flags before any use).
//!   All-or-nothing: an interior-branch/unwind proof over the whole image and a
//!   byte check of all 44 spans run before the first write.
//! - `LARP_FAST_SCAN_4DA9EC0=0|1` (default `1`): AVX2 128-byte `vptest` sparse
//!   scan replacing `0x4da9ec0`'s two qword loops (same callback order, same zeroing).
//! - `LARP_DIV4_PATCH=0|1` (default `1`): `0x4d9f2f8` `div rcx` (constant divisor
//!   4, proven from the helper and table) -> `shr eax, 2`.
//! - `LARP_RT_COLLECTOR_PREFETCH=1` (default `0`): four-record lookahead prefetch
//!   in the RT scene collector's current 24-byte record segment (`rt_collector.rs`).
//! - `LARP_FAST_SCAN_4D9D9F0=1` (default `0`): native priority-ordered queue scan
//!   for the scheduler at `0x4d9d9f0` (`priority_scan.rs`).
//! - `LARP_FAST_TANF=1` (default `0`, **keep off**): IAT redirect of `tanf` to a
//!   Padé [7/6] rational (<= 1 ULP vs. the CRT in tests). Not bit-exact.

use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

mod priority_scan;

mod rt_collector;

const TITLE_IMAGE_BLAKE3: &str = "b99f876b74d4a77f03af5f878223b27bd647b5c35a79d5decd9f716504239e93";

const PSO_LOOKUP_RVA: usize = 0x00b5_a5d0;
/// `push r15; push r14; push r13` (6 bytes, 0 RIP-relative operands).
const PSO_LOOKUP_PROLOGUE: [u8; 6] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55];

const PSO_TEARDOWN_RVA: usize = 0x0248_2c70;
/// `push r14; push rsi; push rdi; push rbp; push rbx` (6 bytes, 0 RIP-relative operands).
const PSO_TEARDOWN_PROLOGUE: [u8; 6] = [0x41, 0x56, 0x56, 0x57, 0x55, 0x53];

/// Global PSO hash table capacity (`u32`) and entries pointer (`usize`).
const PSO_TABLE_CAP_RVA: usize = 0x075d_5ad8;
const PSO_TABLE_PTR_RVA: usize = 0x075d_5ae0;
/// Inline pointer arrays for Blend (`u16`), Depth-Stencil (`u16`), and Rasterizer (`u8`) states.
const BLEND_TBL_RVA: usize = 0x075a_7ee0;
const DS_TBL_RVA: usize = 0x075a_58d0;
const RS_TBL_RVA: usize = 0x075a_5080;
/// Global fallback Depth-Stencil `u16` slot read when `desc[0x1f] == 0`.
const DS_FALLBACK_RVA: usize = 0x09dd_6f40;

/// Exact Scarlett state-table slot capacities proven from disposal loops
/// `0x2475ac0` (`-0x400 / 2`), `0x2475b00` (`-0x21c / 2`), `0x2475b40` (`-0x9c / 2`).
const BLEND_TBL_CAP: usize = 512;
const DS_TBL_CAP: usize = 270;
const RS_TBL_CAP: usize = 78;

const PSO_SETS: usize = 128;
const PSO_GEN_MASK: u64 = (1u64 << 40) - 1;

/// IAT slot for `api-ms-win-crt-math-l1-1-0.dll!tanf` (called 4-5x per call in `#2 self 0x3261fd0`).
const TANF_IAT_RVA: usize = 0x0679_4710;

static TITLE_BASE: AtomicUsize = AtomicUsize::new(0);
static ORIG_PSO_LOOKUP: AtomicUsize = AtomicUsize::new(0);
static ORIG_PSO_TEARDOWN: AtomicUsize = AtomicUsize::new(0);
static ORIG_TANF: AtomicUsize = AtomicUsize::new(0);

/// Monotonic generation bumped on `0x2482c70` entry/exit (and non-empty -> empty transitions).
/// Always mapped to a non-zero 40-bit tag in `PsoEntry::tail_lo_gen`. PSO L1 cache
/// invalidation is driven by `hook_pso_teardown` whenever the global PSO table
/// resets, so steady-state frames keep warm L1 entries.
static PSO_GEN: AtomicU64 = AtomicU64::new(1);
static TABLE_WAS_NONEMPTY: AtomicBool = AtomicBool::new(false);
static PSO_CACHE_VERIFY: AtomicBool = AtomicBool::new(false);
static PSO_PARITY_OK: AtomicU64 = AtomicU64::new(0);
static PSO_PARITY_MISMATCH: AtomicU64 = AtomicU64::new(0);

fn parse_bool_str(v: &str) -> Option<bool> {
    match v.trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" | "no" => Some(false),
        "1" | "true" | "on" | "yes" => Some(true),
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LeverConfig {
    pso_on: bool,
    pso_verify: bool,
    cas_on: bool,
    div4_on: bool,
    tanf_on: bool,
    scan_on: bool,
    rt_prefetch_on: bool,
    priority_scan_on: bool,
}

impl LeverConfig {
    fn from_lookup(mut get: impl FnMut(&str) -> Option<String>) -> Self {
        let mut flag = |name: &str| get(name).as_deref().and_then(parse_bool_str);
        Self {
            pso_on: flag("LARP_PSO_CACHE").unwrap_or(true),
            pso_verify: flag("LARP_PSO_CACHE_VERIFY").unwrap_or(false),
            cas_on: flag("LARP_CAS_TO_LOCK_ADD")
                .or_else(|| flag("LARP_RAGE_REFCOUNT_PATCH"))
                .unwrap_or(true),
            div4_on: flag("LARP_DIV4_PATCH").unwrap_or(true),
            // Not bit-exact: keep strictly default OFF.
            tanf_on: flag("LARP_FAST_TANF").unwrap_or(false),
            scan_on: flag("LARP_FAST_SCAN_4DA9EC0").unwrap_or(true),
            rt_prefetch_on: flag("LARP_RT_COLLECTOR_PREFETCH").unwrap_or(false),
            priority_scan_on: flag("LARP_FAST_SCAN_4D9D9F0").unwrap_or(false),
        }
    }

    fn any_enabled(self) -> bool {
        self.pso_on
            || self.cas_on
            || self.div4_on
            || self.tanf_on
            || self.scan_on
            || self.rt_prefetch_on
            || self.priority_scan_on
    }
}

#[inline(always)]
fn bump_pso_gen(counter: &AtomicU64) -> u64 {
    let mut cur = counter.load(Ordering::Acquire);
    loop {
        let mut next = (cur.wrapping_add(1)) & PSO_GEN_MASK;
        if next == 0 {
            next = 1;
        }
        match counter.compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => return next,
            Err(actual) => cur = actual,
        }
    }
}

#[inline(always)]
fn load_pso_gen(counter: &AtomicU64) -> u64 {
    let g = counter.load(Ordering::Acquire) & PSO_GEN_MASK;
    if g == 0 { 1 } else { g }
}

/// 64-byte cache-line-aligned content-keyed PSO cache entry.
#[repr(C, align(64))]
#[derive(Clone, Copy, Default)]
struct PsoEntry {
    prog_hash: u64,   // *(u64*)(prog + 0x68)
    blend_hash: u64,  // *(u64*)(BLEND_TBL[u16@(desc+0x10)] + 8)
    ds_hash: u64,     // *(u64*)(DS_TBL[eff_ds_u16] + 8)
    rs_hash: u64,     // *(u64*)(RS_TBL[u8@(desc+0x14)] + 8)
    tail_hi: u64,     // *(u64*)(desc + 0x18) [bytes 0x18..0x20, incl. 0x1f DSVFormat]
    tail_lo_gen: u64, // low 24b = (desc[0x15]&0x7f) | (desc[0x16]<<8) | (desc[0x17]<<16); high 40b = pso_gen (nonzero)
    pso: usize,
    _pad: usize,
}

const _: () = {
    assert!(std::mem::size_of::<PsoEntry>() == 64);
    assert!(std::mem::align_of::<PsoEntry>() == 64);
};

#[derive(Clone, Copy, PartialEq, Eq)]
struct PsoKey {
    prog_hash: u64,
    blend_hash: u64,
    ds_hash: u64,
    rs_hash: u64,
    tail_hi: u64,
    tail_lo_gen: u64,
}

impl PsoKey {
    #[inline(always)]
    fn set_index(&self) -> usize {
        let mut h = self.prog_hash
            ^ self.blend_hash.wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ self.ds_hash.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ self.rs_hash.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ self.tail_hi.wrapping_mul(0x517c_c1b7_2722_0a95)
            ^ (self.tail_lo_gen & 0x00FF_FFFF).wrapping_mul(0x2545_f491_4f6c_dd1d);
        h ^= h >> 32;
        h ^= h >> 16;
        (h as usize) & (PSO_SETS - 1)
    }

    #[inline(always)]
    fn matches(&self, e: &PsoEntry) -> bool {
        e.tail_lo_gen == self.tail_lo_gen
            && e.prog_hash == self.prog_hash
            && e.blend_hash == self.blend_hash
            && e.ds_hash == self.ds_hash
            && e.rs_hash == self.rs_hash
            && e.tail_hi == self.tail_hi
    }
}

struct PsoCache {
    sets: [[PsoEntry; 2]; PSO_SETS],
    lru: [u8; PSO_SETS],
}

impl PsoCache {
    fn new() -> Self {
        Self {
            sets: [[PsoEntry::default(); 2]; PSO_SETS],
            lru: [0; PSO_SETS],
        }
    }

    #[inline(always)]
    fn lookup(&mut self, set_idx: usize, key: &PsoKey) -> usize {
        let set = &self.sets[set_idx];
        // Repeated draws tend to reuse the most recent way. A hit there
        // needs neither the other cache line nor an LRU write.
        let lru = self.lru[set_idx] as usize;
        let recent = &set[lru ^ 1];
        if key.matches(recent) {
            return recent.pso;
        }
        if key.matches(&set[lru]) {
            self.lru[set_idx] ^= 1;
            return set[lru].pso;
        }
        0
    }

    #[inline(always)]
    fn insert(&mut self, set_idx: usize, key: &PsoKey, pso: usize) {
        let way = if key.matches(&self.sets[set_idx][0]) {
            0
        } else if key.matches(&self.sets[set_idx][1]) {
            1
        } else {
            (self.lru[set_idx] & 1) as usize
        };
        self.sets[set_idx][way] = PsoEntry {
            prog_hash: key.prog_hash,
            blend_hash: key.blend_hash,
            ds_hash: key.ds_hash,
            rs_hash: key.rs_hash,
            tail_hi: key.tail_hi,
            tail_lo_gen: key.tail_lo_gen,
            pso,
            _pad: 0,
        };
        self.lru[set_idx] = (way ^ 1) as u8;
    }
}

thread_local! {
    /// Heap-allocated per-thread PSO L1 cache (`Box` keeps the 16 KiB array off the
    /// guest thread's stack, and `RefCell::try_borrow_mut` makes nested/re-entrant
    /// lookups cleanly bypass the cache instead of panicking or aliasing).
    static TL_PSO_CACHE: RefCell<Option<Box<PsoCache>>> = const { RefCell::new(None) };
}

#[derive(Clone, Copy)]
struct GuestPsoTables {
    table_cap: *const u32,
    table_ptr: *const usize,
    blend_tbl: *const *const u8,
    ds_tbl: *const *const u8,
    rs_tbl: *const *const u8,
    ds_fallback: *const u16,
}

impl GuestPsoTables {
    #[inline(always)]
    fn from_base(base: usize) -> Self {
        Self {
            table_cap: (base + PSO_TABLE_CAP_RVA) as *const u32,
            table_ptr: (base + PSO_TABLE_PTR_RVA) as *const usize,
            blend_tbl: (base + BLEND_TBL_RVA) as *const *const u8,
            ds_tbl: (base + DS_TBL_RVA) as *const *const u8,
            rs_tbl: (base + RS_TBL_RVA) as *const *const u8,
            ds_fallback: (base + DS_FALLBACK_RVA) as *const u16,
        }
    }

    #[inline(always)]
    unsafe fn table_live(&self) -> bool {
        // SAFETY: caller guarantees mapped title globals for the live process.
        let cap = unsafe { self.table_cap.read_volatile() };
        let ptr = unsafe { self.table_ptr.read_volatile() };
        cap != 0 && ptr != 0
    }

    /// Computes the content-hash `PsoKey` matching `0xb5a5d0` (`0xb5a5e0..0xb5a694`),
    /// enforcing exact Scarlett state-table slot bounds (`blend < 512`, `ds < 270`,
    /// `rs < 78`, including the effective DS fallback slot) before any table read.
    /// Returns `None` on out-of-bounds slots, null pointers, or custom `VtxDecl`.
    #[inline(always)]
    unsafe fn extract_key(&self, desc: *const u8, pso_gen: u64) -> Option<PsoKey> {
        if desc.is_null() {
            return None;
        }
        // SAFETY: valid 32-byte guest PSO descriptor from `0xb5a5d0` caller.
        let prog = unsafe { (desc as *const *const u8).read() };
        if prog.is_null() {
            return None;
        }
        // Match `0xb5a5fc..0xb5ad06`: fast path iff `desc[+8] == null` OR
        // `prog[+8] == null` OR `(prog[+8][+0x56] & 0x10) != 0`.
        let extra = unsafe { (desc.add(8) as *const *const u8).read() };
        if !extra.is_null() {
            let prog8 = unsafe { (prog.add(8) as *const *const u8).read() };
            if !prog8.is_null() && unsafe { (*prog8.add(0x56) & 0x10) == 0 } {
                return None;
            }
        }

        let blend_slot = usize::from(unsafe { (desc.add(0x10) as *const u16).read_unaligned() });
        if blend_slot >= BLEND_TBL_CAP {
            return None;
        }
        let tail_hi = unsafe { (desc.add(0x18) as *const u64).read_unaligned() };
        let dsv_format = (tail_hi >> 56) as u8;
        let ds_slot = if dsv_format == 0 {
            usize::from(unsafe { self.ds_fallback.read_volatile() })
        } else {
            usize::from(unsafe { (desc.add(0x12) as *const u16).read_unaligned() })
        };
        if ds_slot >= DS_TBL_CAP {
            return None;
        }
        let rs_slot = usize::from(unsafe { *desc.add(0x14) });
        if rs_slot >= RS_TBL_CAP {
            return None;
        }

        let blend_ptr = unsafe { self.blend_tbl.add(blend_slot).read_volatile() };
        if blend_ptr.is_null() {
            return None;
        }
        let ds_ptr = unsafe { self.ds_tbl.add(ds_slot).read_volatile() };
        if ds_ptr.is_null() {
            return None;
        }
        let rs_ptr = unsafe { self.rs_tbl.add(rs_slot).read_volatile() };
        if rs_ptr.is_null() {
            return None;
        }

        let prog_hash = unsafe { (prog.add(0x68) as *const u64).read() };
        let blend_hash = unsafe { (blend_ptr.add(8) as *const u64).read() };
        let ds_hash = unsafe { (ds_ptr.add(8) as *const u64).read() };
        let rs_hash = unsafe { (rs_ptr.add(8) as *const u64).read() };

        let b15 = u64::from(unsafe { *desc.add(0x15) & 0x7f });
        let b16 = u64::from(unsafe { *desc.add(0x16) });
        let b17 = u64::from(unsafe { *desc.add(0x17) });
        let tail_lo_gen = b15 | (b16 << 8) | (b17 << 16) | (pso_gen << 24);

        Some(PsoKey {
            prog_hash,
            blend_hash,
            ds_hash,
            rs_hash,
            tail_hi,
            tail_lo_gen,
        })
    }
}

trait PsoCacheAccess {
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R>;
}

struct TlsPsoCache;

impl PsoCacheAccess for TlsPsoCache {
    #[inline(always)]
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R> {
        TL_PSO_CACHE
            .try_with(|cell| {
                let mut guard = cell.try_borrow_mut().ok()?;
                let cache = guard.get_or_insert_with(|| Box::new(PsoCache::new()));
                Some(f(cache))
            })
            .ok()
            .flatten()
    }
}

#[cfg(test)]
impl PsoCacheAccess for &mut PsoCache {
    #[inline(always)]
    fn try_with_cache<R>(&mut self, f: impl FnOnce(&mut PsoCache) -> R) -> Option<R> {
        Some(f(self))
    }
}

/// Single production PSO lookup decision function shared by `hook_pso_lookup`
/// and unit tests (keeps the cache borrow strictly outside `orig`).
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn pso_lookup_with<C, FO>(
    tables: &GuestPsoTables,
    pso_gen: &AtomicU64,
    was_nonempty: &AtomicBool,
    verify_parity: bool,
    cache: &mut C,
    desc: *const u8,
    sync_compile: u8,
    orig: FO,
) -> usize
where
    C: PsoCacheAccess,
    FO: FnOnce(*const u8, u8) -> usize,
{
    if !unsafe { tables.table_live() } {
        if was_nonempty.swap(false, Ordering::AcqRel) {
            bump_pso_gen(pso_gen);
        }
        return orig(desc, sync_compile);
    }
    // Synchronous compilation callers must NEVER receive an async-cached PSO
    // or insert into the async L1 cache â€” always delegate directly to `orig`. Checked
    // AFTER `!table_live()` so a non-empty -> empty transition still bumps `pso_gen`.
    if sync_compile != 0 {
        return orig(desc, sync_compile);
    }
    // Avoid an unconditional shared cache-line write on every draw across 8 workers.
    if !was_nonempty.load(Ordering::Relaxed) {
        was_nonempty.store(true, Ordering::Relaxed);
    }

    let gen_before = load_pso_gen(pso_gen);
    let Some(key) = (unsafe { tables.extract_key(desc, gen_before) }) else {
        return orig(desc, sync_compile);
    };

    // The validated key fixes the set even if orig re-enters the hook.
    // Choose the replacement way only on return, after revalidation.
    let set = key.set_index();
    let hit = cache.try_with_cache(|c| c.lookup(set, &key)).unwrap_or(0);
    if hit != 0 {
        // Recheck generation after hit so a concurrent teardown entry invalidates before return.
        if load_pso_gen(pso_gen) == gen_before {
            if !verify_parity {
                return hit;
            }
            let actual = orig(desc, sync_compile);
            if actual == hit {
                PSO_PARITY_OK.fetch_add(1, Ordering::Relaxed);
            } else {
                let n = PSO_PARITY_MISMATCH.fetch_add(1, Ordering::Relaxed) + 1;
                if n <= 16 {
                    tracing::warn!(
                        cached = format_args!("{hit:#x}"),
                        actual = format_args!("{actual:#x}"),
                        mismatches = n,
                        "larp::title_opt: LARP_PSO_CACHE_VERIFY mismatch!"
                    );
                }
            }
            return actual;
        }
    }

    let pso = orig(desc, sync_compile);
    if pso != 0 && unsafe { tables.table_live() } {
        let gen_after = load_pso_gen(pso_gen);
        if gen_after == gen_before
            && let Some(key_after) = (unsafe { tables.extract_key(desc, gen_after) })
            && key_after == key
        {
            let _ = cache.try_with_cache(|c| c.insert(set, &key, pso));
        }
    }
    pso
}

unsafe extern "C" fn hook_pso_lookup(desc: *const u8, sync_compile: u8) -> usize {
    // SAFETY: detour trampoline for `0xb5a5d0`.
    let orig: unsafe extern "C" fn(*const u8, u8) -> usize =
        unsafe { std::mem::transmute(ORIG_PSO_LOOKUP.load(Ordering::Acquire)) };
    let base = TITLE_BASE.load(Ordering::Relaxed);
    let tables = GuestPsoTables::from_base(base);

    unsafe {
        pso_lookup_with(
            &tables,
            &PSO_GEN,
            &TABLE_WAS_NONEMPTY,
            PSO_CACHE_VERIFY.load(Ordering::Relaxed),
            &mut TlsPsoCache,
            desc,
            sync_compile,
            |d, sc| orig(d, sc),
        )
    }
}

unsafe extern "C" fn hook_pso_teardown() {
    bump_pso_gen(&PSO_GEN);
    TABLE_WAS_NONEMPTY.store(false, Ordering::Release);
    // SAFETY: detour trampoline for `0x2482c70` (`FUN_000142482c70`), a
    // `void FUN_142482c70(void)` (0 args, void return; sole caller `0x248b570`
    // at call site `0x248b697`).
    let orig: unsafe extern "C" fn() =
        unsafe { std::mem::transmute(ORIG_PSO_TEARDOWN.load(Ordering::Acquire)) };
    unsafe { orig() };
    bump_pso_gen(&PSO_GEN);
}

fn install_pso_cache(base: usize) {
    let lookup_target = base + PSO_LOOKUP_RVA;
    let teardown_target = base + PSO_TEARDOWN_RVA;
    // SAFETY: mapped title code in the loaded image before title threads start.
    let lookup_ok = unsafe {
        std::slice::from_raw_parts(lookup_target as *const u8, PSO_LOOKUP_PROLOGUE.len())
    } == PSO_LOOKUP_PROLOGUE;
    let teardown_ok = unsafe {
        std::slice::from_raw_parts(teardown_target as *const u8, PSO_TEARDOWN_PROLOGUE.len())
    } == PSO_TEARDOWN_PROLOGUE;
    if !lookup_ok || !teardown_ok {
        tracing::warn!(
            lookup_ok,
            teardown_ok,
            "larp::title_opt: prologue mismatch; leaving LARP_PSO_CACHE off"
        );
        return;
    }
    // SAFETY: verified prologue of whole instructions with no RIP-relative
    // operand or branch; the title has not started.
    if let Err(e) = unsafe {
        larp_loader::detour(
            teardown_target,
            &PSO_TEARDOWN_PROLOGUE,
            &[],
            hook_pso_teardown as *const () as usize,
            &ORIG_PSO_TEARDOWN,
        )
    } {
        tracing::warn!("larp::title_opt: teardown hook skipped: {e}; leaving LARP_PSO_CACHE off");
        return;
    }
    // SAFETY: as above, for the lookup entry.
    match unsafe {
        larp_loader::detour(
            lookup_target,
            &PSO_LOOKUP_PROLOGUE,
            &[],
            hook_pso_lookup as *const () as usize,
            &ORIG_PSO_LOOKUP,
        )
    } {
        Ok(()) => tracing::info!(
            lookup = format_args!("{PSO_LOOKUP_RVA:#x}"),
            teardown = format_args!("{PSO_TEARDOWN_RVA:#x}"),
            sets = PSO_SETS,
            ways = 2,
            entry_bytes = std::mem::size_of::<PsoEntry>(),
            blend_cap = BLEND_TBL_CAP,
            ds_cap = DS_TBL_CAP,
            rs_cap = RS_TBL_CAP,
            "larp::title_opt: content-keyed lock-free PSO L1 cache active (LARP_PSO_CACHE=1)"
        ),
        // The teardown hook alone only bumps the generation: harmless.
        Err(e) => tracing::warn!("larp::title_opt: PSO lookup hook skipped: {e}"),
    }
}

// ---------------------------------------------------------------------------
// 44-site verified `[gfxContext + 0x12198]` CAS -> LOCK ADD / LOCK XADD
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CasPatchKind {
    /// All four outputs (`eax`, `ecx`, `rN32`, `EFLAGS`) proven locally dead -> `lock add dword ptr [base], delta`.
    DirectAdd,
    /// Full observable-result & flags preservation:
    /// `mov eax, delta; lock xadd dword ptr [base], eax; mov ecx, eax; lea rN32, [rcx + delta]; cmp ecx, eax`.
    XaddFull,
    /// Site `0x325b229` only: leaves intervening `lea rdi, [rbx + 0x12a8]` untouched and omits
    /// trailing `cmp ecx, eax` (1 byte over span; `0x325b257` overwrites flags before any use).
    XaddNoCmp,
}

struct CasSite {
    lea_rva: usize,
    span_rva: usize,
    kind: CasPatchKind,
    #[cfg_attr(not(test), allow(dead_code))]
    delta: i32,
    expected: &'static [u8],
    patch: &'static [u8],
}

static CAS_SITES: [CasSite; 44] = [
    CasSite {
        lea_rva: 0x0056ABA,
        span_rva: 0x0056AB7,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x0056AE0,
        span_rva: 0x0056ADD,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x0093323,
        span_rva: 0x0093321,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x00943C7,
        span_rva: 0x00943C4,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0F, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x45, 0x0F, 0xB1, 0x07, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x00943EB,
        span_rva: 0x00943E8,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x17, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x00BFB42,
        span_rva: 0x00BFB40,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x00BFB66,
        span_rva: 0x00BFB64,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00],
    },
    CasSite {
        lea_rva: 0x00BFC3F,
        span_rva: 0x00BFC3D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x00BFC63,
        span_rva: 0x00BFC61,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00],
    },
    CasSite {
        lea_rva: 0x00BFD16,
        span_rva: 0x00BFD14,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x03, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x00BFD3A,
        span_rva: 0x00BFD38,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x0B, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x13, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xF0, 0x81, 0x03, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x40, 0x00],
    },
    CasSite {
        lea_rva: 0x0139B5B,
        span_rva: 0x0139B59,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x17, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x013E3A1,
        span_rva: 0x013E39D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x45, 0x0F, 0xB1, 0x04, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEB],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x013E3C7,
        span_rva: 0x013E3C3,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x01406B0,
        span_rva: 0x01406AE,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x0F, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x17, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x07, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x02747E5,
        span_rva: 0x02747E2,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x027480B,
        span_rva: 0x0274808,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xF0, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248CB28,
        span_rva: 0x248CB24,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248CB50,
        span_rva: 0x248CB4C,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248CC78,
        span_rva: 0x248CC74,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248CCA0,
        span_rva: 0x248CC9C,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248CD77,
        span_rva: 0x248CD74,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0E, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x45, 0x0F, 0xB1, 0x06, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x44, 0x8D, 0x81, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x248CD9B,
        span_rva: 0x248CD98,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x248CE95,
        span_rva: 0x248CE92,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x248CEBB,
        span_rva: 0x248CEB8,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xF0, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248D093,
        span_rva: 0x248D08F,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248D0BB,
        span_rva: 0x248D0B7,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248D23C,
        span_rva: 0x248D238,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248D264,
        span_rva: 0x248D260,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248D3E3,
        span_rva: 0x248D3DF,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248D40B,
        span_rva: 0x248D407,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x248D58C,
        span_rva: 0x248D588,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x0F, 0x1F, 0x00],
    },
    CasSite {
        lea_rva: 0x248D5B4,
        span_rva: 0x248D5B0,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x2490E46,
        span_rva: 0x2490E44,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x2490E9F,
        span_rva: 0x2490E9D,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x24921C9,
        span_rva: 0x24921C7,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x24921DF,
        span_rva: 0x24921DD,
        kind: CasPatchKind::XaddFull,
        delta: -67108864,
        expected: &[0x8B, 0x0E, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0xFC, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x39, 0xC1, 0x90],
    },
    CasSite {
        lea_rva: 0x325B229,
        span_rva: 0x325B229,
        kind: CasPatchKind::XaddNoCmp,
        delta: 67108864,
        expected: &[0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEE],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x90],
    },
    CasSite {
        lea_rva: 0x4E33EA0,
        span_rva: 0x4E33E94,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x45, 0x00, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x4E33ED0,
        span_rva: 0x4E33EC4,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x4D, 0x00, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x55, 0x00, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x45, 0x00, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x555E6B0,
        span_rva: 0x555E6A4,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x06, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x90],
    },
    CasSite {
        lea_rva: 0x555E6E0,
        span_rva: 0x555E6D3,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0E, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x16, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xED],
        patch: &[0xF0, 0x41, 0x81, 0x06, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x555E890,
        span_rva: 0x555E881,
        kind: CasPatchKind::XaddFull,
        delta: 67108864,
        expected: &[0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xB8, 0x00, 0x00, 0x00, 0x04, 0xF0, 0x41, 0x0F, 0xC1, 0x04, 0x24, 0x89, 0xC1, 0x8D, 0x91, 0x00, 0x00, 0x00, 0x04, 0x39, 0xC1, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
    CasSite {
        lea_rva: 0x555E8C0,
        span_rva: 0x555E8B4,
        kind: CasPatchKind::DirectAdd,
        delta: -67108864,
        expected: &[0x41, 0x8B, 0x0C, 0x24, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x8D, 0x91, 0x00, 0x00, 0x00, 0xFC, 0x89, 0xC8, 0xF0, 0x41, 0x0F, 0xB1, 0x14, 0x24, 0x39, 0xC1, 0x89, 0xC1, 0x75, 0xEC],
        patch: &[0xF0, 0x41, 0x81, 0x04, 0x24, 0x00, 0x00, 0x00, 0xFC, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x66, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00, 0x0F, 0x1F, 0x44, 0x00, 0x00],
    },
];

/// Checks whether any `.pdata` function boundary, chained unwind entry, or direct
/// branch/call target across `code_sections` lands strictly inside `(span_start, span_end)`
/// for any of the 44 CAS sites (excluding each site's own trailing `jne -> lea_rva` edge).
fn verify_cas_spans_no_interior_targets(
    code_sections: &[(u32, &[u8])],
    pdata_entries: &[(u32, u32, u32)],
    chained_entries: &[(u32, u32)],
    sites: &[CasSite],
) -> Result<(), String> {
    let mut spans: Vec<PatchSpan> = sites
        .iter()
        .map(|s| {
            let start = s.span_rva as u64;
            let end = (s.span_rva + s.expected.len()) as u64;
            let own_jne_ip = end.saturating_sub(2);
            (start, end, Some((own_jne_ip, s.lea_rva as u64)))
        })
        .collect();
    verify_spans_no_interior_targets(code_sections, pdata_entries, chained_entries, &mut spans)
}

/// `[start, end)` of a patched span, and the one `(branch ip, target)` edge
/// of its own allowed to land inside it.
type PatchSpan = (u64, u64, Option<(u64, u64)>);

fn verify_spans_no_interior_targets(
    code_sections: &[(u32, &[u8])],
    pdata_entries: &[(u32, u32, u32)],
    chained_entries: &[(u32, u32)],
    spans: &mut [PatchSpan],
) -> Result<(), String> {
    spans.sort_unstable_by_key(|s| s.0);

    let hits_interior = |target: u64, src_ip: Option<u64>| -> Option<(u64, u64)> {
        let idx = spans.partition_point(|s| s.1 <= target);
        if idx < spans.len() {
            let (s0, s1, own_edge) = spans[idx];
            if target > s0 && target < s1 {
                if src_ip.is_some_and(|source| own_edge == Some((source, target))) {
                    return None;
                }
                return Some((s0, s1));
            }
        }
        None
    };

    for &(b, e, _) in pdata_entries {
        if let Some((s0, s1)) = hits_interior(b as u64, None) {
            return Err(format!(".pdata begin {b:#x} lands inside patch span [{s0:#x}, {s1:#x})"));
        }
        if let Some((s0, s1)) = hits_interior(e as u64, None) {
            return Err(format!(".pdata end {e:#x} splits patch span [{s0:#x}, {s1:#x})"));
        }
    }
    for &(cb, ce) in chained_entries {
        if let Some((s0, s1)) = hits_interior(cb as u64, None) {
            return Err(format!("chained unwind begin {cb:#x} lands inside patch span [{s0:#x}, {s1:#x})"));
        }
        if let Some((s0, s1)) = hits_interior(ce as u64, None) {
            return Err(format!("chained unwind end {ce:#x} splits patch span [{s0:#x}, {s1:#x})"));
        }
    }

    for &(sec_rva, bytes) in code_sections {
        let sec_start = sec_rva as usize;
        let sec_end = sec_start + bytes.len();
        check_in_parts(pdata_entries, |functions| {
            for &(fb, fe, _) in functions {
                let fb_u = fb as usize;
                let fe_u = fe as usize;
                if fb_u < sec_start || fe_u > sec_end || fe_u <= fb_u {
                    continue;
                }
                // Linear sweep of the function, as `iced-x86` would: stop at the
                // first invalid or truncated instruction.
                let slice = &bytes[(fb_u - sec_start)..(fe_u - sec_start)];
                let mut pos = 0usize;
                while pos < slice.len() {
                    let ip = (fb_u + pos) as u64;
                    let Some(ins) = x86::decode(&slice[pos..], ip) else {
                        break;
                    };
                    if let Some(tgt) = ins.target
                        && let Some((s0, s1)) = hits_interior(tgt, Some(ip))
                    {
                        return Err(format!(
                            "branch at {ip:#x} targets {tgt:#x} inside patch span [{s0:#x}, {s1:#x})"
                        ));
                    }
                    pos += ins.len;
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

/// Fewer entries than this for each thread are not worth starting one.
const CHECK_PART: usize = 8192;

/// `check` over all `entries`, on up to eight threads with a run of them
/// each: the sweep decodes all of the title's code (about 0.3 s on one
/// thread) and the title's start stands behind it. Every entry is checked,
/// and of several findings the one of the first run is returned, which is
/// the one a single pass over the entries would have met first.
fn check_in_parts<T: Sync>(
    entries: &[T],
    check: impl Fn(&[T]) -> Result<(), String> + Sync,
) -> Result<(), String> {
    let threads = std::thread::available_parallelism().map_or(1, |n| n.get()).min(8).min(entries.len() / CHECK_PART);
    if threads < 2 {
        return check(entries);
    }
    let check = &check;
    std::thread::scope(|scope| {
        let runs: Vec<_> = entries
            .chunks(entries.len().div_ceil(threads))
            .map(|run| {
                let thread = std::thread::Builder::new().name("larp-patch-check".into());
                thread.spawn_scoped(scope, move || check(run)).map_err(|_| run)
            })
            .collect();
        runs.into_iter()
            .map(|run| match run {
                Ok(thread) => thread.join().unwrap_or_else(|_| Err("the check stopped with a panic".into())),
                // No thread for it: checked here.
                Err(run) => check(run),
            })
            .collect()
    })
}

fn verify_image_cas_targets(base: usize, info: &larp_pe::ImageInfo) -> Result<(), String> {
    verify_image_patch_targets(base, info, |code, pdata, chained| {
        verify_cas_spans_no_interior_targets(code, pdata, chained, &CAS_SITES)
    })
}

fn verify_image_spans(base: usize, info: &larp_pe::ImageInfo, spans: &mut [PatchSpan]) -> Result<(), String> {
    verify_image_patch_targets(base, info, |code, pdata, chained| {
        verify_spans_no_interior_targets(code, pdata, chained, spans)
    })
}

fn verify_image_patch_targets(
    base: usize,
    info: &larp_pe::ImageInfo,
    verify: impl FnOnce(&[(u32, &[u8])], &[(u32, u32, u32)], &[(u32, u32)]) -> Result<(), String>,
) -> Result<(), String> {
    const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    const UNW_FLAG_CHAININFO: u8 = 0x04;

    let mapped_end = info.sections.iter().map(|s| s.rva as usize + s.virtual_size as usize).max().unwrap_or(0);
    let mut pdata_entries: Vec<(u32, u32, u32)> = Vec::new();
    let mut chained_entries: Vec<(u32, u32)> = Vec::new();
    if let Some(psec) = info.sections.iter().find(|s| s.name == ".pdata") {
        let len = psec.virtual_size as usize;
        // SAFETY: `.pdata` is part of the mapped image before title threads start.
        let bytes = unsafe { std::slice::from_raw_parts((base + psec.rva as usize) as *const u8, len) };
        for chunk in bytes.chunks_exact(12) {
            let b = u32::from_le_bytes(chunk[0..4].try_into().unwrap());
            let e = u32::from_le_bytes(chunk[4..8].try_into().unwrap());
            let u = u32::from_le_bytes(chunk[8..12].try_into().unwrap());
            if b == 0 && e == 0 {
                break;
            }
            if e > b {
                pdata_entries.push((b, e, u));
                // Follow UNW_FLAG_CHAININFO if unwind info lies within the mapped image.
                if u != 0 && (u as usize) + 16 <= mapped_end {
                    // SAFETY: `u` lies inside mapped image bounds.
                    let hdr = unsafe { std::slice::from_raw_parts((base + u as usize) as *const u8, 4) };
                    let flags = hdr[0] >> 3;
                    if flags & UNW_FLAG_CHAININFO != 0 {
                        let code_count = hdr[2] as usize;
                        let aligned_codes = (code_count + 1) & !1;
                        let chain_off = (u as usize) + 4 + aligned_codes * 2;
                        if chain_off + 12 <= mapped_end {
                            // SAFETY: inside mapped image bounds, checked above.
                            let cbytes = unsafe {
                                std::slice::from_raw_parts((base + chain_off) as *const u8, 12)
                            };
                            let cb = u32::from_le_bytes(cbytes[0..4].try_into().unwrap());
                            let ce = u32::from_le_bytes(cbytes[4..8].try_into().unwrap());
                            if ce > cb {
                                chained_entries.push((cb, ce));
                            }
                        }
                    }
                }
            }
        }
    }

    let code_sections: Vec<(u32, &[u8])> = info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0)
        .map(|s| {
            // SAFETY: executable section mapped in the loaded title image before title threads start.
            let slice = unsafe {
                std::slice::from_raw_parts((base + s.rva as usize) as *const u8, s.virtual_size as usize)
            };
            (s.rva, slice)
        })
        .collect();

    verify(&code_sections, &pdata_entries, &chained_entries)
}

/// Phase 1 of the CAS patch: every span holds the exact retail bytes.
fn cas_sites_match(base: usize) -> Result<(), usize> {
    for site in &CAS_SITES {
        if site.expected.len() != site.patch.len() {
            return Err(site.lea_rva);
        }
        // SAFETY: mapped title code in the byte-verified Scarlett image before title threads start.
        let current = unsafe {
            std::slice::from_raw_parts((base + site.span_rva) as *const u8, site.expected.len())
        };
        if current != site.expected {
            return Err(site.lea_rva);
        }
    }
    Ok(())
}

fn install_cas_to_lock_add(base: usize, info: &larp_pe::ImageInfo) {
    // Phase 0: Verify across the entire image's `.pdata` + unwind chains + executable sections
    // that zero direct branches or unwind entries land inside any of the 44 patched spans.
    if let Err(reason) = verify_image_cas_targets(base, info) {
        tracing::warn!(
            reason = %reason,
            "larp::title_opt: CAS interior-branch/unwind check failed; aborting all 44 patches"
        );
        return;
    }

    // Phase 1: Transactionally verify EVERY SINGLE ONE of the 44 spans matches
    // exact Scarlett bytes before mutating a single byte of title code.
    if let Err(lea_rva) = cas_sites_match(base) {
        tracing::warn!(
            lea_rva = format_args!("{lea_rva:#x}"),
            "larp::title_opt: CAS site byte mismatch; aborting all 44 patches transactionally"
        );
        return;
    }

    // Phase 2: Commit all 44 patches (rolling back on any VirtualProtect error).
    let mut applied: Vec<&CasSite> = Vec::with_capacity(CAS_SITES.len());
    let mut direct_add = 0usize;
    let mut xadd_full = 0usize;
    let mut xadd_nocmp = 0usize;
    for site in &CAS_SITES {
        // SAFETY: verified span bytes (whole instructions no branch enters)
        // inside `.text` before title threads run.
        match unsafe { larp_loader::patch(base + site.span_rva, site.expected, site.patch) } {
            Ok(()) => {
                applied.push(site);
                match site.kind {
                    CasPatchKind::DirectAdd => direct_add += 1,
                    CasPatchKind::XaddFull => xadd_full += 1,
                    CasPatchKind::XaddNoCmp => xadd_nocmp += 1,
                }
            }
            Err(e) => {
                tracing::warn!(
                    lea_rva = format_args!("{:#x}", site.lea_rva),
                    "larp::title_opt: CAS patch failed ({e}); rolling back {} sites",
                    applied.len()
                );
                for prev in applied.into_iter().rev() {
                    // SAFETY: restoring verified bytes just written above.
                    let _ = unsafe { larp_loader::patch(base + prev.span_rva, prev.patch, prev.expected) };
                }
                return;
            }
        }
    }

    tracing::info!(
        total = applied.len(),
        direct_add,
        xadd_full,
        xadd_nocmp,
        "larp::title_opt: 44-site [gfxContext+0x12198] CAS -> LOCK ADD/XADD active (LARP_CAS_TO_LOCK_ADD=1)"
    );
}

// ---------------------------------------------------------------------------
// 0x4da9ec0 AVX2 sparse scan, 0x4d9f2f8 div-by-4, fast tanf
// ---------------------------------------------------------------------------

const SCAN_4DA9EC0_RVA: usize = 0x04da_9ec0;
const SCAN_4DA9EC0_PROLOGUE: [u8; 6] = [0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];
/// Exact full 129-byte body of retail `0x4da9ec0..0x4da9f41`: proves setup call (`0x4e8aa10`),
/// exact `[0xdb40..0xe800)` + `[0xe800..0x12180)` loops calling `0x4da9f50(gctx, val)` BEFORE
/// zeroing each slot, void return, and no trailing work.
const SCAN_4DA9EC0_FULL_BODY: [u8; 129] = [
    0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xCE, 0xE8, 0x42, 0x0B, 0x0E, 0x00, 0xBF, 0x40,
    0xDB, 0x00, 0x00, 0x66, 0x66, 0x66, 0x66, 0x2E, 0x0F, 0x1F, 0x84, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x48, 0x8B, 0x14, 0x3E, 0x48, 0x85, 0xD2, 0x75, 0x0F, 0x48, 0x83, 0xC7, 0x08, 0x48, 0x81, 0xFF,
    0x00, 0xE8, 0x00, 0x00, 0x75, 0xEA, 0xEB, 0x12, 0x48, 0x89, 0xF1, 0xE8, 0x50, 0x00, 0x00, 0x00,
    0x48, 0xC7, 0x04, 0x3E, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xDF, 0xBF, 0x00, 0xE8, 0x00, 0x00, 0x90,
    0x48, 0x8B, 0x14, 0x3E, 0x48, 0x85, 0xD2, 0x75, 0x0F, 0x48, 0x83, 0xC7, 0x08, 0x48, 0x81, 0xFF,
    0x80, 0x21, 0x01, 0x00, 0x75, 0xEA, 0xEB, 0x12, 0x48, 0x89, 0xF1, 0xE8, 0x20, 0x00, 0x00, 0x00,
    0x48, 0xC7, 0x04, 0x3E, 0x00, 0x00, 0x00, 0x00, 0xEB, 0xDF, 0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E,
    0xC3,
];
const SCAN_4DA9EC0_SETUP_RVA: usize = 0x04e8_aa10;
const SCAN_4DA9EC0_CB_RVA: usize = 0x04da_9f50;
static ORIG_SCAN_4DA9EC0: AtomicUsize = AtomicUsize::new(0);

/// `0x4d9f3c0`: the pure divisor-table helper.
const DIV4_HELPER_4D9F3C0: [u8; 23] = [
    0x84, 0xC9, 0x7E, 0x10, 0xFE, 0xC9, 0x48, 0x8D, 0x15, 0xEB, 0xE1, 0x44, 0x01,
    0x0F, 0xB6, 0xC1, 0x8B, 0x04, 0x82, 0xC3, 0x31, 0xC0, 0xC3,
];
/// Exact contiguous window `[0x4d9f2da..0x4d9f2f8)` (30 bytes): `mov rax, r14; xor edx, edx;
/// shr ecx, 3; mov [rsp+0x20], r8; mov dword ptr [rsp+0x28], 0x1688; mov qword ptr [rsp+0x30], 0`.
const DIV4_PRE_DIV_WINDOW: [u8; 30] = [
    0x4C, 0x89, 0xF0, 0x31, 0xD2, 0xC1, 0xE9, 0x03,
    0x4C, 0x89, 0x44, 0x24, 0x20,
    0xC7, 0x44, 0x24, 0x28, 0x88, 0x16, 0x00, 0x00,
    0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00,
];
/// Exact post-div window `[0x4d9f2fb..0x4d9f315)` (26 bytes): `movabs rcx, 0x100000000;
/// mov dword ptr [rsp+0x38], eax; mov rax, [rip+0x507e7b0]; mov [rsp+0x3c], rcx` â€” proves
/// upper 32 bits of `rax` and `rcx` are dead immediately after `div rcx`.
const DIV4_POST_DIV_WINDOW: [u8; 26] = [
    0x48, 0xB9, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
    0x89, 0x44, 0x24, 0x38,
    0x48, 0x8B, 0x05, 0xB0, 0xE7, 0x07, 0x05,
    0x48, 0x89, 0x4C, 0x24, 0x3C,
];
/// `(rva, retail bytes, replacement)` of the four div-by-4 edits.
const DIV4_SITES: [(usize, &[u8], &[u8]); 4] = [
    (0x04d9_f2c9, &[0xE8, 0xF2, 0x00, 0x00, 0x00], &[0x0F, 0x1F, 0x44, 0x00, 0x00]), // call 0x4d9f3c0 -> nop5
    (0x04d9_f2ce, &[0x89, 0xC1], &[0x66, 0x90]),                                     // mov ecx, eax -> nop2
    (0x04d9_f2df, &[0xC1, 0xE9, 0x03], &[0x0F, 0x1F, 0x00]),                         // shr ecx, 3 -> nop3
    (0x04d9_f2f8, &[0x48, 0xF7, 0xF1], &[0xC1, 0xE8, 0x02]),                         // div rcx -> shr eax, 2
];

/// Verifies `0x4d9f28e: mov cl, 0x27`, the surrounding `mov rax, r14; xor edx, edx` + post-div
/// `movabs rcx, 0x100000000; mov [rsp+0x38], eax` (proving `rdx=0`, `ecx` dead, `eax`-only
/// consumer), the pure helper `0x4d9f3c0`, `table[0x26] == 32` (`32 >> 3 == 4`), and the
/// retail bytes of every edit.
fn div4_verified(base: usize) -> bool {
    // SAFETY: mapped retail title image before any title thread runs.
    unsafe {
        std::slice::from_raw_parts((base + 0x04d9_f28e) as *const u8, 2) == [0xB1, 0x27]
            && std::slice::from_raw_parts((base + 0x04d9_f2da) as *const u8, DIV4_PRE_DIV_WINDOW.len()) == DIV4_PRE_DIV_WINDOW
            && std::slice::from_raw_parts((base + 0x04d9_f2fb) as *const u8, DIV4_POST_DIV_WINDOW.len()) == DIV4_POST_DIV_WINDOW
            && std::slice::from_raw_parts((base + 0x04d9_f3c0) as *const u8, DIV4_HELPER_4D9F3C0.len()) == DIV4_HELPER_4D9F3C0
            && ((base + 0x061e_d5b8 + 0x26 * 4) as *const u32).read_unaligned() == 32
            && DIV4_SITES
                .iter()
                .all(|&(rva, old, _)| std::slice::from_raw_parts((base + rva) as *const u8, old.len()) == old)
    }
}

fn install_div4_patch(base: usize) {
    if !div4_verified(base) {
        tracing::warn!("larp::title_opt: div4 patch skipped (context/helper/table/byte verification mismatch)");
        return;
    }
    let mut applied = 0usize;
    for &(rva, old, new) in &DIV4_SITES {
        // SAFETY: verified whole instructions of the retail image; the title has not started.
        if let Err(e) = unsafe { larp_loader::patch(base + rva, old, new) } {
            tracing::warn!(rva = format_args!("{rva:#x}"), "larp::title_opt: div4 patch failed: {e}; rolling back");
            for &(rva, old, new) in DIV4_SITES[..applied].iter().rev() {
                // SAFETY: restoring the verified bytes written above.
                let _ = unsafe { larp_loader::patch(base + rva, new, old) };
            }
            return;
        }
        applied += 1;
    }
    tracing::info!("larp::title_opt: 0x4d9f200 div-by-4 patched to 1-cycle shr eax, 2 (LARP_DIV4_PATCH=1)");
}

#[target_feature(enable = "avx2")]
unsafe fn scan_sparse_qwords_avx2(gctx: *mut u8, cb: unsafe extern "system" fn(*mut u8, usize)) {
    use std::arch::x86_64::*;
    // Exact byte range `[0xdb40 .. 0x12180)` = 17,984 bytes = 2,248 qwords.
    // 17,984 = 140 * 128 + 64 (140 full 128B chunks + 2 final 32B chunks).
    let mut ptr = unsafe { gctx.add(0xdb40) as *mut usize };
    let end128 = unsafe { gctx.add(0xdb40 + 140 * 128) as *mut usize };
    while ptr < end128 {
        let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
        let v1 = unsafe { _mm256_loadu_si256(ptr.add(4) as *const __m256i) };
        let v2 = unsafe { _mm256_loadu_si256(ptr.add(8) as *const __m256i) };
        let v3 = unsafe { _mm256_loadu_si256(ptr.add(12) as *const __m256i) };
        let any = _mm256_or_si256(_mm256_or_si256(v0, v1), _mm256_or_si256(v2, v3));
        if _mm256_testz_si256(any, any) == 0 {
            for k in 0..16usize {
                let slot = unsafe { ptr.add(k) };
                let val = unsafe { slot.read_unaligned() };
                if val != 0 {
                    unsafe {
                        cb(gctx, val);
                        slot.write_unaligned(0);
                    }
                }
            }
        }
        ptr = unsafe { ptr.add(16) };
    }
    let v0 = unsafe { _mm256_loadu_si256(ptr as *const __m256i) };
    let v1 = unsafe { _mm256_loadu_si256(ptr.add(4) as *const __m256i) };
    let any = _mm256_or_si256(v0, v1);
    if _mm256_testz_si256(any, any) == 0 {
        for k in 0..8usize {
            let slot = unsafe { ptr.add(k) };
            let val = unsafe { slot.read_unaligned() };
            if val != 0 {
                unsafe {
                    cb(gctx, val);
                    slot.write_unaligned(0);
                }
            }
        }
    }
}

unsafe extern "system" fn hook_scan_4da9ec0(gctx: *mut u8) {
    let base = TITLE_BASE.load(Ordering::Acquire);
    // SAFETY: verified retail function addresses with these signatures.
    let setup: unsafe extern "system" fn(*mut u8) = unsafe { std::mem::transmute(base + SCAN_4DA9EC0_SETUP_RVA) };
    let cb: unsafe extern "system" fn(*mut u8, usize) = unsafe { std::mem::transmute(base + SCAN_4DA9EC0_CB_RVA) };
    // SAFETY: the guest's context; AVX2 was checked at install.
    unsafe {
        setup(gctx);
        scan_sparse_qwords_avx2(gctx, cb);
    }
}

fn install_fast_scan_4da9ec0(base: usize) {
    if !std::arch::is_x86_feature_detected!("avx2") {
        tracing::warn!("larp::title_opt: 0x4da9ec0 AVX2 scan skipped (no AVX2)");
        return;
    }
    let target = base + SCAN_4DA9EC0_RVA;
    // SAFETY: mapped retail title image before any title thread runs.
    let body = unsafe { std::slice::from_raw_parts(target as *const u8, SCAN_4DA9EC0_FULL_BODY.len()) };
    if body != SCAN_4DA9EC0_FULL_BODY {
        tracing::warn!("larp::title_opt: 0x4da9ec0 AVX2 scan skipped (full 129-byte body mismatch)");
        return;
    }
    // SAFETY: verified prologue of whole instructions with no RIP-relative
    // operand or branch; the title has not started.
    match unsafe {
        larp_loader::detour(
            target,
            &SCAN_4DA9EC0_PROLOGUE,
            &[],
            hook_scan_4da9ec0 as *const () as usize,
            &ORIG_SCAN_4DA9EC0,
        )
    } {
        Ok(()) => tracing::info!(
            target = format_args!("{SCAN_4DA9EC0_RVA:#x}"),
            "larp::title_opt: AVX2 128B vptest sparse scan installed (LARP_FAST_SCAN_4DA9EC0=1)"
        ),
        Err(e) => tracing::warn!("larp::title_opt: 0x4da9ec0 AVX2 scan skipped: {e}"),
    }
}

#[inline(always)]
fn fast_tanf_core(x: f32) -> f32 {
    const INV_HALF_PI: f64 = 0.636_619_772_367_581_4;
    const HALF_PI_HI: f64 = 1.570_796_326_734_125_6;
    const HALF_PI_LO: f64 = 6.077_100_506_506_192e-11;

    let xd = x as f64;
    let kf = (xd * INV_HALF_PI).round();
    let k = kf as i64;
    let r = (xd - kf * HALF_PI_HI) - kf * HALF_PI_LO;
    let r2 = r * r;
    // PadÃ© [7/6] rational for tan(r) on [-pi/4, pi/4]: max rel error < 2e-12 (< 0.5 ULP f32).
    let num = r * (135_135.0 + r2 * (-17_325.0 + r2 * (378.0 - r2)));
    let den = 135_135.0 + r2 * (-62_370.0 + r2 * (3_150.0 - 28.0 * r2));
    if (k & 1) == 0 { (num / den) as f32 } else { (-den / num) as f32 }
}

extern "C" fn hook_fast_tanf(x: f32) -> f32 {
    if x.is_finite() && x.abs() <= 1.0e5 {
        fast_tanf_core(x)
    } else {
        // SAFETY: the CRT `tanf` read from the IAT at install.
        let orig: extern "C" fn(f32) -> f32 = unsafe { std::mem::transmute(ORIG_TANF.load(Ordering::Acquire)) };
        orig(x)
    }
}

/// `0x5f40840`: `jmp qword ptr [rip + 0x853eca]`, the `tanf` thunk through `TANF_IAT_RVA`.
const TANF_THUNK_RVA: usize = 0x05f4_0840;
const TANF_THUNK: [u8; 6] = [0xFF, 0x25, 0xCA, 0x3E, 0x85, 0x00];

fn install_fast_tanf(base: usize) {
    // SAFETY: mapped retail title image before any title thread runs.
    let jmp_check = unsafe { std::slice::from_raw_parts((base + TANF_THUNK_RVA) as *const u8, TANF_THUNK.len()) };
    if jmp_check != TANF_THUNK {
        tracing::warn!("larp::title_opt: fast tanf skipped (0x5f40840 thunk mismatch)");
        return;
    }
    let iat_addr = base + TANF_IAT_RVA;
    // SAFETY: the bound IAT slot of the verified image.
    let old_ptr = unsafe { (iat_addr as *const usize).read_unaligned() };
    if old_ptr == 0 {
        tracing::warn!("larp::title_opt: fast tanf skipped (null IAT slot)");
        return;
    }
    ORIG_TANF.store(old_ptr, Ordering::Release);
    let old_bytes = old_ptr.to_le_bytes();
    let new_bytes = (hook_fast_tanf as *const () as usize).to_le_bytes();
    // SAFETY: an 8-byte pointer slot compared before the write; no title thread runs yet.
    match unsafe { larp_loader::patch(iat_addr, &old_bytes, &new_bytes) } {
        Ok(()) => tracing::info!(
            iat = format_args!("{TANF_IAT_RVA:#x}"),
            "larp::title_opt: PadÃ© [7/6] fast tanf installed (LARP_FAST_TANF=1)"
        ),
        Err(e) => tracing::warn!("larp::title_opt: fast tanf IAT patch failed: {e}"),
    }
}

/// Installs the guest engine micro-architectural optimizations on the
/// byte-verified retail Scarlett build. The four proven bit-exact levers
/// (`LARP_PSO_CACHE`, `LARP_CAS_TO_LOCK_ADD`, `LARP_DIV4_PATCH`,
/// `LARP_FAST_SCAN_4DA9EC0`) default ON with `=0` opt-out; `LARP_FAST_TANF`
/// and the other unpromoted levers stay default OFF. Call after every other
/// hook is placed and before any title thread runs.
pub fn install(blake3_hex: &str, base: usize, info: &larp_pe::ImageInfo) {
    let cfg = LeverConfig::from_lookup(|name| std::env::var(name).ok());
    PSO_CACHE_VERIFY.store(cfg.pso_verify, Ordering::Release);
    tracing::info!(
        "larp::title_opt: LARP_PSO_CACHE={} LARP_PSO_CACHE_VERIFY={} LARP_CAS_TO_LOCK_ADD={} \
         LARP_RT_COLLECTOR_PREFETCH={} LARP_FAST_SCAN_4D9D9F0={} LARP_FAST_SCAN_4DA9EC0={} \
         LARP_DIV4_PATCH={} LARP_FAST_TANF={}",
        u8::from(cfg.pso_on),
        u8::from(cfg.pso_verify),
        u8::from(cfg.cas_on),
        u8::from(cfg.rt_prefetch_on),
        u8::from(cfg.priority_scan_on),
        u8::from(cfg.scan_on),
        u8::from(cfg.div4_on),
        u8::from(cfg.tanf_on),
    );
    if !cfg.any_enabled() {
        return;
    }
    if blake3_hex != TITLE_IMAGE_BLAKE3 {
        tracing::warn!("larp::title_opt: unknown title hash; skipping guest engine optimizations");
        return;
    }

    TITLE_BASE.store(base, Ordering::Release);

    if cfg.pso_on {
        install_pso_cache(base);
    }
    if cfg.cas_on {
        install_cas_to_lock_add(base, info);
    }
    if cfg.div4_on {
        install_div4_patch(base);
    }
    if cfg.tanf_on {
        install_fast_tanf(base);
    }
    if cfg.scan_on {
        install_fast_scan_4da9ec0(base);
    }
    if cfg.rt_prefetch_on {
        rt_collector::install(base, info);
    }
    if cfg.priority_scan_on {
        priority_scan::install(base, info);
    }
}

// x86-decoder-begin
/// Minimal x86-64 (64-bit mode) instruction length decoder.
///
/// The `larp` crate has no `iced-x86`, so the interior-branch proof the
/// patches above rely on decodes with this instead: lengths, the lock and
/// REX prefixes, the opcode map and byte, where the ModRM byte and the
/// immediate lie, and the target of a direct near branch or call
/// (`jcc`/`jmp`/`call` rel8/rel32, `loop*`/`jrcxz`). Byte-for-byte parity
/// with `iced-x86` 1.22 on every `.pdata` function of the retail image was
/// checked offline. `None` is an invalid or truncated instruction.
#[cfg_attr(not(test), allow(dead_code))]
mod x86;
// x86-decoder-end

/// The few kernel32 calls the tests need (the `larp` crate has no `windows-sys`).
#[cfg(test)]
#[allow(non_snake_case, clippy::upper_case_acronyms)]
mod win32 {
    use std::ffi::c_void;

    pub const MEM_COMMIT: u32 = 0x1000;
    pub const MEM_RESERVE: u32 = 0x2000;
    pub const MEM_RELEASE: u32 = 0x8000;
    pub const PAGE_READWRITE: u32 = 0x04;
    pub const PAGE_EXECUTE_READ: u32 = 0x20;
    pub const PAGE_EXECUTE_READWRITE: u32 = 0x40;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        pub fn VirtualAlloc(address: *const c_void, size: usize, kind: u32, protect: u32) -> *mut c_void;
        pub fn VirtualFree(address: *mut c_void, size: usize, kind: u32) -> i32;
        pub fn VirtualProtect(address: *const c_void, size: usize, protect: u32, old: *mut u32) -> i32;
        pub fn FlushInstructionCache(process: *mut c_void, address: *const c_void, size: usize) -> i32;
        pub fn GetCurrentProcess() -> *mut c_void;
    }
}

/// Maps a retail image file the way the loader lays it out (tests only).
#[cfg(test)]
fn map_image_for_test(raw: &[u8]) -> (larp_pe::ImageInfo, Vec<u8>) {
    let info = larp_pe::ImageInfo::parse(raw).expect("parse original image");
    let mut mapped = vec![0; info.size_of_image as usize];
    for section in &info.sections {
        let start = section.rva as usize;
        let from = section.file_offset as usize;
        let len = (section.file_size as usize).min(section.virtual_size as usize);
        mapped[start..start + len].copy_from_slice(&raw[from..from + len]);
    }
    (info, mapped)
}

#[cfg(test)]
mod tests;
