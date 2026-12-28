//! Ported from larp-more-better v0.6.3 (uber_guard.rs, GPL-3.0-or-later).
//!
//! Exact per-command guard for a single-bank constant-specialized twin. Only
//! root constants decide a twin; the predicate over constant views is a
//! test-only model, for no command records it.

use crate::shadow::Shadow;
use larp_shader::emit::HostShader;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, OnceLock};
#[cfg(test)]
use windows::Win32::Graphics::Direct3D12::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) enum ConstKind {
    Ud,
    Cbv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct ConstAssumption {
    pub(crate) kind: ConstKind,
    pub(crate) table_slot: u8,
    pub(crate) ud_index: u8,
    pub(crate) entry_idx: u16,
    pub(crate) byte_off: u32,
    pub(crate) value: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConstAssumptions {
    words: Vec<ConstAssumption>,
    cache_key: [u8; 32],
}

// The shader crate owns validation and the W11 encoding. This adapter is
// shared by profiling, cache lookup and translation.
fn shader_word(w: &ConstAssumption) -> (u8, u8, Option<u16>, u32, u32) {
    (
        w.table_slot,
        w.ud_index,
        (w.kind == ConstKind::Cbv).then_some(w.entry_idx),
        w.byte_off,
        w.value,
    )
}

impl ConstAssumptions {
    pub(crate) fn new(mut words: Vec<ConstAssumption>) -> Option<Self> {
        if words
            .iter()
            .any(|w| w.kind == ConstKind::Ud && w.entry_idx != 0)
        {
            return None;
        }
        words.sort_unstable();
        words.dedup();
        let cache_key = HostShader::const_assumptions(words.iter().map(shader_word))?.cache_key();
        Some(Self { words, cache_key })
    }

    pub(crate) fn as_slice(&self) -> &[ConstAssumption] {
        &self.words
    }

    pub(crate) fn cache_key(&self) -> [u8; 32] {
        self.cache_key
    }

    /// Only call for the original, unmodified CS/PS. Use the returned bytes
    /// exclusively with a predicate built from this same set.
    pub(crate) fn specialize(
        &self,
        base: &HostShader,
        bytecode: &[u8],
        container: &[u8],
    ) -> Option<Vec<u8>> {
        if !enabled()
            || !matches!(
                base.stage,
                larp_shader::HwStage::Cs | larp_shader::HwStage::Ps
            )
        {
            return None;
        }
        HostShader::const_assumptions(self.words.iter().map(shader_word))?
            .specialize(base, bytecode, container)
    }
}

pub(crate) const PREDICATE_CBV_ENV: &str = "LARP_UBER_PREDICATE_CBV";

/// Explicit opt-in: `LARP_UBER_PREDICATE_CBV=1`, or a W11 profile named by
/// `LARP_UBER_CONSTS_SPEC` without `LARP_UBER_PREDICATE_CBV=0`. Without a
/// valid profile the caller can only use the base.
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let on = enabled_from(
            std::env::var(PREDICATE_CBV_ENV).ok().as_deref(),
            std::env::var_os(crate::uber_spec::SPEC_ENV).is_some_and(|p| !p.is_empty()),
        );
        if on {
            tracing::info!("W11 guarded twins: on ({PREDICATE_CBV_ENV}, {})", crate::uber_spec::SPEC_ENV);
        }
        on
    })
}

fn enabled_from(predicate_cbv: Option<&str>, spec: bool) -> bool {
    let off = predicate_cbv.is_some_and(|v| {
        matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
    });
    parse_predicate_cbv_env(predicate_cbv) || (spec && !off)
}

pub(crate) fn parse_predicate_cbv_env(raw: Option<&str>) -> bool {
    raw.is_some_and(|value| {
        matches!(
            value.trim().to_ascii_lowercase().as_str(),
            "1" | "on" | "true" | "yes"
        )
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Outcome {
    Hit,
    Unmapped,
    Mismatch,
    #[cfg(test)]
    GpuWritten,
    #[cfg(test)]
    CopyOverlap,
    #[cfg(test)]
    Repeat,
}

static COUNTS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

pub(crate) fn count(outcome: Outcome) {
    COUNTS[outcome as usize].fetch_add(1, Relaxed);
}

pub(crate) fn report() {
    if enabled() {
        let [hits, fb_unmapped, fb_mismatch] = COUNTS.each_ref().map(|c| c.load(Relaxed));
        tracing::info!(
            hits,
            fb_unmapped,
            fb_mismatch,
            "W11 guarded twins"
        );
    }
}

/// Half-open overlap between a watched dword and an operation's destination.
#[cfg(test)]
pub(crate) fn range_overlaps_word(word_addr: u64, dst: u64, len: u64) -> bool {
    if len == 0 {
        return false;
    }
    match (word_addr.checked_add(4), dst.checked_add(len)) {
        (Some(word_end), Some(dst_end)) => word_addr < dst_end && dst < word_end,
        _ => true,
    }
}

/// The exact view bound for this command. Return None from the resolver for
/// an absent/stale table, a null descriptor, a deferred scratch copy or a
/// binding whose backing resource cannot be identified.
pub(crate) struct BoundCbv {
    pub(crate) shadow: Arc<Shadow>,
    pub(crate) title_address: u64,
    pub(crate) byte_len: u64,
    pub(crate) bound_gpu_va: u64,
}

#[cfg(test)]
struct Source {
    shadow: Arc<Shadow>,
    offset: u64,
    word_addr: u64,
    expected: u32,
}

#[cfg(test)]
fn word_address(base: u64, len: u64, byte: u32) -> Option<u64> {
    let offset = u64::from(byte);
    if base == 0 || !base.is_multiple_of(4) || !byte.is_multiple_of(4) || offset + 4 > len {
        return None;
    }
    base.checked_add(len)?;
    base.checked_add(offset)
}

/// Rejects a source the GPU may write, or whose bytes are not the title's
/// own CPU-written ones, before anything is read from it.
#[cfg(test)]
fn check_source(s: &Source, hazards: &Hazards<'_>) -> Result<(), Outcome> {
    // Includes GPU-owned, uploaded, piece and fed copies.
    if s.shadow.only_held() || s.shadow.readback().is_some() || s.shadow.carded() || s.shadow.writes_pending() {
        return Err(Outcome::GpuWritten);
    }
    hazards.check(s.word_addr)
}

#[cfg(test)]
impl Source {
    fn resolve(view: BoundCbv, word: &ConstAssumption) -> Option<Self> {
        let BoundCbv {
            shadow,
            title_address,
            byte_len,
            bound_gpu_va,
        } = view;
        let word_addr = word_address(title_address, byte_len, word.byte_off)?;
        let base = shadow.offset_in(title_address)?;
        if bound_gpu_va == 0
            || bound_gpu_va.checked_add(byte_len).is_none()
            || base.checked_add(byte_len)? > shadow.span().1
            || shadow.gpu(title_address) != bound_gpu_va
        {
            return None;
        }
        let offset = shadow.offset_in(word_addr)?;
        Some(Self {
            shadow,
            offset,
            word_addr,
            expected: word.value,
        })
    }

    fn read(&self) -> Option<u32> {
        let buffer = &self.shadow.buffer;
        let mut heap = D3D12_HEAP_PROPERTIES::default();
        unsafe { buffer.GetHeapProperties(Some(&mut heap), None) }.ok()?;
        if heap.Type != D3D12_HEAP_TYPE_UPLOAD
            && !(heap.Type == D3D12_HEAP_TYPE_CUSTOM
                && heap.CPUPageProperty == D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
                && heap.MemoryPoolPreference == D3D12_MEMORY_POOL_L0)
        {
            return None;
        }
        let begin = usize::try_from(self.offset).ok()?;
        let end = begin.checked_add(4)?;
        let desc = unsafe { buffer.GetDesc() };
        if desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            || end as u64 > desc.Width
            || end > isize::MAX as usize
        {
            return None;
        }
        let mut ptr = std::ptr::null_mut();
        // SAFETY: the checked range is part of the bound CPU-visible resource.
        // The submission lock prevents concurrent recording-side writes to the
        // guard slot, and callers have rejected GPU writes to this source.
        unsafe {
            buffer.Map(
                0,
                Some(&D3D12_RANGE {
                    Begin: begin,
                    End: end,
                }),
                Some(&mut ptr),
            )
        }
        .ok()?;
        let result = if ptr.is_null() {
            None
        } else {
            let data = unsafe { ptr.cast::<u8>().add(begin) };
            Some(u32::from_le_bytes(std::array::from_fn(|i| unsafe {
                data.add(i).read_volatile()
            })))
        };
        unsafe { buffer.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 })) };
        result
    }
}

/// GPU destinations in title address space, each (start, length). Include
/// pending writes across the full submission. Unknown writes taint every CBV.
pub(crate) struct Hazards<'a> {
    pub(crate) repeated: bool,
    pub(crate) unknown_writes: bool,
    pub(crate) gpu_writes: &'a [(u64, u64)],
    pub(crate) copies: &'a [(u64, u64)],
}

#[cfg(test)]
impl Hazards<'_> {
    fn check(&self, addr: u64) -> Result<(), Outcome> {
        let overlaps = |&(dst, len): &(u64, u64)| range_overlaps_word(addr, dst, len);
        if self.copies.iter().any(overlaps) {
            return Err(Outcome::CopyOverlap);
        }
        let start = usize::try_from(addr).map_err(|_| Outcome::Unmapped)?;
        let end = start.checked_add(4).ok_or(Outcome::Unmapped)?;
        if self.unknown_writes
            || self.gpu_writes.iter().any(overlaps)
            || crate::host::flights_write(start, end)
            || crate::regions::touches_owned(start, 4)
        {
            return Err(Outcome::GpuWritten);
        }
        Ok(())
    }
}

#[cfg(test)]
fn compare(actual: Option<u32>, expected: u32) -> Result<(), Outcome> {
    match actual {
        Some(value) if value == expected => Ok(()),
        Some(_) => Err(Outcome::Mismatch),
        None => Err(Outcome::Unmapped),
    }
}

/// Resolve every word, with no way to silently drop a missing source.
#[cfg(test)]
fn capture<'a, T>(
    assumptions: &ConstAssumptions,
    mut constants: impl FnMut(u8) -> Option<&'a [u32]>,
    mut resolve: impl FnMut(&ConstAssumption) -> Option<T>,
) -> Result<Vec<T>, Outcome> {
    let mut sources = Vec::new();
    for word in assumptions.as_slice() {
        match word.kind {
            ConstKind::Ud => {
                let value = constants(word.table_slot)
                    .and_then(|words| words.get(word.byte_off as usize))
                    .copied();
                compare(value, word.value)?;
            }
            ConstKind::Cbv => sources.push(resolve(word).ok_or(Outcome::Unmapped)?),
        }
    }
    Ok(sources)
}

#[cfg(test)]
fn evaluate<T>(
    sources: &[T],
    hazards: &Hazards<'_>,
    mut check: impl FnMut(&T) -> Result<(), Outcome>,
    mut read: impl FnMut(&T) -> (Option<u32>, u32),
) -> Outcome {
    if hazards.repeated {
        return Outcome::Repeat;
    }
    if hazards.unknown_writes && !sources.is_empty() {
        return Outcome::GpuWritten;
    }
    // Disqualify the entire command before touching any mapped resource.
    for source in sources {
        if let Err(reason) = check(source) {
            return reason;
        }
    }
    for source in sources {
        let (value, expected) = read(source);
        if let Err(reason) = compare(value, expected) {
            return reason;
        }
    }
    Outcome::Hit
}

/// One command's immutable root snapshot and retained CBV bindings. Failures
/// during capture must record only the base PSO. Initialize a deferred
/// D3D12 predicate slot to 1 (base) until the submission lock is held.
#[cfg(test)]
pub(crate) struct Predicate {
    sources: Vec<Source>,
}

#[cfg(test)]
impl Predicate {
    /// Capture from the active graphics or compute roots before they change.
    pub(crate) fn capture<'a>(
        assumptions: &ConstAssumptions,
        constants: impl FnMut(u8) -> Option<&'a [u32]>,
        mut cbv: impl FnMut(u8, u16) -> Option<BoundCbv>,
    ) -> Result<Self, Outcome> {
        let sources = capture(assumptions, constants, |word| {
            Source::resolve(cbv(word.table_slot, word.entry_idx)?, word)
        })?;
        Ok(Self { sources })
    }

    /// Evaluate after uploads under the submission lock. The checked bytes
    /// must remain immutable until GPU completion. Replays use the base.
    pub(crate) fn evaluate(&self, hazards: &Hazards<'_>) -> Outcome {
        evaluate(
            &self.sources,
            hazards,
            |s| check_source(s, hazards),
            |s| (s.read(), s.expected),
        )
    }

    /// D3D12 skips the twin on nonzero and skips the base on zero. Use the
    /// command's own aligned upload slot, held until the list is joined.
    pub(crate) fn publish(&self, slot: &mut u64, hazards: &Hazards<'_>) {
        let outcome = self.evaluate(hazards);
        // SAFETY: exclusive access to one aligned, live upload word.
        unsafe { std::ptr::write_volatile(slot, u64::from(outcome != Outcome::Hit)) };
    }
}

#[cfg(test)]
mod tests;
