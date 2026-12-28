//! When a texture's copy in another format has to be brought up to date.

use super::*;

pub(super) fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

/// A prelude copy from a host shadow into a title list's scratch buffer.
pub(super) type CardFill = (ID3D12Resource, u64, std::sync::Arc<crate::shadow::Shadow>, u64, u64);

pub(super) enum PreludeWork<T> {
    Sync,
    Fills(Vec<T>),
    TitleBarriers(Vec<crate::barriers::Batch>),
}

/// Empty native recordings can separate two pieces of maintenance. Look
/// through them only within this fence group. A repeated sync or a fill
/// belongs before its own write mark, even on a skipped recording.
pub(super) fn next_in_group(
    following: impl Iterator<Item = (u8, Repeat, bool, bool)>,
) -> Option<(u8, Repeat, bool)> {
    for (work, repeat, fills, boundary) in following {
        if work != GPU_EMPTY || (repeat.again && repeat.syncs) || fills {
            return Some((work, repeat, fills));
        }
        if boundary {
            break;
        }
    }
    None
}

/// Keep a lone barrier recording intact. Only look ahead for a merge if
/// there is no open tail or pending work and this fence group continues.
pub(super) fn can_fold_here(
    has_title_tail: bool,
    has_prelude: bool,
    write_mark: bool,
    next: impl FnOnce() -> Option<(u8, Repeat, bool)>,
) -> bool {
    has_title_tail || has_prelude || (!write_mark && next().is_some_and(|(work, repeat, fills)| {
        work == GPU_BARRIERS || (repeat.again && repeat.syncs) || fills
    }))
}

pub(super) fn can_append_prelude(unique: bool, write_mark: bool, separate: bool) -> bool {
    unique && !write_mark && !separate
}

pub(super) fn share_trailing_prelude(has_title_tail: bool, has_prelude: bool, enabled: bool) -> bool {
    enabled && has_prelude && !has_title_tail
}

#[inline(always)]
pub(super) fn work_after_command(work: u8, preserves_twin: impl FnOnce() -> bool) -> u8 {
    if work == GPU_TWIN_SYNCED && preserves_twin() { GPU_TWIN_SYNCED } else { GPU_COMMANDS }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TwinSync {
    pub(super) depth: usize,
    pub(super) colour: usize,
    // A separately drawn depth twin is a third possible write target.
    pub(super) plane: usize,
    pub(super) mips: [u32; 2],
    pub(super) slices: [u32; 2],
}

impl TwinSync {
    pub(super) fn for_twin(
        depth: &crate::resource::HostTexture,
        twin: &crate::resource::Twin,
        sub: [u32; 6],
    ) -> Option<Self> {
        let mut entry = Self::for_copy(
            depth.texture.as_raw() as usize,
            twin.colour.texture.as_raw() as usize,
            sub,
            depth.shape(),
            twin.has_plane() && !twin_opt(),
        )?;
        if twin.has_plane() {
            if sub != crate::barriers::WHOLE {
                return None;
            }
            // A depth plane twin not made yet ([`crate::resource::Twin::plane_or_make`])
            // still keeps the proof apart from a pair without a plane; once
            // made, the proofs before it no longer match.
            entry.plane = twin.plane_if_made().map_or(usize::MAX, |plane| plane.texture.as_raw() as usize);
        }
        Some(entry)
    }

    pub(super) fn for_copy(depth: usize, colour: usize, sub: [u32; 6], shape: [u32; 3], has_plane_pass: bool) -> Option<Self> {
        // Where there is also a depth plane pass, equality of the copied
        // stencil plane says nothing about the depth plane.
        let [mips, slices, planes] = shape;
        if has_plane_pass || mips == 0 || slices == 0 {
            return None;
        }
        let [first_mip, mip_count, first_slice, slice_count, first_plane, plane_count] = sub;
        let (mips, slices) = if sub == crate::barriers::WHOLE {
            ([0, mips], [0, slices])
        } else if planes != 1 {
            return None;
        } else if mip_count == 0 {
            // With NumMipLevels zero, the first field is a flat index.
            let (mip, slice) = (first_mip % mips, first_mip / mips);
            if slice >= slices {
                return None;
            }
            ([mip, mip + 1], [slice, slice + 1])
        } else {
            let end_mip = first_mip.checked_add(mip_count)?;
            let end_slice = first_slice.checked_add(slice_count)?;
            if end_mip > mips || end_slice > slices || slice_count == 0 || first_plane != 0 || plane_count != 1 {
                return None;
            }
            ([first_mip, end_mip], [first_slice, end_slice])
        };
        Some(Self { depth, colour, plane: 0, mips, slices })
    }

    pub(super) fn covers(self, next: Self) -> bool {
        self.depth == next.depth
            && self.colour == next.colour
            && self.plane == next.plane
            && self.mips[0] <= next.mips[0]
            && next.mips[1] <= self.mips[1]
            && self.slices[0] <= next.slices[0]
            && next.slices[1] <= self.slices[1]
    }

    // A copy makes both sides equal, independent of its direction.
    // Grow that proof only by a single adjacent or overlapping strip.
    // A hole, an L shape or two uncovered ends requires the original copy.
    pub(super) fn extend(self, next: Self) -> Option<(Self, [u32; 6])> {
        if self.depth != next.depth || self.colour != next.colour || self.plane != 0 || next.plane != 0 {
            return None;
        }
        let mut union = self;
        let mut strip = next;
        let (old, new, span, needed) = if self.mips == next.mips {
            (self.slices, next.slices, &mut union.slices, &mut strip.slices)
        } else if self.slices == next.slices {
            (self.mips, next.mips, &mut union.mips, &mut strip.mips)
        } else {
            return None;
        };
        if old[0] <= new[0] && new[0] <= old[1] && old[1] < new[1] {
            span[1] = new[1];
            needed[0] = old[1];
        } else if new[0] < old[0] && old[0] <= new[1] && new[1] <= old[1] {
            span[0] = new[0];
            needed[1] = old[0];
        } else {
            return None;
        }
        let [m, end_m] = strip.mips;
        let [s, end_s] = strip.slices;
        Some((union, [m, end_m - m, s, end_s - s, 0, 1]))
    }

    pub(super) fn is_whole(self, [mips, slices, planes]: [u32; 3]) -> bool {
        planes == 1 && self.mips == [0, mips] && self.slices == [0, slices]
    }
}

/// Default-on runtime optimization flag (mirrors Whiskey's `optimization`).
pub(super) fn opt_flag(name: &str) -> bool {
    std::env::var(name).map_or(true, |v| {
        !matches!(v.trim().to_ascii_lowercase().as_str(), "off" | "0" | "false")
    })
}

/// `LARP_TWIN_OPT` (opt-in, default off; `=1` / `on` enables): a depth texture
/// with a stencil plane and its twins are proved equal behind the pass that
/// draws the depth plane's twin into the plane ([`HostList::twin_out`]), so the
/// pair's next copies either way in the same list, with nothing that may write
/// recorded between, are left out. Kept opt-in to match VODKA 0.7.7 / LMB 0.6.3
/// conservative sync defaults.
pub(super) fn twin_opt() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("LARP_TWIN_OPT").is_ok_and(|v| {
            matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true" | "yes")
        })
    })
}

/// `LARP_TWIN_OPT`, since the start: proofs recorded behind a depth plane
/// pass, and the copies (with their passes) of such pairs they left out.
pub(super) static TWIN_OPT_PROVED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `LARP_TWIN_FAST` (`crate::barriers::twin_fast`), since the start: depth
/// plane passes that ended in DEPTH_STENCIL_WRITE, the title's barrier of
/// the texture starting there, with no layout change to COMMON between.
pub(super) static TWIN_FAST_FOLDED: AtomicU64 = AtomicU64::new(0);

/// `LARP_TWIN_SKIP_CLEAN` (default on; `0`/`off`/`false`/`no` turns it
/// off): a depth texture with a stencil plane and its twins are proved
/// clean behind the copy of the stencil plane into its twin
/// ([`HostList::twin_in`]), not only behind the pass that draws the depth
/// plane's twin back ([`HostList::twin_out`]).
///
/// Behind that copy the stencil plane and its twin are equal. The depth
/// plane's twin is not given the plane (the shortcut of
/// [`record_twin_copy`]: nothing of the title's writes the plane but the
/// twin's pass, so the two already hold the same). From there, while
/// nothing may write the depth texture or either twin (the proof is
/// dropped, as every proof of the list is, at any command that may: a
/// draw, a copy, a clear, a dispatch that stores to images, a use that
/// writes one of the three, a discard), what the texture holds is what the
/// title's shaders left in it: the next copy out of the twins and its
/// plane pass would write the texture with what it already holds (or, were
/// the plane's twin behind, with less), and the next copy into the twins
/// would copy the stencil plane its twin already holds. Both are left out
/// ([`TwinSyncTracker::covers`]). Generations are not carried across
/// lists: lists are recorded on many threads in no order of their run, so
/// a list proves only what its own commands did.
pub(super) fn twin_skip_clean() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::barriers::runtime_switch_on(std::env::var("LARP_TWIN_SKIP_CLEAN").ok().as_deref());
        tracing::info!(on, "host: depth/stencil twins proved clean behind the copy into them (LARP_TWIN_SKIP_CLEAN)");
        on
    })
}

/// [`twin_skip_clean`], since the start: pairs with a plane pass proved
/// behind the copy of the stencil plane into its twin.
pub(super) static TWIN_SKIP_CLEAN_PROVED: AtomicU64 = AtomicU64::new(0);

/// `LARP_TWIN_BATCH_BARRIERS` (default on; `0`/`off`/`false`/`no` turns it
/// off): the legacy transitions around a copy between a depth texture and
/// its twins, and ahead of the pass that draws a depth plane's twin into
/// the plane, are recorded in as few `ResourceBarrier` calls as their
/// order allows ([`HostList::record_carried`]), where each was a call of
/// its own. On the card each call may wait for the work ahead of it to drain and
/// flush caches again.
///
/// What joins (one call each, in order):
/// - the twin's move to the copy's state, and the stencil plane's buffer's
///   move to COPY_DEST: both ahead of the first copy;
/// - the buffer's move back to COMMON, the twin's back to UNORDERED_ACCESS,
///   and, ahead of a plane pass, the depth plane's twin's move to
///   PIXEL_SHADER_RESOURCE: all behind the last copy and ahead of the
///   next command (the query's end and the depth texture's barrier ahead
///   of the pass touch none of the three).
///
/// Every transition is the one recorded before, of the same resource and
/// states, and none is moved across a command that uses its resource: each
/// orders the same work before and after it. Off: one call each, as before.
pub(super) fn twin_batch_barriers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = crate::barriers::runtime_switch_on(std::env::var("LARP_TWIN_BATCH_BARRIERS").ok().as_deref());
        tracing::info!(on, "host: depth twin transitions batched into fewer barrier calls (LARP_TWIN_BATCH_BARRIERS)");
        on
    })
}

/// [`twin_batch_barriers`], since the start: `ResourceBarrier` calls left
/// out by recording a twin's transitions together.
pub(super) static TWIN_BATCHED: AtomicU64 = AtomicU64::new(0);

/// `LARP_PLANE_RANGES` (default on): a range of a depth texture with a
/// stencil plane is copied to and from its twins (and its plane's pass
/// drawn) range by range, not only whole.
pub(super) fn plane_ranges() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_PLANE_RANGES"))
}

/// `LARP_TWIN_ASKED_GATE` (`crate::perf_flags::twin_asked_gate`), since the
/// start: copies into twins left out, and copies out of them (or plane
/// passes) left out, as no unordered view of the twin was ever made.
pub(super) static TWIN_GATED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// `LARP_TWIN_GIVE_LATE`, since the start: copies into twins left due at the
/// title's barrier; those of them forgotten as a dispatch wrote all of the
/// twin; and those never needed, left out with the copy back.
pub(super) static TWINS_LATE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Twin textures (a colour twin, or a depth plane's twin) an unordered
/// access view was made of, by interface pointer: what shaders write a twin
/// through. An insert-only open-addressed set, read by every barrier that
/// takes a depth texture with a twin into or out of UNORDERED_ACCESS.
/// A pointer the host reuses for another twin stays in: that twin's copies
/// run as without the gate. Full, every twin counts as asked for.
pub(super) struct AskedSet {
    pub(super) slots: [std::sync::atomic::AtomicUsize; ASKED_SLOTS],
    pub(super) full: AtomicBool,
}

pub(super) const ASKED_SLOTS: usize = 4096;
/// The most slots an insert or a lookup probes.
pub(super) const ASKED_PROBES: usize = 64;

impl AskedSet {
    pub(super) const fn new() -> Self {
        Self { slots: [const { std::sync::atomic::AtomicUsize::new(0) }; ASKED_SLOTS], full: AtomicBool::new(false) }
    }

    pub(super) fn home(key: usize) -> usize {
        ((key as u64 >> 4).wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - ASKED_SLOTS.trailing_zeros())) as usize
    }

    pub(super) fn insert(&self, key: usize) {
        if key == 0 {
            return;
        }
        let home = Self::home(key);
        for probe in 0..ASKED_PROBES {
            let slot = &self.slots[(home + probe) % ASKED_SLOTS];
            match slot.compare_exchange(0, key, Ordering::AcqRel, Ordering::Acquire) {
                Ok(_) => return,
                Err(held) if held == key => return,
                Err(_) => {}
            }
        }
        self.full.store(true, Ordering::Release);
    }

    pub(super) fn contains(&self, key: usize) -> bool {
        if self.full.load(Ordering::Acquire) {
            return true;
        }
        let home = Self::home(key);
        for probe in 0..ASKED_PROBES {
            match self.slots[(home + probe) % ASKED_SLOTS].load(Ordering::Acquire) {
                0 => return false,
                held if held == key => return true,
                _ => {}
            }
        }
        // Not found within the probes: only a set past full hides a key.
        true
    }
}

pub(super) static TWINS_ASKED: AskedSet = AskedSet::new();

/// An unordered access view of twin texture `texture` (a colour twin, or a
/// depth plane's twin) was made (`crate::descriptor::host`): shaders may
/// write it from here on ([`HostList::twin_in`], [`HostList::twin_out`]).
pub(crate) fn note_twin_asked(texture: usize) {
    TWINS_ASKED.insert(texture);
}

/// Whether an unordered access view was ever made of `twin`'s colour twin
/// and of its depth plane's twin ([`note_twin_asked`]).
pub(super) fn twin_asked(twin: &crate::resource::Twin) -> (bool, bool) {
    (
        TWINS_ASKED.contains(twin.colour.texture.as_raw() as usize),
        twin.plane_if_made().is_some_and(|p| TWINS_ASKED.contains(p.texture.as_raw() as usize)),
    )
}

/// A copy of a depth texture into its colour twin that a list owes
/// (`LARP_TWIN_GIVE_LATE`): what [`HostList::twin_in`] was asked for.
pub(super) struct TwinDue {
    pub(super) depth: std::sync::Arc<crate::resource::HostTexture>,
    pub(super) twin: std::sync::Arc<crate::resource::Twin>,
    pub(super) sub: [u32; 6],
    /// Whether the command being bound has a view of the colour twin, and
    /// of the depth plane's ([`HostList::twin_viewed`]).
    pub(super) viewed: [bool; 2],
    /// Whether a dispatch recorded since may have written the depth plane's
    /// twin.
    pub(super) plane: bool,
}

impl TwinDue {
    /// The colour twin's width and height.
    pub(super) fn size(&self) -> [u32; 2] {
        // SAFETY: a live texture.
        let d = unsafe { self.twin.colour.texture.GetDesc() };
        [u32::try_from(d.Width).unwrap_or(u32::MAX), d.Height]
    }
}

/// The copies into twins a list owes ([`TwinDue`]).
#[derive(Default)]
pub(super) struct TwinsDue {
    pub(super) twins: Vec<TwinDue>,
    /// Whether the command being bound has a view of any twin.
    pub(super) viewed: bool,
}

/// What a dispatch reaches of the twins of depth textures, as far as its
/// program is known (`crate::draw` `twin_reach`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum TwinReach {
    /// Any of them.
    Any,
    /// None: the program has no unordered access to a texture.
    Nothing,
    /// Those its tables have views of.
    Viewed,
    /// The one its table has a view of, whose every texel inside this width
    /// and height it writes, reading none.
    Covers([u32; 2]),
}

/// What becomes of a copy into a twin that is due ahead of a dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum DueStep {
    /// It stays due: the dispatch does not reach the twin.
    Keep,
    /// It is recorded ahead of the dispatch.
    Give,
    /// It is forgotten: the dispatch writes all it would.
    Drop,
}

/// [`DueStep`] ahead of a dispatch that reaches `reach`. `any`: a view of
/// some twin was bound for it (none was seen of a program that has them:
/// nothing is known of the bind); `this`: a view of the colour twin the copy
/// is into, `size` texels wide and high; `only`: and of no other twin with a
/// copy due.
pub(super) fn due_step(reach: TwinReach, any: bool, this: bool, only: bool, size: [u32; 2]) -> DueStep {
    match reach {
        TwinReach::Nothing => DueStep::Keep,
        TwinReach::Viewed | TwinReach::Covers(_) if any && !this => DueStep::Keep,
        TwinReach::Covers([width, height]) if any && only && size[0] <= width && size[1] <= height => DueStep::Drop,
        _ => DueStep::Give,
    }
}

/// Whether the range `sub` of a depth texture of `shape` (mips, slices,
/// planes) is all its colour twin stands for, the texture having one mip and
/// one slice: the stencil plane (`stencil`, [`crate::resource::Twin::through`])
/// or its only plane.
pub(crate) fn holds_colour_twin(sub: [u32; 6], shape: [u32; 3], stencil: bool) -> bool {
    shape[0] == 1
        && shape[1] == 1
        && plane_range(sub, shape).is_some_and(|r| (r[4]..r[4] + r[5]).contains(&u32::from(stencil)))
}

#[cfg(test)]
pub(super) mod twins_due_tests {
    use super::*;

    #[test]
    fn a_dispatch_settles_only_the_copies_it_may_need() {
        let size = [2048, 1024];
        // Of a program nothing is known of, every copy; of one without
        // textures, none.
        for (any, this) in [(false, false), (true, false), (true, true)] {
            assert_eq!(due_step(TwinReach::Any, any, this, true, size), DueStep::Give);
            assert_eq!(due_step(TwinReach::Nothing, any, this, true, size), DueStep::Keep);
        }
        for reach in [TwinReach::Viewed, TwinReach::Covers([2048, 1024])] {
            // A bind that showed no view of a twin tells nothing.
            assert_eq!(due_step(reach, false, false, false, size), DueStep::Give);
            assert_eq!(due_step(reach, true, false, false, size), DueStep::Keep);
        }
        assert_eq!(due_step(TwinReach::Viewed, true, true, true, size), DueStep::Give);
        // Written over whole, or short of an edge.
        assert_eq!(due_step(TwinReach::Covers([2048, 1024]), true, true, true, size), DueStep::Drop);
        assert_eq!(due_step(TwinReach::Covers([2048, 1024]), true, true, false, size), DueStep::Give);
        assert_eq!(due_step(TwinReach::Covers([2016, 1024]), true, true, true, size), DueStep::Give);
        assert_eq!(due_step(TwinReach::Covers([2048, 992]), true, true, true, size), DueStep::Give);
    }

    #[test]
    fn only_ranges_of_one_mip_and_slice_that_hold_the_twins_plane_wait() {
        const WHOLE: [u32; 6] = crate::barriers::WHOLE;
        assert!(holds_colour_twin(WHOLE, [1, 1, 1], false));
        assert!(holds_colour_twin(WHOLE, [1, 1, 2], true));
        assert!(holds_colour_twin([0, 1, 0, 1, 0, 2], [1, 1, 2], true));
        assert!(holds_colour_twin([0, 1, 0, 1, 1, 1], [1, 1, 2], true));
        // The depth plane alone; a flat index of each plane.
        assert!(!holds_colour_twin([0, 1, 0, 1, 0, 1], [1, 1, 2], true));
        assert!(!holds_colour_twin([0, 0, 0, 0, 0, 0], [1, 1, 2], true));
        assert!(holds_colour_twin([1, 0, 0, 0, 0, 0], [1, 1, 2], true));
        // Mips and slices.
        assert!(!holds_colour_twin(WHOLE, [2, 1, 1], false));
        assert!(!holds_colour_twin(WHOLE, [1, 4, 2], true));
    }
}

/// Outcome of [`HostList::twin_out`]: `left_written` when the caller must
/// start its next whole barrier from `DEPTH_STENCIL_WRITE`, and `colour_copied`
/// only when the colour twin's copy actually executed and returned `true`
/// (`false` when gated out by `LARP_TWIN_ASKED_GATE` or skipped).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TwinOut {
    pub(crate) left_written: bool,
    pub(crate) colour_copied: bool,
}

/// Whether [`HostList::twin_in`] copies into the colour twin: always with
/// the gate off, else only for a twin asked for.
pub(super) fn twin_in_should_copy(gate: bool, asked_colour: bool) -> bool {
    !gate || asked_colour
}

/// Runs `copy` iff `twin_in_should_copy` allows it; returns `None` when gated
/// out by `LARP_TWIN_ASKED_GATE`, or `Some(copied)` with the copy's result.
pub(super) fn twin_in_result(gate: bool, asked_colour: bool, copy: impl FnOnce() -> bool) -> Option<bool> {
    twin_in_should_copy(gate, asked_colour).then(copy)
}

/// What [`HostList::twin_out`] gives the depth texture: the colour twin's
/// copy, and the depth plane's pass.
pub(super) fn twin_out_targets(gate: bool, asked: (bool, bool)) -> (bool, bool) {
    (!gate || asked.0, !gate || asked.1)
}

/// Whether a twin copy just recorded (`colour`: into the twins) proves the
/// pair equal for the list's later copies ([`TwinSync`]): always for a
/// texture of one plane; for one with a depth plane pass, only behind the
/// copy into the twins and with `skip_clean` ([`twin_skip_clean`]). Behind
/// a stencil copy out of the twin the depth plane's pass still follows
/// ([`HostList::twin_out`] proves the pair behind the pass itself).
pub(super) fn twin_proves_after_copy(has_plane: bool, colour: bool, skip_clean: bool) -> bool {
    !has_plane || (colour && skip_clean)
}

/// Whether [`HostList::twin_out`] leaves the depth texture in
/// DEPTH_STENCIL_WRITE behind its plane pass: only where the caller asked
/// (its next barrier of the texture can start there), the pass drew (with
/// no pipeline nothing was drawn, and the pass's barriers are taken back as
/// before), and the pass covered the whole texture. Partial passes must restore
/// their own ranges.
pub(super) fn plane_pass_stays_written(keep_written: bool, drawn: bool, sub: [u32; 6]) -> bool {
    keep_written && drawn && sub == crate::barriers::WHOLE
}

/// `LARP_TWIN_VERSIONING` (default on): multi-pair depth/twin sync tracking
/// and per-resource invalidation so unrelated writes and buffer-only compute
/// dispatches do not force redundant 4K depth/twin copies.
pub(crate) fn twin_versioning() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_TWIN_VERSIONING"))
}

/// Allow a wholly empty padded SRV to use the shared zero buffer.
pub(crate) fn shadow_pad_elide() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_SHADOW_PAD_ELIDE"))
}

/// Tracks up to 8 simultaneously synchronized `(depth, colour)` pairs on a
/// single command list (`LARP_TWIN_VERSIONING`).
#[derive(Default, Debug, Clone)]
pub(super) struct TwinSyncTracker {
    pub(super) entries: Vec<TwinSync>,
}

impl TwinSyncTracker {
    pub(super) const CAP: usize = 8;

    pub(super) fn clear(&mut self) {
        self.entries.clear();
    }

    pub(super) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub(super) fn covers(&self, next: TwinSync) -> bool {
        self.entries.iter().any(|e| e.covers(next))
    }

    pub(super) fn extend(&self, next: TwinSync) -> Option<(TwinSync, [u32; 6])> {
        self.entries.iter().find_map(|e| e.extend(next))
    }

    pub(super) fn record(&mut self, entry: TwinSync) {
        if let Some(slot) = self
            .entries
            .iter_mut()
            .find(|e| e.depth == entry.depth && e.colour == entry.colour)
        {
            *slot = entry;
            return;
        }
        if self.entries.len() >= Self::CAP {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }

    /// Called only while synchronized. The caller clears the tracker when
    /// this returns false, just as it does for an arbitrary GPU command.
    pub(super) fn retain_after_write(&mut self, dest: usize, versioned: bool) -> bool {
        if !versioned {
            return false;
        }
        self.invalidate_resource(dest);
        !self.is_empty()
    }

    pub(super) fn invalidate_resource(&mut self, raw: usize) {
        self.entries.retain(|e| e.depth != raw && e.colour != raw && e.plane != raw);
    }
}

pub(super) fn plane_range(sub: [u32; 6], [mips, slices, planes]: [u32; 3]) -> Option<[u32; 6]> {
    let stride = mips.checked_mul(slices)?;
    if stride == 0 || planes == 0 {
        return None;
    }
    if sub == crate::barriers::WHOLE {
        return Some([0, mips, 0, slices, 0, planes]);
    }
    if sub[1] == 0 {
        let index = sub[0];
        return (index / stride < planes).then_some([
            index % mips,
            1,
            index % stride / mips,
            1,
            index / stride,
            1,
        ]);
    }
    for (range, end) in sub.chunks_exact(2).zip([mips, slices, planes]) {
        if range[1] == 0 || range[0].checked_add(range[1])? > end {
            return None;
        }
    }
    Some(sub)
}

pub(super) fn queue_barriers<T>(work: &mut Vec<PreludeWork<T>>, batches: Vec<crate::barriers::Batch>) {
    let mut previous_full = ends_in_full_wait(work);
    let keep = |batch: &crate::barriers::Batch| {
        let full = batch.full();
        !(std::mem::replace(&mut previous_full, full) && full)
    };
    if let Some(PreludeWork::TitleBarriers(queued)) = work.last_mut() {
        queued.extend(batches.into_iter().filter(keep));
    } else {
        let mut batches = batches;
        batches.retain(keep);
        if !batches.is_empty() {
            work.push(PreludeWork::TitleBarriers(batches));
        }
    }
}

pub(super) fn ends_in_full_wait<T>(work: &[PreludeWork<T>]) -> bool {
    match work.last() {
        Some(PreludeWork::Sync) => true,
        Some(PreludeWork::TitleBarriers(batches)) => batches.last().is_some_and(crate::barriers::Batch::full),
        _ => false,
    }
}

/// Join neighboring copies or consecutive full waits within a group. A
/// full wait between copies stays in that order on the shared list.
pub(super) fn queue_prelude<T>(work: &mut Vec<PreludeWork<T>>, sync: bool, mut fills: Vec<T>) {
    if sync && !ends_in_full_wait(work) {
        work.push(PreludeWork::Sync);
    }
    if !fills.is_empty() {
        if let Some(PreludeWork::Fills(queued)) = work.last_mut() {
            queued.append(&mut fills);
        } else {
            work.push(PreludeWork::Fills(fills));
        }
    }
}

/// A compare shares the open copy-back list when there is one.
pub(super) fn new_tail_list_if_needed<T>(has_copybacks: bool, make: impl FnOnce() -> T) -> Option<T> {
    (!has_copybacks).then(make)
}

/// Action for one group boundary in [`Host::send_groups`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum GroupAction {
    /// Submit `lists[start..end]` and signal a fresh fence value.
    ExecuteAndSignal(usize, usize),
    /// No lists ran since the previous group boundary: reuse its fence mark.
    ReusePreviousMark,
    /// Leading empty boundary before any list ran: signal the queue as-is.
    SignalEmpty,
}

/// Plans `ExecuteCommandLists` slices and fence signals for `ends`, avoiding
/// redundant `Signal` calls when skipped no-op lists collapse adjacent write
/// boundaries onto the same `lists` index.
pub(super) fn plan_group_actions(ends: &[usize]) -> impl Iterator<Item = GroupAction> + '_ {
    let mut start = 0;
    ends.iter().enumerate().map(move |(group, &end)| {
        if start != end {
            let action = GroupAction::ExecuteAndSignal(start, end);
            start = end;
            action
        } else if group != 0 {
            GroupAction::ReusePreviousMark
        } else {
            GroupAction::SignalEmpty
        }
    })
}

/// Whether two sets of buffer identity keys (`dirty` shadow addresses vs `copies`
/// `(src, dst)` shadow address pairs) are completely disjoint, allowing both to
/// share one graphics command list without breaking D3D12 implicit `COMMON` decay.
pub(super) fn shadow_sets_disjoint(dirty: &[usize], copy_pairs: &[(usize, usize)]) -> bool {
    if dirty.is_empty() || copy_pairs.is_empty() {
        return true;
    }
    if dirty.len() <= 16 {
        copy_pairs.iter().all(|&(src, dst)| !dirty.contains(&src) && !dirty.contains(&dst))
    } else {
        let set: FastSet<usize> = dirty.iter().copied().collect();
        copy_pairs.iter().all(|&(src, dst)| !set.contains(&src) && !set.contains(&dst))
    }
}

#[cfg(test)]
pub(super) mod in_air_seqlock_tests {
    use super::{flights_write, in_air_changed, in_air_disjoint};
    use std::sync::Mutex;

    /// Serializes tests that mutate the global `IN_AIR` state.
    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn seqlock_bounds_match_written_ranges_and_clear_to_disjoint() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        in_air_changed(&[], &[]);
        assert!(in_air_disjoint(0x1000, 0x2000));
        assert!(!flights_write(0x1000, 0x2000));

        in_air_changed(&[(0x2000, 0x3000), (0x5000, 0x6000)], &[(1, 0x2000, 0x3000)]);
        // Strictly outside [0x2000, 0x6000) -> lock-free disjoint fast path.
        assert!(in_air_disjoint(0x1000, 0x2000));
        assert!(in_air_disjoint(0x6000, 0x7000));
        assert!(!flights_write(0x1000, 0x2000));
        assert!(!flights_write(0x6000, 0x7000));

        // Inside gap [0x3000, 0x5000) -> falls through to RwLock and returns false.
        assert!(!in_air_disjoint(0x3000, 0x5000));
        assert!(!flights_write(0x3000, 0x5000));

        // Overlapping ranges -> returns true.
        assert!(!in_air_disjoint(0x2800, 0x2900));
        assert!(flights_write(0x2800, 0x2900));
        assert!(flights_write(0x5F00, 0x6100));

        // Clearing restores empty fast path.
        in_air_changed(&[], &[]);
        assert!(in_air_disjoint(0x2800, 0x2900));
        assert!(!flights_write(0x2800, 0x2900));
    }

    #[test]
    fn seqlock_handles_concurrent_readers_and_writer() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        in_air_changed(&[], &[]);
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let readers: Vec<_> = (0..4)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    while !stop.load(std::sync::atomic::Ordering::Relaxed) {
                        // Far-below range must never falsely report written.
                        assert!(!flights_write(0x100, 0x200));
                        // Overlap query may race with writer, must never panic or hang.
                        let _ = flights_write(0x4000, 0x4100);
                    }
                })
            })
            .collect();
        for i in 0..2000usize {
            if i % 2 == 0 {
                in_air_changed(&[(0x4000, 0x5000)], &[(99, 0x4000, 0x5000)]);
            } else {
                in_air_changed(&[], &[]);
            }
        }
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
        for r in readers {
            r.join().expect("reader thread panicked");
        }
        in_air_changed(&[], &[]);
    }
}
