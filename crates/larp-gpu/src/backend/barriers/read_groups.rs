//! The title's barrier groups read and named.

use super::*;

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access.
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    pub(super) fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_COMMON || after == ACCESS_COMMON {
            return after == ACCESS_COMMON && before != ACCESS_NO_ACCESS;
        }
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        let textures = (before | after) & LAYOUTS.iter().fold(0, |all, l| all | l);
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    pub(super) fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
pub(super) const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
pub(super) const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
pub(super) fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
pub(super) fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
pub(super) fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
pub(super) fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
#[derive(Default)]
pub(crate) struct Read {
    /// The title's list may have run shaders before the call
    /// ([`Read::left_unmade`]).
    pub(super) ran: bool,
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    pub(super) widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    pub(super) any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    pub(super) textures: Vec<Texture>,
    /// Indices into `textures` selected for discard-zero ROP fast-clear or copy.
    pub(super) zeroed: Vec<usize>,
    pub(super) copied: Vec<usize>,
    pub(super) promoted_clears: Vec<usize>,
    pub(super) copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// What each of `textures` says of its texture to the list
    /// (`crate::host::HostList::stated`): its place in `copies`, and
    /// whether the entry goes to a layout the title writes it in.
    pub(super) says: Vec<(usize, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    pub(super) twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Pure UAV dependencies on the legacy colour and optional plane twin.
    pub(super) twin_waits: Vec<std::sync::Arc<crate::resource::Twin>>,
    /// When enabled, every entry naming a depth texture with a twin, in the title's
    /// order ([`TwinStep`]): what the call does to the list's twin ledger.
    pub(super) twin_steps: Vec<TwinStep>,
    /// For each of `twins`: its copy into the twin is left out, the list's
    /// twin ledger proving the twin already holds what it would copy
    /// ([`TwinLedger::step`], `LARP_TWIN_LEDGER`).
    pub(super) twin_skip: Vec<bool>,
    /// For each of `twins`: whether `HostList::twin_out` actually executed the
    /// colour twin copy into the depth texture (`TwinOut::colour_copied`),
    /// never set when gated out by `LARP_TWIN_ASKED_GATE` or skipped.
    pub(super) twin_copied: Vec<bool>,
    /// The host textures of the call's entries that drop their contents
    /// ([`Texture::discards_contents`]), each once: whose depth/twin sync
    /// proofs the call ends ([`twin_discard_scope`]).
    pub(super) discarded: Vec<usize>,
    /// Some texture of `discarded` lives in the alias pool's shared memory
    /// ([`crate::resource::HostTexture::pooled`]).
    pub(super) discarded_pooled: bool,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    pub(super) refused: u32,
    /// Diagnostics: resource and index in `textures` for whole-texture
    /// barriers, in recording order, and resources named by a range.
    #[cfg(feature = "diagnostics")]
    pub(super) told: Vec<(usize, usize)>,
    #[cfg(feature = "diagnostics")]
    pub(super) ranged_named: Vec<usize>,
    /// Diagnostic entries waiting to be counted after host lookups finish.
    #[cfg(feature = "diagnostics")]
    pub(super) entries: Vec<(Global, Option<usize>)>,
}

/// The dispatch record that stands split on `list` ([`HostList::split_record`])
/// if the title call `(count, groups)` leaves it standing, else 0. The call's
/// own epoch bump ends it either way: the caller puts it back.
pub(crate) fn split_record_kept(list: &HostList, count: u32, groups: *const u8) -> u64 {
    let record = list.split_record();
    let bytes = |object| crate::resource::buffer_bytes(object as crate::object::This).map(|(at, size)| (at as u64, size));
    if record == 0 || call_names(count, groups, record, bytes) { 0 } else { record }
}

/// Whether the title call `(count, groups)` may order a write of the dispatch
/// record at title address `record`: an entry names a buffer that reaches
/// into the record (`bytes`: a buffer's address and size), or one that
/// [`read`] makes [`FULL`]. An entry's syncs and accesses do not matter.
pub(super) fn call_names(count: u32, groups: *const u8, record: u64, bytes: impl Fn(usize) -> Option<(u64, u64)>) -> bool {
    if groups.is_null() || count > MOST_GROUPS {
        return true;
    }
    // SAFETY: the title passes `count` groups.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    groups.iter().any(|group| {
        if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
            return true;
        }
        match group.kind {
            GROUP_TEXTURE => false,
            GROUP_BUFFER => {
                // SAFETY: the group holds `count` buffer barriers.
                let records =
                    unsafe { std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize) };
                records.iter().any(|r| {
                    !Global { sync: r.sync, access: r.access }.known()
                        || bytes(r.resource).is_none_or(|(at, size)| {
                            at < record.saturating_add(crate::indirect::PART_BYTES) && record < at.saturating_add(size)
                        })
                })
            }
            _ => true,
        }
    })
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.zeroed.clear();
    read.copied.clear();
    read.promoted_clears.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.twin_waits.clear();
    read.twin_steps.clear();
    read.twin_skip.clear();
    read.discarded.clear();
    read.discarded_pooled = false;
    read.refused = 0;
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
        read.entries.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        read.entries.push((g, Some(r.resource)));
                        read.take(g);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    let mut unmade = 0;
                    for (n, r) in records.iter().enumerate() {
                        #[cfg(feature = "diagnostics")]
                        read.entries.push((Global { sync: r.sync, access: r.access }, None));
                        if n >= unmade {
                            unmade = n + read.left_unmade(&records[n..]);
                        }
                        if n >= unmade {
                            read.texture(r);
                        }
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::entries(&read.entries);
        stats::add(stats::PASSED, read.kept.len() as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

/// `D3D12_BARRIER_FLAG_DISCARD`: prior texture contents are discarded across
/// the layout transition.
pub(super) const BARRIER_FLAG_DISCARD: u32 = 1;

impl Texture {
    pub(super) fn discards_contents(&self) -> bool {
        self.flags & BARRIER_FLAG_DISCARD != 0 || self.layout.contains(&LAYOUT_UNDEFINED)
    }

    pub(super) fn ordering_boundary(&self) -> bool {
        self.flags != 0 || self.layout.contains(&LAYOUT_UNDEFINED)
            || self.access.contains(&ACCESS_NO_ACCESS) || self.sync.iter().any(|s| s & SYNC_SPLIT != 0)
    }
}

/// A read-only layout already in place has no writes to order. Discards,
/// other flags and depth-twin transfers still need the full entry.
#[inline]
pub(super) fn is_noop_rar_texture(before_layout: u32, after_layout: u32, flags: u32, has_transfer: bool) -> bool {
    flags == 0 && !has_transfer && before_layout == after_layout && twin_read_only_layout(before_layout)
}

/// Queue-specific UAV / COMMON enhanced-barrier layout values that may touch a
/// depth texture's colour twin alongside generic `UNORDERED_ACCESS` / `COMMON`.
pub(super) fn layout_touches_twin(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_COMMON | LAYOUT_UNORDERED_ACCESS | 18 | 20 | 24 | 26
    )
}
