//! Top levels updated in place of a full build.

use super::*;

// ---- `LARP_RT_TL_REFIT` ----
//
// Adapted from larp-more-better v0.6.3 (`crates/larp-gpu/src/rt.rs`: `Refit`,
// `refit_plan`, `tl_refit_every`, `refit_on_from`, `refit_every_from`;
// GPL-3.0-or-later), on Tequila's generation map: a top level the title
// builds again from scratch (some 24 a frame in combat) is built with
// `ALLOW_UPDATE` and, while nothing else touched it, updated in place
// (`PERFORM_UPDATE`) instead, with a full build every
// `LARP_RT_TL_REFIT_EVERY` builds (default 8) so traversal quality never
// drifts. The update still passes [`resolved_build_flags`]' legality checks
// ([`update_compatible`]: same level, built with `ALLOW_UPDATE`, same flags
// and same instance count), and any refusal is a plain full build.

/// A top level built for refits: the generation its last build published at
/// the destination, its updates since its last full build, and the frame.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct TlRefit {
    pub(super) build: u64,
    pub(super) updates: u32,
    pub(super) frame: u64,
    /// Its instances' active set ([`instance_activity`]).
    pub(super) activity: u64,
}

/// By destination: the top levels built for refits.
pub(super) static TL_REFITS: Mutex<Option<HashMap<u64, TlRefit>>> = Mutex::new(None);

/// Top-level builds made for refits since the start: `[full, updates]`.
pub(crate) static TL_REFIT_BUILDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Destinations kept at most: a title that moves its top levels around
/// leaves entries no build matches again.
pub(super) const TL_REFITS_KEPT: usize = 4096;

pub(super) fn tl_refit_get(dest: u64) -> Option<TlRefit> {
    TL_REFITS.lock().unwrap_or_else(|e| e.into_inner()).as_ref().and_then(|m| m.get(&dest).copied())
}

/// After a top level built for refits is published at `dest` as generation
/// `build` with the active set `activity` (`None`: either unknown, and no
/// later build updates it), with `updates` updates since its last full build.
pub(super) fn tl_refit_note(dest: u64, built: Option<(u64, u64)>, updates: u32) {
    let mut m = TL_REFITS.lock().unwrap_or_else(|e| e.into_inner());
    let m = m.get_or_insert_with(HashMap::new);
    match built {
        Some((build, activity)) => {
            if m.len() >= TL_REFITS_KEPT && !m.contains_key(&dest) {
                m.clear();
            }
            m.insert(dest, TlRefit { build, updates, frame: crate::frame::current(), activity });
        }
        None => {
            m.remove(&dest);
        }
    }
}

/// Whether generation `build` stands at `dest`: submitted, with no pending
/// writer recorded after it.
pub(super) fn standing_is(dest: u64, build: u64) -> bool {
    map_read().as_ref().and_then(|m| m.get(&dest)).and_then(|v| v.standing()).is_some_and(|g| g.build == build)
}

/// What [`tl_refit_plan`] decides a top-level build by.
#[derive(Clone, Copy, Debug)]
pub(super) struct TlRefitCandidate {
    /// The refit state of the destination, only where the generation standing
    /// there is the one its last build published (nothing else wrote it).
    pub(super) state: Option<TlRefit>,
    /// The new build's instances' active set (`None`: could not be read).
    pub(super) activity: Option<u64>,
    pub(super) frame: u64,
    pub(super) every: u32,
    /// Built at its destination in the title's structure memory (not a slab).
    pub(super) block: bool,
    /// The structure there: its address, level, whether it takes updates, and
    /// whether the update is ordered after it (recorded earlier in this list,
    /// or submitted with nothing pending).
    pub(super) standing: Option<(u64, bool, bool, bool)>,
    pub(super) dest: u64,
    /// The title's flags for the build.
    pub(super) title_flags: u32,
    /// The title asks for its compacted size.
    pub(super) posts: bool,
    /// Scratch bytes `(full build, update)`.
    pub(super) scratch: (u64, u64),
}

/// The updates since the last full build the update would make (`Some`), or
/// `None`: a full build.
pub(super) fn tl_refit_plan(c: &TlRefitCandidate) -> Option<u32> {
    let state = c.state?;
    let (gpu, top, updatable, ordered) = c.standing?;
    let fits = c.block
        && gpu == c.dest
        && top
        && updatable
        && ordered
        // Built recently: a top level the title left alone for frames may
        // lie in memory it has reused since.
        && (state.frame..=state.frame.saturating_add(2)).contains(&c.frame)
        && state.updates.saturating_add(1) < c.every
        // No compaction or its size asked: an update answers neither alike.
        && c.title_flags & (ALLOW_COMPACTION | PERFORM_UPDATE) == 0
        && !c.posts
        // The title sized its scratch for a full build.
        && c.scratch.1 != 0 && c.scratch.1 <= c.scratch.0
        // D3D12 and Vulkan forbid an update to change which instances are
        // active (an instance the translation pass finds no bottom level
        // for is made inactive, its structure null).
        && c.activity == Some(state.activity);
    fits.then(|| state.updates + 1)
}

/// CPU readers of one immutable, sorted (name, GPU address) snapshot.
/// Adjacent instances of the same mesh need just one search, including
/// misses. Never carry a result into a different snapshot.
pub(super) fn instance_rows(table: &[u64]) -> impl FnMut(u64) -> Option<usize> + '_ {
    let (rows, _) = table.as_chunks::<2>();
    let (mut last, mut found) = (0, None);
    move |name| {
        if name != last {
            found = rows.binary_search_by_key(&name, |pair| pair[0]).ok();
            last = name;
        }
        found
    }
}

/// The active set of a top level's instances: a hash of, per instance of
/// `descs` (the title's 64-byte descriptions), whether the translation pass
/// ([`INSTANCES`]) leaves it a bottom level: its title address (at +56) is
/// not null and is in `table` (title, host) pairs sorted by title address.
pub(super) fn instance_activity(descs: &[u8], table: &[u64]) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut row = instance_rows(table);
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let mut word = 0u64;
    let mut count = 0usize;
    for d in descs.chunks_exact(64) {
        let bottom = u64::from_le_bytes(d[56..64].try_into().unwrap_or_default());
        let active = bottom != 0 && row(bottom).is_some();
        word |= u64::from(active) << (count % 64);
        count += 1;
        if count.is_multiple_of(64) {
            word.hash(&mut h);
            word = 0;
        }
    }
    word.hash(&mut h);
    count.hash(&mut h);
    h.finish()
}

/// `flags` of a top level built for refits: with `ALLOW_UPDATE`.
pub(super) fn tl_refit_flags(top: bool, flags: u32, on: bool) -> u32 {
    if top && on { flags | ALLOW_UPDATE } else { flags }
}

/// `LARP_RT_TL_REFIT` (off by default; `1`, `on`, `true` or
/// `yes` turns it on, `0`, `off`, `false` or `no` turns it off): the builds between full builds,
/// `LARP_RT_TL_REFIT_EVERY` (default 8). `ALLOW_UPDATE` costs a fast
/// build about half a millisecond per top level, and a refit from a stale instance snapshot is
/// not safe, so refits stay opt-in. Default adapted from larp-more-better v0.6.3
/// (`rt.rs`, `tl_refit_every`/`refit_on_from`), GPL-3.0-or-later.
pub(super) fn tl_refit_every() -> Option<u32> {
    static EVERY: OnceLock<Option<u32>> = OnceLock::new();
    *EVERY.get_or_init(|| {
        // Synthetic refits cannot override the full-build safety policy.
        let on = !vendor::full_tlas_builds()
            && tl_refit_on_from(std::env::var("LARP_RT_TL_REFIT").ok().as_deref());
        let every = tl_refit_every_from(std::env::var("LARP_RT_TL_REFIT_EVERY").ok().as_deref());
        tracing::info!(
            on,
            every,
            "host ray tracing: top levels refit (LARP_RT_TL_REFIT): updated in place while their description holds,              a full build every {every}"
        );
        (on && every > 1).then_some(every)
    })
}

/// `LARP_RT_TL_REFIT`: only an explicit on turns it on.
pub(super) fn tl_refit_on_from(value: Option<&str>) -> bool {
    matches!(value.map(|v| v.trim().to_ascii_lowercase()).as_deref(), Some("1" | "on" | "true" | "yes"))
}

pub(super) fn tl_refit_every_from(value: Option<&str>) -> u32 {
    value.and_then(|v| v.trim().parse::<u32>().ok()).map_or(8, |n| n.clamp(1, 1000))
}

/// Checks whether an existing structure `(top, updatable, build_flags, geom_sig)` can legally be
/// updated in place with `PERFORM_UPDATE` (`flags` and `geom_sig`; larp #5464).
#[inline]
pub(super) fn update_compatible(existing: (bool, bool, u32, u64), top: bool, flags: u32, geom_sig: u64) -> bool {
    // The host-specific compaction rule is applied in `resolved_build_flags`.
    let mask = !(PERFORM_UPDATE | ALLOW_COMPACTION);
    existing.0 == top && existing.1 && (existing.2 & mask) == (flags & mask) && existing.3 == geom_sig
}

/// Stable signature of an RT structure's geometry/instance layout for validating in-place
/// `PERFORM_UPDATE` compatibility (larp #5464).
pub(super) fn geom_signature(top: bool, count: u32, geometries: &[D3D12_RAYTRACING_GEOMETRY_DESC]) -> u64 {
    use std::hash::{Hash, Hasher};
    // Level is checked separately. For a TLAS the only layout key is the
    // instance count, so compare it exactly and skip hashing on every build.
    if top {
        return u64::from(count);
    }
    let mut h = std::collections::hash_map::DefaultHasher::new();
    top.hash(&mut h);
    count.hash(&mut h);
    if !top {
        geometries.len().hash(&mut h);
        for d in geometries {
            d.Type.0.hash(&mut h);
            d.Flags.0.hash(&mut h);
            if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES {
                // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES`.
                let t = unsafe { d.Anonymous.Triangles };
                t.VertexFormat.0.hash(&mut h);
                t.VertexCount.hash(&mut h);
                t.IndexFormat.0.hash(&mut h);
                t.IndexCount.hash(&mut h);
                (t.Transform3x4 != 0).hash(&mut h);
            } else if d.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
                // SAFETY: `d.Type` is `D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS`.
                let a = unsafe { d.Anonymous.AABBs };
                a.AABBCount.hash(&mut h);
            }
        }
    }
    h.finish()
}
