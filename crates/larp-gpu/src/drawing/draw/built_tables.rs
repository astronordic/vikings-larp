//! Tables as built from the title's records, and how long they last.

use super::*;

pub(super) type HostSignatures = Vec<((u32, u32), ID3D12CommandSignature)>;

// Each thread keeps the host command signatures it asked for: the global lock
// is taken only on a thread's first ask of a `(kind, stride)` pair.
thread_local! {
    pub(super) static HOST_SIGNATURES: std::cell::RefCell<HostSignatures> = const { std::cell::RefCell::new(Vec::new()) };
}

impl State {
    pub(super) fn ensure_signature(&mut self, kind: u32, stride: u32) -> bool {
        if self.last_sig.0 == kind && self.last_sig.1 == stride && self.last_sig.2.is_some() {
            return true;
        }
        let Some(sig) = host_signature_cloned(kind, stride) else { return false };
        self.last_sig = (kind, stride, Some(CachedSig(sig)));
        true
    }
}

/// Returns a cloned host command signature for `(kind, stride)` from the
/// thread-local cache (creating once under the global lock on first sight).
pub(super) fn host_signature_cloned(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    let cached = HOST_SIGNATURES.with_borrow(|m| m.iter().find(|(k, _)| *k == (kind, stride)).map(|(_, s)| s.clone()));
    if cached.is_some() {
        return cached;
    }
    let signature = host_signature_made(kind, stride)?;
    HOST_SIGNATURES.with_borrow_mut(|m| m.push(((kind, stride), signature.clone())));
    Some(signature)
}

/// [`host_signature`], from the signatures every thread shares.
pub(super) fn host_signature_made(kind: u32, stride: u32) -> Option<ID3D12CommandSignature> {
    static MADE: std::sync::Mutex<Vec<((u32, u32), ID3D12CommandSignature)>> =
        std::sync::Mutex::new(Vec::new());
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, s)) = made.iter().find(|(k, _)| *k == (kind, stride)) {
        return Some(s.clone());
    }
    let argument = D3D12_INDIRECT_ARGUMENT_DESC {
        Type: D3D12_INDIRECT_ARGUMENT_TYPE(kind as i32),
        ..Default::default()
    };
    let desc = D3D12_COMMAND_SIGNATURE_DESC {
        ByteStride: stride,
        NumArgumentDescs: 1,
        pArgumentDescs: &argument,
        NodeMask: 0,
    };
    let mut signature: Option<ID3D12CommandSignature> = None;
    // SAFETY: a description of one argument; no root arguments.
    let result = unsafe {
        crate::host::host()?.device.CreateCommandSignature(
            &desc,
            None::<&ID3D12RootSignature>,
            &mut signature,
        )
    };
    if let Err(e) = result {
        once!(error = %e, kind, stride, "host command signature: refused");
        return None;
    }
    let signature = signature?;
    #[cfg(feature = "diagnostics")]
    crate::passes::signature(&signature, kind);
    made.push(((kind, stride), signature.clone()));
    Some(signature)
}

/// For the table at `table`, the entries among the shader's half places
/// there (`halves`, their dwords, `HostShader::half_views`) whose view has
/// an unsigned twin (`crate::halves::twin`): (entry, view, twin). Each half
/// place's view is counted by its format (`crate::halves::looked`).
pub(super) fn half_twins(
    live: &crate::descriptor::stage::Live,
    halves: &[u32],
    snapshot: &[[u64; 4]],
    twins: &mut Vec<(u32, View, View)>,
) {
    for (&dword, &words) in halves.iter().zip(snapshot) {
        let k = dword / 8;
        let decoded = crate::descriptor::record_from_words(words);
        let view = if let Some(DecodedRecord::Staged(r)) = decoded
            && let Some(taken) = crate::descriptor::stage::find(&r, live)
        {
            Some(taken.view().clone())
        } else {
            decoded_view(decoded)
        };
        if let Some(twin) = crate::halves::looked(view.as_ref())
            && let Some(view) = view
            && !twins.iter().any(|w: &(u32, View, View)| w.0 == k)
        {
            twins.push((k, view, twin));
        }
    }
}

/// The kind a list's entry is made readable as: its class in the table's
/// layout ([`Built::entries`]).
pub(super) fn entry_kind(entry: u32) -> ResourceType {
    match entry >> crate::tablefill::CLASS_SHIFT & 3 {
        crate::tablefill::SRV => ResourceType::Srv,
        crate::tablefill::UAV => ResourceType::Uav,
        _ => ResourceType::Cbv,
    }
}

/// The word of the table entry at `handle` if its record carries bytes of
/// the fed heap (`crate::descriptor::stage::carried_bytes`): their place in
/// the heap view (`larp_shader::emit::BYTES_IN_HEAP`), and the list's
/// read of them noted, as for a table's constants ([`table_constants`]):
/// they are complete before the list is closed, and its submission goes
/// behind their copies. No view is made and nothing is held; the word
/// stands while the list does. None for any other record, and for bytes the
/// heap view does not show on 16 bytes (or with no heap view): that entry
/// is a view like any other.
#[cfg(feature = "diagnostics")]
pub(super) fn bytes_word(list: &HostList, host: &crate::descriptor::host::HostHeap, handle: u64) -> Option<u32> {
    let r = crate::descriptor::staged_record(handle)?;
    bytes_word_from_record(list, host, &mut (0, 0), Some(&r))
}

pub(super) fn bytes_word_from_record(
    list: &HostList,
    host: &crate::descriptor::host::HostHeap,
    fed_held: &mut (u64, usize),
    record: Option<&crate::descriptor::Record>,
) -> Option<u32> {
    let r = record?;
    let (at, len) = crate::descriptor::stage::carried_bytes(r)?;
    let units = host.heap_view(at, len)?;
    let copy = crate::heapfeed::copy_holding(at, u64::from(len))?;
    hold_fed_once(fed_held, list, copy, at, u64::from(len), Who::TableSrv);
    Some(larp_shader::emit::BYTES_IN_HEAP | units)
}

/// A list's entry (its index and class) with what a walk found: what its
/// word is ([`Own`]), whether its work is owed again ([`OWED`]) and how long
/// the work done stands ([`Lasts`]).
pub(super) fn walked(entry: u32, found: &Entry) -> u32 {
    entry & !(7 << OWN_SHIFT | OWED | 3 << LASTS_SHIFT)
        | (found.own as u32) << OWN_SHIFT
        | if found.owed { OWED } else { 0 }
        | (found.lasts as u32) << LASTS_SHIFT
}

impl Built {
    /// Where this stage can read the list without making a fresh copy.
    #[inline]
    pub(super) fn placement(
        &self,
        slot: u8,
        at: At,
        reach: u32,
        needs_own: bool,
        cached_own: Option<(usize, u64, usize)>,
    ) -> Option<Placed> {
        let (chunk, offset, len) = match cached_own {
            Some(place) => place,
            None if !needs_own && reach as usize <= self.words.len() => (self.chunk, self.offset, self.words.len()),
            None => return None,
        };
        Some(Placed { slot, source: Source::Table(at), len, chunk, offset })
    }

    /// Reuse a standing list only when this stage needs no guarded records
    /// and none of the work it reads is owed. Its own views are made below
    /// just as for a list returned by stand().
    #[inline]
    pub(super) fn reuse_standing(
        &mut self,
        now: Counts,
        reads: Reads<'_>,
        reach: u32,
        persistent: bool,
        halves: &[u32],
        cached_bytes: impl FnOnce(usize, u64) -> bool,
    ) -> bool {
        use crate::tablefill::{self, N};
        if self.counts.moved != now.moved
            || (persistent && !halves.is_empty())
            || reach as usize > self.words.len()
            || self.lasts_mask & self.counts.dirty_mask(now) != 0
            || !self.ready_for(reads)
            // Making new byte views reads snapshot.entries. For a persistent
            // table only an existing copy can skip the guarded capture.
            || (persistent && reads.needs_byte_views(&self.bytes) && !cached_bytes(self.chunk, self.offset))
        {
            return false;
        }
        if self.counts != now {
            if self.counts.buffers != now.buffers || self.counts.textures != now.textures {
                tablefill::add(N::Emptied, 1);
            }
            if self.counts.objects != now.objects {
                tablefill::add(N::Opened, 1);
            }
            self.counts = now;
        }
        tablefill::add(N::Found, 1);
        if self.owed == 0 {
            self.found.clear();
            tablefill::add(N::Skipped, 1);
        }
        true
    }

    #[inline]
    pub(super) fn ready_for(&self, reads: Reads<'_>) -> bool {
        self.owed == 0
            || (self.found.is_empty()
                && self.owing.iter().zip(reads.bits).all(|(&owed, &named)| owed & named == 0)
                && reads.picks.iter().all(|&k| !self.owes(k)))
    }

    /// Replace a temporary null without touching another slot or changing
    /// the record snapshot used by a later transient fill.
    pub(super) fn resolve_deferred(&mut self, i: usize, k: u32, entry: &Entry) -> bool {
        debug_assert!(Own::of(self.entries[i]) == Own::Deferred && self.owes(k));
        debug_assert!(entry.own != Own::Deferred);
        self.entries[i] = walked(self.entries[i], entry);
        self.lasts_mask |= 1u8 << (entry.lasts as u8);
        if !entry.owed {
            self.owed -= 1;
            self.owing[k as usize / 64] &= !(1 << (k % 64));
        }
        std::mem::replace(&mut self.words[k as usize], entry.word) != entry.word
    }

    /// Records non-heap table slots whose host view has a non-zero raw-buffer
    /// shift (`4, 8, or 12`), for packing into bits `28..29` on `packed_shifts` shaders.
    pub(super) fn refresh_shifts(&mut self, host: &crate::descriptor::host::HostHeap) {
        self.shifted.clear();
        for (k, &w) in self.words.iter().enumerate() {
            if w & larp_shader::emit::BYTES_IN_HEAP == 0 {
                let sh = host.slot_shift(w);
                if sh != 0 && sh < 16 {
                    self.shifted.push((k as u32, sh >> 2));
                }
            }
        }
    }

    // Only a transient layout can carry entries. Still decode the live
    // descriptor for both paths, but never retain persistent snapshots.
    pub(super) fn prepare_snapshots(&mut self, layout: u64) {
        self.records.clear();
        if layout != 0 {
            self.records.resize(self.entries.len(), [0; 4]);
        }
    }

    /// Save the binding and its pending work even when the word is unchanged.
    /// Only a changed word requires a new copy of the list.
    #[inline]
    pub(super) fn write_entry(&mut self, i: usize, layout: u64, record: [u64; 4], entry: &Entry) -> bool {
        let e = self.entries[i];
        let k = (e & crate::tablefill::INDEX) as usize;
        let changed = entry.word != self.words[k];
        self.words[k] = entry.word;
        self.at[k] = i as u16 + 1;
        if layout != 0 {
            self.records[i] = record;
        }
        self.entries[i] = walked(e, entry);
        changed
    }

    /// Lazily allocates and sets slot `k`'s bit in `found` on the first
    /// non-carried entry during a transient carry build.
    #[inline]
    pub(super) fn mark_found(&mut self, k: u32) {
        if self.found.is_empty() {
            self.found.resize(self.words.len().div_ceil(64), 0);
        }
        self.found[k as usize / 64] |= 1 << (k % 64);
    }

    /// Whether this list can be built on for the next fill of `count` slots.
    pub(super) fn sized_for(&self, count: u32) -> bool {
        before_sized_for(count, self.entries.len(), self.records.len(), self.words.len(), self.at.len())
    }

    /// Prepares `owing` and `owed` for a fresh (non-carried) build or retake.
    #[inline]
    pub(super) fn reset_owing(&mut self) {
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
    }

    #[inline]
    pub(super) fn carry_entry(&mut self, i: usize, k: u32, old: u32, dirty_mask: u8, lasts_mask: &mut u8) {
        let lasts = Lasts::of(old);
        let dirty = dirty_mask & (1 << lasts as u8) != 0;
        self.entries[i] = if dirty { old | OWED } else { old };
        self.note_owed(k, dirty || old & OWED != 0, lasts, lasts_mask);
    }

    #[inline]
    pub(super) fn note_owed(&mut self, k: u32, owed: bool, lasts: Lasts, lasts_mask: &mut u8) {
        *lasts_mask |= 1 << lasts as u8;
        if owed {
            self.owing[k as usize / 64] |= 1 << (k % 64);
            self.owed += 1;
        }
    }

    /// Marks standing entries whose `Lasts` class was invalidated as `OWED`
    /// and updates `owing` and `owed` in a single pass.
    pub(super) fn mark_dirty_owed(&mut self, dirty_mask: u8) {
        debug_assert_eq!(self.owing.len(), self.words.len().div_ceil(64));
        for e in &mut self.entries {
            if *e & OWED == 0 && dirty_mask & (1u8 << (Lasts::of(*e) as u8)) != 0 {
                *e |= OWED;
                let k = (*e & crate::tablefill::INDEX) as usize;
                self.owing[k / 64] |= 1 << (k % 64);
                self.owed += 1;
            }
        }
    }

    /// Independent full scan for differential tests.
    #[cfg(test)]
    pub(super) fn owe(&mut self) {
        self.owing.clear();
        self.owing.resize(self.words.len().div_ceil(64), 0);
        self.owed = 0;
        let mut mask = 0u8;
        for &e in &self.entries {
            mask |= 1u8 << (Lasts::of(e) as u8);
            if e & OWED != 0 {
                let k = (e & crate::tablefill::INDEX) as usize;
                self.owing[k / 64] |= 1 << (k % 64);
                self.owed += 1;
            }
        }
        self.lasts_mask = mask;
    }

    /// Whether the entry at slot `k` of the table is owed.
    pub(super) fn owes(&self, k: u32) -> bool {
        self.owing.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0)
    }
}

/// How long the work of `readable`'s answer stands; with none, it is owed
/// at every read.
pub(super) fn lasts_of(steady: Option<Steady>) -> Lasts {
    steady.map_or(Lasts::Buffers, Steady::lasts)
}

/// What a depth view does with its texture: `DEPTH_READ` if the view
/// writes no plane the format has (the title's read-only flags, with
/// which the host view is made), else `DEPTH_WRITE`
/// (`State::targets_used` notes each).
pub(super) fn depth_state(texture: &ID3D12Resource, desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>) -> u32 {
    // D16_UNORM and D32_FLOAT: depth formats without a stencil plane.
    const ONE_PLANE: [i32; 2] = [55, 40];
    let Some(desc) = desc else {
        return DEPTH_WRITE;
    };
    let format = if desc.Format.0 == 0 {
        // SAFETY: a live texture; a view without a format has its own.
        unsafe { texture.GetDesc() }.Format.0
    } else {
        desc.Format.0
    };
    let mut needed = D3D12_DSV_FLAG_READ_ONLY_DEPTH.0;
    if !ONE_PLANE.contains(&format) {
        needed |= D3D12_DSV_FLAG_READ_ONLY_STENCIL.0;
    }
    if desc.Flags.0 & needed == needed {
        DEPTH_READ
    } else {
        DEPTH_WRITE
    }
}

#[inline]
pub(super) fn depth_read_sticky() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| opt_flag("LARP_DEPTH_READ_STICKY"))
}

/// HostList::uses counts transitions out of the shared shader/depth read class
/// into a write. A resting texture can also transition at segment end without
/// advancing that count. Never let a cached Steady answer outlive that.
#[inline]
pub(super) fn steady_texture_read(
    side: &crate::descriptor::host::TextureSide,
    placed: bool,
    flags: u32,
    rest: Option<u32>,
    sticky: bool,
) -> bool {
    const DEPTH_STENCIL: u32 = 0x2;
    !placed && side.alias.is_none() && if sticky {
        rest.is_none() && !side.cast && side.twin.is_none()
    } else {
        flags & DEPTH_STENCIL == 0
    }
}

/// Whether a shader's read of `view` leaves the list nothing to do, now or
/// at a later use: a texture of the registry (`crate::texevents`: a streamed
/// texture, by its address or by a mip handle), as its staged view keeps it
/// (`kept`). No texture object of the title lies there, so nothing the list
/// notes is of it: no last use, no cast, no alias, no twin; its texels reach
/// the card by copies ahead of the lists. A change of what lies there or of
/// the levels shown makes the staged view again in another slot, which is
/// asked anew (`crate::descriptor::stage::moved`). Not kept, it is found
/// again at every use.
#[inline]
pub(super) fn registry_read(kept: Option<&crate::descriptor::host::TextureUse>, view: &View, kind: ResourceType) -> bool {
    const BUFFER: u32 = 1;
    kind == ResourceType::Srv
        && kept.is_some_and(|k| k.placed.is_none())
        && matches!(view, View::Placed(false, resource, _) if resource[0] != BUFFER)
}

/// `staged`: the staged view the list took for `view`. What its making
/// resolved is used in place of resolving the view again: a buffer view's
/// copy (`crate::descriptor::stage`'s `Answer`), and what a use of a texture
/// view finds it to be (`crate::descriptor::host::TextureUse`: the view a
/// placed one stands for, the host copy, a cast, an alias). What is left
/// here is the list's and the command's: the note of the use, an alias's
/// copy, the cast's read or write, the twin's hold. Returns what a later use
/// of the view in the same list needs ([`Steady`]); none: all of this again.
///
/// A buffer view's copy whose card buffer is the layer's
/// (`Shadow::only_held`: the fed heap, pieces, memory the GPU owns, a
/// buffer object's copy) needs of the list only that it hold the copy
/// (`Shadow::owned_use`), so the answer stands while the list does; of a
/// buffer object's copy, until a write lock on an object opens (the use
/// under an open lock is noted, `crate::bufobj::opened`). Any other copy
/// gets its refresh step, which stands until the list's refreshes are
/// emptied. Shaders' writes through a copy whose writes do not stay are
/// declared at every use.
pub(super) fn readable(
    list: &HostList,
    kind: ResourceType,
    view: &View,
    staged: Option<&crate::descriptor::stage::Taken>,
) -> Lookup<Steady> {
    #[cfg(feature = "diagnostics")]
    use crate::descriptor::host::drawstat;
    #[cfg(feature = "diagnostics")]
    let _timed = drawstat::span(drawstat::READABLE, drawstat::READABLE_T);
    #[cfg(feature = "diagnostics")]
    crate::texevents::picked(view);
    #[cfg(feature = "diagnostics")]
    if let View::Shader(resource, _) = view
        && crate::descriptor::host::is_texture_view(view)
    {
        crate::texevents::drawn_object(*resource as crate::object::This);
    }
    // Diagnostics: what the ask found.
    #[cfg(feature = "diagnostics")]
    let mut found = drawstat::OTHER;
    const UNORDERED_ACCESS: u32 = 0x8;
    // A view of nothing: nothing to make readable, now or later.
    if crate::descriptor::stage::of_nothing(view) {
        #[cfg(feature = "diagnostics")]
        drawstat::add(found, 1);
        return Ok(Some(Steady::Any));
    }
    let mut steady = None;
    // A texture view's resolution, kept by its staged view.
    let kept = staged.and_then(crate::descriptor::stage::Taken::texture);
    #[cfg(feature = "diagnostics")]
    if let Some(kept) = kept {
        use crate::descriptor::host::texture_check;
        drawstat::add(drawstat::TEXTURE_KEPT, 1);
        texture_check::compare(view, kept);
    }
    let fresh_placed;
    let placed = match kept {
        Some(kept) => kept.placed.as_ref(),
        None => {
            fresh_placed = crate::descriptor::host::placed_texture(view);
            fresh_placed.as_ref()
        }
    };
    let view = placed.unwrap_or(view);
    // Buffer views read title memory: their range is copied at submission;
    // what shaders write through unordered access goes back to it after.
    let fresh;
    let copy = match staged.and_then(crate::descriptor::stage::Taken::answer) {
        Some((resolved, _stamp, _range)) => {
            #[cfg(feature = "diagnostics")]
            {
                drawstat::add(drawstat::RESOLVED_STAGED, 1);
                let (shadow, address, len) = resolved;
                let now = crate::descriptor::host::buffer_copy(view);
                resolved_check::compare(
                    Asker::TableView.words(),
                    "the staged view",
                    address,
                    len,
                    _stamp,
                    Some(_range),
                    Some((shadow, address, len)),
                    now.as_ref().map(|(s, a, l)| (&**s, *a, *l)),
                );
            }
            resolved.0.used_again();
            Some(resolved)
        }
        // A view of a texture has no buffer copy.
        None if kept.is_some() => None,
        None => {
            #[cfg(feature = "diagnostics")]
            if crate::descriptor::host::buffer_range(view).is_some_and(|r| r.1 > 0) {
                drawstat::add(drawstat::FINDS + Asker::TableView as usize, 1);
            }
            fresh = crate::descriptor::host::try_buffer_copy(view)?;
            fresh.as_ref().map(|(copy, address, len)| (&**copy, *address, *len))
        }
    };
    if let Some((shadow, address, len)) = copy {
        let who = match kind {
            ResourceType::Srv => Who::TableSrv,
            ResourceType::Uav => Who::TableUav,
            ResourceType::Cbv => Who::TableCbv,
            _ => Who::TableOther,
        };
        // Shaders' writes through it stay in the buffer, with nothing to
        // declare: the fed heap. Through any other copy they are declared at
        // every use.
        let declared = kind == ResourceType::Uav && !shadow.writes_stay();
        if shadow.only_held() {
            let _first = shadow.owned_use(list, address, len, Ask::sized(who, len));
            steady = match (shadow.uploaded(), declared) {
                (_, true) => None,
                (true, false) => Some(Steady::Object),
                (false, false) => Some(Steady::Held { writes: shadow.writes_stay() }),
            };
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_OWNED;
                drawstat::add(if _first { drawstat::OWNED_FIRST } else { drawstat::OWNED_AGAIN }, 1);
                drawstat::add(drawstat::OWNED_OBJECT, u64::from(matches!(steady, Some(Steady::Object))));
            }
        } else {
            shadow.refresh(list, address, len, Ask::sized(who, len));
            if !declared {
                steady = Some(Steady::Read);
            }
            #[cfg(feature = "diagnostics")]
            {
                found = drawstat::BUFFER_REFRESH;
                drawstat::add(drawstat::REFRESHES, 1);
            }
        }
        #[cfg(feature = "diagnostics")]
        drawstat::add(drawstat::UNORDERED_DECLARED, u64::from(declared));
        if kind == ResourceType::Uav {
            // A shader that cannot store to buffers leaves the range as
            // the title has it: nothing to find afterwards.
            if STORES.get() {
                shadow.gpu_writes(list, address, len);
            } else {
                #[cfg(feature = "diagnostics")]
                {
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOut, 1);
                    crate::copystat::add(crate::copystat::C::GpuWritesLeftOutBytes, len);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    if found == drawstat::OTHER && view.is_buffer() {
        found = drawstat::BUFFER_NONE;
    }
    // A texture view's host side, asked by the uses below that read it
    // (`crate::descriptor::host::TextureSide`) unless it was kept.
    let mut asked = None;
    match (view, kind) {
        (View::Shader(resource, _), ResourceType::Srv) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE;
            }
            let this = *resource as This;
            // Its host side: whether it is a view the title placed in
            // another format that is a view of the texture the host writes
            // there (`crate::formatviews`), its host copy, and an alias.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::TEXTURE_RESOLVED, u64::from(side.copy.is_some()));
            // A view the title placed, in another format, in the memory of
            // a texture the host writes: that texture's texels, copied on
            // the host (title memory does not have them).
            let alias = side.alias.map(|source| source as This);
            let aliased = alias.is_some_and(|source| crate::texture::alias(list, this, source));
            // Diagnostics: a use of a texture the title fills.
            #[cfg(feature = "diagnostics")]
            if !aliased
                && let Some(copy) = &side.copy
                && copy.title_written()
            {
                crate::texture::used(this);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = aliased;
            if let Some(copy) = &side.copy {
                // Read through a view in another format by a command that
                // also writes it (`CS_ScreenProbes_PrefilterRadianceMips`):
                // the command's use of it is the write, as the console
                // reads the memory as it is.
                let written_here = side.cast && {
                    CAST_USE_DIRTY.set(true);
                    CAST_USE.with_borrow_mut(|c| c.read(*resource))
                };
                if !written_here {
                    const SHADER_READ: u32 = 0x40 | 0x80;
                    list.uses(this, copy, SHADER_READ);
                }
                if steady_texture_read(side, placed.is_some(), copy.flags(), copy.rest(), depth_read_sticky()) {
                    steady = Some(Steady::Texture);
                }
            }
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::read(*resource as usize, &d);
                if d.Flags.0 & 7 == 0 {
                    tracing::trace!(
                        resource = format_args!("{resource:#x}"),
                        ?d,
                        "texture read: a shader reads a texture the title fills"
                    );
                }
            }
        }
        (View::Unordered(resource, _, _), ResourceType::Uav) => {
            #[cfg(feature = "diagnostics")]
            if found == drawstat::OTHER {
                found = drawstat::TEXTURE_UNORDERED;
            }
            #[cfg(feature = "diagnostics")]
            crate::capture::note_target(*resource as This);
            // Its host side: its host copy and a depth texture's twin.
            let side = match kept {
                Some(kept) => &kept.side,
                None => &*asked.insert(crate::descriptor::host::TextureSide::of(view, placed.is_some())),
            };
            #[cfg(feature = "diagnostics")]
            if let Some(copy) = &side.copy {
                drawstat::add(drawstat::TEXTURE_RESOLVED, 1);
                // SAFETY: a live resource.
                let d = unsafe { copy.texture.GetDesc() };
                crate::skinstat::written(*resource as usize, &d);
            }
            if let Some(copy) = &side.copy {
                list.uses(*resource as This, copy, UNORDERED_ACCESS);
                match &side.twin {
                    // Unordered access to a depth texture is its colour
                    // twin's, which holds what the texture does from the
                    // title's barrier into that layout on
                    // (`HostList::twin_in`).
                    Some(twin) => {
                        list.holds_twin(twin);
                        if list.twins_due() {
                            let plane = twin.has_plane() && !crate::descriptor::host::of_stencil_plane(view);
                            list.twin_viewed(twin, plane);
                        }
                    }
                    None => {
                        CAST_USE_DIRTY.set(true);
                        CAST_USE.with_borrow_mut(|c| c.wrote(*resource));
                    }
                }
            }
        }
        _ if registry_read(kept, view, kind) && crate::perf_flags::registry_reads_stand() => {
            steady = Some(Steady::Texture);
        }
        _ => {}
    }
    #[cfg(feature = "diagnostics")]
    drawstat::add(found, 1);
    Ok(steady)
}
