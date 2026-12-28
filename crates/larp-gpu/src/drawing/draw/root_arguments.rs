//! Root arguments as they stand on the host list.

use super::*;

/// Brings a root shader resource view at `address` in `shadow` up to date
/// for a draw: with a `size` from the engine's setter (`crate::rootsize`)
/// that many bytes, copied whole at submission with nothing asked of the
/// guards (`Shadow::refresh_exact`); without one `len` bytes from there,
/// as root views always were. Counted either way (diagnostics).
pub(super) fn refresh_root_srv(list: &HostList, shadow: &std::sync::Arc<crate::shadow::Shadow>, address: u64, size: u64, len: u64) {
    let left = shadow.left(address);
    if size != 0 {
        let len = size.min(left);
        #[cfg(feature = "diagnostics")]
        {
            crate::rootsize::used(false, address, size, len, left);
            crate::finals::view_bound(address as usize, len as usize);
        }
        shadow.refresh_exact(list, address, len, Ask::sized(Who::RootSrvSized, size));
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::rootsize::used(false, address, size, len, left);
    shadow.refresh(list, address, len, Ask::sizeless(Who::RootSrv));
}

/// Binds host address `gpu` as the root SRV at `param`, or with none the
/// buffer of zeros (`crate::shadow::zeros`): what a null view reads. False
/// if there is nothing to bind.
pub(super) fn root_srv_at(sent: &mut Sent, list: &HostList, gpu: Option<u64>, param: u32, compute: bool) -> bool {
    let Some(gpu) = gpu.or_else(crate::shadow::zeros) else {
        return false;
    };
    // SAFETY: an open list; the address is in a buffer the list holds, or
    // in the buffer of zeros, which lives as long as the process.
    unsafe { sent.set(list, compute, param, Arg::Srv, gpu) };
    true
}

/// A kind of root argument a bind sends a host list ([`Sent`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub(super) enum Arg {
    Srv = 1,
    Cbv,
    Uav,
    Table,
    Constants,
}

pub(super) const HAD_INLINE_WORDS: usize = 32;

/// One root parameter's argument as the host list has it.
pub(super) struct Had {
    pub(super) kind: Option<Arg>,
    /// Number of valid words in `inline` (`u8::MAX` means `overflow` is active).
    pub(super) inline_len: u8,
    /// Signature generation at this bind point. Fits in the padding
    /// before the GPU address, including for inline constant blocks.
    pub(super) generation: u32,
    /// A view's address or a table's handle.
    pub(super) value: u64,
    /// Inline block of constants (covers all normal `<= 32` dword root constant
    /// parameters without a heap pointer chase).
    pub(super) inline: [u32; HAD_INLINE_WORDS],
    /// Overflow storage for unusually large root constant blocks (`> 32` dwords).
    pub(super) overflow: Vec<u32>,
}

impl Default for Had {
    fn default() -> Self {
        Self { kind: None, inline_len: 0, generation: 0, value: 0, inline: [0; HAD_INLINE_WORDS], overflow: Vec::new() }
    }
}

impl Had {
    #[inline]
    pub(super) fn words(&self) -> &[u32] {
        let n = usize::from(self.inline_len);
        if n <= HAD_INLINE_WORDS { &self.inline[..n] } else { &self.overflow }
    }

    #[inline]
    pub(super) fn words_mut(&mut self) -> &mut [u32] {
        let n = usize::from(self.inline_len);
        if n <= HAD_INLINE_WORDS { &mut self.inline[..n] } else { &mut self.overflow }
    }

    #[inline]
    pub(super) fn set_words(&mut self, values: &[u32]) {
        if values.len() <= HAD_INLINE_WORDS {
            self.inline[..values.len()].copy_from_slice(values);
            self.inline_len = values.len() as u8;
        } else {
            self.inline_len = u8::MAX;
            self.overflow.clear();
            self.overflow.extend_from_slice(values);
        }
    }
}

/// The root arguments the host list has, by bind point (graphics, compute)
/// and root parameter, as the binds sent them under the root signature set
/// there ([`State::host_roots`]): a bind sends an argument only if it is
/// another than the list has. A list keeps its root arguments from draw to
/// draw while the root signature stays, and a set of an equal one is still
/// work for the driver.
///
/// Known from the root signature's set on ([`Sent::begin`]). Whatever else
/// sets root arguments on the list, a pass of the layer's, sets its own
/// root signature for them, after which the next bind sets the pipeline's
/// again (`State::host_compute_lost`, `State::set_again`). A split dispatch
/// patches a known block's group base or forgets the block.
///
/// Surgical invalidation (VODKA v0.7.7 #3350, GPL-3.0-or-later): a write
/// the list records after an argument was sent (indirect, texture or
/// RTAS epochs, [`Sent::sync_epochs`]) marks only the parameters it can
/// affect dirty, and [`Sent::finish`] sends again just those a bind
/// visited, instead of forgetting the whole signature.
#[derive(Default)]
pub(super) struct Sent {
    pub(super) fast: Option<Box<v2_bind::FastSent>>,
    pub(super) had: [Vec<Had>; 2],
    pub(super) generation: [u32; 2],
    pub(super) dirty: [u64; 2],
    // List, indirect writes and texture writes, per bind point.
    pub(super) epochs: [(u64, u64, u64); 2],
    // Arguments visited by this bind, including elided ones. A later stage
    // can write after an earlier stage already sent a static argument.
    pub(super) visited: u64,
}

impl Sent {
    #[inline]
    pub(super) fn fast_mut(&mut self) -> Option<&mut v2_bind::FastSent> {
        if self.fast.is_none() && v2_bind::enabled() {
            self.fast = Some(Box::new(v2_bind::FastSent::new()));
        }
        self.fast.as_deref_mut()
    }

    pub(super) fn reset(&mut self) {
        if let Some(fast) = self.fast.as_deref_mut() {
            fast.invalidate_all();
        }
        for i in 0..2 {
            if !self.had[i].is_empty() {
                self.invalidate_legacy(i, true);
            }
        }
        self.dirty = [0; 2];
        self.visited = 0;
    }

    // Static-data arguments can become dirty *after* a hit. Keep the value
    // available for finish(), even if we elided the original host call.
    pub(super) fn pending(&mut self, compute: bool, param: u32) -> Option<(Arg, u64)> {
        if let Some(fast) = self.fast_mut() {
            let (kind, value) = fast.slot(compute, param)?;
            let arg = [Arg::Srv, Arg::Cbv, Arg::Uav, Arg::Table].into_iter().find(|&a| a as u8 == kind)?;
            return Some((arg, value));
        }
        let had = self.at(compute, param);
        Some((had.kind?, had.value))
    }

    /// A root signature was set at the bind point: none of its arguments is
    /// known.
    pub(super) fn begin(&mut self, compute: bool, epochs: (u64, u64, u64)) {
        self.invalidate(compute, fast_draw_bindings());
        let bp = usize::from(compute);
        self.dirty[bp] = 0;
        self.epochs[bp] = epochs;
        self.visited = 0;
    }

    /// Writes recorded since the arguments were sent (another list: all
    /// unknown; indirect or texture writes: the static-data parameters
    /// `data` gives, computed only then, are sent again when visited).
    #[inline]
    pub(super) fn sync_epochs(&mut self, compute: bool, epochs: (u64, u64, u64), data: impl FnOnce() -> u64) {
        let bp = usize::from(compute);
        let prev = self.epochs[bp];
        if prev == epochs {
            return;
        }
        if prev.0 != epochs.0 {
            self.begin(compute, epochs);
            return;
        }
        self.dirty[bp] |= data();
        self.epochs[bp] = epochs;
    }

    #[inline]
    pub(super) fn update(&mut self, compute: bool, param: u32, kind: Arg, value: u64) -> bool {
        if param >= 64 {
            return true;
        }
        let bit = 1u64 << param;
        self.visited |= bit;
        let dirty = &mut self.dirty[usize::from(compute)];
        let forced = *dirty & bit != 0;
        *dirty &= !bit;
        if let Some(fast) = self.fast_mut() {
            return fast.check_and_update_slot(compute, param, kind as u8, value) || forced;
        }
        let had = self.at(compute, param);
        if !forced && (had.kind, had.value) == (Some(kind), value) {
            return false;
        }
        (had.kind, had.value) = (Some(kind), value);
        true
    }

    // Promotion and later stages can record writes after some arguments
    // were set. Re-emit just those affected before the draw or dispatch.
    #[inline]
    pub(super) fn finish(&mut self, list: &HostList, compute: bool) {
        let bp = usize::from(compute);
        let mut pending = self.visited & self.dirty[bp];
        while pending != 0 {
            let param = pending.trailing_zeros();
            pending &= pending - 1;
            if let Some((kind, value)) = self.pending(compute, param) {
                // The cached value is already current. Only the host needs
                // a forced replay, so don't probe and update the slot again.
                self.dirty[bp] &= !(1u64 << param);
                // SAFETY: visited only contains views and tables set on this
                // open list under this signature and held through execution.
                unsafe { Self::emit(list, compute, param, kind, value) };
            }
        }
    }

    pub(super) fn invalidate(&mut self, compute: bool, lazy: bool) {
        if let Some(fast) = self.fast.as_deref_mut() {
            fast.begin(compute);
        }
        self.invalidate_legacy(usize::from(compute), lazy);
    }

    pub(super) fn invalidate_legacy(&mut self, i: usize, lazy: bool) {
        // Avoid touching every inline constants block on a signature
        // switch. Wrap must also invalidate entries last used at zero.
        if lazy {
            self.generation[i] = self.generation[i].wrapping_add(1);
            if self.generation[i] != 0 {
                return;
            }
        }
        for h in &mut self.had[i] {
            h.kind = None;
        }
    }

    pub(super) fn group_base(&mut self, param: u32, word: u32) -> Option<&mut u32> {
        if let Some(fast) = self.fast.as_deref_mut() {
            return fast.compute_constant_mut(param, Arg::Constants as u8, word);
        }
        let h = self.had[1].get_mut(param as usize)?;
        if param >= 64 || h.generation != self.generation[1] || h.kind != Some(Arg::Constants) {
            return None;
        }
        h.words_mut().get_mut(word as usize)
    }

    pub(super) fn group_base_zero(&mut self, param: u32, word: u32) -> bool {
        self.group_base(param, word).is_some_and(|v| *v == 0)
    }

    // Dispatch and the single-DISPATCH indirect signature do not modify
    // root arguments. Leave the last base in place. The next full bind
    // supplies USER_GROUP_BASE = 0 and can combine it with other changes.
    pub(super) fn end_split(&mut self, param: u32, word: u32, last: u32, restore: impl FnOnce()) {
        if let Some(base) = self.group_base(param, word) {
            *base = last;
        } else {
            restore();
            self.forget(true, param);
        }
    }

    pub(super) fn forget(&mut self, compute: bool, param: u32) {
        if let Some(fast) = self.fast.as_deref_mut() {
            fast.forget(compute, param);
        }
        if let Some(h) = self.had[usize::from(compute)].get_mut(param as usize) {
            h.kind = None;
        }
    }

    #[inline]
    pub(super) fn at(&mut self, compute: bool, param: u32) -> &mut Had {
        let had = &mut self.had[usize::from(compute)];
        if had.len() <= param as usize {
            had.resize_with(param as usize + 1, Had::default);
        }
        let h = &mut had[param as usize];
        let generation = self.generation[usize::from(compute)];
        if h.generation != generation {
            h.kind = None;
            h.generation = generation;
        }
        h
    }

    /// Sets the view at address `value`, or the table at handle `value`, at
    /// root parameter `param`, unless the list has it there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; the address is
    /// in memory that lives until the list has run, the handle in the bound
    /// heap.
    #[inline]
    pub(super) unsafe fn set(&mut self, list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        use crate::tablefill::{N, add};
        if !self.update(compute, param, kind, value) {
            add(if kind == Arg::Table { N::RootTablesSame } else { N::RootViewsSame }, 1);
            return;
        }
        // SAFETY: same requirements as set.
        unsafe { Self::emit(list, compute, param, kind, value) };
    }

    /// # Safety
    /// As for Self::set, with the cache already updated.
    #[inline]
    pub(super) unsafe fn emit(list: &HostList, compute: bool, param: u32, kind: Arg, value: u64) {
        use crate::tablefill::{N, add};
        add(if kind == Arg::Table { N::RootTables } else { N::RootViews }, 1);
        let l = &list.list;
        // SAFETY: the caller's.
        unsafe {
            match (kind, compute) {
                (Arg::Srv, false) => l.SetGraphicsRootShaderResourceView(param, value),
                (Arg::Srv, true) => l.SetComputeRootShaderResourceView(param, value),
                (Arg::Cbv, false) => l.SetGraphicsRootConstantBufferView(param, value),
                (Arg::Cbv, true) => l.SetComputeRootConstantBufferView(param, value),
                (Arg::Uav, false) => l.SetGraphicsRootUnorderedAccessView(param, value),
                (Arg::Uav, true) => l.SetComputeRootUnorderedAccessView(param, value),
                (Arg::Table, false) => l.SetGraphicsRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Table, true) => l.SetComputeRootDescriptorTable(param, D3D12_GPU_DESCRIPTOR_HANDLE { ptr: value }),
                (Arg::Constants, _) => unreachable!("constants are set whole (Sent::constants)"),
            }
        }
    }

    /// Sets the constants `values`, the whole of root parameter `param`,
    /// unless the list has them there.
    ///
    /// # Safety
    /// An open list with the root signature of `param` set; `values` covers
    /// the parameter.
    #[inline]
    pub(super) unsafe fn constants(&mut self, list: &HostList, compute: bool, param: u32, values: &[u32]) {
        use crate::tablefill::{N, add};
        if let Some(fast) = self.fast_mut() {
            let Some((first, count)) = fast.check_and_update_constants(compute, param, Arg::Constants as u8, values)
            else {
                add(N::RootConstantsSame, 1);
                return;
            };
            add(N::RootConstants, 1);
            // SAFETY: this span lies within the caller's full parameter.
            unsafe {
                let ptr = values.as_ptr().add(first).cast();
                if compute {
                    list.list.SetComputeRoot32BitConstants(param, count as u32, ptr, first as u32);
                } else {
                    list.list.SetGraphicsRoot32BitConstants(param, count as u32, ptr, first as u32);
                }
            }
            return;
        }
        let had = self.at(compute, param);
        if param < 64 && had.kind == Some(Arg::Constants) {
            let prev = had.words();
            if prev.len() == values.len() {
                let mut lo = 0usize;
                while lo < values.len() && prev[lo] == values[lo] {
                    lo += 1;
                }
                if lo == values.len() {
                    add(N::RootConstantsSame, 1);
                    return;
                }
                let mut hi = values.len() - 1;
                while hi > lo && prev[hi] == values[hi] {
                    hi -= 1;
                }
                let span = (hi - lo + 1) as u32;
                had.words_mut()[lo..=hi].copy_from_slice(&values[lo..=hi]);
                add(N::RootConstants, 1);
                let l = &list.list;
                // SAFETY: the caller's; `lo..=hi` lies within `values`.
                unsafe {
                    if compute {
                        l.SetComputeRoot32BitConstants(param, span, values.as_ptr().add(lo).cast(), lo as u32);
                    } else {
                        l.SetGraphicsRoot32BitConstants(param, span, values.as_ptr().add(lo).cast(), lo as u32);
                    }
                }
                return;
            }
        }
        had.kind = Some(Arg::Constants);
        had.set_words(values);
        add(N::RootConstants, 1);
        let (l, count) = (&list.list, values.len() as u32);
        // SAFETY: the caller's.
        unsafe {
            if compute {
                l.SetComputeRoot32BitConstants(param, count, values.as_ptr().cast(), 0);
            } else {
                l.SetGraphicsRoot32BitConstants(param, count, values.as_ptr().cast(), 0);
            }
        }
    }
}

/// The root parameters of `stages` whose data is static while set at
/// execute under Root Signature 1.1 (`crate::pipeline::host`'s layout,
/// VODKA v0.7.7 `derive_static_param_masks`): those a write recorded after
/// they were sent must be sent again ([`Sent::sync_epochs`]). Root and
/// promoted CBVs; root SRVs but the shared system ones, when no stage
/// stores (always the scratch tables and ray-tracing structures); promoted
/// table SRVs and bundles by their range flags. Constants, samplers and
/// UAVs carry no static data. Parameters past 63 are never elided.
pub(crate) fn static_data_params(stages: &[crate::pipeline::host::Stage]) -> u64 {
    use larp_shader::emit::{SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES, sites};
    let stores = stages.iter().any(|s| s.translated().stores);
    let mut data = 0u64;
    let mut mark = |param: u32| {
        if let Some(bit) = 1u64.checked_shl(param) {
            data |= bit;
        }
    };
    let srv = |slot: u8| {
        slot == SLOT_TABLES || sites::is_rtas_slot(slot) || (!stores && !matches!(slot, SLOT_MEMORY | SLOT_SHIFTS | SLOT_STRIDES))
    };
    let table = |flags: D3D12_DESCRIPTOR_RANGE_FLAGS| flags & D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE == D3D12_DESCRIPTOR_RANGE_FLAG_NONE;
    for s in stages {
        for &(_, param) in &s.root_cbvs {
            mark(param);
        }
        for &(_, _, param) in &s.promoted_cbvs {
            mark(param);
        }
        for &(slot, param) in &s.root_srvs {
            if srv(slot) {
                mark(param);
            }
        }
        for &(idx, _, _, _, param) in &s.promoted_srvs {
            if srv(larp_shader::emit::PROMOTED_SRV_BASE + idx) {
                mark(param);
            }
        }
        for &(_, _, _, shape, param) in &s.promoted_table_srvs {
            if table(crate::pipeline::host::table_srv_range_flags([shape], stores)) {
                mark(param);
            }
        }
        if let Some(bundle) = &s.promoted_bundle
            && table(crate::pipeline::host::table_srv_range_flags(bundle.entries.iter().map(|e| e.4), stores))
        {
            mark(bundle.param);
        }
    }
    data
}

/// Resolve before taking a dynamic slot. A refused upload leaves the
/// entry vacant, while an ordinary missing or read-only copy gets a null.
#[inline]
pub(super) fn root_uav_slot(
    slots: &mut crate::host::FastMap<(usize, u64, u64), RootSlot>,
    heap: usize,
    address: Option<u64>,
    find: impl FnOnce(u64) -> Lookup<std::sync::Arc<crate::shadow::Shadow>>,
    make: impl FnOnce(Option<(u64, &crate::shadow::Shadow)>) -> Option<u32>,
) -> Option<&RootSlot> {
    let vacant = match slots.entry((heap, address.unwrap_or(0), 0)) {
        HashEntry::Occupied(slot) => return Some(slot.into_mut()),
        HashEntry::Vacant(slot) => slot,
    };
    let copy = match address {
        Some(a) => find(a).ok()?,
        None => None,
    };
    #[cfg(feature = "diagnostics")]
    let had_copy = copy.is_some();
    let shadow = copy.filter(|s| {
        let flags = s.host_shape().1;
        if flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 == 0 {
            once!("root UAV: of a buffer whose host copy shaders cannot write");
            return false;
        }
        true
    });
    let index = make(address.zip(shadow.as_deref()))?;
    #[cfg(feature = "diagnostics")]
    if address.is_some() && shadow.is_none() {
        use crate::descriptor::host::buffer_null as w;
        crate::nullviews::path(crate::nullviews::PATH_ROOT);
        crate::nullviews::made_null(if had_copy { w::NOT_WRITABLE } else { w::NO_COPY });
    }
    Some(vacant.insert((index, shadow)))
}
