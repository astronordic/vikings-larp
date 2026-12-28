//! `State`: descriptor tables staged, kept and placed.

use super::*;

impl State {
    /// The view tables the stage of `t` reads, as lists of host view slots
    /// in the host list's scratch memory ([`Built`]). Returns the handle of
    /// the raw view of the scratch chunk that holds them (`t<SLOT_TABLES>`)
    /// and puts into `made`, by root parameter, each table's user-data
    /// dword: its list's byte offset in the chunk times 8. None if the stage
    /// cannot run (no view heap, a table nothing described, no scratch
    /// memory, no single slot); `made` is then as it was. `plan`: the
    /// stage's tables, as its host pipeline laid them out.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn table_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        list_ctx: Option<(&crate::descriptor::Heap, &crate::descriptor::host::HostHeap, usize, Option<(u32, u32)>, u64, u64)>,
        made: &mut Vec<(u8, u32)>,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        #[cfg(feature = "diagnostics")]
        let _whole = (drawstat::span(drawstat::TABLES, drawstat::TABLES_T), drawstat::span(drawstat::LIST_BINDS, drawstat::LIST_T));
        let handle = self.with_table_scratch(|state, scratch| {
            state.stage_lists(list, t, plan, compute, list_ctx, made, scratch)
        });
        #[cfg(feature = "diagnostics")]
        if handle.is_none() {
            drawstat::add(drawstat::LIST_DROPPED, 1);
        }
        handle
    }

    #[inline]
    pub(super) fn with_table_scratch<T>(&mut self, bind: impl FnOnce(&mut Self, &mut TableScratch) -> T) -> T {
        let mut scratch = self.scratch.tables.take().unwrap_or_default();
        scratch.words.clear();
        scratch.starts.clear();
        let result = bind(self, &mut scratch);
        // The views are needed only while making this stage's lists.
        scratch.twins.clear();
        self.scratch.tables = Some(scratch);
        result
    }

    /// [`State::table_lists`], with the bind's vectors: the words of the
    /// stage's own lists, where it reads each table's list, the entries a
    /// table selects.
    ///
    /// A table's list is built at the first bind that reads it and found at
    /// later ones ([`State::stand`]). The stage reads it as it is, unless it
    /// is shown the unsigned twin of a view at an entry (`crate::halves`),
    /// reads an entry named by its bytes' place that its program does not
    /// take so ([`bytes_word`]), or names or selects an entry at or past the
    /// table's size: then it reads a list of its own, made at this bind, the
    /// table's with the twins and those entries' views in place and the null
    /// slot past the table's end.
    ///
    /// The stage reads its lists through one raw view of a scratch chunk: a
    /// list that lies in another chunk than the bind's is copied into it,
    /// its words only, and lies there from then on.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stage_lists(
        &mut self,
        list: &HostList,
        t: &crate::pipeline::Translated,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        list_ctx: Option<(&crate::descriptor::Heap, &crate::descriptor::host::HostHeap, usize, Option<(u32, u32)>, u64, u64)>,
        made: &mut Vec<(u8, u32)>,
        scratch: &mut TableScratch,
    ) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let TableScratch { words, starts, selected, twins, viewed, kinds, snapshot } = scratch;
        let Some((heap, host, heap_key, staged_here, list_id, live_serial)) = list_ctx else {
            if self.heaps[0] == 0 {
                once!("draw: dropped, a stage reads its tables through lists without a bound view heap");
            }
            return None;
        };
        // The counts the lists stand under, before any record's slot is
        // loaded. Earlier stages can move staged slots or write texture UAVs.
        let now = {
            self.seen.refreshes_now(list);
            self.seen.textures_now(list);
            Counts {
                moved: crate::descriptor::stage::moved(),
                buffers: self.seen.buffers_emptied,
                textures: self.seen.textures_emptied,
                objects: self.seen.objects_emptied,
            }
        };
        self.staged_memo.observe_move(now.moved);
        if !t.host.half_views.is_empty() {
            crate::halves::add(crate::halves::N::Binds, 1);
        }
        let mut last_own_cache_key: Option<(usize, u64, usize)> = None;
        for table_plan in &plan.tables {
            let slot = table_plan.slot;
            let Some(&Root::Table(table)) = self.roots_ref(compute).get(usize::from(slot)) else {
                continue;
            };
            // A table of another heap (samplers): as without lists, its
            // entries' host slots made from the title's records. (The view
            // heap is the bound heap `heap_of` asks first, and the other
            // is a sampler heap: the table is of the view heap exactly
            // when it lies in it.)
            let Some(first) = heap.index(table) else {
                self.mirror_sampler_used(list, &table_plan.used, compute);
                continue;
            };
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::LIST_TABLES, 1);
            let described = self.table_slots[usize::from(compute)]
                .get(usize::from(slot))
                .filter(|s| s.table == table)
                .map_or(Described::None, |s| s.described);
            let at = match described {
                Described::None => {
                    once!(
                        slot,
                        table = format_args!("{table:#x}"),
                        "descriptor table: a draw or dispatch reads one nothing described (not the table of its \
                         thread's last fill, not a persistent table), it is dropped"
                    );
                    crate::tablefill::add(crate::tablefill::N::Dropped, 1);
                    return None;
                }
                Described::Transient(_) => At::Slot(slot),
                Described::Persistent(i) => At::Persistent(i),
            };
            // The entries the stage reads beside those it names: those it
            // selects by a root constant, those it moves halves through (a
            // range of several views names only its first).
            let picks: &[u32] = if table_plan.indexed.is_empty() && table_plan.halves.last().is_none_or(|&k| k < LIST_MOST) {
                &table_plan.halves
            } else {
                selected.clear();
                selected.extend(table_plan.indexed.iter().map(|index| {
                    let constant = self.user_value(compute, index.constant_slot, RootType::Constants, index.constant_dword);
                    // The shader adds i32 byte offsets and shifts by 5.
                    index.byte_offset.wrapping_add(constant << index.shift) / 32
                }));
                selected.extend_from_slice(&table_plan.halves);
                selected.sort_unstable();
                selected.dedup();
                if selected.last().is_some_and(|&k| k >= LIST_MOST) {
                    once!(slot, "table entry: one selected past the most a list holds is not written");
                    selected.retain(|&k| k < LIST_MOST);
                }
                &selected[..]
            };
            let reads = Reads {
                named: &table_plan.named,
                bits: &table_plan.named_bits,
                picks,
                slot_bits: (!table_plan.every_slot).then_some(table_plan.slot_bits.as_slice()),
            };
            let reach = (table_plan.named.len() as u32).max(picks.last().map_or(0, |&k| k + 1));
            // A transient bind can read its half views directly. A persistent
            // bind needs the same guarded snapshot for halves and entries.
            let writes = match described {
                Described::Persistent(i) => crate::tablefill::writes(i),
                _ => 0,
            };
            if self.own_cache_list != list_id {
                self.own_cache_list = list_id;
                self.byte_views.clear();
                self.own_table_cache.clear();
            }
            let single_table_stage = plan.tables.len() == 1;
            let table_plan_ptr = std::ptr::from_ref(table_plan) as usize;
            let persistent = matches!(described, Described::Persistent(_));
            // The diagnostic check reads constant records as well. Use the
            // same guarded snapshot as the rest of a persistent bind.
            #[cfg(feature = "diagnostics")]
            let check_constants = persistent && !table_plan.constant_reads.is_empty();
            #[cfg(not(feature = "diagnostics"))]
            let check_constants = false;
            // Borrow just the list storage, leaving the live guard and own
            // table cache available while preparing this stage's placement.
            let existing = match at {
                At::Slot(i) => self.table_slots[usize::from(compute)].get_mut(usize::from(i)).and_then(|s| s.built.as_deref_mut()),
                At::Persistent(i) if (i as usize) < PERSISTENT_FAST => {
                    self.persistent_fast.get_mut(i as usize).and_then(Option::as_deref_mut)
                }
                At::Persistent(i) => self.persistent.get_mut(&i).map(Box::as_mut),
            };
            let cacheable = draw_byte_views_cache_on() && cfg!(not(feature = "diagnostics")) && single_table_stage && picks.is_empty();
            let mut cached_own = None;
            let mut rebuilt = None;
            let stood;
            let captured;
            // `LARP_W4_STAGE_ELIDE` (larp-more-better v0.6.3 w4,
            // GPL-3.0-or-later): a list that still stands is not taken
            // through `State::stand` again; off, every bind walks it.
            let built: &Built = if let Some(built) = existing
                && crate::w4::stage_elide()
                && !check_constants
                && built.made
                && built.part == self.part
                && built.list == list_id
                && built.live == live_serial
                && built.heap == heap_key
                && built.writes == writes
                && built.reuse_standing(now, reads, reach, persistent, &table_plan.half_dwords, |chunk, offset| {
                    if cacheable {
                        cached_own = self.own_table_cache.get(&(chunk, offset, table_plan_ptr)).copied();
                    }
                    cached_own.is_some()
                })
            {
                stood = Some(());
                captured = false;
                built
            } else {
                captured = true;
                let lent = self.lent.take().unwrap_or_default();
                let mut built = std::mem::replace(self.built_mut(compute, at), lent);
                stood = self.try_stand(&mut built, |state, built| {
                    state.stand(
                        list, host, heap, heap_key, staged_here, (table, first, described), now, reads,
                        built, snapshot, &table_plan.half_dwords,
                    )
                });
                rebuilt.insert(built)
            };
            // Extract standing-list metadata directly from `built` before
            // putting it back, avoiding a redundant third `built_ref` lookup.
            let len = built.words.len();
            let (b_chunk, b_offset, b_count) = (built.chunk, built.offset, built.count);
            twins.clear();
            if stood.is_some() && !table_plan.half_dwords.is_empty() {
                if !captured {
                    debug_assert!(!persistent);
                    let in_heap = view_records_in(heap, table);
                    snapshot.capture_halves(&table_plan.half_dwords, |k| table_handle(table, in_heap, k));
                }
                half_twins(&self.live, &table_plan.half_dwords, &snapshot.halves, twins);
            }
            viewed.clear();
            let takes_slots = stood.is_some() && reads.needs_byte_views(&built.bytes);
            let pack_shifts = stood.is_some() && t.host.packed_shifts && !built.shifted.is_empty();
            if cached_own.is_none() && (takes_slots || pack_shifts) && cacheable && twins.is_empty() && reach as usize <= len {
                cached_own = self.own_table_cache.get(&(b_chunk, b_offset, table_plan_ptr)).copied();
            }
            if takes_slots && cached_own.is_none() {
                viewed.extend(built.bytes.iter().filter_map(|&k| {
                    let slot = table_plan.slot_bits.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0);
                    if !(table_plan.every_slot || slot) || !reads.has(k) {
                        return None;
                    }
                    let entry = usize::from(*built.at.get(k as usize)?).checked_sub(1)?;
                    Some((k, entry_kind(*built.entries.get(entry)?), entry))
                }));
            }
            // The standing fast path skipped capture. Batch only the byte
            // views needed now, never stale entries from another table.
            if !captured && !viewed.is_empty() {
                debug_assert!(!persistent);
                let in_heap = view_records_in(heap, table);
                snapshot.capture_byte_views(viewed, built.entries.len(), table, in_heap);
            }
            let needs_own = !twins.is_empty() || !viewed.is_empty() || pack_shifts;
            let placed = built.placement(slot, at, reach, needs_own, cached_own);
            let own_start = if stood.is_some() && placed.is_none() {
                let start = words.len();
                words.extend_from_slice(&built.words);
                words.resize(start + len.max(reach as usize), host.title_null());
                if t.host.packed_shifts {
                    for &(k, sh2) in &built.shifted {
                        if let Some(w) = words.get_mut(start + k as usize)
                            && *w & larp_shader::emit::BYTES_IN_HEAP == 0
                        {
                            *w |= u32::from(sh2) << larp_shader::emit::SHIFT_PACK_SHIFT;
                        }
                    }
                }
                kinds.clear();
                kinds.extend(twins.iter().map(|(k, ..)| {
                    built.entries.iter().find(|&&e| e & crate::tablefill::INDEX == *k).copied().map(entry_kind)
                }));
                Some(start)
            } else {
                None
            };
            if let Some(built) = rebuilt {
                self.lent = Some(std::mem::replace(self.built_mut(compute, at), built));
            }
            stood?;
            if let Some(placed) = placed {
                // No private words, other chunks or diagnostics to process.
                // Reuse only a live view of this exact heap and chunk.
                #[cfg(not(feature = "diagnostics"))]
                if single_table_stage && crate::perf_flags::placed_words_fast()
                    && let Some(view) = self.placed_view(heap_key, &placed, made)
                {
                    return Some(host.gpu_handle(view));
                }
                starts.push(placed);
            } else {
                if reach > b_count {
                    once!(
                        slot,
                        reach,
                        count = b_count,
                        "table entry: a stage names or selects one at or past the table's size, it reads the null \
                         slot"
                    );
                }
                let start = own_start.unwrap();
                if !twins.is_empty() {
                    crate::halves::add(crate::halves::N::Fresh, 1);
                }
                self.try_table_slots(|state| {
                    for ((k, view, twin), &kind) in twins.iter().zip(kinds.iter()) {
                        let Some(kind) = kind else {
                            continue;
                        };
                        let word = state.twin_entry(list, host, heap_key, view, twin, kind)?;
                        if let Some(w) = words.get_mut(start + *k as usize) {
                            *w = word;
                        }
                    }
                    if table_plan.every_slot {
                        crate::tablefill::add(crate::tablefill::N::ByteViewsEvery, viewed.len() as u64);
                    }
                    for &(k, kind, entry) in viewed.iter() {
                        let record = snapshot.entry(entry);
                        let mut word = state.view_entry(list, host, heap_key, record, kind)?;
                        if t.host.packed_shifts {
                            let sh = host.slot_shift(word);
                            if sh != 0 && sh < 16 {
                                word |= u32::from(sh >> 2) << larp_shader::emit::SHIFT_PACK_SHIFT;
                            }
                        }
                        if let Some(w) = words.get_mut(start + k as usize) {
                            *w = word;
                        }
                    }
                    Some(())
                })?;
                starts.push(Placed { slot, source: Source::Own(start), len: words.len() - start, chunk: 0, offset: 0 });
                if cacheable
                    && twins.is_empty()
                    && (!viewed.is_empty() || pack_shifts)
                    && picks.is_empty()
                    && reach as usize <= len
                {
                    last_own_cache_key = Some((b_chunk, b_offset, table_plan_ptr));
                }
            }
            // Diagnostics: the constant views in the heap view this stage
            // reads past their size (`crate::constcheck::read_past`).
            #[cfg(feature = "diagnostics")]
            if let Some(placed) = starts.last() {
                for &(dword, end, computed) in &table_plan.constant_reads {
                    let k = (dword / 8) as usize;
                    let word = match placed.source {
                        Source::Table(at) => self.built_ref(compute, at).words.get(k).copied(),
                        Source::Own(start) => words[start..start + placed.len].get(k).copied(),
                    };
                    if !word.is_some_and(|w| w & larp_shader::emit::CONSTANTS_IN_HEAP != 0) {
                        continue;
                    }
                    let view = if persistent {
                        self.built_ref(compute, at).at.get(k).and_then(|&i| {
                            let entry = usize::from(i).checked_sub(1)?;
                            decoded_view(crate::descriptor::record_from_words(snapshot.entries[entry]))
                        })
                    } else {
                        crate::descriptor::view(table + k as u64 * 32)
                    };
                    if let Some(View::Constant(address, size)) = view {
                        let place = (std::ptr::from_ref(t) as usize, slot, dword);
                        crate::constcheck::read_past(place, address, size, end, computed, || program_of(self.pipeline, t));
                    }
                }
            }
        }
        // A stage that reads no view table here still reads its view.
        let lone = starts.is_empty();
        if lone {
            words.push(host.title_null());
            starts.push(Placed { slot: 0, source: Source::Own(0), len: 1, chunk: 0, offset: 0 });
        }
        // The stage's own lists, together.
        if !words.is_empty() {
            let (chunk, offset) = self.put(list, heap_key, host, words)?;
            for p in starts.iter_mut() {
                if let Source::Own(start) = p.source {
                    (p.chunk, p.offset) = (chunk, offset + start as u64 * 4);
                }
            }
            if cfg!(not(feature = "diagnostics"))
                && starts.len() == 1
                && let Some(key) = last_own_cache_key
            {
                self.own_table_cache.insert(key, (starts[0].chunk, starts[0].offset, starts[0].len));
            }
        }
        // One chunk: converge lists that span multiple scratch chunks into a
        // single chunk, preferring the active slab or active scratch chunk so
        // tables already there are not copied onto themselves. Three rounds at
        // most, strictly monotonic across scratch chunks.
        let mut target = starts[0].chunk;
        let all_in_target = if starts.len() == 1 || starts.iter().all(|p| p.chunk == target) {
            true
        } else {
            let (slab_chunk, slab_rem, latest_chunk) = self.place_slab.active_for(list_id);
            let slab_viewed = slab_chunk != 0 && slab_rem > 0 && self.has_list_view(heap_key, slab_chunk);
            target = choose_target_chunk(starts, !words.is_empty(), slab_chunk, slab_rem, slab_viewed, latest_chunk);
            for _ in 0..3 {
                let away: usize = starts.iter().filter(|p| p.chunk != target).map(|p| p.len).sum();
                if away == 0 {
                    break;
                }
                // Never allocate backwards into an older slab chunk than `target`.
                if self.place_slab.list == list_id && self.place_slab.chunk != target {
                    self.place_slab.retire();
                }
                let (chunk, offset, to) = self.place(list, heap_key, host, PlaceRequest::Converge(away))?;
                let mut at = 0;
                for p in starts.iter_mut().filter(|p| p.chunk != target) {
                    {
                        let from: &[u32] = match p.source {
                            Source::Table(table) => &self.built_ref(compute, table).words,
                            Source::Own(start) => &words[start..start + p.len],
                        };
                        // SAFETY: room for `away` words at `to`, of the list's
                        // scratch memory, which nothing else writes; `at` and
                        // the list's length are within it.
                        unsafe { std::ptr::copy_nonoverlapping(from.as_ptr(), to.add(at), p.len) };
                    }
                    (p.chunk, p.offset) = (chunk, offset + at as u64 * 4);
                    if let Source::Table(table) = p.source {
                        let built = self.built_mut(compute, table);
                        (built.chunk, built.offset) = (p.chunk, p.offset);
                        crate::tablefill::add(crate::tablefill::N::Copied, 1);
                    }
                    at += p.len;
                }
                target = chunk;
            }
            starts.iter().all(|p| p.chunk == target)
        };
        // Diagnostics: the lists' slots that show a destroyed object
        // (`crate::shows`).
        #[cfg(feature = "diagnostics")]
        if crate::shows::stale_any() {
            for p in starts.iter() {
                let list_words: &[u32] = match p.source {
                    Source::Table(table) => &self.built_ref(compute, table).words,
                    Source::Own(start) => &words[start..start + p.len],
                };
                crate::shows::listed(list_words, |slot| host.cpu(slot).ptr, || program_of(self.pipeline, t));
            }
        }
        let view = if all_in_target && target != 0 && self.last_list_view.0 == heap_key && self.last_list_view.1 == target {
            self.last_list_view.2
        } else {
            match self.list_views.get(&(heap_key, target)) {
                Some(&view) if all_in_target => {
                    self.last_list_view = (heap_key, target, view);
                    view
                }
                _ => {
                    once!("draw: dropped, a stage's table lists could not be put in one scratch chunk");
                    return None;
                }
            }
        };
        if !lone {
            made.extend(starts.iter().map(|p| (p.slot, (p.offset * 8) as u32)));
        }
        Some(host.gpu_handle(view))
    }

    /// Makes `built` the list of the view table at `table`, descriptor
    /// `first` of `heap`, as `described` lays it out, for a bind by a stage
    /// that reads the entries `reads`, under the counts `now` ([`Built`]).
    /// Where the list does not stand it is built: every entry's slot taken,
    /// the memory of those the stage reads made readable, but for the
    /// entries carried from the list of the fill before ([`Built`]), whose
    /// owed work is then done as a standing list's (and theirs alone: the
    /// build did the work of the entries it found). Where it
    /// stands, a staged slot that may have moved has every entry taken
    /// again, and a count moved leaves owed the work of the entries whose
    /// work lasted until it ([`Lasts`]); then, if any entry is owed, the
    /// work owed by the entries the stage reads is done, and nothing else
    /// is read. None (and the list not made) if the description gives no
    /// layout, an entry needs a single slot and none is free, a required
    /// upload was refused, or there is no scratch memory.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn stand(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap: &crate::descriptor::Heap,
        heap_key: usize,
        staged_here: Option<(u32, u32)>,
        (table, first, described): (u64, u32, Described),
        now: Counts,
        reads: Reads<'_>,
        built: &mut Built,
        snapshot: &mut TableSnapshot,
        halves: &[u32],
    ) -> Option<()> {
        use crate::tablefill::{self, N};
        let in_heap = view_records_in(heap, table);
        // The unlocked fast-path count could have changed while waiting
        // for the last rewrite. Pair the count with the records under the
        // same guard. A later rewrite invalidates this list at its next bind.
        let (guard, writes) = match described {
            Described::Persistent(i) => (crate::list::table_reading(i), tablefill::writes(i)),
            _ => (None, 0),
        };
        let stands = built.made
            && built.part == self.part
            && built.list == list.id()
            && built.live == self.live.serial()
            && built.heap == heap_key
            && built.writes == writes;
        let prior = !stands && std::mem::take(&mut built.prior);
        let count = if stands {
            built.count
        } else {
            built.made = false;
            if prior {
                std::mem::swap(&mut built.entries, &mut built.before);
                std::mem::swap(&mut built.bytes, &mut built.before_bytes);
            }
            built.entries.clear();
            built.bytes.clear();
            tablefill::entries(described, &mut built.entries)?
        };
        // tablefill::entries excludes indices >= count. Only use the
        // unchecked layout batch when the entire new layout fits.
        let all_in_heap = count <= in_heap;
        let all = !stands || built.counts.moved != now.moved || cfg!(feature = "diagnostics");
        let single_read = matches!(described, Described::Transient(_)) && crate::perf_flags::single_read_stand();
        snapshot.capture(built, all_in_heap.then_some(table), all, built.counts.dirty_mask(now), reads, halves,
            single_read, |k| table_handle(table, in_heap, k));
        // No driver calls, staging, residency waits or scratch uploads under
        // the rewrite lock. Live still protects the staged slots we resolve.
        drop(guard);
        let title = |k: u32| (k < in_heap).then(|| first + k);
        let record_at = |i: usize| snapshot.entry(i);
        // Sample after the striped snapshot. Never give an answer from an
        // older movement epoch the newer stamp, including a prior carry.
        let scope = StagedScope {
            heap_key, list_id: list.id(), live_serial: self.live.serial(),
            moved: crate::descriptor::stage::moved(),
            seq: crate::descriptor::stage::seq(),
            published: crate::descriptor::stage::published(),
        };
        self.staged_memo.sync(scope, self.flags.carry_stream_isolate);
        let revision = (scope.seq, scope.published);
        let mut insert = None;
        let mut hit = false;
        if !stands && let Described::Transient(layout) = described {
            let mode = transient_mode();
            if !matches!(mode, TransientMode::Off) && all_in_heap && scope.moved == now.moved
                && count <= TRANSIENT_MAX_SLOTS && (1..=TRANSIENT_MAX_ENTRIES).contains(&built.entries.len())
                && let Some((base, slots)) = staged_here
                && self.transient_tables.should_probe()
            {
                self.transient_tables.begin(self.part, scope, TableEpoch {
                    frame: crate::frame::current(),
                    allocation: host.paging_id(),
                    title_null: host.title_null(),
                    counts: now,
                    ended: crate::descriptor::ended_count(),
                    refresh: list.refresh_key(),
                    indirect: list.indirect_epoch(),
                    texture_writes: list.texture_writes(),
                }, self.flags.transient_keep_on_stream);
                let records = snapshot.full_records();
                let hash = TransientTableCache::hash(layout, count, &built.entries, records);
                if let Some(saved) = self.transient_tables.lookup(hash, layout, count, &built.entries, records, (base, slots)) {
                    hit = true;
                    if matches!(mode, TransientMode::Reuse) {
                        built.copy_standing(saved);
                        built.check_transient_reads(reads, |word, kind, texture| {
                            crate::descriptor::stage::numbered_in(base, slots, word).is_some_and(|n| {
                                self.seen.named.test(n) && self.seen.ready(list, n, kind, texture).is_some()
                            })
                        });
                    }
                } else if !self.transient_tables.missed() {
                    insert = Some((hash, (base, slots)));
                } else if matches!(mode, TransientMode::Probe) {
                    TRANSIENT_TABLE_BACKOFFS.fetch_add(1, Ordering::Relaxed);
                }
                // Report only sampled lookups. Probe always builds normally.
                if matches!(mode, TransientMode::Probe) {
                    let counter = if hit { &TRANSIENT_TABLE_HITS } else { &TRANSIENT_TABLE_MISSES };
                    counter.fetch_add(1, Ordering::Relaxed);
                    hit = false;
                }
            }
        }
        if !stands && !hit {
            // Built from the list of the fill before at this root slot
            // ([`Built`]), where that list would stand now but for the new
            // fill: it stood when this fill was bound, in the same part of
            // the title's list, host list, live serial and view heap, with
            // no staged slot moved since its words were taken, and the
            // layout is the same one and, read now, names the same entries.
            let layout = match described {
                Described::Transient(layout) => layout,
                _ => 0,
            };
            let from_before = prior
                && layout != 0
                && built.layout == layout
                && scope.can_carry(built, now.moved, self.flags.carry_stream_isolate)
                && built.part == self.part
                && built.list == list.id()
                && built.live == self.live.serial()
                && built.heap == heap_key;
            let streaming_changed = built.revision.0 != scope.seq;
            let from_before = from_before
                && count == built.count
                && built.entries.len() == built.before.len()
                && built.entries.iter().zip(&built.before).all(|(e, old)| (e ^ old) & TABLE_SHAPE == 0)
                && built.sized_for(count);
            if !from_before {
                built.words.clear();
                built.words.resize(count.max(1) as usize, host.title_null());
                built.at.clear();
                built.at.resize(built.words.len(), 0);
                built.prepare_snapshots(layout);
            }
            // What lasted until a count that moved is owed again by a
            // carried entry, as by a standing list's below.
            let dirty_mask = if from_before { built.counts.dirty_mask(now) & built.lasts_mask } else { 0 };
            // A standing read can clear a shared slot bit while another
            // entry still owes work. Rebuild the bits in the existing pass.
            built.reset_owing();
            // Whether a word is another than the list before had there (the
            // draws recorded before read that list where it lies).
            let mut changed = !from_before;
            let (mut carried, mut next_bytes) = (0u64, 0);
            let mut lasts_mask = 0u8;
            built.found.clear();
            let prefetch = staged_here.is_some() && crate::descriptor::stage::stand_prefetch();
            for i in 0..built.entries.len() {
                if prefetch && i + PREFETCH_AHEAD < built.entries.len() {
                    let ahead = i + PREFETCH_AHEAD;
                    let record = record_at(ahead);
                    // (A carried entry's view is not looked at again.)
                    if !from_before || streaming_changed || !records_eq_nonzero(&built.records[ahead], &record) {
                        self.staged_memo.prefetch(record);
                    }
                }
                let e = built.entries[i];
                let k = e & tablefill::INDEX;
                let title = title(k);
                let record = record_at(i);
                // The entry of the list before, if its word was found from
                // this very record; and whether its word names bytes by
                // their place (the slots of those are in the entries' order).
                let before = (from_before && records_eq_nonzero(&built.records[i], &record))
                    .then(|| built.before[i])
                    .filter(|&old| !streaming_changed || carry_after_streaming(Own::of(old), record, built.words[k as usize], staged_here));
                let was_bytes = from_before && built.before_bytes.get(next_bytes) == Some(&k);
                next_bytes += usize::from(was_bytes);
                // Carried: a staged view's slot or the null slot, bytes'
                // place, the place of constants the card reads in place.
                let carries = |old: u32| match Own::of(old) {
                    Own::None => true,
                    Own::Place => was_bytes || built.words[k as usize] & larp_shader::emit::CONSTANTS_IN_HEAP != 0,
                    Own::View | Own::Refused | Own::Deferred => false,
                };
                let kept = match before {
                    Some(old) if carries(old) => {
                        #[cfg(feature = "diagnostics")]
                        {
                            let handle = table + u64::from(k) * 32;
                            self.carry_checked(list, title, host, heap_key, staged_here, handle, old, built.words[k as usize], was_bytes);
                        }
                        built.carry_entry(i, k, old, dirty_mask, &mut lasts_mask);
                        if was_bytes {
                            built.bytes.push(k);
                        }
                        carried += 1;
                        continue;
                    }
                    // A single slot of the list's own with a view of the
                    // record: taken again for the same record, as at a walk
                    // again. (A constant view's bytes are taken anew.)
                    Some(old) if Own::of(old) != Own::Place => Some((Own::of(old), built.words[k as usize])),
                    _ => None,
                };
                if from_before {
                    built.mark_found(k);
                }
                let decoded = crate::descriptor::record_from_words(record);
                let staged = match decoded.as_ref() {
                    Some(crate::descriptor::DecodedRecord::Staged(record)) => Some(record),
                    _ => None,
                };
                let entry = match bytes_word_from_record(list, host, &mut self.fed_held, staged) {
                    Some(word) => {
                        built.bytes.push(k);
                        // A rebuilt bytes entry may have a different 32-byte
                        // record (format/stride) at the same fed-heap span;
                        // force a fresh placement so `own_table_cache` stays
                        // coherent with its record.
                        if from_before {
                            changed = true;
                        }
                        Entry { word, owed: false, lasts: Lasts::List, own: Own::Place }
                    }
                    None => self.list_entry(list, title, host, heap_key, staged_here, entry_kind(e), reads.has(k), kept, decoded)?,
                };
                changed |= built.write_entry(i, layout, record, &entry);
                built.note_owed(k, entry.owed, entry.lasts, &mut lasts_mask);
            }
            built.lasts_mask = lasts_mask;
            built.refresh_shifts(host);
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            (built.part, built.list, built.live, built.heap, built.writes) =
                (self.part, list.id(), self.live.serial(), heap_key, writes);
            (built.counts, built.count, built.layout, built.made) = (now, count, layout, true);
            built.revision = revision;
            if let Some((hash, region)) = insert {
                // Retain the original counts and owed bits. A later hit may
                // repeat a check, but cannot assume this draw completed it.
                self.transient_tables.remember(hash, built, region, host.title_null(), &self.seen);
            }
            tablefill::add(if matches!(described, Described::Persistent(_)) { N::BuiltPersistent } else { N::BuiltTransient }, 1);
            tablefill::add(N::Entries, built.entries.len() as u64);
            tablefill::add(N::Bytes, built.bytes.len() as u64);
            if !from_before {
                return Some(());
            }
            tablefill::add(N::Carries, 1);
            tablefill::add(N::Carried, carried);
            tablefill::add(N::CarriesInPlace, u64::from(!changed));
            // (The work owed by the carried entries this stage reads: below,
            // as a standing list's; not that of the entries found anew,
            // whose work this build did.)
        }
        if built.counts.moved != now.moved {
            // Taken again by the function that built it: a word that changed
            // (a staged view's slot moved) is written with the rest anew, as
            // the draws recorded before read the list where it lies.
            tablefill::add(N::Retaken, 1);
            let mut changed = false;
            built.reset_owing();
            let mut lasts_mask = 0u8;
            let mut next_bytes = 0usize;
            for (i, e) in built.entries.iter_mut().enumerate() {
                let k = *e & tablefill::INDEX;
                // (Bytes named by their place lie there for the run; their
                // slots are stored in `entries` order.)
                if built.bytes.get(next_bytes) == Some(&k) {
                    next_bytes += 1;
                    lasts_mask |= 1u8 << (Lasts::of(*e) as u8);
                    if *e & OWED != 0 {
                        built.owing[k as usize / 64] |= 1 << (k % 64);
                        built.owed += 1;
                    }
                    continue;
                }
                let word = &mut built.words[k as usize];
                let kept = match Own::of(*e) {
                    Own::None => None,
                    own => Some((own, *word)),
                };
                let decoded = crate::descriptor::record_from_words(record_at(i));
                let entry = self.list_entry(list, title(k), host, heap_key, staged_here, entry_kind(*e), reads.has(k), kept, decoded)?;
                changed |= entry.word != *word;
                *word = entry.word;
                *e = walked(*e, &entry);
                lasts_mask |= 1u8 << (entry.lasts as u8);
                if entry.owed {
                    built.owing[k as usize / 64] |= 1 << (k % 64);
                    built.owed += 1;
                }
            }
            built.lasts_mask = lasts_mask;
            built.refresh_shifts(host);
            if changed {
                (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
            }
            built.counts = now;
            return Some(());
        }
        if built.counts != now {
            // What lasted until a count that moved is owed again: bits
            // emptied, a write lock on a buffer object opened.
            let buf_emptied = built.counts.buffers != now.buffers;
            let tex_emptied = built.counts.textures != now.textures;
            let opened = built.counts.objects != now.objects;
            if buf_emptied || tex_emptied {
                tablefill::add(N::Emptied, 1);
            }
            if opened {
                tablefill::add(N::Opened, 1);
            }
            let dirty_mask = built.counts.dirty_mask(now);
            if built.lasts_mask & dirty_mask != 0 {
                built.mark_dirty_owed(dirty_mask);
            }
            built.counts = now;
        }
        // Nothing owed by any entry: nothing to read.
        if built.owed == 0 {
            built.found.clear();
            if stands {
                tablefill::add(N::Found, 1);
                tablefill::add(N::Skipped, 1);
            }
            return Some(());
        }
        // The work owed by the entries this stage reads: those it names,
        // then those the bind selects beside them.
        let mut worked = 0;
        let mut changed = false;
        let mut work = |state: &mut Self, built: &mut Built, k: u32| {
            let i = usize::from(built.at[k as usize]) - 1;
            let e = built.entries[i];
            worked += 1;
            let decoded = crate::descriptor::record_from_words(record_at(i));
            if Own::of(e) == Own::Deferred {
                // This entry still needs its descriptor. Reuse the other
                // entries even if no single slots remain for a full rebuild.
                let entry = state.list_entry(list, title(k), host, heap_key, staged_here, entry_kind(e), true, None, decoded)?;
                changed |= built.resolve_deferred(i, k, &entry);
            } else if let Some(lasts) = state.read_entry(list, staged_here, built.words[k as usize], decoded, entry_kind(e)).ok()? {
                built.entries[i] = e & !(OWED | 3 << LASTS_SHIFT) | (lasts as u32) << LASTS_SHIFT;
                built.lasts_mask |= 1u8 << (lasts as u8);
                built.owed -= 1;
                built.owing[k as usize / 64] &= !(1 << (k % 64));
            }
            Some(())
        };
        let has_found = !built.found.is_empty();
        if !has_found {
            for at in 0..built.owing.len().min(reads.bits.len()) {
                let mut both = built.owing[at] & reads.bits[at];
                while both != 0 {
                    work(self, built, at as u32 * 64 + both.trailing_zeros())?;
                    both &= both - 1;
                }
            }
            for &k in reads.picks {
                if !reads.names(k) && built.owes(k) {
                    work(self, built, k)?;
                }
            }
        } else {
            for at in 0..built.owing.len().min(reads.bits.len()) {
                let mut both = built.owing[at] & reads.bits[at] & !built.found.get(at).copied().unwrap_or(0);
                while both != 0 {
                    work(self, built, at as u32 * 64 + both.trailing_zeros())?;
                    both &= both - 1;
                }
            }
            for &k in reads.picks {
                if !reads.names(k) && built.owes(k) && !built.found.get(k as usize / 64).is_some_and(|w| w & 1 << (k % 64) != 0) {
                    work(self, built, k)?;
                }
            }
            built.found.clear();
        }
        if changed {
            built.refresh_shifts(host);
            // Earlier recorded draws must keep the old list of words.
            (built.chunk, built.offset) = self.put(list, heap_key, host, &built.words)?;
        }
        if !stands {
            // (A list just built: not a bind of a standing list.)
        } else if worked == 0 {
            tablefill::add(N::Found, 1);
        } else {
            tablefill::add(N::Worked, 1);
            tablefill::add(N::WorkedEntries, worked);
        }
        Some(())
    }

    /// Diagnostics builds: the word a build finds
    /// for the record at `handle`, against `word`, which the list carries
    /// for it from the list before as entry `old`. Found as a build finds it
    /// for a stage that does not read the entry (a view not staged yet is
    /// made, nothing is made readable). The first differences are said.
    #[cfg(feature = "diagnostics")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn carry_checked(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: Option<(u32, u32)>,
        handle: u64,
        old: u32,
        word: u32,
        was_bytes: bool,
    ) {
        use crate::tablefill::{self, N};
        let found = if was_bytes {
            bytes_word(list, host, handle)
        } else {
            let decoded = title.and_then(|_| crate::descriptor::record_from_words(crate::descriptor::record_words(handle)));
            self.list_entry(list, title, host, heap_key, staged_here, entry_kind(old), false, None, decoded)
                .filter(|e| e.own == Own::of(old))
                .map(|e| e.word)
        };
        tablefill::add(N::CarryCompared, 1);
        if found == Some(word) {
            return;
        }
        // A slot of a set of views of per-frame memory that ended (a new
        // frame began, or the set was full): a build makes the view again
        // in the thread's new set, and the list's word shows the same view
        // until the list ends (`stage::moved`), as a standing list's does.
        let record = crate::descriptor::staged_record(handle);
        if !was_bytes && Own::of(old) == Own::None && crate::descriptor::stage::of_ended_set(word) {
            tablefill::add(N::CarrySetEnded, 1);
            return;
        }
        tablefill::add(N::CarryDifferent, 1);
        static SAID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        if SAID.fetch_add(1, Ordering::Relaxed) < 8 {
            tracing::warn!(
                handle = format_args!("{handle:#x}"),
                word = format_args!("{word:#x}"),
                found = ?found.map(|w| format!("{w:#x}")),
                was_bytes,
                own = Own::of(old) as u32,
                record = ?record.map(|r| format!("i {:#x} generation {:#x} carried {:x?}", r.i, r.generation, r.carried)),
                quick = ?record.as_ref().and_then(crate::descriptor::stage::quick).map(|q| format!("{:#x} carried {}", q.index, q.carried)),
                "table lists: a list carries for a record another word than a build finds (the first 8 are said)"
            );
        }
    }

    /// The memory of a list's entry made readable for a stage that reads
    /// it, at a bind after the one that took its slot: `word` is the list's
    /// word for the captured record, an entry its layout names as `kind`,
    /// and stands ([`Built`]). Whether nothing is owed at its next read, and
    /// for how long: the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer. The view is the one
    /// the record names, found with nothing taken or made: a staged view at
    /// the slot the record gives with one load (`stage::quick`), else the
    /// record's own view.
    pub(super) fn read_entry(
        &mut self,
        list: &HostList,
        staged_here: Option<(u32, u32)>,
        word: u32,
        record: Option<DecodedRecord>,
        kind: ResourceType,
    ) -> Lookup<Lasts> {
        use crate::descriptor::stage;
        if let Some(DecodedRecord::Staged(r)) = record
            && let Some(region) = staged_here
            && let Some((texture, lasts)) = self.staged_memo.read_again(
                &r, region, word, &mut self.seen,
                |seen, n, texture| seen.ready(list, n, kind, texture),
            )
        {
            #[cfg(feature = "diagnostics")]
            self.repeat_checked(list, &r, !texture);
            #[cfg(not(feature = "diagnostics"))]
            let _ = texture;
            count_view(Sight::Repeat);
            return Ok(Some(lasts));
        }
        if let Some(DecodedRecord::Staged(r)) = record
            && let Some(q) = stage::quick(&r)
            && q.index == word
            && let Some((base, slots)) = staged_here
            && let Some(n) = stage::numbered_in(base, slots, word)
        {
            if self.seen.named.test(n)
                && let Some(lasts) = self.seen.ready(list, n, kind, q.texture)
            {
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, &r, !q.texture);
                count_view(Sight::Repeat);
                return Ok(Some(lasts));
            }
            if let Some(taken) = stage::find(&r, &self.live)
                && taken.index() == word
            {
                return Ok(match readable(list, kind, taken.view(), Some(&taken))? {
                    Some(steady) if self.seen.named.test(n) => {
                        self.seen.made_ready(list, n, steady);
                        Some(steady.lasts())
                    }
                    _ => None,
                });
            }
        }
        Ok(match decoded_view(record) {
            Some(View::Constant(..)) | None => Some(Lasts::List),
            Some(view) => readable(list, kind, &view, None)?.map(Steady::lasts),
        })
    }

    /// The list at `at` (a root slot's of graphics or of compute, or a
    /// persistent table's), made empty where there is none yet.
    #[inline]
    pub(super) fn built_mut(&mut self, compute: bool, at: At) -> &mut Box<Built> {
        match at {
            At::Slot(slot) => {
                let at = &mut self.table_slots[usize::from(compute)][usize::from(slot)];
                at.used = true;
                at.built.get_or_insert_with(|| self.built_pool.take())
            }
            At::Persistent(i) => {
                let idx = i as usize;
                if idx < PERSISTENT_FAST {
                    if self.persistent_fast.len() <= idx {
                        self.persistent_fast.resize_with(idx + 1, || None);
                    }
                    self.persistent_used[idx / 64] |= 1u64 << (idx % 64);
                    let pool = &mut self.built_pool;
                    self.persistent_fast[idx].get_or_insert_with(|| pool.take())
                } else {
                    let pool = &mut self.built_pool;
                    self.persistent.entry(i).or_insert_with(|| pool.take())
                }
            }
        }
    }

    pub(super) fn remember_standing_tables(
        &mut self,
        plan: &crate::pipeline::host::Plan,
        compute: bool,
        list_id: u64,
    ) -> bool {
        let ci = usize::from(compute);
        let Some((heap, view)) = self.view_heap() else { return false };
        for table in &plan.tables {
            let Some(snap) = snapshot_table_slot(self.roots_ref(compute), &self.table_slots[ci], table.slot)
            else { return false };
            if view.index(snap.table_addr).is_none() {
                // The sampler mirror is checked again on every hit.
                continue;
            }
            let at = if snap.persistent { At::Persistent(snap.persistent_idx) } else { At::Slot(snap.slot) };
            let built = self.built_ref(compute, at);
            if !built.made || built.part != self.part || built.heap != heap || built.list != list_id
                || built.live != self.live.serial() || built.writes != snap.version || built.owed != 0
                || built.entries.iter().any(|&e| matches!(Own::of(e), Own::Refused | Own::Deferred))
            {
                return false;
            }
            self.bind_cache[ci].remember(std::slice::from_ref(&snap));
        }
        true
    }

    /// The list at `at`, which [`State::built_mut`] has made.
    #[inline]
    pub(super) fn built_ref(&self, compute: bool, at: At) -> &Built {
        match at {
            At::Slot(slot) => self.table_slots[usize::from(compute)][usize::from(slot)].built.as_deref().expect("walked table"),
            At::Persistent(i) => {
                let idx = i as usize;
                if idx < PERSISTENT_FAST {
                    self.persistent_fast[idx].as_deref().expect("built_mut created persistent_fast slot")
                } else {
                    &self.persistent[&i]
                }
            }
        }
    }

    #[inline]
    #[cfg(any(test, not(feature = "diagnostics")))]
    pub(super) fn placed_view(&mut self, heap: usize, placed: &Placed, made: &mut Vec<(u8, u32)>) -> Option<u32> {
        if !self.has_list_view(heap, placed.chunk) {
            return None;
        }
        made.push((placed.slot, (placed.offset * 8) as u32));
        Some(self.last_list_view.2)
    }

    #[inline]
    pub(super) fn has_list_view(&mut self, heap_key: usize, chunk: usize) -> bool {
        if chunk == 0 {
            return false;
        }
        if self.last_list_view.0 == heap_key && self.last_list_view.1 == chunk {
            return true;
        }
        if let Some(&view) = self.list_views.get(&(heap_key, chunk)) {
            self.last_list_view = (heap_key, chunk, view);
            return true;
        }
        false
    }

    /// Room for `n` words of lists in `list`'s scratch memory: the chunk
    /// they lie in (its buffer, as a number), their byte offset there and
    /// their CPU address. The chunk's raw view, what a stage reads its
    /// lists through (`t<SLOT_TABLES>`), is made at a single slot of the
    /// list's own when a list first lies in the chunk. None without scratch
    /// memory or a free slot.
    pub(super) fn place(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        request: PlaceRequest,
    ) -> Option<(usize, u64, *mut u32)> {
        let mut slab = self.place_slab;
        let mut out_of_scratch = false;
        let result = slab.place_with(
            list.id(),
            request,
            |words| {
                // (The chunk's buffer is lent for this call, not counted: the list
                // holds the chunk until its reset, `HostList::scratch_words`.)
                let Some((buffer, offset, _, to)) = list.scratch_words(words) else {
                    out_of_scratch = true;
                    return None;
                };
                out_of_scratch = false;
                let chunk = buffer.as_raw() as usize;
                Some((buffer, chunk, offset, to.cast()))
            },
            |chunk, buffer| {
                if self.has_list_view(heap_key, chunk) {
                    return Some(());
                }
                let buffer: &ID3D12Resource = buffer?;
                let view = self.single(heap_key, host)?;
                // SAFETY: a live buffer.
                let width = unsafe { buffer.GetDesc() }.Width;
                if !self.write_raw_srv(host, view, buffer, 0, width, false) {
                    self.return_single(heap_key, view);
                    return None;
                }
                self.list_views.insert((heap_key, chunk), view);
                self.last_list_view = (heap_key, chunk, view);
                Some(())
            },
        );
        self.place_slab = slab;
        if result.is_none() && out_of_scratch {
            once!("draw: dropped, no scratch memory for a stage's table lists");
        }
        result
    }

    /// `words` written into `list`'s scratch memory ([`State::place`]):
    /// their chunk and byte offset.
    pub(super) fn put(
        &mut self,
        list: &HostList,
        heap_key: usize,
        host: &crate::descriptor::host::HostHeap,
        words: &[u32],
    ) -> Option<(usize, u64)> {
        let (chunk, offset, to) = self.place(list, heap_key, host, PlaceRequest::Table(words.len()))?;
        // SAFETY: room for these words of the list's scratch memory, which
        // nothing else writes.
        unsafe { std::ptr::copy_nonoverlapping(words.as_ptr(), to, words.len()) };
        Some((chunk, offset))
    }

    /// The word a table's list holds for the captured record, an entry
    /// its layout names as `kind`: the host view slot of its staged view; a
    /// single slot of the list's own for a view not staged here; the null
    /// slot for no view. For a constant view, where its constants lie: their
    /// offset in the heap view, or a single slot of the list's own made a
    /// raw view of them ([`table_constants`]). `read`: the binding stage
    /// reads the entry, and the view's memory is made readable for `kind`.
    /// The entry says whether that work is owed at its next read by a
    /// stage: unless the list's bits say its staged slot is ready
    /// ([`Seen`]), or `readable` gave a steady answer for a view at a slot
    /// of the list's own; and how long the work done stands ([`Lasts`]). A
    /// constant view's place owes nothing while the list stands: its bytes
    /// were asked for when it was made. None if a single slot is needed and
    /// none is free. `title`: the index of the record's descriptor in its
    /// heap, none past the heap's end (the caller's [`entries_in`]).
    ///
    /// `kept`: at a walk again of a list, the entry's word as built when it
    /// is the list's own ([`Own`]): taken again where the record still asks
    /// for that kind of word, with its view's memory made readable again and
    /// nothing made.
    ///
    /// A staged slot the list named already whose view the list made
    /// readable with nothing left to do ([`Seen`]) is named with no more
    /// work via the live list's memo or `crate::descriptor::stage::quick`.
    /// Otherwise the view is taken
    /// (found, or made now; nothing is held for it, [`State::live`]) and
    /// made readable.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn list_entry(
        &mut self,
        list: &HostList,
        title: Option<u32>,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        staged_here: Option<(u32, u32)>,
        kind: ResourceType,
        read: bool,
        kept: Option<(Own, u32)>,
        decoded: Option<DecodedRecord>,
    ) -> Option<Entry> {
        use crate::descriptor::stage::{self, Found, Got};
        #[cfg(feature = "diagnostics")]
        use crate::descriptor::host::drawstat;
        let count = |_what: usize| {
            #[cfg(feature = "diagnostics")]
            drawstat::add(_what, 1);
        };
        #[cfg(feature = "diagnostics")]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind) =
            (drawstat::LIST_STAGED, drawstat::LIST_CONSTANT, drawstat::LIST_SINGLE, drawstat::LIST_NULL, drawstat::LIST_ELSEWHERE);
        #[cfg(feature = "diagnostics")]
        let constant_made_kind = drawstat::CONSTANTS_MADE;
        #[cfg(not(feature = "diagnostics"))]
        let (staged_kind, constant_kind, single_kind, null_kind, elsewhere_kind, constant_made_kind) = (0, 0, 0, 0, 0, 0);
        // The word kept for the entry, if it was of this kind.
        let kept_as = |own: Own| kept.and_then(|(was, word)| (was == own).then_some(word));
        // Diagnostics: an entry the layout names as constants whose record
        // is another view's (the stage reads that view's slot as a raw view
        // of constants).
        let as_constants = || {
            #[cfg(feature = "diagnostics")]
            drawstat::add(drawstat::CONSTANTS_OTHER_RECORD, u64::from(kind == ResourceType::Cbv));
        };
        if title.is_none() {
            count(null_kind);
            return Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None });
        }
        if let Some(entry) = Entry::keep_deferred(read, kept) {
            return Some(entry);
        }
        let record = match decoded {
            Some(DecodedRecord::Staged(r)) => Some(r),
            _ => None,
        };
        // Named by the list already, with nothing left to make readable (or
        // nothing to make readable now: the stage does not read it).
        if let Some(region) = staged_here
            && let Some(r) = &record
            && let Some((e, ready)) = self.staged_memo.repeat(
                r, region, &mut self.seen, read, None,
                |seen, n, texture| seen.ready(list, n, kind, texture),
            )
        {
            #[cfg(feature = "diagnostics")]
            self.repeat_checked(list, r, read && !e.texture());
            count_view(Sight::Repeat);
            count(staged_kind);
            as_constants();
            let lasts = ready.unwrap_or(if e.texture() { Lasts::Textures } else { Lasts::Buffers });
            return Some(Entry { word: e.slot, owed: ready.is_none(), lasts, own: Own::None });
        }
        if let Some((base, slots)) = staged_here
            && let Some(r) = &record
            && let Some(q) = stage::quick(r)
            && let Some(n) = stage::numbered_in(base, slots, q.index)
            && self.seen.named.test(n)
        {
            let ready = self.seen.ready(list, n, kind, q.texture);
            if ready.is_some() || !read {
                // A diagnostic note prevents made_ready. Do not memoize
                // an unread quick answer that might still carry such a note.
                if self.staged_memo.enabled && (!cfg!(feature = "diagnostics") || ready.is_some()) {
                    self.staged_memo.insert(
                        StagedMemo::key(r), q.index, q.texture, host.slot_shape(q.index), host.slot_shift(q.index),
                    );
                }
                #[cfg(feature = "diagnostics")]
                self.repeat_checked(list, r, read && !q.texture);
                count_view(if q.carried { Sight::Carried } else { Sight::Table });
                count_view(Sight::Repeat);
                count(staged_kind);
                as_constants();
                let lasts = ready.unwrap_or(if q.texture { Lasts::Textures } else { Lasts::Buffers });
                return Some(Entry { word: q.index, owed: ready.is_none(), lasts, own: Own::None });
            }
        }
        // What follows a view's slot: its memory made readable if the stage
        // reads the entry.
        let after = |view: &View, staged: Option<&stage::Taken>| {
            if read { readable(list, kind, view, staged) } else { Ok(None) }
        };
        // A buffer view the stage reads left null: counted by why for the
        // stage's program (`crate::nullviews`).
        #[cfg(feature = "diagnostics")]
        crate::nullviews::clear();
        let null_read = |_view: &View| {
            #[cfg(feature = "diagnostics")]
            if read {
                crate::nullviews::note(crate::nullviews::buffer_why(crate::nullviews::last()), 0, 0, _view);
            }
        };
        let view = match (record, staged_here) {
            (Some(r), Some((base, slots))) => match stage::take(&r, &self.live) {
                Got::Staged(taken) => {
                    // What its making noted (a structured view read raw).
                    #[cfg(feature = "diagnostics")]
                    let why = taken.why();
                    #[cfg(not(feature = "diagnostics"))]
                    let why = 0;
                    #[cfg(feature = "diagnostics")]
                    if read {
                        crate::nullviews::note(crate::nullviews::buffer_why(why), 0, 0, taken.view());
                    }
                    let index = taken.index();
                    let n = stage::numbered_in(base, slots, index);
                    count_view(match (taken.made, taken.found) {
                        (true, _) => Sight::Made,
                        (false, Found::Table) => Sight::Table,
                        (false, Found::Carried) => Sight::Carried,
                        (false, Found::Fallback) => Sight::Fallback,
                    });
                    match n {
                        Some(n) if self.seen.named.test(n) => count_view(Sight::Repeat),
                        _ => {
                            count_view(Sight::First);
                            if let Some(n) = n {
                                self.seen.named.set(n);
                            }
                        }
                    }
                    let texture = taken.is_texture();
                    debug_assert_eq!(texture, crate::descriptor::host::is_texture_view(taken.view()));
                    if self.staged_memo.enabled && n.is_some() && why == 0 {
                        self.staged_memo.insert(
                            StagedMemo::key(&r), index, texture, host.slot_shape(index), host.slot_shift(index),
                        );
                    }
                    // (A view whose making noted something is made
                    // readable at every use: the note is counted so.)
                    let mut ready = n.and_then(|n| self.seen.ready(list, n, kind, texture));
                    if ready.is_none()
                        && let Some(steady) = after(taken.view(), Some(&taken)).ok()?
                        && let Some(n) = n
                        && why == 0
                    {
                        self.seen.made_ready(list, n, steady);
                        ready = self.seen.ready(list, n, kind, texture);
                    }
                    count(staged_kind);
                    as_constants();
                    let lasts = ready.unwrap_or(if texture { Lasts::Textures } else { Lasts::Buffers });
                    return Some(Entry { word: index, owed: ready.is_none(), lasts, own: Own::None });
                }
                Got::Direct(view) | Got::Other(view) => Some(view),
                Got::Refused(view) => {
                    null_read(&view);
                    let index = match kept_as(Own::Refused) {
                        Some(index) => index,
                        None => {
                            let index = self.single(heap_key, host)?;
                            host.make_null_for(index, &view);
                            index
                        }
                    };
                    let steady = after(&view, None).ok()?;
                    count(single_kind);
                    as_constants();
                    return Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::Refused });
                }
                Got::Unavailable => return Entry::unavailable(read, host.title_null()),
                Got::Gone => None,
            },
            _ => {
                let view = decoded_view(decoded);
                if record.is_some() && view.as_ref().is_some_and(|v| !matches!(v, View::Constant(..))) {
                    count(elsewhere_kind);
                }
                view
            }
        };
        let constants = |word: u32| Some(Entry { word, owed: false, lasts: Lasts::List, own: Own::Place });
        // A constant view's place, kept: its bytes were asked for when it was
        // made.
        if matches!(view, Some(View::Constant(..)))
            && let Some(word) = kept_as(Own::Place)
        {
            count(constant_kind);
            return constants(word);
        }
        match view {
            // The null constant view (no address, or no bytes): the
            // console's view of no bytes reads zeros, so does the raw view
            // the shader reads it through. (A raw view of its scratch would
            // hold no fewer than four bytes, which no fill writes.)
            Some(View::Constant(address, size)) if address == 0 || size == 0 => {
                let index = self.null_constants(heap_key, host)?;
                count(constant_kind);
                #[cfg(feature = "diagnostics")]
                drawstat::add(drawstat::CONSTANTS_NULL, 1);
                constants(index)
            }
            // A constant view: where its constants lie, for the shader's
            // raw loads (`larp_shader::emit::SLOT_TABLES`).
            Some(View::Constant(address, size)) => match table_constants(list, host, &mut self.memo, &mut self.fed_held, address, size) {
                Err(UploadUnavailable) => Entry::unavailable(read, host.title_null()),
                Ok(Some(Constants::InHeap(units))) => {
                    count(constant_kind);
                    // Diagnostics: the bytes kept for the compare once the
                    // list has run (`crate::constcheck`); and an entry the
                    // layout names as another kind of view, which reads the
                    // null slot for this dword.
                    #[cfg(feature = "diagnostics")]
                    {
                        list.heap_constants(address, size, self.pipeline);
                        drawstat::add(drawstat::CONSTANTS_OTHER_KIND, u64::from(kind != ResourceType::Cbv));
                    }
                    constants(larp_shader::emit::CONSTANTS_IN_HEAP | units)
                }
                Ok(Some(Constants::At(buffer, offset))) => {
                    // Preserve the full room of the original constant buffer view.
                    let len = u64::from(size).next_multiple_of(256);
                    let (view, made) = self.table_raw_at(heap_key, host, &buffer, offset, len, false)?;
                    count(constant_kind);
                    if made {
                        count(constant_made_kind);
                    }
                    let index = view.slot();
                    if view.shown().is_none() {
                        return Some(Entry { word: index, owed: true, lasts: Lasts::List, own: Own::Refused });
                    }
                    constants(index)
                }
                Ok(None) => {
                    count(null_kind);
                    Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
                }
            },
            Some(view) => {
                let index = match kept_as(Own::View) {
                    Some(index) => index,
                    None => match self.held_view(heap_key, host, &view) {
                        Ok(index) => index?,
                        Err(UploadUnavailable) => return Entry::unavailable(read, host.title_null()),
                    },
                };
                null_read(&view);
                let steady = after(&view, None).ok()?;
                count(single_kind);
                as_constants();
                Some(Entry { word: index, owed: steady.is_none(), lasts: lasts_of(steady), own: Own::View })
            }
            None => {
                once!("table entry: one its layout names holds no view, it is given the null slot");
                count(null_kind);
                Some(Entry { word: host.title_null(), owed: false, lasts: Lasts::List, own: Own::None })
            }
        }
    }

    /// A list's entry for the view named by `words`, made in a
    /// single slot of the stage's own list, for a stage whose program takes
    /// as a slot alone an entry named by its bytes' place ([`bytes_word`],
    /// `slot_views`); the view's
    /// memory made readable as `kind`, the layout's class of the entry. The
    /// null slot where the record names no view; None if no single slot is
    /// free.
    pub(super) fn view_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        words: [u64; 4],
        kind: ResourceType,
    ) -> Option<u32> {
        let kind_tag = match kind {
            ResourceType::Srv => 0u8,
            ResourceType::Uav => 1,
            ResourceType::Cbv => 2,
            _ => 3,
        };
        let key = (heap_key, words, kind_tag);
        let cache = draw_byte_views_cache_on() && kind == ResourceType::Srv;
        if cache && let Some(&cached) = self.byte_views.get(&key) {
            return Some(cached);
        }
        let Some(view) = decoded_view(crate::descriptor::record_from_words(words)) else {
            return Some(host.title_null());
        };
        let index = self.held_view(heap_key, host, &view).ok()??;
        readable(list, kind, &view, None).ok()?;
        crate::tablefill::add(crate::tablefill::N::ByteViews, 1);
        if cache {
            self.byte_views.insert(key, index);
        }
        Some(index)
    }

    /// A list's entry for `view`, at a place the shader moves halves
    /// through, shown as `twin`, its unsigned twin (`crate::halves`): a
    /// single slot of the stage's own list; the view's memory made readable
    /// as `kind`, the layout's class of the entry. None if no single slot is
    /// free.
    pub(super) fn twin_entry(
        &mut self,
        list: &HostList,
        host: &crate::descriptor::host::HostHeap,
        heap_key: usize,
        view: &View,
        twin: &View,
        kind: ResourceType,
    ) -> Option<u32> {
        let index = self.held_view(heap_key, host, twin).ok()??;
        readable(list, kind, view, None).ok()?;
        crate::halves::add(crate::halves::N::Twins, 1);
        Some(index)
    }

    /// Diagnostics builds, at an entry of
    /// record `r` named with no more work as a staged slot: (`refreshed`: a
    /// buffer view made readable) the list has its refresh, or holds its
    /// copy whose card buffer is the layer's; of a buffer object's copy, if
    /// no write lock on an object opened since the bind's count ([`Seen`])
    /// and one on this object is open, the list noted its use under the open
    /// lock (the lock was open at the ask the slot's bit stands on).
    #[cfg(feature = "diagnostics")]
    pub(super) fn repeat_checked(&self, list: &HostList, r: &crate::descriptor::Record, refreshed: bool) {
        use crate::descriptor::host::drawstat;
        drawstat::add(drawstat::REPEAT_COMPARED, 1);
        let Some(taken) = crate::descriptor::stage::find(r, &self.live) else {
            return;
        };
        let Some(((shadow, address, len), _, _)) = taken.answer().filter(|_| refreshed) else {
            return;
        };
        if !shadow.refresh_asked(list, address, len) {
            repeat_differs("a staged buffer view's refresh or its copy's hold", address, list.refresh_key().1);
        }
        if let Some(object) = shadow.object()
            && object.in_class()
            && self.seen.opened == crate::bufobj::opened()
            && object.lock_open()
            && !list.noted_open_use(object)
        {
            repeat_differs("a buffer object's use under an open write lock", address, self.seen.opened);
        }
    }

    /// The slot of the list's own, in the view heap `heap_key`, that reads
    /// zeros as a raw view: what a table's null constant view is read
    /// through. Made at the list's first such entry, held with its other
    /// dynamic slots; kept in `list_views` under no chunk.
    pub(super) fn null_constants(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if let Some(&index) = self.list_views.get(&(heap_key, 0)) {
            return Some(index);
        }
        let index = self.single(heap_key, host)?;
        host.null_raw_at(index);
        self.list_views.insert((heap_key, 0), index);
        Some(index)
    }

    /// Ok(None) means no slot is free. An upload refusal leaves the
    /// unpublished slot available to the next entry in this same list.
    pub(super) fn held_view(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap, view: &View) -> Lookup<u32> {
        let typed = self.typed_view_key(heap_key, view);
        if let Some(index) = typed.as_ref().and_then(|(key, _)| self.reused_view(key)) {
            return Ok(Some(index));
        }
        let Some(index) = self.single(heap_key, host) else { return Ok(None) };
        let kind = self.finish_held_view(heap_key, index, host.make_held(index, view))?;
        self.made_typed_view(typed, kind, index);
        Ok(Some(index))
    }

    /// Promoted and ordinary views publish their slot only on success.
    pub(super) fn finish_held_view(
        &mut self,
        heap_key: usize,
        index: u32,
        made: Result<HeldView, UploadUnavailable>,
    ) -> Result<HeldViewKind, UploadUnavailable> {
        match made {
            Ok((resource, kind)) => {
                if let Some(resource) = resource {
                    self.held.push(HeldResource(resource));
                }
                Ok(kind)
            }
            Err(error) => {
                self.return_single(heap_key, index);
                Err(error)
            }
        }
    }

    /// Undo the immediately preceding single allocation if its view was never
    /// published. A single can also come from the tail of a bundle batch.
    #[cold]
    pub(super) fn return_single(&mut self, heap_key: usize, index: u32) {
        for batch in [&mut self.singles, &mut self.bundle_slots] {
            if batch.heap == heap_key && batch.remaining.start == index + 1 {
                batch.remaining.start = index;
                return;
            }
        }
        debug_assert!(false, "unpublished slot did not come from either batch");
    }

    /// A retake or a carry can already have overwritten words, records
    /// and owed bits. Force a fresh build on failure, keeping vector room.
    #[inline]
    pub(super) fn try_stand(&mut self, built: &mut Built, make: impl FnOnce(&mut Self, &mut Built) -> Option<()>) -> Option<()> {
        let result = self.try_table_slots(|state| make(state, built));
        if result.is_none() {
            built.made = false;
            built.prior = false;
        }
        result
    }

    /// A failed table may have taken several single slots before reaching
    /// the unavailable view. Restore only this unpublished group's slots.
    /// Earlier draws can still name every slot taken before this call.
    #[inline]
    pub(super) fn try_table_slots(&mut self, make: impl FnOnce(&mut Self) -> Option<()>) -> Option<()> {
        let singles = self.singles.clone();
        let bundle_slots = self.bundle_slots.clone();
        let dynamic = self.dynamic.len();
        let held = self.held.len();
        let result = make(self);
        if result.is_none() {
            self.rollback_table_slots(singles, bundle_slots, dynamic, held);
        }
        result
    }

    #[cold]
    pub(super) fn rollback_table_slots(&mut self, singles: SingleSlots, bundle_slots: SingleSlots, dynamic: usize, held: usize) {
        self.transient_tables.invalidate();
        self.invalidate_bundle_views();
        // Before the first refill, any new slots came from the unused
        // tail of the previous batch. Later batches belong wholly to us.
        let batches = &self.dynamic[dynamic..];
        let keep = |heap, index| {
            !(heap == singles.heap && singles.remaining.contains(&index))
                && !(heap == bundle_slots.heap && bundle_slots.remaining.contains(&index))
                && !batches.iter().any(|&(h, first, n)| h == heap && (first..first + n).contains(&index))
        };
        self.list_views.retain(|&(heap, _), index| keep(heap, *index));
        self.own_table_cache.clear();
        self.byte_views.retain(|&(heap, ..), index| keep(heap, *index));
        self.table_const_raw_srv.retain(|&(heap, ..), index| keep(heap, *index));
        self.host_views.retain(|key, index| keep(key.heap(), *index));
        self.const_raw_srv.retain(|&(heap, ..), index| keep(heap, *index));
        self.table_srv_slot_cache.retain(|&(heap, ..), binding| keep(heap, binding.slot));
        self.last_list_view = (0, 0, 0);
        self.singles = singles;
        self.bundle_slots = bundle_slots;
        self.held.truncate(held);
        for (heap, first, n) in self.dynamic.drain(dynamic..) {
            crate::descriptor::release_dynamic(heap, first, n);
        }
    }

    /// A single dynamic slot of the view heap `heap_key`
    /// for this list, taken [`SINGLES_AT_ONCE`] at a time and held with the
    /// list's other dynamic slots until its submission has run.
    pub(super) fn single(&mut self, heap_key: usize, host: &crate::descriptor::host::HostHeap) -> Option<u32> {
        if let Some(index) = self.singles.take(heap_key) {
            return Some(index);
        }
        if let Some(index) = self.bundle_slots.run(heap_key, 1) {
            return Some(index);
        }
        let (first, n) = host.dynamic_batch(1, SINGLES_AT_ONCE)?;
        self.dynamic.push((heap_key, first, n));
        #[cfg(feature = "diagnostics")]
        crate::descriptor::host::drawstat::add(crate::descriptor::host::drawstat::LIST_SINGLES, u64::from(n));
        self.singles = SingleSlots { heap: heap_key, remaining: first + 1..first + n };
        Some(first)
    }

    /// The first draws, at debug level: what they bind and read
    /// (diagnostics builds).
    #[cfg(feature = "diagnostics")]
    pub(super) fn trace(&self, kind: &str, count: u32, first: u32) {
        static TRACED: AtomicU64 = AtomicU64::new(0);
        if !tracing::enabled!(tracing::Level::DEBUG) {
            return;
        }
        let listed = crate::capture::listed(crate::queue::presented() + 1);
        let logged = listed || (TRACED.load(Ordering::Relaxed) < 64 && TRACED.fetch_add(1, Ordering::Relaxed) < 64);
        if !logged && FRAME_LEN.load(Ordering::Acquire) == FRAME_LIMIT {
            return;
        }
        let targets: Vec<String> = self
            .targets
            .iter()
            .filter_map(|&t| crate::resource::host_made(t as This))
            .map(|t| {
                // SAFETY: a live resource.
                let d = unsafe { t.GetDesc() };
                format!("{}x{} f{}", d.Width, d.Height, d.Format.0)
            })
            .collect();
        let v = self.vertex[0];
        let line = format!(
            "{kind} {count} from {first} topology {} pipeline {:#x} targets {targets:?} vb {:#x}+{} stride {} reads {:?}",
            self.topology,
            self.pipeline,
            v.address,
            v.size,
            v.stride,
            self.reads(false)
        );
        if logged {
            tracing::debug!("draw {line}");
        }
        if FRAME_LEN.load(Ordering::Acquire) == FRAME_LIMIT {
            return;
        }
        let mut frame = FRAME.lock().unwrap_or_else(|e| e.into_inner());
        if frame.len() < FRAME_LIMIT {
            frame.push(line);
            FRAME_LEN.store(frame.len(), Ordering::Release);
        }
    }

    /// What a draw's shaders read, one line per used resource (diagnostics
    /// builds).
    #[cfg(feature = "diagnostics")]
    pub(super) fn reads(&self, compute: bool) -> Vec<String> {
        let Some(p) = crate::pipeline::peek_host_pipeline(self.pipeline as This) else {
            return vec!["no host pipeline".into()];
        };
        let mut out = Vec::new();
        for stage in &p.stages {
            let t = stage.translated();
            for u in &t.used {
                let what = match (u.root, self.roots_ref(compute).get(usize::from(u.slot))) {
                    (RootType::Table, Some(Root::Table(table))) => {
                        let handle = table + u64::from(u.table_offset_dwords) * 4;
                        describe(crate::descriptor::view(handle).as_ref())
                    }
                    (root, _) => format!("{root:?}"),
                };
                out.push(format!(
                    "{} {:?} s{}+{}: {what}",
                    stage.shader.hash, u.kind, u.slot, u.table_offset_dwords
                ));
            }
        }
        out
    }

    pub(crate) fn draw(
        &mut self,
        list: &HostList,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        if self.masked_out() {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.trace("draw", vertices, first);
        let prepared = self.prepare_for(list, false);
        let ready = prepared.is_some();
        // Zero-GS rectangle pipelines expand counts `3 -> 6` directly into a
        // triangle list without VB expansion; GS rectangle pipelines draw the
        // title's 3 vertices as they are; others fall back to CPU VB expansion.
        let rect_mode = prepared.map_or(RectMode::None, |p| p.rects);
        let cpu_rects = ready && self.topology == RECTANGLES && rect_mode == crate::pipeline::host::RectMode::None;
        let expand_rects = self.topology == RECTANGLES && rect_mode == crate::pipeline::host::RectMode::ExpandTriangles;
        let ran = ready && (!cpu_rects || self.rectangles(list, vertices, first));
        #[cfg(feature = "diagnostics")]
        if ready && !ran {
            my_counter_shard().failed(PrepPath::Direct, PrepFailure::Geometry);
        }
        if cpu_rects {
            // (the expansion set vertex buffers of its own on the host list)
            self.vertex_input.forget();
        }
        if ran && let Some(p) = prepared {
            let (count, from) = if cpu_rects {
                (crate::indirect::expand_rect_vertices(vertices), 0)
            } else if expand_rects {
                (
                    crate::indirect::expand_rect_vertices(vertices),
                    crate::indirect::expand_rect_vertices(first),
                )
            } else {
                (vertices, first)
            };
            #[cfg(feature = "diagnostics")]
            list.note_op(|| self.op_text(format!("draw {count}x{instances}"), false));
            #[cfg(not(feature = "diagnostics"))]
            list.note_program(|| self.program_text("draw"));
            #[cfg(feature = "diagnostics")]
            self.draw_bytes(list, None);
            #[cfg(feature = "diagnostics")]
            let cells = self.cells_before(list);
            #[cfg(feature = "diagnostics")]
            let recorded =
                self.record_before(list, false, || format!("draw {count}x{instances} from {from} instance {first_instance}"));
            list.note_gpu_work();
            let mut without_interface = None;
            if crate::hudless::wanted() && self.targets.len() == 1 && self.depth == 0 {
                let triangle = vertices == 3 && instances == 1;
                self.hudless_candidate |= triangle;
                without_interface = crate::hudless::before_target_draw(list, self.targets[0] as This, p, triangle);
            }
            // SAFETY: an open list with everything set.
            unsafe {
                list.list
                    .DrawInstanced(count, instances, from, first_instance)
            };
            if let Some(drawn) = without_interface {
                // Now the frame itself (copies leave all that is set as it is).
                drawn.copied(list);
                // SAFETY: as above.
                unsafe { list.list.DrawInstanced(count, instances, from, first_instance) };
            }
            #[cfg(feature = "diagnostics")]
            crate::passrec::after(list, recorded);
            #[cfg(feature = "diagnostics")]
            self.cells_after(list, cells);
            #[cfg(feature = "diagnostics")]
            self.note_views(list, false, None);
            inc_drawn();
            if crate::rrraw::armed() && vertices == 3 && instances == 1 {
                self.raw_trace_drawn(list, p);
            }
        }
        self.queried(list, ran);
        if !ran {
            DROPPED.fetch_add(1, Ordering::Relaxed);
            trace_dropped(self.pipeline);
            #[cfg(feature = "diagnostics")]
            dropped(self.pipeline);
        }
    }
}
