use super::*;

#[test]
fn alignment_satisfies_all_d3d12_view_and_footprint_requirements() {
    for req in [512u64, 256, 16, 12, 8, 4, 2, 1] {
        assert_eq!(ALIGN % req, 0, "ALIGN={ALIGN} must divide {req}");
    }
    assert_eq!(MAX_SLICE % ALIGN, 0);
    assert_eq!(USABLE % ALIGN, 0);
    assert!(USABLE <= SLAB_SIZE);
    assert!(SLAB_SIZE - USABLE < ALIGN);
}

#[test]
fn slice_len_reserves_view_slack_and_rejects_oversized_buffers() {
    let slack = crate::descriptor::host::VIEW_SLACK;
    for len in 0..=MAX_PAYLOAD {
        let width = slice_len(len).unwrap();
        assert_eq!(width % ALIGN, 0);
        assert!(width <= MAX_SLICE);
        assert!((slack..slack + ALIGN).contains(&(width - len)));
    }
    assert_eq!(slice_len(MAX_PAYLOAD), Some(MAX_SLICE));
    assert_eq!(slice_len(MAX_PAYLOAD + 1), None);
    assert_eq!(slice_len(u64::MAX), None);
}

#[test]
fn packing_stops_before_the_unaligned_tail() {
    let mut ranges = SlabRanges::default();
    for at in (0..USABLE).step_by(ALIGN as usize) {
        assert_eq!(ranges.take(ALIGN), Some((at, false)));
    }
    assert_eq!(ranges.take(ALIGN), None);
    assert_eq!(ranges.bump, USABLE);
    ranges.retire();
    assert!(!ranges.reclaim(ALIGN, ALIGN));
    assert_eq!(ranges.take(ALIGN), Some((ALIGN, true)));
}

#[test]
fn free_runs_coalesce_left_right_and_both_neighbors() {
    let mut f = FreeRuns::default();
    // Give three adjacent spans out of order: left, right, middle.
    f.give(0, ALIGN);
    f.give(2 * ALIGN, ALIGN);
    assert_eq!(f.spans.len(), 2);
    assert_eq!(f.bytes, 2 * ALIGN);

    f.give(ALIGN, ALIGN);
    assert_eq!(f.spans.len(), 1);
    assert_eq!(f.spans.get(&0), Some(&(3 * ALIGN)));
    assert_eq!(f.bytes, 3 * ALIGN);

    // Take a 2-unit slice and verify remainder.
    assert_eq!(f.take(2 * ALIGN), Some(0));
    assert_eq!(f.spans.len(), 1);
    assert_eq!(f.spans.get(&(2 * ALIGN)), Some(&ALIGN));
    assert_eq!(f.bytes, ALIGN);

    // Take the final unit.
    assert_eq!(f.take(ALIGN), Some(2 * ALIGN));
    assert!(f.spans.is_empty());
    assert_eq!(f.bytes, 0);
    assert_eq!(f.take(ALIGN), None);
}
#[test]
fn fits_matches_take_and_skips_packed_slabs() {
    let mut ranges = SlabRanges::default();
    // Packed to the end of the bump, with two separate one-unit holes.
    while ranges.take(ALIGN).is_some() {}
    for at in [ALIGN, 4 * ALIGN] {
        ranges.retire();
        assert!(!ranges.reclaim(at, ALIGN));
    }
    assert_eq!(ranges.free.bytes, 2 * ALIGN);
    assert!(ranges.fits(ALIGN));
    // Enough free bytes in all, but no span of two units: no take.
    assert!(!ranges.fits(2 * ALIGN));
    assert_eq!(ranges.take(2 * ALIGN), None);
    // Short in all: rejected before walking spans.
    assert!(!ranges.fits(3 * ALIGN));
    assert_eq!(ranges.take(3 * ALIGN), None);
    assert_eq!(ranges.used(), USABLE - 2 * ALIGN);
    for len in [ALIGN, ALIGN] {
        assert!(ranges.fits(len));
        assert!(ranges.take(len).is_some());
    }
    assert!(!ranges.fits(ALIGN));
    assert_eq!(ranges.take(ALIGN), None);
    assert_eq!(ranges.used(), USABLE);
}

#[test]
fn pressure_packs_into_the_fullest_slab_and_steady_state_keeps_oldest_first() {
    let mut sparse = SlabRanges::default();
    sparse.take(ALIGN).unwrap();
    let mut dense = SlabRanges::default();
    for _ in 0..8 {
        dense.take(ALIGN).unwrap();
    }
    let mut equal = SlabRanges::default();
    for _ in 0..8 {
        equal.take(ALIGN).unwrap();
    }
    let mut full = SlabRanges::default();
    while full.take(ALIGN).is_some() {}
    let slabs = [(1, &full), (2, &sparse), (3, &dense), (4, &equal)];
    // Steady state: the oldest that fits, as before.
    assert_eq!(pick(slabs.into_iter(), ALIGN, false), Some(2));
    // Under pressure: the fullest that fits (the oldest of equals), so
    // the sparse slab drains and is let go.
    assert_eq!(pick(slabs.into_iter(), ALIGN, true), Some(3));
    assert_eq!(pick([(1, &full)].into_iter(), ALIGN, true), None);
    assert_eq!(pick([(1, &full)].into_iter(), ALIGN, false), None);
    assert_eq!(pick(std::iter::empty(), ALIGN, true), None);
}

#[test]
fn readback_and_large_copies_do_not_take_a_slice() {
    assert_eq!(eligible_slice(MAX_PAYLOAD, false), Some(MAX_SLICE));
    assert_eq!(eligible_slice(MAX_PAYLOAD, true), None);
    assert_eq!(eligible_slice(MAX_PAYLOAD + 1, false), None);
}

#[test]
fn slab_ranges_reuse_only_fence_retired_slices_and_detect_empty() {
    let mut ranges = SlabRanges::default();
    assert_eq!(ranges.take(ALIGN), Some((0, false)));
    assert_eq!(ranges.take(ALIGN), Some((ALIGN, false)));
    ranges.retire();
    let entry = Retired {
        slab_id: 1,
        offset: 0,
        len: ALIGN,
        retired_at: 4,
    };
    assert!(!entry.ready(3));
    assert_eq!(ranges.take(ALIGN), Some((2 * ALIGN, false)));
    assert!(entry.ready(4));
    assert!(!ranges.reclaim(entry.offset, entry.len));
    assert_eq!(ranges.take(ALIGN), Some((0, true)));

    for _ in 0..3 {
        ranges.retire();
    }
    assert!(!ranges.reclaim(2 * ALIGN, ALIGN));
    assert!(!ranges.reclaim(ALIGN, ALIGN));
    assert!(ranges.reclaim(0, ALIGN));
}

#[test]
fn zeroing_a_reused_slice_preserves_its_neighbors() {
    let mut bytes = [0xA5u8; 3 * ALIGN as usize];
    let start = ALIGN as usize;
    // SAFETY: this slice is private to the test.
    unsafe { zero_slice(bytes[start..].as_mut_ptr(), start) };
    assert!(bytes[..start].iter().all(|&value| value == 0xA5));
    assert!(bytes[start..2 * start].iter().all(|&value| value == 0));
    assert!(bytes[2 * start..].iter().all(|&value| value == 0xA5));
}

fn gpu_reads_pattern(host: &crate::host::Host, slice: &DirectAlloc, byte: u8) {
    let out = host
        .read_back_buffer(crate::hostmem::Pool::ReadBack, ALIGN)
        .expect("readback buffer");
    let list = host.new_list().expect("copy list");
    list.note_gpu_work();
    // SAFETY: an open list; the source and destination ranges are live.
    unsafe {
        list.list
            .CopyBufferRegion(&out, 0, &slice.buffer, slice.lease.offset, ALIGN)
    };
    list.close();
    host.execute(&[&list]);
    let mut data = std::ptr::null_mut();
    // SAFETY: the synchronous submission finished, and the mapped
    // readback buffer is at least ALIGN bytes.
    unsafe {
        out.Map(0, None, Some(&mut data)).expect("map readback");
        assert!(
            std::slice::from_raw_parts(data.cast::<u8>(), ALIGN as usize)
                .iter()
                .all(|&actual| actual == byte)
        );
        out.Unmap(0, None);
    }
}

#[test]
fn direct_slabs_require_known_physical_memory_below_16_gib() {
    assert!(!under_16_gib(0));
    assert!(under_16_gib(8 << 30));
    assert!(under_16_gib(12 << 30));
    assert!(under_16_gib(UNDER_16_GIB - 1));
    assert!(!under_16_gib(UNDER_16_GIB));
    assert!(!under_16_gib(24 << 30));
}

#[test]
fn may_grow_slab_caps_total_vram_and_blocks_over_budget_growth() {
    let gib = 1u64 << 30;
    assert_eq!(slab_cap(0), SLAB_CAP_MAX);
    assert_eq!(slab_cap(8 * gib), 256 << 20);
    assert_eq!(slab_cap(16 * gib), 256 << 20);
    assert_eq!(slab_cap(512 << 20), SLAB_CAP_MIN);

    // Fresh pool under budget is allowed up to SLAB_GROWTH_SLACK.
    assert!(may_grow_slab(0, 0, 12 * gib, false));
    assert!(may_grow_slab(0, SLAB_GROWTH_SLACK - SLAB_SIZE, 12 * gib, false));
    // Past 2 * live + slack is refused (prevents fragmentation/leak runaway).
    assert!(!may_grow_slab(0, SLAB_GROWTH_SLACK, 12 * gib, false));
    assert!(may_grow_slab(16 << 20, 60 << 20, 12 * gib, false));
    assert!(!may_grow_slab(16 << 20, 64 << 20, 12 * gib, false));
    // Over budget always refuses new 4 MiB slabs.
    assert!(!may_grow_slab(64 << 20, 4 << 20, 12 * gib, true));
    // Hard cap stops growth even with huge live slice bytes.
    assert!(!may_grow_slab(512 << 20, SLAB_CAP_MAX, 16 * gib, false));
}

fn finish_submission(host: &crate::host::Host) {
    let list = host.new_list().expect("advance retirement fence");
    list.close();
    host.execute(&[&list]);
}

#[test]
#[ignore = "requires a D3D12 adapter with GPU_UPLOAD support"]
fn d3d12_directslab_gpu_upload_zero_and_reclaim() {
    let host = crate::host::host().expect("D3D12 host");
    assert!(host.card_mapped_supported());
    let anchor = alloc(PoolKind::Taken, ALIGN, false).expect("anchor slice");
    let first = alloc(PoolKind::Taken, ALIGN, false).expect("slice to recycle");
    let mut properties = D3D12_HEAP_PROPERTIES::default();
    unsafe { first.buffer.GetHeapProperties(Some(&mut properties), None) }.expect("slab heap type");
    assert_eq!(properties.Type, D3D12_HEAP_TYPE_GPU_UPLOAD);
    let stride = anchor.lease.alloc_len;
    assert_eq!(first.lease.offset, anchor.lease.offset + stride);
    assert_eq!(
        first.gpu - unsafe { first.buffer.GetGPUVirtualAddress() },
        first.lease.offset
    );
    let mut data = std::ptr::null_mut();
    // SAFETY: this test owns the disjoint slice, and the slab
    // resource is CPU-visible for writes.
    unsafe {
        first.buffer.Map(0, None, Some(&mut data)).expect("GPU_UPLOAD mapping");
        std::ptr::write_bytes(data.cast::<u8>().add(first.lease.offset as usize), 0xAF, ALIGN as usize);
        std::arch::x86_64::_mm_sfence();
        first.buffer.Unmap(0, None);
    }
    gpu_reads_pattern(host, &first, 0xAF);
    let first_at = first.lease.offset;
    // A pinned view (a host descriptor's) keeps its own slice live.
    let pinned_view = first.buffer.clone();
    let pin = pin_view(&pinned_view, first_at + 1).expect("the view pins its slice");
    assert_eq!(pin.key(), first.lease.key());
    assert!(pin_view(&pinned_view, USABLE).is_none());
    drop(first);
    finish_submission(host);
    let other = alloc(PoolKind::Taken, ALIGN, false).expect("slice while first is pinned by a view");
    assert_eq!(other.lease.offset, first_at + stride);
    drop(pin);
    drop(pinned_view);
    // An unpinned view (a bare reference) holds every retirement back.
    let held_view = other.buffer.clone();
    finish_submission(host);
    let held = alloc(PoolKind::Taken, ALIGN, false).expect("slice while a view is unpinned");
    assert_eq!(held.lease.offset, first_at + 2 * stride);
    drop(held_view);
    let before_fence = alloc(PoolKind::Taken, ALIGN, false).expect("slice before fence");
    assert_eq!(before_fence.lease.offset, first_at + 3 * stride);
    finish_submission(host);
    let reused = alloc(PoolKind::Taken, ALIGN, false).expect("reused slice");
    assert_eq!(reused.lease.offset, first_at);
    gpu_reads_pattern(host, &reused, 0);
    drop((anchor, other, held, before_fence, reused));
    finish_submission(host);
    reclaim();
    assert_eq!(stats(), [0; 4], "the empty slab is released");
}
