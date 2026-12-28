use super::*;

#[test]
fn a_textures_slices_are_left_unmade_together() {
    let out = |resource, sub| TextureRecord {
        sync: [SYNC_ALL; 2],
        access: [ACCESS_COMMON; 2],
        layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE],
        resource,
        sub,
        flags: 0,
        _pad: 0,
    };
    let slice = |s| [0, 1, s, 1, 0, 1];
    let mut records: Vec<_> = (0..6).map(|s| out(1, slice(s))).collect();
    records.push(out(2, WHOLE));
    assert_eq!(whole_run([1, 6, 1], &records), 6);
    assert_eq!(whole_run([1, 1, 1], &records[6..]), 1);
    // A slice in the next call, one never named, a plane not named.
    assert_eq!(whole_run([1, 6, 1], &records[..5]), 0);
    assert_eq!(whole_run([1, 6, 1], &records[1..]), 0);
    assert_eq!(whole_run([1, 6, 2], &records), 0);
    // One slice goes elsewhere, or is dropped.
    records[3].layout[1] = LAYOUT_DEPTH_STENCIL_WRITE;
    assert_eq!(whole_run([1, 6, 1], &records), 0);
    records[3].layout[1] = LAYOUT_SHADER_RESOURCE;
    records[3].flags = BARRIER_FLAG_DISCARD;
    assert_eq!(whole_run([1, 6, 1], &records), 0);
    records[3].flags = 0;
    assert_eq!(whole_run([1, 6, 1], &records), 6);
    // Half of a split barrier: the other half names the host copy.
    for (first, half) in [(0, 0), (0, 1), (3, 0), (3, 1)] {
        records[first].sync[half] = SYNC_SPLIT;
        assert_eq!(whole_run([1, 6, 1], &records), 0);
        records[first].sync[half] = SYNC_ALL;
    }
}

/// A shadow map on the card: nothing is made for the barrier that takes
/// it out of the layout of its creation, no twin for its depth draws, and
/// the twin made at the first barrier into unordered access has the depth
/// drawn before.
#[test]
#[ignore = "requires a hardware D3D12 adapter and LARP_LAZY_DEPTH=1"]
fn a_shadow_map_is_made_at_its_first_use_and_its_twin_at_the_first_write() {
    use crate::resource::{host_side, host_waits, unordered_waits};
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_D32_FLOAT, DXGI_FORMAT_R32_TYPELESS};
    const SIDE: u32 = 256;
    const DEPTH: f32 = 0.25;
    assert!(crate::perf_flags::lazy_depth());
    let host = crate::host::host().expect("D3D12 host");
    let memory = crate::resource::Memory::zeroed(1 << 20, 1 << 16).expect("title memory");
    let map = crate::resource::shadow_map_for_test(memory.address(), SIDE);
    crate::descriptor::unordered_view_for_test(map as usize);
    let list = host.new_list().expect("open list");
    let take = |from, to| {
        let record = TextureRecord {
            sync: [SYNC_ALL; 2],
            access: [ACCESS_COMMON; 2],
            layout: [from, to],
            resource: map as usize,
            sub: WHOLE,
            flags: 0,
            _pad: 0,
        };
        let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
        title_groups(&list, false, 1, std::ptr::from_ref(&group).cast());
        list.flush_pending_barriers();
    };
    take(LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE);
    assert!(host_waits(map), "a host copy for a barrier alone");
    take(LAYOUT_SHADER_RESOURCE, LAYOUT_DEPTH_STENCIL_WRITE);
    let (copy, twin) = host_side(map).expect("the host copy");
    assert!(twin.is_none() && unordered_waits(map), "a colour twin for a depth draw");
    let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
        Format: DXGI_FORMAT_D32_FLOAT,
        ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D,
        ..Default::default()
    };
    // SAFETY: an open list, and the texture in the layout a clear needs.
    unsafe { list.list.ClearDepthStencilView(host.dsv(&copy.texture, Some(&view)), D3D12_CLEAR_FLAG_DEPTH, DEPTH, 0, None) };
    list.note_gpu_work();
    take(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS);
    let (same, twin) = host_side(map).expect("the host copy");
    let twin = twin.expect("the colour twin");
    assert!(std::sync::Arc::ptr_eq(&same, &copy) && !unordered_waits(map));
    let colour = &twin.colour.texture;
    let row = SIDE * 4;
    let out = host.read_back_buffer(crate::hostmem::Pool::ReadBack, u64::from(row * SIDE)).expect("read-back buffer");
    let (unordered, source) = (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
    // SAFETY: an open list, live resources and one whole subresource
    // that the buffer has room for.
    unsafe {
        list.list.ResourceBarrier(&[crate::host::transition(colour, unordered, source)]);
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(colour),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&out),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: DXGI_FORMAT_R32_TYPELESS, Width: SIDE, Height: SIDE, Depth: 1, RowPitch: row,
                    },
                },
            },
        };
        list.list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.list.ResourceBarrier(&[crate::host::transition(colour, source, unordered)]);
    }
    list.note_gpu_work();
    take(LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE);
    list.close();
    host.execute(&[&list]);
    let mut read = std::ptr::null_mut();
    // SAFETY: the submission has finished; the buffer holds the texels.
    unsafe {
        host.device.GetDeviceRemovedReason().expect("the device");
        out.Map(0, None, Some(&mut read)).expect("read-back mapping");
        let texels = std::slice::from_raw_parts(read.cast::<f32>(), (SIDE * SIDE) as usize);
        assert!(texels.iter().all(|&d| d == DEPTH), "the twin began with {}", texels[0]);
        out.Unmap(0, None);
    }
    drop(list);
    crate::resource::release_paging_test_texture(map);
}

#[test]
fn a_call_names_a_dispatch_record_through_its_buffer_or_when_it_cannot_be_read() {
    const RECORD: u64 = 0x1_0000;
    // Each buffer object stands for its number: where it lies, its size.
    let bytes = |object| match object {
        1 => Some((RECORD - 0x100, 0x200)), // holds the record
        2 => Some((RECORD - 0x100, 0x100)), // ends where it starts
        3 => Some((RECORD + 12, 0x100)),    // starts where it ends
        4 => Some((RECORD + 8, 4)),         // holds its last word
        _ => None,
    };
    let buffer = |resource| BufferRecord {
        sync: [SYNC_COMPUTE_SHADING; 2],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        resource,
        offset: 0,
        size: u64::MAX,
    };
    let group = |kind, records: &[BufferRecord]| Group { kind, count: records.len() as u32, records: records.as_ptr().cast() };
    let names = |groups: &[Group]| call_names(groups.len() as u32, groups.as_ptr().cast(), RECORD, bytes);
    for (object, named) in [(1, true), (2, false), (3, false), (4, true), (5, true)] {
        let records = [buffer(2), buffer(object)];
        assert_eq!(names(&[group(GROUP_BUFFER, &records)]), named, "{object}");
    }
    // An entry that ends the buffer's use names it as well.
    let ends = [BufferRecord { sync: [SYNC_COMPUTE_SHADING, 0], access: [ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS], ..buffer(1) }];
    assert!(names(&[group(GROUP_BUFFER, &ends)]));
    let (left, textures) = ([buffer(2), buffer(3)], [buffer(1)]);
    assert!(!names(&[group(GROUP_BUFFER, &left), group(GROUP_TEXTURE, &textures)]));
    assert!(names(&[group(GROUP_BUFFER, &left), group(0, &textures)]), "a group of a kind not known");
    let strange = [BufferRecord { sync: [SYNC_COMPUTE_SHADING, 1 << 30], ..buffer(2) }];
    assert!(names(&[group(GROUP_BUFFER, &strange)]), "a value outside the title's mappings");
    assert!(names(&[Group { records: std::ptr::null(), ..group(GROUP_BUFFER, &left) }]));
    assert!(names(&[Group { count: MOST_RECORDS + 1, ..group(GROUP_BUFFER, &left) }]));
    assert!(call_names(1, std::ptr::null(), RECORD, bytes));
}

fn transition(mip: u32, slice: u32) -> Texture {
    Texture {
        sync: [SYNC_COMPUTE_SHADING; 2],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        layout: [20, 21],
        resource: std::ptr::null_mut(),
        sub: [mip, 1, slice, 1, 0, 1],
        flags: 0,
    }
}

#[test]
#[ignore = "CPU microbenchmark, run with optimized larp-gpu and --nocapture"]
fn benchmark_barrier_recording() {
    use std::hint::black_box;
    let input: [_; 8] = std::array::from_fn(|i| transition(i as u32, 0));
    let mut pending = Batch::default();
    for count in [1, 2, 8] {
        let mut samples = [0.; 7];
        for sample in &mut samples {
            let start = std::time::Instant::now();
            for _ in 0..100_000 {
                for item in black_box(&input[..count]) {
                    assert!(pending.try_merge(&[], std::slice::from_ref(item)));
                }
                record_ordered(&pending.globals, &pending.textures, pending.prefix, |groups| {
                    black_box(groups);
                });
                pending.clear();
            }
            *sample = start.elapsed().as_secs_f64() * 1e9 / 100_000.;
        }
        samples.sort_by(f64::total_cmp);
        eprintln!("{count} adjacent transitions, merge + group preparation: {:.1} ns/batch", samples[3]);
    }
}

fn folded(batches: &[Batch], enabled: bool) -> Vec<Batch> {
    let mut out = Vec::new();
    coalesce_batches(batches, enabled, |batch| out.push(batch.clone()));
    out
}

#[test]
fn clearing_a_pending_batch_reuses_storage_without_replaying_stale_barriers() {
    let mut batch = Batch::new(&[FULL], &[transition(0, 0)]);
    let capacity = (batch.globals.capacity(), batch.textures.capacity());
    batch.clear();
    assert!(batch.is_empty());
    assert_eq!((batch.globals.capacity(), batch.textures.capacity()), capacity);
    assert!(batch.try_merge(&[], &[transition(1, 0)]));
    assert!(batch.globals.is_empty());
    assert_eq!(batch.textures.len(), 1);
    assert_eq!(batch.textures[0].sub, transition(1, 0).sub);
    batch.globals.reserve(MOST_RECORDS as usize + 1);
    batch.textures.reserve(MOST_RECORDS as usize + 1);
    batch.clear();
    assert_eq!((batch.globals.capacity(), batch.textures.capacity()), (2, 2));
}

#[test]
fn depth_and_stencil_barriers_join_only_for_identical_rectangles_and_scopes() {
    let depth = transition(1, 2);
    let stencil = Texture { sub: [1, 1, 2, 1, 1, 1], ..depth };
    for pair in [[depth, stencil], [stencil, depth]] {
        let batches = pair.map(|t| Batch::new(&[], &[t]));
        let joined = folded(&batches, true);
        assert_eq!(joined.len(), 1);
        let mut scratch = Vec::new();
        let result = transition_runs(&joined[0].textures, &mut scratch);
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].sub, [1, 1, 2, 1, 0, 2]);
    }
    for other in [
        Texture { sub: [1, 0, 2, 1, 1, 1], ..stencil },
        Texture { sub: [1, 1, 3, 1, 1, 1], ..stencil },
        Texture { sub: [1, 1, 2, 1, 2, 1], ..stencil },
        Texture { flags: BARRIER_FLAG_DISCARD, ..stencil },
        Texture { sync: [SYNC_SPLIT, SYNC_ALL], ..stencil },
    ] {
        assert!(adjacent_transition(&depth, &other).is_none());
    }
}

#[test]
fn transition_runs_join_only_complete_mip_and_slice_rectangles() {
    let input = [transition(1, 2), transition(2, 2), transition(1, 3), transition(2, 3), transition(1, 4)];
    let mut scratch = Vec::new();
    let runs = transition_runs(&input, &mut scratch);
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[0].sub, [1, 2, 2, 2, 0, 1]);
    assert_eq!(runs[1].sub, input[4].sub);
    for sub in 0..60 {
        let count = |entries: &[Texture]| entries.iter().filter(|t| subresource_in_range([6, 5, 2], t.sub, sub)).count();
        assert_eq!(count(runs), count(&input));
    }
    let slices = [transition(2, 3), transition(2, 4), transition(2, 5)];
    assert_eq!(transition_runs(&slices, &mut scratch)[0].sub, [2, 1, 3, 3, 0, 1]);
}

#[test]
fn short_batches_stay_inline_and_large_runs_reuse_their_storage() {
    let mut batch = Batch::new(&[FULL], &[transition(0, 0)]);
    assert!(!batch.globals.spilled() && !batch.textures.spilled());
    batch.clear();
    assert!(batch.try_merge(&[], &[transition(1, 0), transition(2, 0)]));
    assert!(!batch.textures.spilled());
    let input: Vec<_> = (0..128).flat_map(|s| [transition(0, s * 2), transition(1, s * 2)]).collect();
    let mut scratch = Vec::new();
    assert_eq!(transition_runs(&input, &mut scratch).len(), 128);
    let allocation = scratch.as_ptr();
    for _ in 0..10 {
        let runs = transition_runs(&input, &mut scratch);
        assert_eq!(runs.as_ptr(), allocation);
        assert_eq!(runs[127].sub, [0, 2, 254, 1, 0, 1]);
    }
}

#[test]
fn cached_texture_checks_never_hide_a_new_boundary() {
    let mut batch = Batch::default();
    let fence = Texture { flags: BARRIER_FLAG_DISCARD, ..transition(3, 0) };
    for _ in 0..3 {
        batch.clear();
        for mip in 0..3 {
            assert!(batch.try_merge(&[], &[transition(mip, 0)]));
        }
        assert!(batch.textures_checked);
        assert!(!batch.try_merge(&[], &[fence]));
        assert_eq!(batch.textures.len(), 3);
        batch.clear();
        assert!(batch.try_merge(&[], &[fence]));
        assert!(!batch.try_merge(&[], &[transition(4, 0)]));
        assert!(!batch.try_merge(&[FULL], &[]));
    }
}

#[test]
fn descending_transitions_join_exact_rectangles_only() {
    let mut scratch = Vec::new();
    let input = [transition(2, 1), transition(1, 1), transition(2, 0), transition(1, 0)];
    let runs = transition_runs(&input, &mut scratch);
    assert_eq!(runs.len(), 1);
    assert_eq!(runs[0].sub, [1, 2, 0, 2, 0, 1]);
    assert_eq!(transition_runs(&input[..3], &mut scratch).len(), 2);
    for other in [transition(0, 1), transition(1, 0), Texture { flags: 1, ..input[1] }] {
        assert_eq!(transition_runs(&[input[0], other], &mut scratch).len(), 2);
    }
}

#[test]
fn transition_runs_never_bridge_gaps_scopes_or_ambiguous_ranges() {
    let first = transition(0, 0);
    let next = transition(1, 0);
    for other in [
        first, transition(2, 0), transition(1, 1),
        Texture { layout: [20, 22], ..next },
        Texture { access: [ACCESS_COMMON; 2], ..next },
        Texture { sync: [SYNC_ALL; 2], ..next },
        Texture { resource: std::ptr::dangling_mut(), ..next },
        Texture { flags: BARRIER_FLAG_DISCARD, ..next },
        Texture { sub: WHOLE, ..next },
        Texture { sub: [1, 0, 0, 0, 0, 0], ..next },
        Texture { sub: [1, 1, 0, 1, 1, 1], ..next },
        Texture { sub: [1, u32::MAX, 0, 1, 0, 1], ..next },
    ] {
        let input = [first, other];
        let mut scratch = Vec::new();
        let unchanged = transition_runs(&input, &mut scratch);
        assert_eq!(unchanged.as_ptr(), input.as_ptr());
    }
    let split = [first, next].map(|t| Texture { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], ..t });
    assert_eq!(transition_runs(&split, &mut Vec::new()).len(), 2);
}

#[test]
fn consecutive_batches_split_at_any_overlapping_transition_and_keep_order() {
    let first = transition(0, 0);
    let other = Texture { resource: std::ptr::dangling_mut(), ..first };
    let chained = Texture { layout: [21, 22], ..first };
    let input = [
        Batch::new(&[], &[first]), Batch::default(), Batch::new(&[], &[transition(1, 0), other]),
        Batch::new(&[], &[chained]), Batch::new(&[], &[transition(0, 1)]),
    ];
    assert_eq!(folded(&input, false).len(), 4);
    let out = folded(&input, true);
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].textures.len(), 3);
    assert_eq!(out[0].textures[2].resource, other.resource);
    assert_eq!(out[1].textures.len(), 2);
    assert_eq!(out[1].textures[0].layout, chained.layout);
    let range = [2, 3, 1, 2, 0, 1];
    for sub in [WHOLE, [0; 6], [4, 2, 2, 2, 0, 1], [7, 1, 5, 0, 0, 1]] {
        assert!(subresources_overlap(range, sub));
        assert!(subresources_overlap(sub, range));
    }
    for sub in [[5, 1, 1, 2, 0, 1], [2, 3, 3, 1, 0, 1], [2, 3, 1, 2, 1, 1]] {
        assert!(!subresources_overlap(range, sub));
    }
    assert!(!subresources_overlap([0; 6], [1, 0, 0, 0, 0, 0]));
    assert!(subresources_overlap([0; 6], [u32::MAX, 0, 0, 1, 0, 1]));
}

#[test]
fn coalescing_deduplicates_globals_without_subsuming_common() {
    let common = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [ACCESS_COMMON; 2] };
    let specific = Global { sync: [SYNC_ALL_SHADING; 2], access: [ACCESS_SHADER_RESOURCE; 2] };
    for order in [[common, specific], [specific, common]] {
        let mut pending = Batch::default();
        for g in [order[0], order[1], order[0]] {
            assert!(pending.try_merge(&[g], &[]));
        }
        assert_eq!(pending.globals.as_slice(), order);
    }
    let full = Batch::new(&[FULL], &[]);
    let out = folded(&[full.clone(), full], true);
    assert_eq!(out.len(), 1);
    assert!(out[0].full());
}

#[test]
fn split_discard_and_explicit_ordering_boundaries_survive_coalescing() {
    let a = transition(0, 0);
    let b = transition(1, 0);
    let plain = Batch::new(&[], &[a]);
    let global = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [ACCESS_UNORDERED_ACCESS; 2] };
    let split = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], ..global };
    for fence in [
        Batch::new(&[FULL], &[]), Batch::new(&[split], &[]),
        Batch::new(&[], &[Texture { sync: split.sync, ..b }]),
        Batch::new(&[], &[Texture { flags: BARRIER_FLAG_DISCARD, ..b }]),
        Batch::new(&[], &[Texture { layout: [LAYOUT_UNDEFINED, 21], ..b }]),
        Batch::new(&[], &[Texture { access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE], ..b }]),
    ] {
        assert_eq!(folded(&[plain.clone(), fence, plain.clone()], true).len(), 3);
    }
    // A UAV write scope can conflict with the transition to a shader read.
    let mut pending = plain;
    assert!(!pending.try_merge(&[global], &[b]));
    assert!(pending.globals.is_empty());
    assert_eq!(pending.textures.len(), 1);
    pending.clear();
    assert!(pending.try_merge(&[global], &[b]));
}

#[test]
fn discard_zero_mode_defaults_to_auto_and_parses_overrides() {
    for raw in [Some("0"), Some("off"), Some("FALSE"), Some(" no ")] {
        assert_eq!(parse_discard_zero_mode(raw), DiscardZeroMode::Off, "{raw:?}");
    }
    for raw in [None, Some(""), Some("unknown")] {
        assert_eq!(parse_discard_zero_mode(raw), DiscardZeroMode::Auto, "{raw:?}");
    }
    for raw in ["auto", " AUTO ", "1", "on", "true", "yes"] {
        assert_eq!(parse_discard_zero_mode(Some(raw)), DiscardZeroMode::Auto, "{raw:?}");
    }
    assert_eq!(parse_discard_zero_mode(Some("pooled")), DiscardZeroMode::Pooled);
    assert_eq!(parse_discard_zero_mode(Some("All")), DiscardZeroMode::All);
    // Auto and pooled zero only shared alias-pool memory; the pool is
    // asked only where it decides.
    for mode in [DiscardZeroMode::Auto, DiscardZeroMode::Pooled] {
        assert!(should_zero_on_discard(mode, || true));
        assert!(!should_zero_on_discard(mode, || false));
    }
    assert!(should_zero_on_discard(DiscardZeroMode::All, || unreachable!()));
    assert!(!should_zero_on_discard(DiscardZeroMode::Off, || unreachable!()));
}

#[test]
fn discard_zero_takes_only_undefined_discards_into_shader_use() {
    let into = |to: u32, flags: u32| Texture { layout: [LAYOUT_UNDEFINED, to], flags, ..transition(0, 0) };
    // Shader reads (and unordered access, which may read unwritten texels).
    for to in [LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ, LAYOUT_COMMON, 21, 27] {
        assert!(discards_into_shader_use(&into(to, BARRIER_FLAG_DISCARD), written_layout(to)), "{to}");
    }
    for to in [LAYOUT_UNORDERED_ACCESS, 20, 26] {
        assert!(discards_into_shader_use(&into(to, BARRIER_FLAG_DISCARD), true), "{to}");
    }
    // Draws, clears, copies and resolves write what they take: no zeros.
    for to in [LAYOUT_RENDER_TARGET, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COPY_DEST, LAYOUT_RESOLVE_DEST, 23, 29] {
        assert!(!discards_into_shader_use(&into(to, BARRIER_FLAG_DISCARD), written_layout(to)), "{to}");
    }
    // No discard, not out of UNDEFINED, or into UNDEFINED: kept as stated.
    assert!(!discards_into_shader_use(&into(LAYOUT_SHADER_RESOURCE, 0), false));
    let from_read = Texture { layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE], flags: BARRIER_FLAG_DISCARD, ..transition(0, 0) };
    assert!(!discards_into_shader_use(&from_read, false));
    assert!(!discards_into_shader_use(&into(LAYOUT_UNDEFINED, BARRIER_FLAG_DISCARD), false));
}

#[test]
fn zero_boxes_cover_every_texel_once_within_the_zero_buffer() {
    // (height, depth, pitch): a 4K HDR target, a small volume, a tall
    // slice past the buffer, one row.
    for (height, depth, pitch) in [(2160, 1, 3840 * 8), (64, 32, 256), (8192, 2, 16384 * 16), (1, 1, 256)] {
        let mut covered = vec![0u32; (height * depth) as usize];
        for [y, z, h, d] in zero_boxes(height, depth, pitch) {
            assert!(h >= 1 && d >= 1 && y + h <= height && z + d <= depth);
            assert!(u64::from(h) * u64::from(d) * u64::from(pitch) <= ZERO_TEXELS);
            for zz in z..z + d {
                for yy in y..y + h {
                    covered[(zz * height + yy) as usize] += 1;
                }
            }
        }
        assert!(covered.iter().all(|&n| n == 1), "{height}x{depth}x{pitch}");
    }
}

#[test]
fn mixed_groups_keep_native_order_masks_and_transition_run_boundaries() {
    let a = transition(0, 0);
    let b = transition(1, 0);
    let g = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], access: [ACCESS_SHADER_RESOURCE; 2] };
    let mut pending = Batch::new(&[], &[a]);
    assert!(!pending.try_merge_mixed(&[g], &[], false));
    assert!(pending.try_merge_mixed(&[g], &[], true));
    assert!(pending.try_merge_mixed(&[g], &[], true));
    assert_eq!(pending.globals.as_slice(), [g]);
    assert_eq!(pending.prefix, 1);
    record_ordered(&pending.globals, &pending.textures, pending.prefix, |groups| {
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].Type, D3D12_BARRIER_TYPE_TEXTURE);
        assert_eq!(groups[1].Type, D3D12_BARRIER_TYPE_GLOBAL);
    });

    pending.clear();
    assert_eq!(pending.prefix, 0);
    assert!(pending.try_merge_mixed(&[], &[a], true));
    assert!(pending.try_merge_mixed(&[g], &[b], true));
    assert!(!pending.try_merge_mixed(&[g], &[], true), "cannot fold across a second transition");
    record_ordered(&pending.globals, &pending.textures, pending.prefix, |groups| {
        assert_eq!(groups.len(), 3);
        assert!(groups.iter().all(|group| group.NumBarriers == 1));
        assert_eq!(groups[1].Type, D3D12_BARRIER_TYPE_GLOBAL);
        // SAFETY: record_ordered borrows these native-layout arrays for the callback.
        assert_eq!(unsafe { *groups[1].Anonymous.pGlobalBarriers.cast::<Global>() }, g);
        for (group, expected) in [(&groups[0], a), (&groups[2], b)] {
            assert_eq!(group.Type, D3D12_BARRIER_TYPE_TEXTURE);
            // SAFETY: each texture group has exactly one live Texture.
            let entry = unsafe { *group.Anonymous.pTextureBarriers.cast::<Texture>() };
            assert_eq!((entry.sync, entry.access, entry.layout, entry.sub),
                (expected.sync, expected.access, expected.layout, expected.sub));
        }
    });
    let read_first = Texture { access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS], layout: [21, 20], ..a };
    let mut reverse = Batch::new(&[g], &[]);
    assert!(reverse.try_merge_mixed(&[], &[read_first], true));
    record_ordered(&reverse.globals, &reverse.textures, reverse.prefix, |groups| {
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].Type, D3D12_BARRIER_TYPE_GLOBAL);
        assert_eq!(groups[1].Type, D3D12_BARRIER_TYPE_TEXTURE);
    });
    assert!(!reverse.try_merge_mixed(&[g], &[], true));
    let input = [Batch::new(&[], &[a]), Batch::new(&[g], &[])];
    assert_eq!(folded(&input, true).len(), if mixed_barriers_enabled() { 1 } else { 2 });
    assert_eq!(folded(&input, false).len(), 2);
}

#[test]
fn mixed_groups_reject_raw_war_waw_and_unknown_access_in_texture_first_and_preserve_g_then_t() {
    let read = ACCESS_SHADER_RESOURCE;
    let write = ACCESS_UNORDERED_ACCESS;
    for first in [read, write, ACCESS_COMMON, ACCESS_NO_ACCESS, 0x4000_0000] {
        for second in [read, write, ACCESS_COMMON, ACCESS_NO_ACCESS, 0x4000_0000] {
            let mut t = transition(0, 0);
            let mut g = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [read; 2] };
            t.access[1] = first;
            g.access[0] = second;
            let mut pending = Batch::new(&[], &[t]);
            let merged = pending.try_merge_mixed(&[g], &[], true);
            assert_eq!(merged, first == read && second == read, "T->G {first:x} {second:x}");
            if !merged {
                assert_eq!(pending.prefix, 0);
                assert!(pending.globals.is_empty());
                assert!(!pending.textures.is_empty());
            }
        }
    }
    // Baseline G-then-T (e.g. UAV flush followed by RT->SRV transition)
    // must keep coalescing both when mixed=false (A/B parity) and mixed=true.
    for mixed in [false, true] {
        let g = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [write, read] };
        let mut t = transition(0, 0);
        t.access = [write, read];
        let mut pending = Batch::new(&[g], &[]);
        assert!(pending.try_merge_mixed(&[], &[t], mixed), "G->T parity mixed={mixed}");
        assert_eq!(pending.prefix, 0);
    }
}

#[test]
fn mixed_groups_respect_splits_discard_full_and_overlapping_layouts() {
    let a = transition(0, 0);
    let g = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [ACCESS_CONSTANT_BUFFER; 2] };
    for side in 0..2 {
        let mut split = g;
        split.sync[side] = SYNC_SPLIT;
        let mut no_access = g;
        no_access.access[side] = ACCESS_NO_ACCESS;
        for fence in [FULL, split, no_access] {
            assert!(!Batch::new(&[], &[a]).try_merge_mixed(&[fence], &[], true));
            assert!(!Batch::new(&[fence], &[]).try_merge_mixed(&[], &[a], true));
        }
        let mut undefined = a;
        undefined.layout[side] = LAYOUT_UNDEFINED;
        let mut inactive = a;
        inactive.access[side] = ACCESS_NO_ACCESS;
        for fence in [undefined, inactive, Texture { sync: split.sync, ..a }, Texture { flags: BARRIER_FLAG_DISCARD, ..a }] {
            assert!(!Batch::new(&[], &[fence]).try_merge_mixed(&[g], &[], true));
            assert!(!Batch::new(&[g], &[]).try_merge_mixed(&[], &[fence], true));
        }
    }
    let mut pending = Batch::new(&[], &[a]);
    for sub in [a.sub, WHOLE, [0, 2, 0, 1, 0, 1]] {
        assert!(!pending.try_merge_mixed(&[g], &[Texture { sub, layout: [21, 20], ..a }], true));
        assert!(pending.globals.is_empty() && pending.prefix == 0);
    }
    assert!(pending.try_merge_mixed(&[g], &[], true));
    assert!(!pending.try_merge_mixed(&[], &[a], true));
}

#[test]
fn coalesced_ranges_match_every_finalized_direct_and_compute_statement() {
    for compute in [false, true] {
        let mut read = Read::default();
        for mip in [1, 2] {
            let t = transition(mip, 1);
            let title = TextureRecord {
                sync: [SYNC_PIXEL_SHADING; 2], access: t.access, layout: t.layout, resource: 1,
                sub: t.sub, flags: 0, _pad: 0,
            };
            read.push_texture(0, t.resource, &title, false);
        }
        read.prepare_for_list(compute);
        let input: Vec<_> = read.textures.iter().map(|t| Batch::new(&[], std::slice::from_ref(t))).collect();
        let out = folded(&input, true);
        assert_eq!(out.len(), 1);
        let mut scratch = Vec::new();
        let runs = transition_runs(&out[0].textures, &mut scratch);
        assert_eq!(runs.len(), 1);
        assert_eq!(runs[0].layout, if compute { [26, 27] } else { [20, 21] });
        assert_eq!(runs[0].sync, if compute { [SYNC_COMPUTE_SHADING; 2] } else { [SYNC_PIXEL_SHADING; 2] });
        assert_eq!(runs[0].sub, [1, 2, 1, 1, 0, 1]);
        for sub in 0..8 {
            let published = read.statements().map(|(_, t, _)| (t.sub, t.layout[1]));
            let emitted = runs.iter().map(|t| (t.sub, t.layout[1]));
            assert_eq!(
                resolve_subresource_layout([4, 2, 1], LAYOUT_COMMON, published, sub),
                resolve_subresource_layout([4, 2, 1], LAYOUT_COMMON, emitted, sub),
            );
        }
    }
}

#[test]
fn other_queue_cannot_reach_names_only_the_layouts_of_one_queue_type() {
    // From a direct list: the compute queue cannot use targets, depth
    // writes, resolves, the shading rate or the direct queue's own.
    for layout in [2, 4, 9, 10, 11, 18, 19, 20, 21, 22, 23] {
        assert!(other_queue_cannot_reach(layout, false), "{layout}");
        // Each is one the compute sanitizer has no layout for (it takes
        // it to COMMON or to the compute queue's own).
        assert_ne!(compute_layout(layout), layout, "{layout}");
    }
    // The compute queue reaches the generic and its own layouts: the
    // bracket of a texture in one of them still orders the queues.
    for layout in [0, 1, 3, 6, 7, 8, 24, 25, 26, 27, 28, 29, LAYOUT_UNDEFINED] {
        assert!(!other_queue_cannot_reach(layout, false), "{layout}");
    }
    // Conservative: a depth read and the video and display layouts are not said.
    for layout in [5, 12, 13, 14, 15, 16, 17, 31] {
        assert!(!other_queue_cannot_reach(layout, false), "{layout}");
    }
    // From a compute list: the direct queue reaches everything but the
    // compute queue's own layouts.
    for layout in 0..=31 {
        assert_eq!(other_queue_cannot_reach(layout, true), (24..=29).contains(&layout), "{layout}");
    }
    assert!(!other_queue_cannot_reach(LAYOUT_UNDEFINED, true));
}

#[test]
fn copyback_limits_producer_access_without_shortening_sync() {
    for (layout, access) in [
        (LAYOUT_RENDER_TARGET, ACCESS_RENDER_TARGET),
        (LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
        (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS),
        (26, ACCESS_UNORDERED_ACCESS), (27, ACCESS_SHADER_RESOURCE), (29, ACCESS_COPY_DEST),
        (31, ACCESS_COMMON), (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS),
    ] {
        let [mut to, _] = bracket_range(std::ptr::dangling_mut(), FIRST, layout, ACCESS_COPY_SOURCE).unwrap();
        if layout != LAYOUT_UNDEFINED {
            to.access[0] = ACCESS_COMMON;
        }
        let mut sources = [to];
        prepare_copyback(&mut sources);
        assert!(same_texture_barrier(&sources[0], &Texture { access: [access, ACCESS_COPY_SOURCE], ..to }));
    }
}

#[test]
fn copyback_terminal_return_keeps_layout_and_does_not_block_following_stages() {
    let resource = std::ptr::dangling_mut();
    for layout in [LAYOUT_RENDER_TARGET, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, 26, 27, 29] {
        let [_, back] = bracket_range(resource, FIRST, layout, ACCESS_COPY_SOURCE).unwrap();
        let mut returns = [back];
        finish_copyback(&mut returns);
        let [t] = returns;
        assert_eq!(t.layout, [LAYOUT_COPY_SOURCE, layout]);
        assert_eq!(t.sub, FIRST);
        assert_eq!(t.sync, [SYNC_COPY, SYNC_NONE]);
        assert_eq!(t.access, [ACCESS_COPY_SOURCE, ACCESS_NO_ACCESS]);
        if layout >= 26 {
            let compute = sanitize_compute_texture(&t);
            assert_eq!(compute.sync, t.sync);
            assert_eq!(compute.access, t.access);
            assert_eq!(compute.layout, t.layout);
        }
    }
}

#[test]
fn copyback_barriers_use_one_call_and_only_copy_sources() {
    let sources = [1usize, 2].map(|id| copyback_source(id as *mut _));
    let textures = [transition(0, 0)];
    for (i, b) in sources.iter().enumerate() {
        assert_eq!(b.resource as usize, i + 1);
        assert_eq!(b.sync, [SYNC_ALL, SYNC_COPY]);
        assert_eq!(b.access, [ACCESS_COMMON, ACCESS_COPY_SOURCE]);
        assert_eq!((b.offset, b.size), (0, u64::MAX));
    }
    for n in 0..=1 {
        for m in 0..=2 {
            let mut called = false;
            copyback_groups(&textures[..n], &sources[..m], |groups| {
                called = true;
                assert_eq!(groups.len(), n + usize::from(m != 0));
                if n == 1 {
                    assert_eq!(groups[0].Type, D3D12_BARRIER_TYPE_TEXTURE);
                    assert_eq!(groups[0].NumBarriers, 1);
                }
                if m > 0 {
                    assert_eq!(groups[n].Type, D3D12_BARRIER_TYPE_BUFFER);
                    assert_eq!(groups[n].NumBarriers, m as u32);
                    // SAFETY: the group type selects the buffer member.
                    assert_eq!(unsafe { groups[n].Anonymous.pBufferBarriers }, sources.as_ptr().cast());
                }
            });
            assert_eq!(called, n + m != 0);
        }
    }
}

#[test]
fn copyback_policy_is_local_to_the_recording_and_restored_on_unwind() {
    assert!(COPYBACK.with_borrow(Option::is_none));
    let outer = copyback_scope(false, || {
        COPYBACK.with_borrow_mut(|c| c.as_mut().unwrap().unreached.push(11));
        assert!(std::panic::catch_unwind(|| copyback_scope(true, || panic!("cancelled"))).is_err());
        assert!(copyback_scope(true, || {}).is_empty());
    });
    assert_eq!(outer, [11]);
    assert!(COPYBACK.with_borrow(Option::is_none));
}

#[test]
fn copyback_brackets_only_the_read_flat_index_in_queue_specific_layouts() {
    let resource = std::ptr::without_provenance_mut(1);
    for layout in [18, 19, 22, 24, 25, 28] {
        assert!(bracket_range(resource, FIRST, layout, ACCESS_COPY_SOURCE).is_none());
    }
    for layout in [26, 27, 29] {
        let pair = bracket_range(resource, FIRST, layout, ACCESS_COPY_SOURCE).unwrap();
        let [to, back] = pair.map(|t| sanitize_compute_texture(&t));
        assert_eq!((to.sub, back.sub), (FIRST, FIRST));
        assert_eq!(to.layout, [layout, LAYOUT_COPY_SOURCE]);
        assert_eq!(back.layout, [LAYOUT_COPY_SOURCE, layout]);
    }
}

#[test]
fn first_subresource_range_names_one_flat_index() {
    // A flat index (NumMipLevels 0) of subresource 0, inside every shape
    // and covering nothing else.
    for shape in [[1, 1, 1], [12, 1, 1], [1, 6, 1], [10, 4, 2]] {
        let total = shape[0] * shape[1] * shape[2];
        assert!(subresource_in_range(shape, FIRST, 0));
        for sub in 1..total {
            assert!(!subresource_in_range(shape, FIRST, sub), "{shape:?} {sub}");
        }
    }
    assert!(subresources_overlap(FIRST, WHOLE));
    assert!(!subresources_overlap(FIRST, [1, 0, 0, 0, 0, 0]));
}

#[test]
fn only_discard_or_undefined_layout_invalidates_twin_contents_at_a_barrier() {
    let barrier = Texture {
        sync: [SYNC_ALL; 2],
        access: [ACCESS_COMMON; 2],
        layout: [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ],
        resource: std::ptr::null_mut(),
        sub: WHOLE,
        flags: 0,
    };
    assert!(!barrier.discards_contents());
    assert!(Texture { flags: BARRIER_FLAG_DISCARD, ..barrier }.discards_contents());
    assert!(Texture { layout: [LAYOUT_UNDEFINED, LAYOUT_COMMON], ..barrier }.discards_contents());
    assert!(Texture { layout: [LAYOUT_COMMON, LAYOUT_UNDEFINED], ..barrier }.discards_contents());
}

#[test]
fn twin_scoping_only_accepts_unambiguous_shader_uav_waits() {
    let mut r = TextureRecord {
        sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
        access: [ACCESS_UNORDERED_ACCESS; 2],
        layout: [LAYOUT_UNORDERED_ACCESS; 2],
        resource: 1, sub: WHOLE, flags: 0, _pad: 0,
    };
    assert!(pure_twin_wait(&r));
    for layout in [20, 26] {
        r.layout = [layout; 2];
        assert!(pure_twin_wait(&r));
        r.layout[1] = LAYOUT_UNORDERED_ACCESS;
        assert!(!pure_twin_wait(&r));
    }
    r.layout = [LAYOUT_UNORDERED_ACCESS; 2];
    for side in 0..2 {
        let sync = r.sync[side];
        for other in [SYNC_ALL, SYNC_SPLIT, SYNC_NONE, SYNC_COMPUTE_SHADING | SYNC_COPY] {
            r.sync[side] = other;
            assert!(!pure_twin_wait(&r));
        }
        r.sync[side] = sync;
        r.access[side] = ACCESS_COMMON;
        assert!(!pure_twin_wait(&r));
        r.access[side] = ACCESS_UNORDERED_ACCESS;
        r.layout[side] = LAYOUT_COMMON;
        assert!(!pure_twin_wait(&r));
        r.layout[side] = LAYOUT_UNORDERED_ACCESS;
    }
    r.flags = BARRIER_FLAG_DISCARD;
    assert!(!pure_twin_wait(&r));
}

fn depth_exit(resource: usize, layout: [u32; 2]) -> Texture {
    Texture {
        sync: [SYNC_ALL | SYNC_COPY, SYNC_DEPTH_STENCIL],
        access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
        layout,
        resource: std::ptr::without_provenance_mut(resource),
        sub: WHOLE,
        flags: 0,
    }
}

#[test]
fn automatic_exit_requires_a_known_after_scope() {
    let mut t = depth_exit(0x10, [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_READ]);
    t.sync = [SYNC_COPY, SYNC_DEPTH_STENCIL];
    t.access = [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_READ];
    assert!(automatic_plane_exit(&t));
    for (layout, access) in [
        (LAYOUT_DIRECT_GENERIC_READ, ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADER_RESOURCE),
        (21, ACCESS_SHADER_RESOURCE), (22, ACCESS_COPY_SOURCE), (LAYOUT_RESOLVE_SOURCE, ACCESS_RESOLVE_SOURCE),
    ] {
        let mut exit = Texture { layout: [LAYOUT_COMMON, layout], access: [ACCESS_COMMON, access],
            sync: [SYNC_ALL; 2], ..t };
        assert!(automatic_plane_exit(&exit));
        fold_plane_pass_exit(&mut exit, false);
        assert_eq!(exit.sync, [SYNC_ALL; 2]);
        assert_eq!(exit.layout, [LAYOUT_DEPTH_STENCIL_WRITE, layout]);
        assert_eq!(exit.access, [ACCESS_DEPTH_STENCIL_WRITE, access]);
    }
    for invalid in [
        Texture { access: [ACCESS_COMMON, ACCESS_UNORDERED_ACCESS], ..t },
        Texture { layout: [LAYOUT_COMMON; 2], ..t },
        Texture { sync: [SYNC_SPLIT, SYNC_DEPTH_STENCIL], ..t },
        Texture { flags: BARRIER_FLAG_DISCARD, ..t },
    ] {
        assert!(!automatic_plane_exit(&invalid));
    }
}

#[test]
fn plane_pass_exit_entry_takes_the_one_whole_barrier_from_common() {
    let depth = std::ptr::without_provenance_mut(0x10);
    let textures = [
        depth_exit(0x20, [LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE]),
        depth_exit(0x10, [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE]),
        depth_exit(0x30, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]),
    ];
    assert_eq!(plane_pass_exit_entry(&textures, depth), Some(1));
    // Every layout the title may take the texture to from UNORDERED_ACCESS.
    for to in [LAYOUT_DEPTH_STENCIL_READ, LAYOUT_GENERIC_READ, LAYOUT_COPY_SOURCE, LAYOUT_COMMON, 18, 20] {
        assert_eq!(plane_pass_exit_entry(&[depth_exit(0x10, [LAYOUT_COMMON, to])], depth), Some(0), "{to}");
    }
    // Not named: the pass ends in the common layout.
    assert_eq!(plane_pass_exit_entry(&textures[..1], depth), None);
    assert_eq!(plane_pass_exit_entry(&[], depth), None);
}

#[test]
fn plane_pass_exit_entry_refuses_what_the_pass_cannot_end_into() {
    let depth = std::ptr::without_provenance_mut(0x10);
    let exit = depth_exit(0x10, [LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE]);
    // Two barriers of the texture in the call (a chain, or planes apart).
    assert_eq!(plane_pass_exit_entry(&[exit, exit], depth), None);
    assert_eq!(plane_pass_exit_entry(&[exit, Texture { sub: [0, 1, 0, 1, 1, 1], ..exit }], depth), None);
    // A range: the pass's layout would not hold for the rest.
    assert_eq!(plane_pass_exit_entry(&[Texture { sub: [0, 1, 0, 1, 0, 1], ..exit }], depth), None);
    assert_eq!(plane_pass_exit_entry(&[Texture { sub: FIRST, ..exit }], depth), None);
    // Not from the common layout (not where the pass's barriers start).
    assert_eq!(
        plane_pass_exit_entry(&[depth_exit(0x10, [LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE])], depth),
        None
    );
    // Contents not kept, or a layout with none.
    assert_eq!(plane_pass_exit_entry(&[Texture { flags: BARRIER_FLAG_DISCARD, ..exit }], depth), None);
    assert_eq!(plane_pass_exit_entry(&[depth_exit(0x10, [LAYOUT_COMMON, LAYOUT_UNDEFINED])], depth), None);
    // Half of a split barrier: its other half states the title's layouts.
    assert_eq!(plane_pass_exit_entry(&[Texture { sync: [SYNC_SPLIT, SYNC_SPLIT], ..exit }], depth), None);
    assert_eq!(plane_pass_exit_entry(&[Texture { sync: [SYNC_ALL, SYNC_SPLIT], ..exit }], depth), None);
}

#[test]
fn fold_plane_pass_exit_starts_where_the_pass_ends_and_keeps_the_title_after() {
    let mut t = depth_exit(0x10, [LAYOUT_COMMON, LAYOUT_DIRECT_GENERIC_READ]);
    t.access[1] = ACCESS_SHADER_RESOURCE;
    t.sync[1] = SYNC_PIXEL_SHADING;
    let after = (t.sync[1], t.access[1], t.layout[1], t.sub, t.flags, t.resource);
    fold_plane_pass_exit(&mut t, true);
    // The before side of the pass's own exit barrier (`depth_written`).
    assert_eq!(t.sync[0], SYNC_DEPTH_STENCIL);
    assert_eq!(t.access[0], ACCESS_DEPTH_STENCIL_WRITE);
    assert_eq!(t.layout[0], LAYOUT_DEPTH_STENCIL_WRITE);
    assert_eq!((t.sync[1], t.access[1], t.layout[1], t.sub, t.flags, t.resource), after);
    // It no longer qualifies: a second pass in the call would not end into it.
    assert_eq!(plane_pass_exit_entry(&[t], t.resource), None);
}

#[test]
fn only_unchanged_read_layouts_without_flags_or_transfers_are_noops() {
    for layout in [1, 5, 6, 7, 9, 11, 19, 21, 22, 25, 27, 28] {
        assert!(is_noop_rar_texture(layout, layout, 0, false));
        assert!(!is_noop_rar_texture(layout, layout, 1, false));
        assert!(!is_noop_rar_texture(layout, layout, 0, true));
    }
    for layout in [0, 2, 3, 4, 8, 10, 18, 20, 23, 24, 26, 29, LAYOUT_UNDEFINED] {
        assert!(!is_noop_rar_texture(layout, layout, 0, false));
    }
    assert!(!is_noop_rar_texture(LAYOUT_GENERIC_READ, LAYOUT_COPY_SOURCE, 0, false));
}

#[test]
fn twin_barrier_actions_gates_global_and_discard() {
    // Non-UAV transitions on a depth texture never touch its colour twin.
    assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE, 0), (false, None));
    assert_eq!(twin_barrier_actions(LAYOUT_SHADER_RESOURCE, LAYOUT_DEPTH_STENCIL_WRITE, 0), (false, None));
    assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ, 0), (false, None));

    // Entering UNORDERED_ACCESS: global barrier + twin_in unless discarded or UNDEFINED.
    assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, 0), (true, Some(true)));
    assert_eq!(
        twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_UNORDERED_ACCESS, BARRIER_FLAG_DISCARD),
        (true, None)
    );
    assert_eq!(twin_barrier_actions(LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 0), (true, None));

    // Leaving UNORDERED_ACCESS: global barrier + twin_out unless discarded or UNDEFINED.
    assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, 0), (true, Some(false)));
    assert_eq!(
        twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_DEPTH_STENCIL_WRITE, BARRIER_FLAG_DISCARD),
        (true, None)
    );
    assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNDEFINED, 0), (true, None));

    // UAV -> UAV keeps global barrier without redundant copy; queue-specific
    // UAV layouts (20 = direct, 26 = compute) mirror generic UNORDERED_ACCESS.
    assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS, 0), (true, None));
    for uav in [20, 26] {
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, uav, 0), (true, Some(true)));
        assert_eq!(twin_barrier_actions(LAYOUT_DEPTH_STENCIL_WRITE, uav, BARRIER_FLAG_DISCARD), (true, None));
        assert_eq!(twin_barrier_actions(LAYOUT_UNDEFINED, uav, 0), (true, None));
        assert_eq!(twin_barrier_actions(uav, LAYOUT_SHADER_RESOURCE, 0), (true, Some(false)));
        assert_eq!(twin_barrier_actions(uav, LAYOUT_DEPTH_STENCIL_WRITE, 0), (true, Some(false)));
        assert_eq!(twin_barrier_actions(uav, LAYOUT_SHADER_RESOURCE, BARRIER_FLAG_DISCARD), (true, None));
        assert_eq!(twin_barrier_actions(uav, LAYOUT_UNDEFINED, 0), (true, None));
        assert_eq!(twin_barrier_actions(uav, LAYOUT_UNORDERED_ACCESS, 0), (true, None));
        assert_eq!(twin_barrier_actions(LAYOUT_UNORDERED_ACCESS, uav, 0), (true, None));
    }
    assert_eq!(twin_barrier_actions(20, 26, 0), (true, None));
}

#[test]
fn queue_specific_unordered_access_on_a_depth_texture_is_its_twins() {
    for uav in [20, 26] {
        assert_eq!(made_in(uav, true), made_in(LAYOUT_UNORDERED_ACCESS, true));
        assert_eq!(side(uav, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, true).0, LAYOUT_COMMON);
        assert_eq!(side(uav, ACCESS_UNORDERED_ACCESS, SYNC_COMPUTE_SHADING, false).0, uav);
    }
}

#[test]
fn prepare_flush_subsumes_covered_globals_and_keeps_textures() {
    let narrow = Global {
        sync: [SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING],
        access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
    };
    let draw = Global { sync: [SYNC_DRAW, SYNC_DRAW], access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE] };
    let split = Global {
        sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
    };
    let mut globals = vec![narrow, split, draw, narrow];
    let n = subsume_globals(&mut globals);
    globals.truncate(n);
    assert_eq!(globals, vec![split, draw]);

    let mut batch = Batch::default();
    assert!(!batch.prepare_flush());
    batch.globals = smallvec::smallvec![narrow, draw];
    batch.textures = smallvec::smallvec![whole(0x4000, [LAYOUT_UNORDERED_ACCESS, LAYOUT_RENDER_TARGET])];
    assert!(batch.prepare_flush());
    assert_eq!(batch.textures.len(), 1);
    if barrier_merge_enabled() {
        assert_eq!(batch.globals.as_slice(), vec![draw]);
    }
}

#[test]
fn full_wait_folding_keeps_batches_with_texture_transitions() {
    let texture = Texture {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [0, 1],
        resource: std::ptr::null_mut(),
        sub: WHOLE,
        flags: 0,
    };
    let batch = Batch::new(&[FULL], &[texture]);
    assert!(!batch.full());
    assert_eq!(batch.textures[0].layout, [0, 1]);
    assert_eq!(batch.textures[0].sub, WHOLE);
    assert!(Batch::new(&[FULL], &[]).full());
}

#[test]
fn runtime_switches_default_on_and_turn_off_only_by_name() {
    for on in [None, Some(""), Some("1"), Some("on"), Some("true"), Some("auto"), Some(" yes ")] {
        assert!(runtime_switch_on(on), "{on:?}");
    }
    for off in [Some("0"), Some("off"), Some("OFF"), Some("false"), Some("False"), Some(" no "), Some("0 ")] {
        assert!(!runtime_switch_on(off), "{off:?}");
    }
}

#[test]
fn s3_fast_clear_takes_only_a_rectangle_that_covers_the_whole_view() {
    // Exactly the view, and past it (D3D12 clips to the view).
    assert!(clear_rects_cover([[0, 0, 3840, 2160]], 3840, 2160));
    assert!(clear_rects_cover([[-8, -8, 4096, 4096]], 3840, 2160));
    // One covering rectangle among others.
    assert!(clear_rects_cover([[0, 0, 16, 16], [0, 0, 3840, 2160]], 3840, 2160));
    // Short by one texel on any side, or offset: rectangles kept.
    for r in [[1, 0, 3840, 2160], [0, 1, 3840, 2160], [0, 0, 3839, 2160], [0, 0, 3840, 2159]] {
        assert!(!clear_rects_cover([r], 3840, 2160), "{r:?}");
    }
    // Two halves cover the view together, but a union is not proved.
    assert!(!clear_rects_cover([[0, 0, 1920, 2160], [1920, 0, 3840, 2160]], 3840, 2160));
    // No rectangles, empty or inverted ones, or a view with no extent.
    assert!(!clear_rects_cover([], 3840, 2160));
    assert!(!clear_rects_cover([[0, 0, 0, 0], [3840, 2160, 0, 0]], 3840, 2160));
    assert!(!clear_rects_cover([[0, 0, 1, 1]], 0, 1));
    assert!(!clear_rects_cover([[0, 0, 1, 1]], 1, 0));
    // A width past i32 can never be covered by an i32 rectangle.
    assert!(!clear_rects_cover([[0, 0, i32::MAX, i32::MAX]], u64::from(u32::MAX) + 1, 1));
}

#[test]
fn s3_view_extent_follows_the_views_mip_and_stops_past_the_last() {
    assert_eq!(mip_extent(3840, 2160, 12, 0), Some((3840, 2160)));
    assert_eq!(mip_extent(3840, 2160, 12, 1), Some((1920, 1080)));
    assert_eq!(mip_extent(3840, 2160, 12, 11), Some((1, 1)));
    assert_eq!(mip_extent(3840, 2160, 12, 12), None);
    assert_eq!(mip_extent(3840, 1, 12, 3), Some((480, 1)));
    // MipLevels 0 in a description read back still has mip zero.
    assert_eq!(mip_extent(64, 64, 0, 0), Some((64, 64)));
    assert_eq!(mip_extent(64, 64, u16::MAX, 64), None);
    // A half-size mip's rectangle never clears the full-size view.
    let (w, h) = mip_extent(3840, 2160, 12, 1).unwrap();
    assert!(clear_rects_cover([[0, 0, 1920, 1080]], w, h));
    assert!(!clear_rects_cover([[0, 0, 1920, 1080]], 3840, 2160));
}

fn global(sync: u32, access: u32) -> Global {
    Global { sync: [sync; 2], access: [access; 2] }
}

fn whole(resource: usize, layout: [u32; 2]) -> Texture {
    Texture {
        sync: [SYNC_ALL_SHADING; 2],
        access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        layout,
        resource: resource as *mut core::ffi::c_void,
        sub: WHOLE,
        flags: 0,
    }
}

/// A same-layout shader-resource barrier of `resource`, pixel shading
/// to `after`.
fn read_barrier(resource: usize, after: u32) -> Texture {
    Texture {
        sync: [SYNC_PIXEL_SHADING, after],
        access: [ACCESS_SHADER_RESOURCE; 2],
        layout: [LAYOUT_SHADER_RESOURCE; 2],
        resource: resource as *mut core::ffi::c_void,
        sub: WHOLE,
        flags: 0,
    }
}

#[test]
fn only_the_adjacent_global_can_cover_plain_uav_waits() {
    let g = global(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    let t = Texture { access: g.access, layout: [LAYOUT_UNORDERED_ACCESS; 2], ..transition(0, 0) };
    let pixel = Texture { sync: [SYNC_PIXEL_SHADING; 2], ..t };
    assert!(after_global_uav(UAV_GLOBAL, &[t, pixel]).is_empty());
    assert_eq!(after_global_uav(g, &[t, pixel, t]).len(), 2);
    for layout in [20, 26] {
        assert!(after_global_uav(g, &[Texture { layout: [layout; 2], ..t }]).is_empty());
    }
    for first in [
        transition(0, 0), Texture { flags: 1, ..t }, Texture { layout: [LAYOUT_COMMON; 2], ..t },
        Texture { sync: [SYNC_SPLIT, SYNC_COMPUTE_SHADING], ..t },
        Texture { sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], ..t },
        Texture { access: [ACCESS_COMMON; 2], ..t },
    ] {
        assert_eq!(after_global_uav(g, &[first, t]).len(), 2);
    }
    for other in [FULL, Global { sync: [SYNC_SPLIT; 2], ..g }, Global { sync: [SYNC_NONE; 2], ..g }] {
        assert_eq!(after_global_uav(other, &[t]).len(), 1);
    }
}

#[test]
fn mixed_repeats_need_full_scope_range_and_chain_coverage() {
    let g = global(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    let a = Texture { access: g.access, layout: [20; 2], sub: [1, 3, 2, 2, 0, 1], ..transition(1, 2) };
    let sub = Texture { sub: [2, 2, 3, 1, 0, 1], ..a };
    let mut batch = Batch::new(&[g], &[a]);
    assert!(batch.merge(&[g], &[sub], true, false, true));
    assert_eq!((batch.globals.len(), batch.textures.len()), (1, 1));
    assert!(!batch.merge(&[UAV_GLOBAL], &[sub], true, false, true));
    assert!(!batch.merge(&[g], &[sub], false, false, true));
    assert!(!batch.merge(&[g], &[sub], true, false, false));
    for range in [[2, 3, 3, 1, 0, 1], [2, 2, 3, 2, 0, 1], [2, 1, 3, 1, 0, 2], WHOLE, FIRST] {
        assert!(!batch.merge(&[g], &[Texture { sub: range, ..a }], true, false, true));
    }
    assert!(!range_contains([1, u32::MAX, 1, 1, 0, 1], [1, 1, 1, 1, 0, 1]));
    let chain = read_barrier(2, SYNC_COMPUTE_SHADING);
    let mut chained = Batch::new(&[g], &[a, chain]);
    assert!(!chained.merge(&[g], &[sub], true, false, true));
    assert_eq!((chained.globals.len(), chained.textures.len()), (1, 2));
}

#[test]
fn repeat_barriers_join_the_pending_batch_left_out() {
    let a = read_barrier(1, SYNC_PIXEL_SHADING);
    let mut off = Batch::new(&[], &[a]);
    assert!(!off.try_merge_repeats(&[], &[a], false), "off: the overlap keeps two calls");
    let mut batch = Batch::new(&[], &[a]);
    assert!(batch.try_merge_repeats(&[], &[a], true));
    assert_eq!(batch.textures.len(), 1);
    // One subresource of a texture the batch holds whole.
    let one = Texture { sub: [3, 0, 0, 0, 0, 0], ..a };
    assert!(batch.try_merge_repeats(&[], &[one], true));
    assert_eq!(batch.textures.len(), 1);
    // Entries naming other textures join as before; the repeat does not.
    let other = read_barrier(2, SYNC_COMPUTE_SHADING);
    assert!(batch.try_merge_repeats(&[], &[other, a], true));
    assert_eq!(batch.textures.len(), 2);
    assert!(batch.textures[1].resource == other.resource);
}

#[test]
fn repeat_barriers_never_drop_transitions_scopes_or_boundaries() {
    let a = read_barrier(1, SYNC_PIXEL_SHADING);
    let refused = |pending: &[Texture], incoming: &[Texture], globals: &[Global]| {
        let mut batch = Batch::new(&[], pending);
        let before = batch.textures.len();
        let joined = batch.try_merge_repeats(globals, incoming, true);
        assert_eq!(batch.textures.len(), before, "a refused merge leaves the batch intact");
        !joined
    };
    // A pending transition of the range.
    let into = Texture { layout: [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE], ..a };
    assert!(refused(&[into], &[a], &[]));
    // The incoming entry changes the layout, even repeating exactly.
    assert!(refused(&[into], &[into], &[]));
    // A different scope or access on either side.
    assert!(refused(&[a], &[Texture { sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], ..a }], &[]));
    assert!(refused(&[a], &[Texture { access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS], ..a }], &[]));
    // Discards stay ordering boundaries.
    assert!(refused(&[a], &[Texture { flags: BARRIER_FLAG_DISCARD, ..a }], &[]));
    // Only a pending subresource named, the whole texture incoming.
    assert!(refused(&[Texture { sub: [3, 0, 0, 0, 0, 0], ..a }], &[a], &[]));
    // A call with globals keeps its own place.
    assert!(refused(&[a], &[a], &[global(SYNC_PIXEL_SHADING, ACCESS_SHADER_RESOURCE)]));
}

#[test]
fn repeat_barriers_keep_chains_through_barriers_between() {
    let a = read_barrier(1, SYNC_PIXEL_SHADING);
    // A barrier between `a` and its repeat whose SyncAfter reaches the
    // repeat's SyncBefore would chain the repeat behind it: kept.
    for after in [SYNC_PIXEL_SHADING, SYNC_ALL, SYNC_DRAW, SYNC_ALL_SHADING] {
        let chain = read_barrier(2, after);
        let chain = Texture { sync: [SYNC_COMPUTE_SHADING, after], ..chain };
        let mut batch = Batch::new(&[], &[a, chain]);
        assert!(!batch.try_merge_repeats(&[], &[a], true), "{after:#x}");
        // Ahead of the repeat in its own call as well.
        let mut batch = Batch::new(&[], &[a]);
        assert!(!batch.try_merge_repeats(&[], &[chain, a], true), "{after:#x}");
    }
    // A barrier between that reaches no stage the repeat waits for.
    let apart = Texture { sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING], ..read_barrier(2, 0) };
    let mut batch = Batch::new(&[], &[a, apart]);
    assert!(batch.try_merge_repeats(&[], &[a], true));
    assert_eq!(batch.textures.len(), 2);
    // One of the repeat's own barrier on another texture chains nothing new.
    let twin = read_barrier(3, SYNC_PIXEL_SHADING);
    let mut batch = Batch::new(&[], &[a, twin]);
    assert!(batch.try_merge_repeats(&[], &[a], true));
    assert_eq!(batch.textures.len(), 2);
    // A global group stands between a texture prefix and the repeat.
    let mut batch = Batch::new(&[], &[a]);
    batch.globals = smallvec::smallvec![global(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS)];
    batch.prefix = 1;
    assert!(!batch.try_merge_repeats(&[], &[a], true));
    // Behind the globals, as the repeat would stand: joined.
    batch.prefix = 0;
    assert!(batch.try_merge_repeats(&[], &[a], true));
    assert_eq!(batch.textures.len(), 1);
}

#[test]
fn sync_chaining_is_conservative_for_aggregates() {
    assert!(sync_may_chain(SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING));
    assert!(!sync_may_chain(SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING));
    assert!(!sync_may_chain(SYNC_NONE, SYNC_ALL));
    for aggregate in [SYNC_ALL, SYNC_DRAW, SYNC_ALL_SHADING, 0x2000] {
        assert!(sync_may_chain(aggregate, SYNC_COPY));
        assert!(sync_may_chain(SYNC_COPY, aggregate));
    }
}

#[test]
fn list_start_dedup_joins_calls_whose_globals_the_pending_ones_cover() {
    let wide = global(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE);
    let narrow = global(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    let (a, b) = (whole(0x1000, [3, 6]), whole(0x2000, [3, 6]));
    // Off: a call with a global never joins a batch holding textures.
    let mut pending = Batch::new(&[wide], &[a]);
    assert!(!pending.try_merge_with(&[narrow], &[b], false));
    assert_eq!((pending.globals.len(), pending.textures.len()), (1, 1));
    // On: the covered global is left out, the texture joins, in order.
    assert!(pending.try_merge_with(&[narrow], &[b], true));
    assert_eq!(pending.globals.as_slice(), [wide]);
    assert_eq!(pending.textures.len(), 2);
    assert_eq!(pending.textures[1].resource, b.resource);
    // The same global again with no texture adds nothing.
    assert!(pending.try_merge_with(&[wide], &[], true));
    assert_eq!((pending.globals.len(), pending.textures.len()), (1, 2));
}

#[test]
fn list_start_dedup_never_moves_an_uncovered_or_boundary_global_ahead_of_a_transition() {
    let narrow = global(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    let wide = global(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE);
    let a = whole(0x1000, [3, 6]);
    let fresh = |g: &[Global]| Batch::new(g, &[a]);
    // A wider global than the pending one: not covered.
    assert!(!fresh(&[narrow]).try_merge_with(&[wide], &[], true));
    // Another stage: not covered.
    assert!(!fresh(&[narrow]).try_merge_with(&[global(SYNC_PIXEL_SHADING, ACCESS_UNORDERED_ACCESS)], &[], true));
    // One of two incoming globals uncovered: the call stays apart.
    assert!(!fresh(&[wide]).try_merge_with(&[narrow, global(SYNC_COPY, ACCESS_COPY_DEST)], &[], true));
    // FULL, split halves and NO_ACCESS are boundaries on either side.
    assert!(!fresh(&[FULL]).try_merge_with(&[narrow], &[], true));
    assert!(!fresh(&[wide]).try_merge_with(&[FULL], &[], true));
    let split = Global { sync: [SYNC_COMPUTE_SHADING | SYNC_SPLIT, SYNC_COMPUTE_SHADING], ..narrow };
    assert!(!fresh(&[wide]).try_merge_with(&[split], &[], true));
    let none = Global { access: [ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS], ..narrow };
    assert!(!fresh(&[wide]).try_merge_with(&[none], &[], true));
    // A covered global whose texture overlaps a pending transition, or
    // is a boundary itself (discard), keeps both calls apart.
    let chained = Texture { layout: [6, 3], ..a };
    assert!(!fresh(&[wide]).try_merge_with(&[narrow], &[chained], true));
    let discard = Texture { flags: BARRIER_FLAG_DISCARD, ..whole(0x3000, [3, 6]) };
    assert!(!fresh(&[wide]).try_merge_with(&[narrow], &[discard], true));
    // A pending batch of globals alone still merges as before.
    let mut globals_only = Batch::new(&[wide], &[]);
    assert!(globals_only.try_merge_with(&[narrow], &[a], true));
    assert_eq!(globals_only.globals.as_slice(), [wide]);
}

#[test]
fn list_start_dedup_never_drops_a_global_that_chains_a_pending_transition() {
    // Pending: a wide global, then a render target taken to be read by
    // pixel shaders. The title's next call waits on pixel shading for
    // compute: it chains the target's writes to compute through the
    // transition. The pending global stands ahead of the transition and
    // chains nothing of it, so the call is kept apart.
    let wide = global(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE);
    let target = Texture {
        sync: [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
        access: [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
        ..whole(0x1000, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE])
    };
    let chain = Global { sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_SHADER_RESOURCE; 2] };
    assert!(globals_subsumed(&[wide], &[chain]), "covered: only the chain keeps it");
    assert!(transition_chains_global(&target, &chain));
    let mut pending = Batch::new(&[wide], &[target]);
    assert!(!pending.try_merge_with(&[chain], &[], true));
    assert_eq!((pending.globals.len(), pending.textures.len()), (1, 1), "a failed merge leaves the batch intact");
    // The same global where the transition's own SyncAfter already
    // holds compute: the work behind waits for the transition itself.
    let held = Texture { sync: [SYNC_RENDER_TARGET, SYNC_ALL_SHADING], ..target };
    assert!(!transition_chains_global(&held, &chain));
    assert!(Batch::new(&[wide], &[held]).try_merge_with(&[chain], &[], true));
    // A transition whose SyncAfter cannot reach the global's SyncBefore.
    let copied = Texture { sync: [SYNC_RENDER_TARGET, SYNC_COPY], ..target };
    assert!(!transition_chains_global(&copied, &chain));
    assert!(Batch::new(&[wide], &[copied]).try_merge_with(&[chain], &[], true));
    // Transitions ahead of the pending globals (T,G) are chained by
    // those globals themselves: the covered call joins.
    let mut prefixed = Batch::new(&[], &[target]);
    prefixed.globals = smallvec::smallvec![wide];
    prefixed.prefix = 1;
    assert!(prefixed.try_merge_with(&[chain], &[], true));
    assert_eq!(prefixed.globals.as_slice(), [wide]);
}

#[test]
fn list_start_dedup_keeps_a_twin_call_apart_from_a_global_chained_behind_it() {
    // A queued twin call (the depth texture into the twin's layout,
    // compute after) then a title wait from compute to pixel shading:
    // the wait chains the twin entry's work to the pixel shaders.
    let (shaders, depth) = twin_in_call(0x5000);
    let wide = global(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE);
    let mut pending = Batch::default();
    assert!(pending.try_merge_with(&[wide], &[], true));
    assert!(pending.try_merge_with(&[shaders], &[depth], true));
    let to_pixels = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    assert!(!pending.try_merge_with(&[to_pixels], &[], true));
    // A compute-to-compute wait is held by the entry's own SyncAfter.
    let in_compute = global(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    assert!(pending.try_merge_with(&[in_compute], &[], true));
}

#[test]
fn list_start_dedup_subsumption_matches_the_spec_coverage_rules() {
    let uav = global(SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS);
    // ALL_SHADING supersedes compute shading; COMMON access covers a specific one.
    assert!(globals_subsumed(&[global(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS)], &[uav]));
    assert!(globals_subsumed(&[global(SYNC_COMPUTE_SHADING, ACCESS_COMMON)], &[uav]));
    // A specific access never covers COMMON.
    assert!(!globals_subsumed(&[uav], &[global(SYNC_COMPUTE_SHADING, ACCESS_COMMON)]));
    // Nothing incoming proves nothing; nothing pending covers nothing.
    assert!(!globals_subsumed(&[uav], &[]));
    assert!(!globals_subsumed(&[], &[uav]));
    // The legacy UAV wait's global is one D3D12 takes, covers itself,
    // and is no boundary.
    assert!(UAV_GLOBAL.global_takes());
    assert!(globals_subsumed(&[UAV_GLOBAL], &[UAV_GLOBAL, uav]));
    assert!(!ordering_boundary(&[UAV_GLOBAL], &[]));
}

#[test]
fn expand_sync_covers_draw_and_all_shading_aggregates() {
    // Spec aggregates: DRAW = INDEX_INPUT|VERTEX|PIXEL|DEPTH_STENCIL|RENDER_TARGET,
    // ALL_SHADING = VERTEX|PIXEL|COMPUTE (constituent bits checked individually).
    let draw = expand_sync(SYNC_DRAW);
    for bit in [SYNC_INDEX_INPUT, SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING, SYNC_DEPTH_STENCIL, SYNC_RENDER_TARGET] {
        assert_ne!(draw & bit, 0, "DRAW must supersede {bit:#x}");
    }
    assert_eq!(draw & SYNC_COMPUTE_SHADING, 0, "DRAW must not claim compute shading");
    let shading = expand_sync(SYNC_ALL_SHADING);
    for bit in [SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING] {
        assert_ne!(shading & bit, 0, "ALL_SHADING must supersede {bit:#x}");
    }
    assert_eq!(shading & SYNC_DEPTH_STENCIL, 0, "ALL_SHADING must not claim depth-stencil");
    // Non-aggregates pass through, and SPLIT is preserved.
    assert_eq!(expand_sync(SYNC_COPY), SYNC_COPY);
    assert_ne!(expand_sync(SYNC_SPLIT | SYNC_COMPUTE_SHADING) & SYNC_SPLIT, 0);
}

#[test]
fn sync_and_access_covers_are_conservative() {
    assert!(sync_covers(SYNC_ALL, SYNC_COPY));
    assert!(sync_covers(SYNC_DRAW, SYNC_VERTEX_SHADING));
    assert!(sync_covers(SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING));
    assert!(sync_covers(SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING));
    assert!(!sync_covers(SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING));
    assert!(!sync_covers(SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING, SYNC_ALL_SHADING));
    // COMMON is a wildcard for specific accesses, never for NO_ACCESS.
    assert!(access_covers(ACCESS_COMMON, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE));
    assert!(access_covers(ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE));
    assert!(!access_covers(ACCESS_COMMON, ACCESS_NO_ACCESS));
    assert!(!access_covers(ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS));
    assert!(access_covers(ACCESS_NO_ACCESS, ACCESS_NO_ACCESS));
    assert!(!access_covers(ACCESS_NO_ACCESS, ACCESS_UNORDERED_ACCESS));
    assert!(!access_covers(ACCESS_SHADER_RESOURCE, ACCESS_COMMON));
    assert!(access_covers(ACCESS_COMMON, ACCESS_COMMON));
    // NO_ACCESS never merges; COMMON absorbs a specific access.
    assert_eq!(merge_access(ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE), None);
    assert_eq!(merge_access(ACCESS_SHADER_RESOURCE, ACCESS_NO_ACCESS), None);
    assert_eq!(merge_access(ACCESS_COMMON, ACCESS_SHADER_RESOURCE), Some(ACCESS_COMMON));
    assert_eq!(
        merge_access(ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE),
        Some(ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE)
    );
}

#[test]
fn in_place_global_compaction_matches_a_separate_output_buffer() {
    fn reference(input: &[Global]) -> Vec<Global> {
        if input.contains(&FULL) {
            return std::iter::once(FULL).chain(input.iter().copied().filter(|&g| has_split(g))).collect();
        }
        let mut merged = Vec::<Global>::new();
        for &g in input {
            if has_split(g) || !merged.iter_mut().any(|prev| {
                if has_split(*prev) || prev.sync != g.sync {
                    return false;
                }
                let (Some(a), Some(b)) = (merge_access(prev.access[0], g.access[0]), merge_access(prev.access[1], g.access[1]))
                    else { return false };
                let candidate = Global { sync: g.sync, access: [a, b] };
                if !candidate.global_takes() {
                    return false;
                }
                *prev = candidate;
                true
            }) {
                merged.push(g);
            }
        }
        let covers = |a: Global, b: Global| (0..2).all(|i| {
            sync_covers(a.sync[i], b.sync[i]) && access_covers(a.access[i], b.access[i])
        });
        merged.iter().enumerate().filter_map(|(i, &g)| {
            let remove = !has_split(g) && merged.iter().enumerate().any(|(j, &other)| {
                i != j && !has_split(other) && covers(other, g) && (j < i || !covers(g, other))
            });
            (!remove).then_some(g)
        }).collect()
    }
    let sync = [SYNC_ALL, SYNC_DRAW, SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING, SYNC_SPLIT, SYNC_NONE];
    let access = [ACCESS_COMMON, ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS,
        ACCESS_COPY_SOURCE, ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE];
    let mut seed = 77u32;
    let mut pick = |table: &[u32]| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        table[(seed >> 16) as usize % table.len()]
    };
    for i in 0..1024 {
        let mut input = Vec::new();
        for j in 0..i % 42 {
            let entry = Global { sync: [pick(&sync), pick(&sync)], access: [pick(&access), pick(&access)] };
            input.push(entry);
            if j % 3 == 0 {
                input.push(entry);
            }
        }
        let expected = reference(&input);
        dedup_globals_with(&mut input, true);
        assert_eq!(input, expected);
    }
}

#[test]
fn dedup_globals_merges_same_sync_and_prunes_subsumed_safely() {
    // Ported from OceanDrive 58d4718b8b.
    let g1 = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let g2 = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE] };
    let g3 = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let no_acc = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE] };
    let incompatible = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE] };

    // Same-sync compatible accesses merge into one barrier.
    let mut mergeable = vec![g1, g2];
    dedup_globals_with(&mut mergeable, true);
    assert_eq!(
        mergeable,
        vec![Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE],
        }]
    );

    // `ACCESS_NO_ACCESS` and layout-incompatible pairs are preserved separately:
    // the merged candidate would fail `global_takes()`, and nothing covers either.
    let mut preserve = vec![g1, no_acc, incompatible];
    dedup_globals_with(&mut preserve, true);
    assert_eq!(preserve, vec![g1, no_acc, incompatible]);

    // Broader aggregate sync + same access subsumes the narrower entry.
    let mut subsumed = vec![g1, g3];
    dedup_globals_with(&mut subsumed, true);
    assert_eq!(subsumed, vec![g3]);
}

#[test]
fn dedup_globals_subsumes_via_aggregates_and_common() {
    // DRAW covers a vertex/pixel entry on both slots (different syncs: no merge).
    let narrow = Global { sync: [SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING], access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE] };
    let draw = Global { sync: [SYNC_DRAW, SYNC_DRAW], access: [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE] };
    let mut via_draw = vec![narrow, draw];
    dedup_globals_with(&mut via_draw, true);
    assert_eq!(via_draw, vec![draw]);

    // ACCESS_COMMON on the covering entry subsumes a specific access.
    let specific = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let common = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_COMMON, ACCESS_COMMON] };
    let mut via_common = vec![specific, common];
    dedup_globals_with(&mut via_common, true);
    assert_eq!(via_common, vec![common]);

    // The wider sync alone cannot cover COMMON with a specific access.
    let shading = Global { sync: [SYNC_ALL_SHADING; 2], access: [ACCESS_SHADER_RESOURCE; 2] };
    let compute = Global { sync: [SYNC_COMPUTE_SHADING; 2], access: [ACCESS_COMMON; 2] };
    for order in [[shading, compute], [compute, shading]] {
        let mut kept = order.to_vec();
        dedup_globals_with(&mut kept, true);
        assert_eq!(kept, order);
    }

    // Coverage must hold on BOTH sync and BOTH access slots: a broader
    // SyncBefore alone does not drop the narrower entry.
    let half = Global { sync: [SYNC_ALL_SHADING, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] };
    let mut not_covered = vec![specific, half];
    dedup_globals_with(&mut not_covered, true);
    assert_eq!(not_covered, vec![specific, half]);
}

#[test]
fn dedup_globals_preserves_no_access_and_split_entries() {
    // A COMMON-access entry must not subsume a NO_ACCESS entry.
    let no_acc = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE] };
    let common = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_SHADER_RESOURCE] };
    let mut keep_no_access = vec![no_acc, common];
    dedup_globals_with(&mut keep_no_access, true);
    assert_eq!(keep_no_access, vec![no_acc, common]);

    // Split halves are never merged (identical sync, unionable accesses)
    // and never dropped, even beside a broader non-split entry; a split
    // entry is also never a coverer for a narrower non-split entry.
    let split_a = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let split_b = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE] };
    let broad = Global { sync: [SYNC_ALL_SHADING, SYNC_ALL_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let narrow = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let mut splits = vec![split_a, split_b];
    dedup_globals_with(&mut splits, true);
    assert_eq!(splits, vec![split_a, split_b]);
    let mut split_beside_broad = vec![split_a, broad];
    dedup_globals_with(&mut split_beside_broad, true);
    assert_eq!(split_beside_broad, vec![split_a, broad]);
    let mut split_not_coverer = vec![narrow, split_a];
    dedup_globals_with(&mut split_not_coverer, true);
    assert_eq!(split_not_coverer, vec![narrow, split_a]);
    // FULL collapses non-split entries but keeps split halves.
    let mut full_with_split = vec![narrow, FULL, split_a];
    dedup_globals_with(&mut full_with_split, true);
    assert_eq!(full_with_split, vec![FULL, split_a]);
}

#[test]
fn barrier_merge_kill_switch_disables_merge_and_subsumption() {
    assert!(barrier_merge_setting(None));
    assert!(barrier_merge_setting(Some("1")));
    assert!(barrier_merge_setting(Some("")));
    assert!(!barrier_merge_setting(Some("0")));
    assert!(!barrier_merge_setting(Some(" 0 ")));

    let g1 = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let g2 = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_SHADER_RESOURCE, ACCESS_COPY_SOURCE] };
    // Off: the mergeable pair survives untouched (exact dedup only).
    let mut off = vec![g1, g2, g1];
    dedup_globals_with(&mut off, false);
    assert_eq!(off, vec![g1, g2]);
    // Off: FULL still collapses non-split entries but keeps split halves.
    let split = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let mut off_full = vec![g1, FULL, g2, split];
    dedup_globals_with(&mut off_full, false);
    assert_eq!(off_full, vec![FULL, split]);
}

#[test]
fn window_mask_wait_covers_the_argument_fetch_and_shader_reads() {
    use windows::Win32::Graphics::Direct3D12::*;
    let g = Wait::WindowMask.global();
    assert!(g.orders_indirect());
    assert!(g.global_takes());
    let indirect_and_shaders = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0 | D3D12_BARRIER_SYNC_ALL_SHADING.0;
    assert_eq!(g.sync, [D3D12_BARRIER_SYNC_COMPUTE_SHADING.0 as u32, indirect_and_shaders as u32]);
    let reads = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0 | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0;
    assert_eq!(g.access, [D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 as u32, reads as u32]);
}

#[test]
fn s3_clear_formats_and_taken_classification() {
    use windows::Win32::Graphics::Direct3D12::*;
    assert_eq!(clear_format(27), Some(28));
    assert_eq!(clear_format(90), Some(87));
    assert_eq!(clear_format(19), None);
    assert_eq!(clear_format(70), None);
    assert_eq!(clear_format_from_clear_value(28), Some(28));
    assert_eq!(clear_format_from_clear_value(27), None);
    assert_eq!(clear_format_from_clear_value(20), None);
    assert_eq!(clear_format_from_clear_value(71), None);

    let rt = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let ds = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE], BARRIER_FLAG_DISCARD, rt, 28, 1, false), Some(Taken::Cleared));
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE], BARRIER_FLAG_DISCARD, rt | uav, 28, 1, true), Some(Taken::Copied));
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE], BARRIER_FLAG_DISCARD, rt, 28, 1, true), Some(Taken::Other));
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE], BARRIER_FLAG_DISCARD, uav, 28, 1, false), Some(Taken::Copied));
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS], BARRIER_FLAG_DISCARD, rt | uav, 28, 1, false), Some(Taken::Cleared));
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET], BARRIER_FLAG_DISCARD, rt, 28, 1, false), Some(Taken::Written));
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE], 0, rt, 28, 1, false), Some(Taken::Kept));
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE], BARRIER_FLAG_DISCARD, rt, 28, 4, false), Some(Taken::Samples));
    assert_eq!(taken([LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE], BARRIER_FLAG_DISCARD, ds | rt, 28, 1, false), Some(Taken::Other));
    assert_eq!(taken([LAYOUT_COMMON, LAYOUT_SHADER_RESOURCE], BARRIER_FLAG_DISCARD, rt, 28, 1, false), None);
}

#[test]
fn s3_zeroed_and_copied_batches_handle_flush_splits_and_compute() {
    let rt_use = Texture {
        sync: [SYNC_NONE, SYNC_NONE],
        access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
        layout: [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
        resource: 0x10 as *mut _,
        sub: WHOLE,
        flags: BARRIER_FLAG_DISCARD,
    };
    let mut scratch = BatchScratch::new();
    zeroed_batch(&[rt_use], &[0], &[], true, &mut scratch);
    assert_eq!(scratch.cleared, [0]);
    assert!(scratch.needs_rt_flush);
    assert_eq!(scratch.first[0].sync, [SYNC_ALL, SYNC_RENDER_TARGET]);
    assert_eq!(scratch.first[0].access, [ACCESS_NO_ACCESS, ACCESS_RENDER_TARGET]);
    assert_eq!(scratch.first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
    assert_eq!(scratch.then[0].sync, [SYNC_RENDER_TARGET, SYNC_ALL]);
    assert_eq!(scratch.then[0].access, [ACCESS_RENDER_TARGET, ACCESS_COMMON]);
    assert_eq!(scratch.then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);

    let mut kept = vec![];
    ensure_rt_clear_flush(&mut kept);
    assert_eq!(kept, [FLUSH_FOR_RT_CLEAR]);
    ensure_rt_clear_flush(&mut kept);
    assert_eq!(kept, [FLUSH_FOR_RT_CLEAR]);

    // Split barriers and chains ending in UNDEFINED are skipped.
    let split = Texture { sync: [SYNC_COMPUTE_SHADING, SYNC_SPLIT], ..rt_use };
    zeroed_batch(&[split], &[0], &[], true, &mut scratch);
    assert!(scratch.cleared.is_empty());
    let to_undef = Texture { layout: [LAYOUT_UNDEFINED, LAYOUT_UNDEFINED], ..rt_use };
    assert_eq!(chain_end(&[to_undef], 0), None);

    // Compute zero-copies keep universal SHADER_RESOURCE and sanitize DIRECT_QUEUE_SHADER_RESOURCE.
    copied_batch(&[rt_use], &[0], true, &mut scratch);
    assert_eq!(scratch.copied_picks, [0]);
    assert_eq!(scratch.to_copy[0].layout, [LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_DEST]);
    assert_eq!(scratch.from_copy[0].layout, [LAYOUT_COPY_DEST, LAYOUT_SHADER_RESOURCE]);
    assert_eq!(scratch.from_copy[0].sync, [SYNC_COPY, SYNC_ALL]);
    let direct_srv = Texture { layout: [LAYOUT_UNDEFINED, LAYOUT_DIRECT_SHADER_RESOURCE], ..rt_use };
    copied_batch(&[direct_srv], &[0], true, &mut scratch);
    assert_eq!(scratch.to_copy[0].layout, [LAYOUT_COMPUTE_SHADER_RESOURCE, LAYOUT_COPY_DEST]);
    assert_eq!(scratch.from_copy[0].layout, [LAYOUT_COPY_DEST, LAYOUT_COMPUTE_SHADER_RESOURCE]);

    let mut copies = vec![2usize];
    fallback_promoted_clears(&mut copies, &[0]);
    assert_eq!(copies, [0, 2]);
    assert!(ensure_memory_drain(&mut kept, &[rt_use], &[0], &[]));
    assert_eq!(kept, [FULL]);
}

#[test]
fn dedup_globals_removes_duplicates_and_collapses_under_full() {
    let a = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING], access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE] };
    let b = Global { sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT], access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT] };

    let mut kept = vec![a, a, b, a, b];
    dedup_globals(&mut kept);
    assert_eq!(kept, vec![a, b]);

    let mut with_full = vec![a, FULL, b];
    dedup_globals(&mut with_full);
    assert_eq!(with_full, vec![FULL]);

    let mut single = vec![a];
    dedup_globals(&mut single);
    assert_eq!(single, vec![a]);
}

#[test]
fn sync_none_is_kept_only_with_no_access() {
    let cases = [
        (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
        (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
        (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
        (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
    ];
    for (layout, access, depth_unordered) in cases {
        let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
        assert_ne!(actual_access, ACCESS_NO_ACCESS);
        assert_eq!(sync, SYNC_ALL);
    }
    assert_eq!(
        side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
        (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE)
    );
    assert_eq!(side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false), (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE));
}

#[test]
fn sync_all_is_never_combined_with_other_scopes() {
    let (_, _, sync) = side(LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_ALL | SYNC_COPY, false);
    assert_eq!(sync, SYNC_ALL);
}

#[test]
fn twin_calls_queue_only_with_both_switches_and_no_zeros() {
    // (twins, no zeros, LARP_TWIN_COALESCE, LARP_COALESCE_LIST_BARRIERS)
    assert!(twin_call_queues(true, true, true, true));
    assert!(!twin_call_queues(false, true, true, true), "a call without twins keeps its own rule");
    assert!(!twin_call_queues(true, false, true, true), "zeros are native copies between entries");
    assert!(!twin_call_queues(true, true, false, true), "off: recorded at once, as before");
    assert!(!twin_call_queues(true, true, true, false), "no list coalescing: nothing is queued");
    for bits in 0u8..16 {
        let [a, b, c, d] = [0, 1, 2, 3].map(|i| bits & (1 << i) != 0);
        assert_eq!(twin_call_queues(a, b, c, d), a && b && c && d, "{bits:04b}");
    }
}

#[test]
fn only_a_queued_call_without_copies_out_keeps_the_earlier_batch_open() {
    // Copies into the twins only follow the entries: the earlier batch
    // may wait to be joined.
    assert!(twin_call_skips_flush(true, false));
    // A copy out of a twin is recorded ahead of the entries, and may
    // write where an earlier pending barrier left the texture.
    assert!(!twin_call_skips_flush(true, true));
    // Not queued: the earlier batch is recorded first, as before.
    assert!(!twin_call_skips_flush(false, false));
    assert!(!twin_call_skips_flush(false, true));
}

/// The textures of a batch as (resource, layouts), in order.
fn named(textures: &[Texture]) -> Vec<(usize, [u32; 2])> {
    textures.iter().map(|t| (t.resource as usize, t.layout)).collect()
}

/// A call into UNORDERED_ACCESS of depth texture `depth` as `title_groups`
/// reads it: the texture's entry into the twin's layout and the shaders'
/// global ([`twin_barrier_actions`]).
fn twin_in_call(depth: usize) -> (Global, Texture) {
    let entering = Texture {
        sync: [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
        access: [ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS],
        layout: [LAYOUT_SHADER_RESOURCE, LAYOUT_UNORDERED_ACCESS],
        ..whole(depth, [0, 0])
    };
    assert_eq!(twin_barrier_actions(entering.layout[0], entering.layout[1], 0), (true, Some(true)));
    (Global { sync: entering.sync, access: entering.access }, entering)
}

#[test]
fn a_queued_twin_call_joins_a_pending_batch_in_order() {
    let pending_wait = global(SYNC_ALL_SHADING, ACCESS_UNORDERED_ACCESS | ACCESS_SHADER_RESOURCE);
    let (shaders, depth) = twin_in_call(0x5000);
    // Earlier pending: a wait alone. The twin call's entries join it:
    // one call where there were two, the earlier group first.
    let mut pending = Batch::new(&[pending_wait], &[]);
    assert!(pending.try_merge_with(&[shaders], &[depth], true));
    assert_eq!(pending.globals.first(), Some(&pending_wait));
    assert_eq!(named(&pending.textures), named(&[depth]));
    // The twin call stays pending: a later call of another texture
    // with no command between joins behind it.
    let other = whole(0x6000, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    assert!(pending.try_merge_with(&[], &[other], true));
    assert_eq!(named(&pending.textures), named(&[depth, other]));
}

#[test]
fn a_queued_twin_call_never_joins_across_its_own_texture() {
    let (shaders, depth) = twin_in_call(0x5000);
    // Pending holds a transition of the same depth texture: the twin
    // call is recorded apart, behind it (`HostList::queue_barriers`
    // records the batch, then queues the call).
    let earlier = whole(0x5000, [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_SHADER_RESOURCE]);
    let mut pending = Batch::new(&[], &[earlier]);
    assert!(!pending.try_merge_with(&[shaders], &[depth], true));
    assert_eq!(named(&pending.textures), named(&[earlier]), "a failed merge leaves the batch intact");
    // A later call naming the depth texture again (leaving the twin's
    // layout) after a queued twin call is kept apart the same way.
    let mut queued = Batch::new(&[shaders], &[depth]);
    let leaving = Texture { layout: [LAYOUT_UNORDERED_ACCESS, LAYOUT_SHADER_RESOURCE], ..depth };
    assert!(!queued.try_merge_with(&[], &[leaving], true));
    // A discard of another texture is an ordering boundary: apart.
    let discard = Texture { flags: BARRIER_FLAG_DISCARD, ..whole(0x7000, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]) };
    assert!(!queued.try_merge_with(&[], &[discard], true));
}

#[test]
fn a_queued_twin_call_alone_records_as_its_own_call_did() {
    // Into an empty pending batch the call is the batch: the same
    // groups in the same order as `record` gave it.
    let (shaders, depth) = twin_in_call(0x5000);
    let mut pending = Batch::default();
    assert!(pending.try_merge_with(&[shaders], &[depth], true));
    let mut queued = Vec::new();
    record_ordered(&pending.globals, &pending.textures, pending.prefix, |groups| {
        queued.extend(groups.iter().map(|g| (g.Type, g.NumBarriers)));
    });
    let mut direct = Vec::new();
    record_ordered(&[shaders], &[depth], 0, |groups| {
        direct.extend(groups.iter().map(|g| (g.Type, g.NumBarriers)));
    });
    assert_eq!(queued, direct);
    assert_eq!(direct.len(), 2);
}
