use super::*;

#[test]
fn adaptive_parts_round_up_and_preserve_the_full_clamp_limit() {
    assert_eq!(parts_for_groups(0), SPLIT);
    assert_eq!(parts_for_groups(65_535), 1);
    assert_eq!(parts_for_groups(65_536), 2);
    for n in 1..=SPLIT {
        let edge = u64::from(n * PART);
        assert_eq!(parts_for_groups(edge - 1), n);
        assert_eq!(parts_for_groups(edge), n);
        assert_eq!(parts_for_groups(edge + 1), (n + 1).min(SPLIT));
    }
    assert_eq!(parts_for_groups(u64::MAX), SPLIT);
}

#[test]
fn a_grid_that_one_part_holds_is_not_split() {
    // The binned trace of the reflections, a tile list, a half-rate shadow trace.
    let parts = |w, h| ["6d7fe7745ab9c6d8", "03e3e26783a5799b", "ffd9788ba9fec033"].map(|p| grid_parts(p, [w, h]));
    assert_eq!(parts(1920, 1080), [Some(1), Some(1), Some(1)]);
    assert_eq!(parts(2293, 960), [Some(2), Some(1), Some(1)]); // 3440x1440, Quality
    assert_eq!(parts(2560, 1440), [Some(2), Some(1), Some(1)]);
    assert_eq!(parts(2957, 1663), [Some(3), Some(2), Some(1)]); // 2160p, Ultra Quality
    assert_eq!(parts(3840, 2160), [Some(4), Some(2), Some(1)]);
    assert_eq!(parts(5120, 2160), [Some(6), Some(3), Some(2)]);
    // By content, unknown, or no grid: all the parts, as before.
    assert_eq!(grid_parts("559d9f0184e15fe3", [1280, 720]), None);
    assert_eq!(grid_parts("9a33a94e28209a2e", [1280, 720]), None);
    assert_eq!(grid_parts("6d7fe7745ab9c6d8", [0, 720]), None);
    assert_eq!(fitting_parts("6d7fe7745ab9c6d8", None), None);
    // Whatever has a grid is one of the split programs, and what the comments of the table say.
    for &hash in OVER {
        let at_2160p = pixels_a_group(hash).map(|n| 3840 * 2160 / n);
        assert!(matches!(at_2160p, None | Some(64_800 | 129_600 | 259_200)), "{hash}");
    }
    assert_eq!(OVER.iter().filter(|h| pixels_a_group(h).is_some()).count(), 52);
}

#[test]
fn adaptive_lists_use_the_current_render_grid() {
    // Revisit a smaller grid after an ultrawide one. Neither the
    // display nor a previous dispatch sets the bound.
    for (w, h, x, y, gather, decal) in [
        (1280, 720, 80, 45, 1, 1),
        (1920, 1080, 120, 68, 1, 1),
        (1920, 1089, 120, 69, 2, 1),
        (2560, 1440, 160, 90, 2, 1),
        (3440, 1440, 215, 90, 3, 2),
        (3840, 2160, 240, 135, 4, 2),
        (3840, 2176, 240, 136, 4, 2),
        (5120, 2160, 320, 135, 6, 3),
        (7680, 4320, 480, 270, 6, 6),
        (1279, 719, 80, 45, 1, 1),
    ] {
        let tiles = u64::from(x) * u64::from(y);
        let groups = gather_groups((w, h), (x, y), tiles * 8).unwrap();
        assert_eq!(groups, tiles * 8);
        assert_eq!(parts_for_groups(groups), gather, "{w}x{h}");
        let groups = decal_groups((w, h), tiles * 16, tiles * 64).unwrap();
        assert_eq!(groups, tiles * 4);
        assert_eq!(parts_for_groups(groups), decal, "{w}x{h}");
    }
    assert_eq!(decal_groups((1920, 1080), 32_400 * 4, 32_400 * 16), Some(32_400));
    assert_eq!(decal_groups((2048, 2048), 65_536 * 4, 65_536 * 16), Some(65_536));
}

#[test]
fn adaptive_lists_require_matching_capacities() {
    assert_eq!(gather_groups((0, 720), (0, 45), 0), None);
    assert_eq!(gather_groups((1280, 720), (45, 80), 28_800), None);
    assert_eq!(gather_groups((1280, 720), (80, 45), 65_280), None);
    assert_eq!(gather_groups((1280, 720), (80, 45), 14_400), None);
    assert_eq!(decal_groups((1280, 0), 0, 0), None);
    assert_eq!(decal_groups((1280, 720), 14_400 * 4, 14_399 * 16), None);
    assert_eq!(decal_groups((1280, 720), 14_400 * 4 + 1, 14_400 * 16), None);
    assert_eq!(decal_groups((u32::MAX, u32::MAX), 4, 16), None);
}

#[test]
fn adaptive_split_is_opt_in_and_requires_a_known_one_dimensional_list() {
    for &hash in OVER {
        let (shape, layout) = match hash {
            "2dc364df5d3278b8" | "940c2635dc1312f4" => ([8, 4, 1], TileList::Gather),
            "1f1fbd86759b3da2" | "b96880482a17f632" => ([64, 1, 1], TileList::DecalReduce),
            "c4183d3cbee28e8e" | "e4a9f58e3acfcf7b" => ([64, 1, 1], TileList::DecalResolve),
            _ => {
                for shape in [[8, 4, 1], [64, 1, 1], [8, 8, 1]] {
                    assert_eq!(active_parts(true, hash, Some(shape), |_| unreachable!()), SPLIT);
                }
                continue;
            }
        };
        assert_eq!(active_parts(false, hash, Some(shape), |_| unreachable!()), SPLIT);
        assert_eq!(active_parts(true, hash, Some(shape), |_| None), SPLIT);
        for other in [None, Some([8, 4, 2]), Some([1, 64, 1])] {
            assert_eq!(active_parts(true, hash, other, |_| unreachable!()), SPLIT);
        }
        for (groups, expected) in [(65_280, 1), (115_200, 2), (345_600, SPLIT)] {
            let n = active_parts(true, hash, Some(shape), |actual| {
                assert_eq!(actual, layout);
                Some(groups)
            });
            assert_eq!(n, expected, "{hash}");
        }
    }
    for hash in ["9a33a94e28209a2f", "unknown"] {
        assert_eq!(active_parts(true, hash, Some([8, 4, 1]), |_| unreachable!()), SPLIT);
    }
}

#[test]
fn paired_parts_hold_every_group_in_half_the_records() {
    assert_eq!(parts_to_run(SPLIT, false), (SPLIT, 0));
    assert_eq!(parts_to_run(SPLIT, true), (SPLIT / 2, PAIRED_BASE));
    for active in 1..=SPLIT {
        let (records, bit) = parts_to_run(active, true);
        assert!((active * PART).div_ceil(2) <= records * PART, "{active}");
        // The group numbers of the last record leave the bit alone.
        assert_eq!((records * PART) & bit, 0);
    }
    // The bit the clamp's source reads, and no other mode's.
    assert!(SOURCE.contains(&format!("(has_count & {PAIRED}u) != 0 ? (groups.x + 1u) / 2u")));
    assert_eq!(PAIRED & (1 | IN_PARTS | FINAL_GATHER | 8 | RECT_EXPAND_DRAW | RECT_EXPAND_INDEXED), 0);
}

#[test]
fn indexed_bounds_match_both_tables_and_reject_prefix_collisions() {
    for &(hash, bound) in BOUNDED {
        assert_eq!(bounded(hash), Some(bound), "{hash}");
    }
    for hash in OVER.iter().copied().chain(BOUNDED.iter().map(|p| p.0)) {
        let collision = format!("{}!", &hash[..15]);
        assert_eq!(bounded(&collision), Some(Bound::Unread));
    }
    for hash in ["", "71883e40", "df3aef23e6df0b240", "DF3AEF23E6DF0B24"] {
        assert_eq!(bounded(hash), Some(Bound::Unread));
    }
}

#[test]
fn over_table_is_sorted_disjoint_and_splits_4k_passes() {
    assert!(OVER.windows(2).all(|pair| pair[0] < pair[1]), "OVER must be strictly sorted");
    // The original eleven, NEAT's 46, VODKA #4224's three and the binned reflections' eight.
    assert_eq!(OVER.len(), 68);
    for &h in OVER {
        assert_eq!(h.len(), 16, "{h}");
        assert!(h.bytes().all(|c| c.is_ascii_hexdigit() && !c.is_ascii_uppercase()), "{h}");
        assert_eq!(bounded(h), None, "{h} must split in parts");
        assert!(BOUNDED.binary_search_by(|(b, _)| (*b).cmp(h)).is_err(), "{h} in both OVER and BOUNDED");
        assert!(!guarded(h), "{h} in both OVER and GUARDED");
    }
    for h in ["0f303afc7d91c03a", "1a90e86251be0059", "731a39171b568298"] {
        assert_eq!(bounded(h), None, "{h}");
    }
}

#[test]
fn both_final_gathers_split_through_native_5k2k() {
    assert!(OVER.windows(2).all(|pair| pair[0] < pair[1]));
    for hash in ["2dc364df5d3278b8", "940c2635dc1312f4"] {
        assert_eq!(bounded(hash), None, "{hash}");
        assert_eq!(split_flags(hash), IN_PARTS | FINAL_GATHER);
    }
    for hash in OVER {
        if !matches!(*hash, "2dc364df5d3278b8" | "940c2635dc1312f4") {
            assert_eq!(split_flags(hash), IN_PARTS);
        }
    }
    for (width, height, parts) in [
        (2560u32, 1440u32, 2),
        (2400, 1728, 2),
        (2480, 1792, 3),
        (2560, 1856, 3),
        (2960, 1664, 3),
        (3440, 1440, 3),
        (2960, 2144, 4),
        (5120, 1440, 4),
        (3840, 2160, 4),
        (3840, 2176, 4), // padded to 136 tile rows
        (5120, 2160, 6),
        (5120, 2176, 6),
    ] {
        let groups = width.div_ceil(16) * height.div_ceil(16) * 8;
        assert_eq!(groups.div_ceil(PART), parts, "{width}x{height}");
        assert!(groups <= SPLIT * PART, "{width}x{height}");
    }
}

// #904 (rinsrevenge): check the proposed eight parts against actual
// render grids. A display resolution alone does not give the group count.
#[test]
fn final_gather_capacity_depends_on_render_grid_and_checkerboarding() {
    for (width, height, parts) in [
        (5120u32, 1440u32, 4), // 7680x2160 at 2/3 scale (#508)
        (3840, 2400, 5),
        (5120, 2160, 6),
        (7680, 2160, 8),
        (7680, 2176, 8), // padded to 136 rows
        (7680, 4320, 16),
    ] {
        let tiles = width.div_ceil(16) * height.div_ceil(16);
        assert_eq!((tiles * 8).div_ceil(PART), parts, "{width}x{height}");
        // At four groups per tile, even the padded 32:9 grid fits
        // today's split wherever the unsplit one-group tile passes fit.
        assert_eq!(tiles <= PART, parts <= 8);
        assert_eq!(tiles * 4 <= SPLIT * PART, parts <= 8);
    }
}

#[test]
fn headroom_defaults_to_one_and_is_bounded() {
    assert_eq!(parse_headroom(None), DEFAULT_HEADROOM);
    assert_eq!(parse_headroom(Some("")), DEFAULT_HEADROOM);
    assert_eq!(parse_headroom(Some("x")), DEFAULT_HEADROOM);
    assert_eq!(parse_headroom(Some("0")), 0);
    assert_eq!(parse_headroom(Some("2")), 2);
    assert_eq!(parse_headroom(Some("9")), MOST_HEADROOM);
    let off = clamp_source_with(SPLIT, 0);
    assert!(off.contains("static const uint BUDGET = 134217728u;"));
    assert!(off.contains("static const uint RECORD_WORK = 67108864u;"));
    assert!(!SOURCE.contains("1u << 26"));
    let most = clamp_source_with(SPLIT, MOST_HEADROOM);
    assert!(most.contains(&format!("static const uint BUDGET = {}u;", 1u32 << 30)));
    assert!(most.contains(&format!("static const uint RECORD_WORK = {}u;", 1u32 << 29)));
    // The clamp adds a record's cost to a total below the budget.
    assert!(u64::from(BUDGET << MOST_HEADROOM) * 2 <= u64::from(u32::MAX) + 1);
}

#[test]
fn split_records_fit_the_host_signature_and_scratch() {
    assert_eq!(PART, 65_535);
    assert_eq!(SPLIT_BYTES, 72);
    assert_eq!(BUDGET, 1 << 27);
    let source = clamp_source(SPLIT);
    assert!(source.contains(&format!("static const uint SPLIT = {SPLIT}u;")));
    assert!(source.contains("static const uint GROUPS = 1u << 20;"));
    assert!(source.contains(&format!("static const uint BUDGET = {}u;", BUDGET << headroom())));
    assert_eq!(SPLIT * PART, 393_210);
    assert_eq!(SPLIT * PART / 8, 49_151);
    assert_eq!(Some(PART_BYTES as u32), min_stride(2));
    assert_eq!(validate_layout((2, PART_BYTES as u32, SPLIT), 0, None), Some(SPLIT_BYTES));
    assert_eq!(SPLIT_BYTES, size_of::<[[u32; 3]; SPLIT as usize]>() as u64);
}

#[test]
#[ignore = "requires a hardware D3D12 adapter"]
fn hardware_clamp_readback() -> windows::core::Result<()> {
    let device = crate::host::test_device()?;
    let (records, words) = readback_parts::<{ SPLIT as usize }>(&device, 345_600, 0)?;
    assert_eq!(records, [PART, PART, PART, PART, PART, 17_925].map(|x| [x, 1, 1]));
    assert_eq!(words[0], 345_600 * 64);
    assert_eq!(words[5], 0);

    let (records, words) = readback_parts::<4>(&device, 2 * PART + 7, 0)?;
    assert_eq!(records, [[PART, 1, 1], [PART, 1, 1], [7, 1, 1], [0, 1, 1]]);
    assert_eq!(words[0], (2 * PART + 7) * 64);

    let (records, words) = readback_parts::<4>(&device, 230_400, 0)?;
    assert_eq!(records, [PART, PART, PART, 33_795].map(|x| [x, 1, 1]));
    assert_eq!(words[0], 230_400 * 64);
    assert_eq!(words[5], 0);

    // Compare the same 480 x 136 full-rate request with #904's eight
    // parts, on isolated buffers only. Never execute the generated work.
    let groups = 480 * 136 * 8;
    let (records, words) = readback_parts::<4>(&device, groups, 0)?;
    assert_eq!(records, [PART, 0, 0, 0].map(|x| [x, 1, 1]));
    assert_eq!(words[0], PART * 64);
    assert_eq!(words[5], 1);

    let cost = groups * 64;
    let (records, words) = readback_parts::<8>(&device, groups, budget() - cost)?;
    assert_eq!(records, [PART, PART, PART, PART, PART, PART, PART, 63_495].map(|x| [x, 1, 1]));
    assert_eq!(words[0], budget());
    assert_eq!(words[5], 0);

    let (records, words) = readback_parts::<8>(&device, groups, budget() - cost + 1)?;
    assert_eq!(records, [[0; 3]; 8]);
    assert_eq!(words[0], budget());
    assert_eq!(words[5], 1);
    Ok(())
}

fn readback_parts<const N: usize>(
    device: &ID3D12Device,
    groups: u32,
    spent: u32,
) -> windows::core::Result<([[u32; 3]; N], [u32; 10])> {
    use crate::host::transition;
    use std::time::{Duration, Instant};
    use windows::core::Interface;

    let clamp = if N == SPLIT as usize {
        make_for(device)?
    } else {
        make_from(device, &clamp_source(N as u32))?
    };
    let split_bytes = N as u64 * PART_BYTES;
    // Only four tiny committed buffers. No global host, pools, or presentation.
    let buffer = |kind, bytes, state| -> windows::core::Result<ID3D12Resource> {
        let mut desc = crate::poolheap::buffer_desc(bytes);
        if kind != D3D12_HEAP_TYPE_DEFAULT {
            desc.Flags = D3D12_RESOURCE_FLAG_NONE;
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: kind,
            ..Default::default()
        };
        let mut resource = None;
        // SAFETY: the heap, buffer description and out pointer live through creation.
        unsafe {
            device.CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut resource,
            )?
        };
        resource.ok_or_else(windows::core::Error::empty)
    };
    const BUDGET_BYTES: u64 = 10 * 4;
    let upload = buffer(
        D3D12_HEAP_TYPE_UPLOAD,
        PART_BYTES + BUDGET_BYTES,
        D3D12_RESOURCE_STATE_GENERIC_READ,
    )?;
    let budget = buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        BUDGET_BYTES,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let dst = buffer(
        D3D12_HEAP_TYPE_DEFAULT,
        split_bytes,
        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
    )?;
    let back = buffer(
        D3D12_HEAP_TYPE_READBACK,
        split_bytes + BUDGET_BYTES,
        D3D12_RESOURCE_STATE_COPY_DEST,
    )?;
    let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
    // SAFETY: the upload holds one argument and ten initialized budget words.
    // All resources stay alive through submission and fence completion.
    unsafe {
        let mut ptr = std::ptr::null_mut();
        upload.Map(0, Some(&D3D12_RANGE::default()), Some(&mut ptr))?;
        ptr.cast::<[u32; 3]>().write_unaligned([groups, 1, 1]);
        let mut initial = [0u32; 10];
        initial[0] = spent;
        ptr.cast::<u8>().add(PART_BYTES as usize).cast::<[u32; 10]>().write_unaligned(initial);
        upload.Unmap(0, None);

        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: direct,
            ..Default::default()
        })?;
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(direct)?;
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, direct, &allocator, None)?;
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
        list.CopyBufferRegion(&budget, 0, &upload, PART_BYTES, BUDGET_BYTES);
        list.ResourceBarrier(&[transition(&budget, D3D12_RESOURCE_STATE_COPY_DEST, uav)]);
        // One clamp group only. The generated indirect records are never executed.
        let input = ClampInput::new(
            (&upload, 0),
            None,
            (2, PART_BYTES as u32, 1),
            split_flags("2dc364df5d3278b8"),
        ).unwrap();
        input.record(&clamp, &list, dst.GetGPUVirtualAddress(), budget.GetGPUVirtualAddress());
        list.ResourceBarrier(&[
            transition(&dst, uav, D3D12_RESOURCE_STATE_COPY_SOURCE),
            transition(&budget, uav, D3D12_RESOURCE_STATE_COPY_SOURCE),
        ]);
        list.CopyBufferRegion(&back, 0, &dst, 0, split_bytes);
        list.CopyBufferRegion(&back, split_bytes, &budget, 0, BUDGET_BYTES);
        list.Close()?;
        queue.ExecuteCommandLists(&[Some(list.cast()?)]);
        queue.Signal(&fence, 1)?;
        let start = Instant::now();
        while fence.GetCompletedValue() < 1 {
            assert!(
                start.elapsed() < Duration::from_secs(10),
                "clamp fence timed out"
            );
            std::thread::sleep(Duration::from_millis(1));
        }
        device.GetDeviceRemovedReason()?;

        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped))?;
        let records = mapped.cast::<[[u32; 3]; N]>().read_unaligned();
        let words = mapped
            .cast::<u8>()
            .add(split_bytes as usize)
            .cast::<[u32; 10]>()
            .read_unaligned();
        back.Unmap(0, Some(&D3D12_RANGE::default()));
        eprintln!("clamp readback parts={N} groups={groups} spent={spent}: {records:?}, budget {words:?}");
        let probe = cfg!(feature = "diagnostics");
        assert_eq!(words[3], if probe { groups } else { 0 });
        assert_eq!(words[4], u32::from(probe && groups > N as u32 * PART));
        assert_eq!(words[6], 1);
        Ok((records, words))
    }
}

// Adapted from larpcity/larp via KleynArt's #601. Read the real clamp
// output so a shader regression cannot pass by matching a CPU model.
fn split_on_card(given: [u32; 3]) -> [[u32; 3]; SPLIT as usize] {
    split_on_card_for("2dc364df5d3278b8", given)
}

fn split_on_card_for(hash: &str, given: [u32; 3]) -> [[u32; 3]; SPLIT as usize] {
    split_on_card_as(hash, given, false)
}

fn split_on_card_as(hash: &str, given: [u32; 3], paired: bool) -> [[u32; 3]; SPLIT as usize] {
    use crate::hostmem::Pool;

    let host = host().expect("D3D12 host");
    let (src, data) = host.upload_buffer(Pool::Upload, PART_BYTES).unwrap();
    // SAFETY: the mapped upload buffer holds one dispatch record.
    unsafe { data.cast::<[u32; 3]>().write_unaligned(given) };
    let clamp = host.new_list().unwrap();
    let (dst, at) = bound_split(&clamp, (&src, 0), hash, paired).unwrap();
    clamp.close();
    host.execute(&[&clamp]);

    let back = host.read_back_buffer(Pool::ReadBack, SPLIT_BYTES).unwrap();
    let copy = host.new_list().unwrap();
    // SAFETY: the clamp has completed and both ranges cover SPLIT records.
    unsafe { copy.list.CopyBufferRegion(&back, 0, &dst, at, SPLIT_BYTES) };
    copy.note_gpu_work();
    copy.close();
    host.execute(&[&copy]);
    // SAFETY: execute waits for the copy. Read the mapped records before unmapping.
    let records = unsafe {
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).unwrap();
        let records = mapped.cast::<[[u32; 3]; SPLIT as usize]>().read_unaligned();
        back.Unmap(0, Some(&D3D12_RANGE::default()));
        records
    };
    clamp.release();
    copy.release();
    records
}

#[test]
#[ignore = "requires D3D12 to read back budget-free rectangle expansions"]
fn rectangle_roots_survive_repeated_expansions_and_a_late_charging_clamp() {
    use crate::hostmem::Pool;

    let host = host().expect("D3D12 host");
    let records = [[3u32, 2, 6, 77, 8], [9, 1, 12, 66, 7], [6, 3, 0, 55, 9]];
    let (src, data) = host.upload_buffer(Pool::Upload, 60).unwrap();
    let back = host.read_back_buffer(Pool::ReadBack, 48).unwrap();
    // SAFETY: three complete indexed records in the mapped upload.
    unsafe { data.cast::<[[u32; 5]; 3]>().write_unaligned(records) };
    let list = host.new_list().unwrap();
    let mut state = crate::draw::State::default();
    state.reset(std::ptr::null());
    let mut slots = Vec::new();
    for i in 0..3 {
        let (dst, at, stride) = expand_rect_draw(&list, &mut state, (&src, i * 20), None, 1, 20, 1).unwrap();
        assert_eq!(stride, 16);
        slots.push((dst, at));
        let rec = Recording::take(list.id()).unwrap();
        assert_eq!(rec.budget.is_some(), i == 2);
        LAST.set(Some(rec));
        if i == 1 {
            bound_split(&list, (&src, 0), "test", false).unwrap();
            state.host_compute_lost();
        }
    }
    list.close();
    host.execute(&[&list]);
    let copy = host.new_list().unwrap();
    for (i, (dst, at)) in slots.iter().enumerate() {
        // SAFETY: distinct output records from the completed submission.
        unsafe { copy.list.CopyBufferRegion(&back, i as u64 * 16, dst, *at, 16) };
    }
    copy.note_gpu_work();
    copy.close();
    host.execute(&[&copy]);
    // SAFETY: all 48 bytes were copied and the fence has completed.
    let actual = unsafe {
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped)).unwrap();
        let data = mapped.cast::<[[u32; 4]; 3]>().read_unaligned();
        back.Unmap(0, Some(&D3D12_RANGE::default()));
        data
    };
    copy.release();
    list.release();
    assert_eq!(actual, [[6, 2, 12, 8], [18, 1, 24, 7], [12, 3, 0, 9]]);
}

#[test]
#[ignore = "requires D3D12 to read back consecutive clamped records"]
fn batched_clamps_preserve_records_across_refill_and_reset() {
    use crate::hostmem::Pool;

    const N: usize = 18;
    let host = host().expect("D3D12 host");
    let (src, data) = host.upload_buffer(Pool::Upload, N as u64 * PART_BYTES).unwrap();
    let back = host.read_back_buffer(Pool::ReadBack, N as u64 * SPLIT_BYTES).unwrap();
    let list = host.new_list().unwrap();
    for round in 0..2 {
        if round != 0 {
            list.reset();
        }
        let mut slots = Vec::new();
        for i in 0..N {
            let groups = PART + 1 + i as u32 + round;
            // SAFETY: one distinct mapped record, previous submission complete.
            unsafe { data.cast::<[u32; 3]>().add(i).write_unaligned([groups, 1, 1]) };
            let slot = bound_split(&list, (&src, i as u64 * PART_BYTES), "test", false).unwrap();
            assert_eq!(slot.1, i as u64 * SPLIT_BYTES);
            slots.push(slot);
        }
        list.close();
        host.execute(&[&list]);
        let copy = host.new_list().unwrap();
        for (i, (dst, at)) in slots.iter().enumerate() {
            // SAFETY: copy each full output after the clamp submission completed.
            unsafe { copy.list.CopyBufferRegion(&back, i as u64 * SPLIT_BYTES, dst, *at, SPLIT_BYTES) };
        }
        copy.note_gpu_work();
        copy.close();
        host.execute(&[&copy]);
        // SAFETY: execute waited for all N copies. No generated work is executed.
        let records = unsafe {
            let mut mapped = std::ptr::null_mut();
            back.Map(0, None, Some(&mut mapped)).unwrap();
            let data = mapped.cast::<[[[u32; 3]; SPLIT as usize]; N]>().read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE::default()));
            data
        };
        for (i, parts) in records.into_iter().enumerate() {
            assert_eq!(parts, [PART, 1 + i as u32 + round, 0, 0, 0, 0].map(|x| [x, 1, 1]));
        }
        copy.release();
    }
    list.release();
}

#[test]
#[ignore = "requires D3D12 to run the clamp and read back its records"]
fn water_resolve_records_preserve_every_group_at_native_4k() {
    for (tiles, expected) in [
        (16_383, [65_532, 0, 0, 0, 0, 0]),
        (16_384, [PART, 1, 0, 0, 0, 0]),
        (240 * 135, [PART, 64_065, 0, 0, 0, 0]),
        (240 * 136, [PART, 65_025, 0, 0, 0, 0]),
    ] {
        let records = split_on_card_for("9a33a94e28209a2f", [4 * tiles, 1, 1]);
        assert_eq!(records, expected.map(|x| [x, 1, 1]));
    }
}

#[test]
#[ignore = "requires D3D12 to run the clamp and read back its records"]
fn the_card_writes_half_the_groups_for_pairs() {
    for (given, expected) in [
        (0, [0, 0, 0, 0, 0, 0]),
        (8, [4, 0, 0, 0, 0, 0]),
        (9, [5, 0, 0, 0, 0, 0]),
        (115_200, [57_600, 0, 0, 0, 0, 0]),
        (2 * PART + 2, [PART, 1, 0, 0, 0, 0]),
        (259_200, [PART, 64_065, 0, 0, 0, 0]),
        (393_210, [PART, PART, PART, 0, 0, 0]),
        // Beyond capacity: half of the one dispatch left.
        (u32::MAX, [32_768, 0, 0, 0, 0, 0]),
    ] {
        let records = split_on_card_as("2dc364df5d3278b8", [given, 1, 1], true);
        assert_eq!(records, expected.map(|x| [x, 1, 1]), "{given}");
    }
}

#[test]
#[ignore = "requires D3D12 to run the clamp and read back its records"]
fn the_card_writes_every_group_into_one_part() {
    for (given, expected) in [
        (0, [0, 0, 0, 0, 0, 0]),
        (1, [1, 0, 0, 0, 0, 0]),
        (PART, [PART, 0, 0, 0, 0, 0]),
        (PART + 1, [PART, 1, 0, 0, 0, 0]),
        (131_070, [PART, PART, 0, 0, 0, 0]),
        (131_071, [PART, PART, 1, 0, 0, 0]),
        (16_384 * 8, [PART, PART, 2, 0, 0, 0]),
        (153_920, [PART, PART, 22_850, 0, 0, 0]),
        (3 * PART, [PART, PART, PART, 0, 0, 0]),
        (3 * PART + 1, [PART, PART, PART, 1, 0, 0]),
        (259_200, [PART, PART, PART, 62_595, 0, 0]),
        (262_140, [PART, PART, PART, PART, 0, 0]),
        (262_141, [PART, PART, PART, PART, 1, 0]),
        (345_600, [PART, PART, PART, PART, PART, 17_925]),
        (393_210, [PART; 6]),
        // Beyond capacity the original single-dispatch clamp still applies.
        (393_211, [PART, 0, 0, 0, 0, 0]),
        (u32::MAX, [PART, 0, 0, 0, 0, 0]),
    ] {
        assert_eq!(split_on_card([given, 1, 1]), expected.map(|x| [x, 1, 1]), "{given}");
    }
    // Multi-dimensional dispatches must never opt into the extended X range.
    let mut expected = [[0, 2, 1]; SPLIT as usize];
    expected[0][0] = PART;
    assert_eq!(split_on_card([PART + 1, 2, 1]), expected);
}

#[test]
fn expand_rect_vertices_scales_three_to_six() {
    assert_eq!(expand_rect_vertices(0), 0);
    assert_eq!(expand_rect_vertices(1), 0);
    assert_eq!(expand_rect_vertices(2), 0);
    assert_eq!(expand_rect_vertices(3), 6);
    assert_eq!(expand_rect_vertices(6), 12);
    assert_eq!(expand_rect_vertices(9), 18);
    assert_eq!(expand_rect_vertices(300), 600);
    assert_eq!(expand_rect_vertices(u32::MAX), u32::MAX);
}

#[test]
fn validate_layout_accepts_draw_and_indexed_rect_expand() {
    assert_eq!(validate_layout((0, 16, 4), 0, None), Some(64));
    assert_eq!(validate_layout((1, 20, 4), 4, Some(8)), Some(80));
    assert_eq!(validate_layout((0, 12, 1), 0, None), None);
    assert_eq!(validate_layout((1, 16, 1), 0, None), None);
    assert_eq!(validate_layout((0, 16, 1), 2, None), None);
    assert_eq!(validate_layout((0, 16, 1), 0, Some(2)), None);
}

#[test]
fn indirect_clamp_source_compiles_with_rect_expand() {
    let source = clamp_source(SPLIT);
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the HLSL source and entry strings live through the call.
    let res = unsafe {
        D3DCompile(
            source.as_ptr().cast(),
            source.len(),
            s!("clamp"),
            None,
            None,
            s!("main"),
            s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = res {
        let msg = errors.map(|b| {
            // SAFETY: valid D3DBlob memory.
            let slice = unsafe { std::slice::from_raw_parts(b.GetBufferPointer().cast::<u8>(), b.GetBufferSize()) };
            String::from_utf8_lossy(slice).into_owned()
        });
        panic!("indirect SOURCE failed to compile ({e}): {msg:?}");
    }
    assert!(code.is_some());
}
