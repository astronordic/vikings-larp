use super::*;

#[test]
fn boxed_readback_preserves_row_tails_and_slice_gaps() {
    let dst = PlacedFootprint { offset: 32, format: 28, width: 80, height: 4, depth: 3, row_pitch: 336 };
    let (host, size, rows) = dst.host_rows([0; 3], [2, 2, 2]).unwrap();
    assert_eq!((host.offset, host.row_pitch, size), (0, 512, 6144));
    assert_eq!(rows.row, 8);
    assert_eq!(rows.span(), 1688);
    assert_eq!(rows.offsets().collect::<Vec<_>>(), [(0, 0), (512, 336), (2048, 1344), (2560, 1680)]);
    let mut title = vec![0xff; 336 * 12];
    for (_, at) in rows.offsets() {
        title[at..at + rows.row].fill(0);
    }
    assert_eq!(title.iter().filter(|&&v| v == 0).count(), 32);
    assert_eq!(title[8], 0xff);
    assert_eq!(title[672], 0xff);
    assert_eq!(title[1688], 0xff);
}

#[test]
fn smaller_mip_lands_only_at_the_requested_destination() {
    let dst = PlacedFootprint { offset: 512, format: 28, width: 80, height: 4, depth: 3, row_pitch: 336 };
    let (_, size, rows) = dst.host_rows([78, 2, 1], [2, 2, 2]).unwrap();
    assert_eq!(rows.offsets().collect::<Vec<_>>(), [(3384, 2328), (3896, 2664), (5432, 3672), (5944, 4008)]);
    assert_eq!(rows.span() as u64, dst.bytes().unwrap());
    let mut title = vec![0xff; rows.span()];
    let mut staging = vec![0; size as usize];
    for (src, dst) in rows.offsets() {
        staging[src..src + 8].fill(42);
        title[dst..dst + rows.row].copy_from_slice(&staging[src..src + rows.row]);
    }
    assert_eq!(title.iter().filter(|&&b| b == 42).count(), 32);
    assert!(!title.contains(&0));
    for origin in [[79, 2, 1], [78, 3, 1], [78, 2, 2], [u32::MAX, 0, 0]] {
        assert!(dst.host_rows(origin, [2, 2, 2]).is_none());
    }
}

#[test]
fn readback_uses_block_rows_and_checks_box_extents() {
    let dst = PlacedFootprint { offset: 0, format: 71, width: 16, height: 12, depth: 1, row_pitch: 48 };
    let (_, _, full) = dst.host_rows([0; 3], [16, 12, 1]).unwrap();
    assert_eq!((full.row, full.span()), (32, 128));
    let (_, _, part) = dst.host_rows([0; 3], [8, 8, 1]).unwrap();
    assert_eq!((part.row, part.span()), (16, 64));
    assert_eq!(part.offsets().collect::<Vec<_>>(), [(0, 0), (256, 48)]);
    assert!(dst.host_rows([0; 3], [20, 8, 1]).is_none());
    assert!(dst.host_rows([0; 3], [4, 4, 0]).is_none());
    let (_, _, shifted) = dst.host_rows([4, 4, 0], [8, 8, 1]).unwrap();
    assert_eq!(shifted.offsets().collect::<Vec<_>>(), [(264, 56), (520, 104)]);
    assert_eq!(shifted.span(), 120);
    assert!(dst.host_rows([2, 4, 0], [8, 8, 1]).is_none());
}
use windows::Win32::Graphics::Direct3D12::*;

fn volume(width: u32, height: u32, depth: u32) -> [u32; 14] {
    // RGBA8, implicit full chain, SW_64KB_S.
    [
        TEXTURE_3D, 0, 0, 0, width, 0, height, depth, 28, 1, 0, 0x109, 0, 0,
    ]
}

#[test]
fn nested_layout_queries_keep_the_outer_texture_and_check_the_full_key() {
    let words = volume(64, 64, 32);
    // SAFETY: the fixture is a full description in the title layout.
    let desc = unsafe { words.as_ptr().cast::<ResourceDesc>().read_unaligned() };
    let other = ResourceDesc { width: 256, ..desc };
    with_texture_layout(&desc, |outer| {
        let layout = &outer.unwrap().planes[0].layout;
        let inner = footprint(&other).unwrap();
        assert!(inner.size > layout.size);
        assert_eq!(layout.desc.width, 64);
    });
    assert!(footprint(&other).unwrap().size > footprint(&desc).unwrap().size);
}

#[test]
fn placement_reuses_layout_but_rechecks_alignment_and_mip_range() {
    let mut key = volume(64, 64, 32);
    let layout = placed_layout(&key).unwrap();
    let whole = placed_bytes(&key).unwrap();
    assert_eq!(placed_bytes_from(&key, 0), Some(whole));
    for first in 1..6 {
        assert_eq!(placed_bytes_from(&key, first), Some(layout.bytes_from(first).next_multiple_of(KIB_64).min(whole)));
    }
    key[2] = MIB_4 as u32;
    assert_eq!(placed_bytes_from(&key, 0), Some(whole.next_multiple_of(MIB_4)));
    key[2] += 1;
    assert_eq!(placed_bytes_from(&key, 0), None);
    key[0] = BUFFER;
    assert_eq!(placed_bytes_from(&key, 1), None);
}

fn streamed(key: &[u32; 14], first: u32) -> D3D12_RESOURCE_DESC {
    let shape = crate::texevents::handle_shape(key, first).unwrap();
    let (base, held) = shape.levels();
    assert_eq!((base, held), (first, first));
    let words = placed_desc_from(key, base, shape.layout().desc.mips);
    placed_host_desc(&words).unwrap()
}

#[test]
fn volume_upload_fills_exactly_the_rebased_depth() {
    let key = volume(64, 64, 32);
    let layout = placed_layout(&key).unwrap();
    let host = streamed(&key, 1);
    assert_eq!(host.Dimension, D3D12_RESOURCE_DIMENSION_TEXTURE3D);
    assert_eq!((host.Width, host.Height), (32, 32));
    assert_eq!((host.DepthOrArraySize, host.MipLevels), (16, 6));

    // The read still holds the full tiled image. Mark the first texel
    // in each source slice and detile into a simulated host footprint.
    let mut tiled = vec![0; layout.size as usize];
    for z in 0..layout.subresource_depth(1) {
        tiled[layout.offset(1, 0, 0, z).unwrap() as usize] = (z + 1) as u8;
    }
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
            Format: host.Format,
            Width: host.Width as u32,
            Height: host.Height,
            Depth: u32::from(host.DepthOrArraySize),
            RowPitch: 256,
        },
    };
    let part = crate::texture::Part {
        mip: 1,
        slice: 0,
        footprint,
        rows: host.Height,
    };
    let stride = 256 * host.Height as usize;
    let mut upload = vec![0; stride * usize::from(host.DepthOrArraySize)];
    assert!(crate::texture::detile_into(
        &layout,
        &tiled,
        upload.as_mut_ptr(),
        &[part]
    ));
    for (z, slice) in upload.chunks_exact(stride).enumerate() {
        assert_eq!(slice[0], (z + 1) as u8);
    }
}

#[test]
fn retained_volume_levels_match_in_both_streaming_directions() {
    for key in [volume(61, 53, 31), volume(4, 4, 64), volume(64, 32, 3)] {
        let layout = placed_layout(&key).unwrap();
        let mips = layout.desc.mips;
        let extent = |host: &D3D12_RESOURCE_DESC, level: u32| {
            (
                (host.Width >> level).max(1),
                (host.Height >> level).max(1),
                (u32::from(host.DepthOrArraySize) >> level).max(1),
            )
        };
        for (before, after) in [(0, 1), (1, 3), (3, 1), (1, 0), (0, mips - 1)] {
            let from = streamed(&key, before);
            let to = streamed(&key, after);
            assert_eq!(u32::from(to.MipLevels), mips - after);
            for level in before.max(after)..mips {
                let mip = &layout.mips[level as usize];
                let expected = (u64::from(mip.width), mip.height, mip.depth);
                assert_eq!(extent(&from, level - before), expected);
                assert_eq!(extent(&to, level - after), expected);
            }
        }
    }
}

#[test]
fn explicit_full_chain_and_array_layers_survive_rebasing() {
    for (dimension, height, layers) in [(2, 1, 7), (3, 32, 12), (TEXTURE_3D, 32, 15)] {
        let packed = (7 << 16) | layers;
        let key = [dimension, 0, 0, 0, 64, 0, height, packed, 28, 1, 0, 1, 0, 0];
        assert_eq!(placed_desc_from(&key, 0, 7), key);
        let host = streamed(&key, 3);
        let expected = if dimension == TEXTURE_3D { 1 } else { layers };
        assert_eq!(u32::from(host.DepthOrArraySize), expected);
        assert_eq!(
            (host.Width, host.Height, host.MipLevels),
            (8, (height >> 3).max(1), 4)
        );
    }
}
