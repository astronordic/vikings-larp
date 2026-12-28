use super::*;

#[test]
fn volume_depth_pitch_must_cover_the_last_active_row() {
    let pixels = [1, 2, 0xcc, 0xcc, 3, 4, 5, 6, 0xcc, 0xcc, 7, 8];
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S] {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex3d,
            depth: 2,
            width: 2,
            height: 2,
            mips: 2,
            element_bytes: 1,
            block: 1,
            samples: 1,
            swizzle,
        })
        .unwrap();
        let mut tiled = vec![0xaa; layout.size as usize];
        let mut back = [0xcc; 12];
        for pitch in [0, 5] {
            assert_eq!(
                layout.tile(&mut tiled, 0, 0, &pixels, 4, pitch),
                Err(Error::TooSmall)
            );
            assert!(tiled.iter().all(|&b| b == 0xaa));
            assert_eq!(
                layout.detile(&tiled, 0, 0, &mut back, 4, pitch),
                Err(Error::TooSmall)
            );
            assert_eq!(back, [0xcc; 12]);
        }
        // The next slice may start immediately after the last active pixel.
        layout.tile(&mut tiled, 0, 0, &pixels, 4, 6).unwrap();
        layout.detile(&tiled, 0, 0, &mut back, 4, 6).unwrap();
        assert_eq!(back, pixels);
        // Mip 1 has only one slice and needs no depth pitch.
        layout.tile(&mut tiled, 1, 0, &[42], 1, 0).unwrap();
        let mut mip = [0];
        layout.detile(&tiled, 1, 0, &mut mip, 1, 0).unwrap();
        assert_eq!(mip, [42]);
    }
}

fn verify_roundtrip(desc: Desc, mip: u32, slice: u32, extra_pitch: usize) {
    verify_roundtrip_after(desc, mip, slice, extra_pitch, &|| {});
}

fn verify_roundtrip_after(
    desc: Desc,
    mip: u32,
    slice: u32,
    extra_pitch: usize,
    ready: &dyn Fn(),
) {
    let layout = Layout::new(&desc).expect("valid layout");
    let m = &layout.mips[mip as usize];
    let n = desc.element_bytes as usize;
    let row_bytes = m.width as usize * n;
    let row_pitch = row_bytes + extra_pitch;
    let depth_pitch = row_pitch * m.height as usize;

    let mut tiled = vec![0u8; layout.size as usize];
    for (i, b) in tiled.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(131) ^ (i >> 7)) & 0xFF) as u8;
    }
    let mut linear = vec![0xAAu8; depth_pitch * m.depth as usize];
    ready();
    layout
        .detile(&tiled, mip, slice, &mut linear, row_pitch, depth_pitch)
        .expect("detile");

    let step_x = (m.width / 17).max(1);
    let step_y = (m.height / 17).max(1);
    for z in 0..m.depth {
        let z_coord = if desc.dimension == Dimension::Tex3d {
            z
        } else {
            slice
        };
        for y in (0..m.height).step_by(step_y as usize) {
            for x in (0..m.width).step_by(step_x as usize) {
                let off = layout.offset(mip, x, y, z_coord).unwrap() as usize;
                let lin = z as usize * depth_pitch + y as usize * row_pitch + x as usize * n;
                assert_eq!(&linear[lin..lin + n], &tiled[off..off + n]);
            }
        }
    }

    let mut retiled = vec![0u8; layout.size as usize];
    layout
        .tile(&mut retiled, mip, slice, &linear, row_pitch, depth_pitch)
        .expect("tile");
    let mut redetiled = vec![0x55u8; depth_pitch * m.depth as usize];
    layout
        .detile(&retiled, mip, slice, &mut redetiled, row_pitch, depth_pitch)
        .expect("re-detile");
    for z in 0..m.depth as usize {
        for y in 0..m.height as usize {
            let off = z * depth_pitch + y * row_pitch;
            assert_eq!(
                &redetiled[off..off + row_bytes],
                &linear[off..off + row_bytes]
            );
        }
    }
}

#[test]
fn detile_of_a_large_mip_bands_its_tile_rows() {
    for extra_pitch in [0, 64] {
        verify_roundtrip(
            Desc {
                dimension: Dimension::Tex2d,
                width: 2048,
                height: 2048,
                depth: 1,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
            0,
            0,
            extra_pitch,
        );
    }
}

#[test]
fn detile_of_a_3d_mip_bands_rows_across_its_slices() {
    for extra_pitch in [0, 64] {
        verify_roundtrip(
            Desc {
                dimension: Dimension::Tex3d,
                width: 256,
                height: 256,
                depth: 64,
                mips: 1,
                element_bytes: 4,
                block: 1,
                samples: 1,
                swizzle: Swizzle::SW_64KB_S,
            },
            0,
            0,
            extra_pitch,
        );
    }
}

#[test]
fn detile_helpers_are_bounded_across_callers() {
    let busy = AtomicUsize::new(0);
    let a = Helpers::take(&busy, 3);
    assert_eq!(a.0, 3);
    let b = Helpers::take(&busy, 3);
    assert_eq!(b.0, 0);
    drop(a);
    let c = Helpers::take(&busy, 2);
    let d = Helpers::take(&busy, 3);
    assert_eq!((c.0, d.0), (2, 1));
    drop((b, c, d));
    assert_eq!(busy.load(Ordering::SeqCst), 0);

    let peak = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..8 {
            s.spawn(|| {
                for _ in 0..2000 {
                    let h = Helpers::take(&busy, 3);
                    peak.fetch_max(busy.load(Ordering::SeqCst), Ordering::SeqCst);
                    drop(h);
                }
            });
        }
    });
    assert!(peak.load(Ordering::SeqCst) <= DETILE_HELPERS);
    assert_eq!(busy.load(Ordering::SeqCst), 0);
}

#[test]
fn large_detiles_at_once_share_the_helpers() {
    let start = std::sync::Barrier::new(4);
    std::thread::scope(|s| {
        for extra_pitch in [0, 64, 0, 64] {
            let start = &start;
            s.spawn(move || {
                verify_roundtrip_after(
                    Desc {
                        dimension: Dimension::Tex2d,
                        width: 2048,
                        height: 2048,
                        depth: 1,
                        mips: 1,
                        element_bytes: 4,
                        block: 1,
                        samples: 1,
                        swizzle: Swizzle::SW_64KB_S,
                    },
                    0,
                    0,
                    extra_pitch,
                    &|| {
                        start.wait();
                    },
                );
            });
        }
    });
}

fn desc(
    dimension: Dimension,
    [width, height, depth]: [u32; 3],
    mips: u32,
    element_bytes: u32,
    block: u32,
    swizzle: Swizzle,
) -> Desc {
    Desc {
        dimension,
        width,
        height,
        depth,
        mips,
        element_bytes,
        block,
        samples: 1,
        swizzle,
    }
}

fn fill_pattern(buf: &mut [u8], seed: u64) {
    let mut x = seed ^ 0x9e37_79b9_7f4a_7c15;
    for chunk in buf.chunks_mut(8) {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        let bytes = x.wrapping_mul(0x2545_f491_4f6c_dd1d).to_le_bytes();
        chunk.copy_from_slice(&bytes[..chunk.len()]);
    }
}

fn verify_layout(d: Desc, extra_row_pad: usize) {
    let layout = Layout::new(&d).expect("valid layout");
    assert!(layout.addressable());
    let mut tiled = vec![0u8; layout.size as usize];
    fill_pattern(&mut tiled, 0x1234_5678);
    let bpe = d.element_bytes as usize;
    let slices = if d.dimension == Dimension::Tex3d {
        1
    } else {
        layout.slices
    };

    for mip in 0..d.mips {
        let m = &layout.mips[mip as usize];
        let row_bytes = m.width as usize * bpe;
        let row_pitch = (row_bytes + extra_row_pad).next_multiple_of(256);
        let depth_pitch = row_pitch * m.height as usize;
        let linear_len = depth_pitch * m.depth as usize;
        let mut linear = vec![0xAAu8; linear_len];

        for slice in 0..slices {
            linear.fill(0xAA);
            layout
                .detile(&tiled, mip, slice, &mut linear, row_pitch, depth_pitch)
                .unwrap();
            let mut retiled = vec![0x5Au8; layout.size as usize];
            layout
                .tile(&mut retiled, mip, slice, &linear, row_pitch, depth_pitch)
                .unwrap();

            for z in 0..m.depth {
                let z_arg = if d.dimension == Dimension::Tex3d {
                    z
                } else {
                    slice
                };
                for y in 0..m.height {
                    for x in 0..m.width {
                        let off = layout.offset(mip, x, y, z_arg).unwrap() as usize;
                        let lin =
                            z as usize * depth_pitch + y as usize * row_pitch + x as usize * bpe;
                        assert_eq!(
                            &linear[lin..lin + bpe],
                            &tiled[off..off + bpe],
                            "detile {d:?} m={mip} ({x},{y},{z})"
                        );
                        assert_eq!(
                            &retiled[off..off + bpe],
                            &tiled[off..off + bpe],
                            "tile {d:?} m={mip} ({x},{y},{z})"
                        );
                    }
                }
            }

            // Also verify detile on a truncated buffer of exact `bytes_from(mip)` length.
            let min_bytes = layout.bytes_from(mip) as usize;
            if min_bytes < tiled.len() {
                let mut linear_min = vec![0x55u8; linear_len];
                layout
                    .detile(
                        &tiled[..min_bytes],
                        mip,
                        slice,
                        &mut linear_min,
                        row_pitch,
                        depth_pitch,
                    )
                    .unwrap();
                for z in 0..m.depth {
                    for y in 0..m.height {
                        let row = z as usize * depth_pitch + y as usize * row_pitch;
                        assert_eq!(
                            &linear_min[row..row + row_bytes],
                            &linear[row..row + row_bytes]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn detile_and_tile_match_offset_across_2d_swizzles_sizes_and_mips() {
    let swizzles = [
        Swizzle::LINEAR,
        Swizzle::SW_256B_S,
        Swizzle::SW_256B_D,
        Swizzle::SW_4KB_S,
        Swizzle::SW_4KB_D,
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_D,
    ];
    // Power-of-two, odd, non-block-aligned, partial/multi macro-tiles, and mip tails.
    let shapes: &[(u32, u32, u32, u32)] = &[
        (1, 1, 1, 1),
        (3, 5, 1, 1),
        (13, 7, 1, 4),
        (65, 67, 1, 7),
        (128, 128, 2, 8),
        (260, 132, 1, 5),
    ];
    for swizzle in swizzles {
        for &bpe in &[1u32, 2, 4, 8, 16] {
            let blk = if bpe >= 8 { 4 } else { 1 };
            for &(w, h, depth, mips) in shapes {
                verify_layout(
                    desc(
                        Dimension::Tex2d,
                        [w * blk, h * blk, depth],
                        mips,
                        bpe,
                        blk,
                        swizzle,
                    ),
                    0,
                );
            }
        }
    }
}

#[test]
fn detile_and_tile_match_offset_for_non_minimal_pitch_and_odd_blocks() {
    for swizzle in [
        Swizzle::SW_64KB_S,
        Swizzle::SW_64KB_D,
        Swizzle::SW_4KB_S,
        Swizzle::SW_4KB_D,
    ] {
        for &bpe in &[1u32, 2, 4, 8, 16] {
            verify_layout(
                desc(Dimension::Tex2d, [197, 131, 1], 4, bpe, 1, swizzle),
                512,
            );
        }
    }
}

#[test]
fn sw4kb_metadata_matches_bc_offsets_including_mip_tails() {
    fn deposit(mut value: u32, mut mask: u32) -> u32 {
        let mut bits = 0;
        while mask != 0 {
            bits |= (value & 1) << mask.trailing_zeros();
            mask &= mask - 1;
            value >>= 1;
        }
        bits
    }

    for bytes in [8, 16] {
        let d = desc(Dimension::Tex2d, [1001, 517, 2], 10, bytes, 4, Swizzle::SW_4KB_S);
        let l = Layout::new(&d).unwrap();
        assert!(l.sw4kb_address(0, 2).is_none());
        assert!(l.sw4kb_address(d.mips, 0).is_none());
        for mip in 0..d.mips {
            let m = &l.mips[mip as usize];
            let a = l.sw4kb_address(mip, 1).unwrap();
            for y in 0..m.height {
                for x in 0..m.width {
                    let (tx, ty) = (x + a.tail_x, y + a.tail_y);
                    let block = (ty >> a.y_shift) * a.pitch_blocks + (tx >> a.x_shift);
                    let within = deposit(tx, a.x_mask) | deposit(ty, a.y_mask);
                    let relative = u64::from(block * 4096 + within);
                    assert!(relative + u64::from(bytes) <= a.size);
                    assert_eq!(a.offset + relative, l.offset(mip, x, y, 1).unwrap());
                }
            }
        }
    }
}

#[test]
fn odd_bc_mips_accept_the_exact_tiled_prefix() {
    for element_bytes in [8, 16] {
        let d = desc(
            Dimension::Tex2d,
            [517, 269, 1],
            8,
            element_bytes,
            4,
            Swizzle::SW_4KB_D,
        );
        verify_layout(d, 17);

        let layout = Layout::new(&d).unwrap();
        // Test both a standard mip and the first mip sharing the tail.
        for mip in [1, layout.first_tail_mip] {
            let m = &layout.mips[mip as usize];
            let row_pitch = m.width as usize * element_bytes as usize + 5;
            let depth_pitch = row_pitch * m.height as usize;
            let mut linear = vec![0x3C; depth_pitch];
            let tiled_len = layout.bytes_from(mip) as usize;
            assert!(tiled_len < layout.size as usize);
            let mut tiled = vec![0x5A; tiled_len];

            layout.tile(&mut tiled, mip, 0, &linear, row_pitch, depth_pitch).unwrap();
            layout.detile(&tiled, mip, 0, &mut linear, row_pitch, depth_pitch).unwrap();
            assert!(linear.iter().all(|&b| b == 0x3C));

            assert_eq!(
                layout.tile(&mut tiled[..tiled_len - 1], mip, 0, &linear, row_pitch, depth_pitch),
                Err(Error::TooSmall)
            );
            assert_eq!(
                layout.detile(&tiled[..tiled_len - 1], mip, 0, &mut linear, row_pitch, depth_pitch),
                Err(Error::TooSmall)
            );
        }
    }
}

#[test]
fn thick_3d_slabs_repeat_the_whole_mip_chain() {
    let d = desc(Dimension::Tex3d, [128, 128, 64], 8, 4, 1, Swizzle::SW_64KB_S);
    let layout = Layout::new(&d).unwrap();
    assert_eq!(layout.block, [32, 32, 16]);
    assert_eq!(layout.slices, 4);
    assert_eq!(layout.first_tail_mip, 3);
    assert_eq!(layout.mips[2].offset, 64 * 1024);
    assert_eq!(layout.mips[1].offset, 128 * 1024);
    assert_eq!(layout.mips[0].offset, 384 * 1024);
    assert_eq!(layout.slice_size, 1408 * 1024);
    assert_eq!(layout.size, 4 * 1408 * 1024);
    assert_eq!(layout.offset(0, 0, 0, 16).unwrap(), 1792 * 1024);
    assert_eq!(layout.offset(1, 0, 0, 16).unwrap(), 1536 * 1024);
    for mip in layout.first_tail_mip..d.mips {
        let tail = layout.mips[mip as usize].tail.unwrap();
        assert_eq!(layout.offset(mip, 0, 0, 0).unwrap(), u64::from(tail.offset));
    }
    verify_layout(d, 0);
}

// Seed each copy direction independently at the first texel of slab 1.
// A round trip alone also passes when both copies use the wrong stride.
fn check_second_slab_rgba8(layout: &Layout, address: usize) {
    assert_eq!(layout.offset(0, 0, 0, 16).unwrap(), address as u64);
    let row = layout.desc.width as usize * 4;
    let depth = row * layout.desc.height as usize;
    let at = 16 * depth;
    let mut linear = vec![0; depth * layout.desc.depth as usize];
    let mut tiled = vec![0; layout.size as usize];
    tiled[address..address + 4].copy_from_slice(&[1, 2, 3, 4]);
    layout
        .detile(&tiled, 0, 0, &mut linear, row, depth)
        .unwrap();
    assert_eq!(&linear[at..at + 4], &[1, 2, 3, 4]);

    tiled.fill(0);
    linear.fill(0);
    linear[at..at + 4].copy_from_slice(&[5, 6, 7, 8]);
    layout.tile(&mut tiled, 0, 0, &linear, row, depth).unwrap();
    assert_eq!(&tiled[address..address + 4], &[5, 6, 7, 8]);
}

#[test]
fn thick_3d_full_chain_matches_gfx10_slab_addresses() {
    // larpcity/larp#3845. Per 16-slice slab, addrlib places one 64 KiB
    // tail block, one block of mip 1 and four blocks of mip 0.
    let tex = Texture::new(&texture(Dimension::Tex3d, [64, 64, 32], 0, 28)).unwrap();
    let layout = &tex.planes[0].layout;
    assert_eq!(layout.block, [32, 32, 16]);
    assert_eq!(layout.first_tail_mip, 2);
    assert_eq!(layout.slices, 2);
    assert_eq!(layout.slice_size, 0x60000);
    assert_eq!(tex.size, 0xc0000);
    assert_eq!(layout.bytes_from(1), 0xc0000);
    assert_eq!(layout.offset(2, 0, 0, 0).unwrap(), 0x8000);
    assert_eq!(layout.offset(1, 0, 0, 0).unwrap(), 0x10000);
    assert_eq!(layout.offset(0, 0, 0, 0).unwrap(), 0x20000);
    check_second_slab_rgba8(layout, 0x80000);
}

#[test]
fn thick_3d_deep_tail_repeats_in_every_slab() {
    let d = desc(Dimension::Tex3d, [16, 16, 64], 7, 4, 1, Swizzle::SW_64KB_S);
    let layout = Layout::new(&d).unwrap();
    assert_eq!(layout.first_tail_mip, 0);
    assert!(layout.mips.iter().all(|m| m.tail.is_some()));
    assert_eq!(layout.slices, 4);
    assert_eq!(layout.slice_size, 0x10000);
    assert_eq!(layout.size, 0x40000);
    // GFX10 SW_64K_S3 places the first tail mip at x=16 (address bit 15).
    check_second_slab_rgba8(&layout, 0x18000);
    assert_eq!(layout.offset(0, 0, 0, 48).unwrap(), 0x38000);
    verify_layout(d, 0);

    let no_chain = Layout::new(&Desc { mips: 1, ..d }).unwrap();
    assert_eq!(no_chain.size, 4 * 64 * 1024);
    assert_eq!(no_chain.offset(0, 0, 0, 48).unwrap(), 3 * 64 * 1024);
}

#[test]
fn thick_3d_partial_slabs_reserve_whole_chains() {
    for (depth, slabs) in [(8, 1), (17, 2)] {
        let d = desc(
            Dimension::Tex3d,
            [64, 64, depth],
            7,
            4,
            1,
            Swizzle::SW_64KB_S,
        );
        let layout = Layout::new(&d).unwrap();
        assert_eq!(layout.slices, slabs);
        assert_eq!(layout.size, u64::from(slabs) * 0x60000);
        assert_eq!(layout.offset(0, 0, 0, depth), Err(Error::Invalid));
        let last = if depth == 8 { 0x20490 } else { 0x80000 };
        assert_eq!(layout.offset(0, 0, 0, depth - 1).unwrap(), last);

        let single = Layout::new(&Desc { mips: 1, ..d }).unwrap();
        assert_eq!(single.slice_size, 0x40000);
        assert_eq!(single.size, u64::from(slabs) * 0x40000);
        assert_eq!(single.mips[0].depth_pitch, slabs * 16);
    }
}

#[test]
fn thick_3d_bc_blocks_match_gfx10_at_the_far_corner() {
    // Altroo's compiled addrlib case on larpcity/larp#4123. Coordinates
    // are in 16-byte blocks, including the partial blocks at both edges.
    let d = desc(Dimension::Tex3d, [61, 53, 31], 6, 16, 4, Swizzle::SW_64KB_S);
    let layout = Layout::new(&d).unwrap();
    assert_eq!(layout.offset(0, 15, 13, 30).unwrap(), 0x3fee0);
}

#[test]
fn detile_and_tile_match_offset_for_3d_thick_and_1d() {
    for swizzle in [Swizzle::LINEAR, Swizzle::SW_4KB_S, Swizzle::SW_64KB_S] {
        for &bpe in &[1u32, 2, 4, 8, 16] {
            verify_layout(desc(Dimension::Tex3d, [35, 19, 19], 4, bpe, 1, swizzle), 0);
        }
    }
    for swizzle in [
        Swizzle::LINEAR,
        Swizzle::SW_256B_S,
        Swizzle::SW_4KB_S,
        Swizzle::SW_64KB_S,
    ] {
        for &bpe in &[1u32, 4, 16] {
            verify_layout(desc(Dimension::Tex1d, [137, 1, 3], 3, bpe, 1, swizzle), 0);
        }
    }
}

#[test]
fn detile_and_tile_handle_unaligned_slices_and_tight_pitches() {
    let layout = Layout::new(&desc(
        Dimension::Tex2d,
        [133, 71, 1],
        1,
        4,
        1,
        Swizzle::SW_64KB_S,
    ))
    .unwrap();
    let m = &layout.mips[0];
    let row_pitch = m.width as usize * 4 + 3;
    let depth_pitch = row_pitch * m.height as usize;
    let mut tiled_buf = vec![0u8; layout.size as usize + 3];
    fill_pattern(&mut tiled_buf, 0xABCD_EF01);
    let tiled = &tiled_buf[1..1 + layout.size as usize];
    let mut linear_buf = vec![0xEEu8; depth_pitch + 3];
    let linear = &mut linear_buf[1..1 + depth_pitch];
    let mut retiled_buf = vec![0x33u8; layout.size as usize + 3];
    let retiled = &mut retiled_buf[1..1 + layout.size as usize];

    layout
        .detile(tiled, 0, 0, linear, row_pitch, depth_pitch)
        .unwrap();
    layout
        .tile(retiled, 0, 0, linear, row_pitch, depth_pitch)
        .unwrap();
    for y in 0..m.height {
        for x in 0..m.width {
            let off = layout.offset(0, x, y, 0).unwrap() as usize;
            let lin = y as usize * row_pitch + x as usize * 4;
            assert_eq!(&linear[lin..lin + 4], &tiled[off..off + 4]);
            assert_eq!(&retiled[off..off + 4], &tiled[off..off + 4]);
        }
    }
}

#[test]
fn swizzle_tables_select_coalesced_strips_for_all_thin_patterns() {
    for block_idx in 0..3 {
        for elem_log2 in 0..5 {
            assert_eq!(
                SWIZZLE_TABLES[0][elem_log2][block_idx].strip,
                StripKind::Rows4x16
            );
        }
        assert_eq!(SWIZZLE_TABLES[1][0][block_idx].strip, StripKind::SingleRow);
        assert_eq!(SWIZZLE_TABLES[1][1][block_idx].strip, StripKind::Rows4x16);
        assert_eq!(SWIZZLE_TABLES[1][2][block_idx].strip, StripKind::Rows4x16);
        assert_eq!(SWIZZLE_TABLES[1][3][block_idx].strip, StripKind::Rows2x16);
        assert_eq!(SWIZZLE_TABLES[1][4][block_idx].strip, StripKind::Rows2x32);
    }
    // Every table a layout can select copies whole runs (`copy_block`
    // has no per-element row path); thick ones copy a row at a time.
    // Thick tables exist for 4 KiB and 64 KiB blocks only.
    for (kind, by_element) in SWIZZLE_TABLES.iter().enumerate() {
        for by_block in by_element {
            for (block_idx, table) in by_block.iter().enumerate() {
                if kind == 2 && block_idx == 0 {
                    continue;
                }
                assert!(
                    matches!(table.run_bytes, 4 | 8 | 16 | 32),
                    "kind {kind} block {block_idx}: run_bytes {}",
                    table.run_bytes
                );
                if kind == 2 {
                    assert_eq!(table.strip, StripKind::SingleRow, "thick block {block_idx}");
                }
            }
        }
    }
}

/// Main's (eb85fe36) element-run walk, kept as an oracle for the
/// macro-tile copies. Its offsets come from `pattern` and `spread`
/// directly, not from the swizzle tables, so a wrong table entry shows
/// up as a difference. Main copied equal runs as fixed-size chunks; the
/// bytes are the same as copying every run with `copy_run`, done here.
fn reference_walk<const DETILE: bool>(
    l: &Layout,
    src: &[u8],
    dst: &mut [u8],
    mip: u32,
    slice: u32,
    row_pitch: usize,
    depth_pitch: usize,
) -> Result<(), Error> {
    let m = l.mips.get(mip as usize).ok_or(Error::Invalid)?;
    let depth = m.depth;
    let first = if l.desc.dimension == Dimension::Tex3d {
        if slice != 0 {
            return Err(Error::Invalid);
        }
        0
    } else {
        slice
    };
    if first >= l.slices {
        return Err(Error::Invalid);
    }
    if !l.addressable() {
        return Err(Error::Unsupported);
    }
    let n = l.desc.element_bytes as usize;
    let bytes = m.width as usize * n;
    let need = (depth as usize - 1)
        .checked_mul(depth_pitch)
        .zip((m.height as usize - 1).checked_mul(row_pitch))
        .and_then(|(depth_offset, row_offset)| depth_offset.checked_add(row_offset))
        .and_then(|offset| offset.checked_add(bytes))
        .ok_or(Error::TooSmall)?;
    let (tiled_len, linear_len) = if DETILE {
        (src.len(), dst.len())
    } else {
        (dst.len(), src.len())
    };
    if tiled_len < l.bytes_from(mip) as usize || linear_len < need || row_pitch < bytes {
        return Err(Error::TooSmall);
    }
    if l.desc.swizzle == Swizzle::LINEAR {
        for z in 0..depth {
            let (s, _) = l.split(first + z);
            let base = u64::from(s) * l.slice_size + m.offset;
            for y in 0..m.height {
                let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
                let tiled_row = base + u64::from(y) * u64::from(m.pitch) * n as u64;
                copy_run::<DETILE>(src, dst, tiled_row as usize, linear_row, bytes);
            }
        }
        return Ok(());
    }
    let kind = if l.thick {
        2
    } else {
        usize::from(l.desc.swizzle.display())
    };
    let block_log2 = l.desc.swizzle.block_log2().expect("tiled swizzle");
    let pattern = pattern(kind, l.desc.element_bytes.trailing_zeros(), block_log2)
        .map(|bits| spread(&bits));
    let log2 = l.alignment.trailing_zeros();
    let [bw_l2, bh_l2, _] = l.block_log2;
    let row = |y: u32, z: u32| {
        let y = y + m.tail.map_or(0, |t| t.y);
        let z = z + m.tail.map_or(0, |t| t.z);
        let blocks = u64::from(y >> bh_l2) * u64::from(m.pitch >> bw_l2);
        (blocks << log2)
            + u64::from(pattern[1][(y & ((1 << bh_l2) - 1)) as usize] | pattern[2][z as usize])
    };
    let column = |x: u32| {
        let x = x + m.tail.map_or(0, |t| t.x);
        (u64::from(x >> bw_l2) << log2)
            + u64::from(pattern[0][(x & ((1 << bw_l2) - 1)) as usize])
    };
    let mut runs = Vec::new();
    let mut first_linear = 0;
    let mut first_tiled = column(0) as usize;
    for x in 1..m.width {
        let offset = column(x) as usize;
        let at = x as usize * n;
        if offset != first_tiled + (at - first_linear) {
            runs.push((first_tiled, first_linear, at - first_linear));
            first_tiled = offset;
            first_linear = at;
        }
    }
    runs.push((first_tiled, first_linear, bytes - first_linear));
    for z in 0..depth {
        let (s, inner) = l.split(first + z);
        let base = u64::from(s) * l.slice_size + m.offset;
        for y in 0..m.height {
            let linear_row = z as usize * depth_pitch + y as usize * row_pitch;
            let tiled_row = (base + row(y, inner)) as usize;
            for &(tiled, linear, len) in &runs {
                copy_run::<DETILE>(src, dst, tiled_row + tiled, linear_row + linear, len);
            }
        }
    }
    Ok(())
}

/// Xorshift64: a seeded, reproducible source of test layouts.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len() as u64) as usize]
    }
}

/// Mips in a full chain for the largest side.
fn full_chain(sides: &[u32]) -> u32 {
    32 - sides.iter().copied().max().unwrap_or(1).leading_zeros()
}

/// Any description, valid or not: `Layout::new` sorts them out.
fn random_desc(rng: &mut Rng) -> Desc {
    let dimension = rng.pick(&[Dimension::Tex1d, Dimension::Tex2d, Dimension::Tex3d]);
    let width = 1 + rng.below(300) as u32;
    let height = match dimension {
        Dimension::Tex1d => 1,
        _ => 1 + rng.below(300) as u32,
    };
    let depth = match dimension {
        Dimension::Tex3d => 1 + rng.below(40) as u32,
        _ => 1 + rng.below(4) as u32,
    };
    let sides: &[u32] = match dimension {
        Dimension::Tex3d => &[width, height, depth],
        _ => &[width, height],
    };
    let mips = 1 + rng.below(u64::from(full_chain(sides))) as u32;
    let samples = if rng.below(16) == 0 {
        rng.pick(&[2, 4])
    } else {
        1
    };
    Desc {
        samples,
        ..desc(
            dimension,
            [width, height, depth],
            mips,
            rng.pick(&[1, 2, 4, 8, 16]),
            rng.pick(&[1, 4]),
            Swizzle(rng.below(30) as u32),
        )
    }
}

/// The first byte where two buffers differ, for a readable failure.
fn assert_same_bytes(got: &[u8], want: &[u8], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    if got == want {
        return;
    }
    if let Some(at) = got.iter().zip(want).position(|(a, b)| a != b) {
        panic!(
            "{what}: first difference at byte {at}: got {:#04x}, want {:#04x}",
            got[at], want[at]
        );
    }
}

/// Detiles and tiles every mip (and one past the last) of `l` with the
/// PR's walk and the reference, over random pitches, buffer lengths
/// (exact, one short, whole texture) and slices (one past the last
/// included), and compares the results and the whole buffers: bytes
/// outside the subresource and in row padding must stay untouched.
fn reference_bytes_from(l: &Layout, first: u32) -> u64 {
    let whole = first == 0
        || l.slices != 1
        || l.thick
        || l.desc.dimension == Dimension::Tex3d
        || l.desc.samples != 1
        || first >= l.desc.mips;
    if whole {
        return l.size;
    }
    l.mips[first as usize..]
        .iter()
        .map(|m| match m.tail {
            Some(_) => l.alignment,
            None => m.offset + u64::from(m.pitch) * u64::from(m.rows) * u64::from(l.desc.element_bytes),
        })
        .max()
        .unwrap_or(l.size)
        .min(l.size)
}

fn check_against_reference(l: &Layout, rng: &mut Rng) {
    let n = l.desc.element_bytes as usize;
    let slices = if l.desc.dimension == Dimension::Tex3d {
        1
    } else {
        l.slices
    };
    let mut tiled_full = vec![0u8; l.size as usize];
    fill_pattern(&mut tiled_full, rng.next());
    for mip in 0..=l.desc.mips {
        let (width, height, depth) = l
            .mips
            .get(mip as usize)
            .map_or((1, 1, 1), |m| (m.width, m.height, m.depth));
        let bytes = width as usize * n;
        let from_u64 = l.bytes_from(mip);
        assert_eq!(from_u64, reference_bytes_from(l, mip), "{:?} mip={mip}", l.desc);
        let from = from_u64 as usize;
        for trial in 0..2 {
            let row_pitch = bytes + rng.pick(&[0, 3, 256]);
            let depth_pitch = row_pitch * height as usize + rng.pick(&[0, 5]);
            let need =
                (depth as usize - 1) * depth_pitch + (height as usize - 1) * row_pitch + bytes;
            // Trial 0 fits; trial 1 may be short or name a missing slice.
            let (linear_len, tiled_len, slice) = if trial == 0 {
                let slice = rng.below(u64::from(slices)) as u32;
                (need, rng.pick(&[from, l.size as usize]), slice)
            } else {
                let slice = rng.below(u64::from(slices) + 1) as u32;
                let tiled_len = rng.pick(&[from.saturating_sub(1), from, l.size as usize]);
                (need - rng.pick(&[0, 1]), tiled_len, slice)
            };
            let ctx = format!(
                "{:?} mip={mip} slice={slice} row_pitch={row_pitch} \
                 depth_pitch={depth_pitch} linear_len={linear_len} tiled_len={tiled_len}",
                l.desc
            );
            let tiled = &tiled_full[..tiled_len];

            let mut want = vec![0xAAu8; linear_len];
            let mut got = want.clone();
            let want_result =
                reference_walk::<true>(l, tiled, &mut want, mip, slice, row_pitch, depth_pitch);
            let got_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                l.detile(tiled, mip, slice, &mut got, row_pitch, depth_pitch)
            }))
            .unwrap_or_else(|_| panic!("detile panicked: {ctx}"));
            assert_eq!(got_result, want_result, "detile result: {ctx}");
            assert_same_bytes(&got, &want, &format!("detile bytes: {ctx}"));

            let mut linear = vec![0u8; linear_len];
            fill_pattern(&mut linear, rng.next());
            let mut want = tiled.to_vec();
            let mut got = want.clone();
            let want_result = reference_walk::<false>(
                l,
                &linear,
                &mut want,
                mip,
                slice,
                row_pitch,
                depth_pitch,
            );
            let got_result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                l.tile(&mut got, mip, slice, &linear, row_pitch, depth_pitch)
            }))
            .unwrap_or_else(|_| panic!("tile panicked: {ctx}"));
            assert_eq!(got_result, want_result, "tile result: {ctx}");
            assert_same_bytes(&got, &want, &format!("tile bytes: {ctx}"));
        }
    }
}

#[test]
fn detile_and_tile_match_reference_walk() {
    const SHAPES_2D: [[u32; 2]; 10] = [
        [1, 1],
        [2, 3],
        [15, 17],
        [16, 16],
        [17, 4],
        [255, 257],
        [256, 256],
        [257, 129],
        [1024, 4],
        [4, 1024],
    ];
    const SHAPES_3D: [[u32; 3]; 4] = [[1, 1, 1], [8, 8, 8], [33, 17, 9], [64, 32, 33]];
    let mut rng = Rng(0x1716_5eed_d00d_f00d);
    let check = |d: Desc, rng: &mut Rng| match Layout::new(&d) {
        Ok(l) => {
            check_against_reference(&l, rng);
            1
        }
        Err(_) => 0,
    };
    let mut checked = 0;
    for swizzle in [0, 1, 2, 5, 6, 9, 10].map(Swizzle) {
        for element_bytes in [1, 2, 4, 8, 16] {
            for block in [1, 4] {
                for [w, h] in SHAPES_2D {
                    for mips in [1, full_chain(&[w, h])] {
                        let d = desc(
                            Dimension::Tex2d,
                            [w, h, 1],
                            mips,
                            element_bytes,
                            block,
                            swizzle,
                        );
                        checked += check(d, &mut rng);
                    }
                }
                for shape in SHAPES_3D {
                    for mips in [1, full_chain(&shape)] {
                        let d =
                            desc(Dimension::Tex3d, shape, mips, element_bytes, block, swizzle);
                        checked += check(d, &mut rng);
                    }
                }
            }
        }
    }
    // 7 swizzles x 5 sizes x 2 blocks x 10 shapes x 2 chains, plus the
    // 3D shapes of the 3 swizzles 3D textures can use.
    assert_eq!(checked, 7 * 5 * 2 * 10 * 2 + 3 * 5 * 2 * 4 * 2);
    checked = 0;
    for _ in 0..500 {
        let d = random_desc(&mut rng);
        checked += check(d, &mut rng);
    }
    assert!(
        checked > 100,
        "only {checked} random descriptions were valid"
    );
}

#[test]
fn mip_tails_align_to_coalesced_runs_and_strips() {
    let mut checked = 0usize;
    let mut checked_tails = 0usize;
    for swizzle in [1, 2, 5, 6, 9, 10, 17, 18, 21, 22, 24, 25, 26].map(Swizzle) {
        for element_bytes in [1, 2, 4, 8, 16] {
            for block in [1, 4] {
                for &(dimension, shape) in &[
                    (Dimension::Tex1d, [257, 1, 1]),
                    (Dimension::Tex2d, [129, 127, 1]),
                    (Dimension::Tex2d, [256, 256, 3]),
                    (Dimension::Tex3d, [64, 33, 19]),
                ] {
                    let d = desc(
                        dimension,
                        shape,
                        full_chain(&shape),
                        element_bytes,
                        block,
                        swizzle,
                    );
                    let Ok(l) = Layout::new(&d) else {
                        continue;
                    };
                    checked += 1;
                    for mip in 0..=d.mips {
                        assert_eq!(l.bytes_from(mip), reference_bytes_from(&l, mip));
                    }
                    let Some(table) = l.table.map(|t| t.0) else {
                        continue;
                    };
                    let strip_rows = match table.strip {
                        StripKind::Rows4x16 => 4,
                        StripKind::Rows2x32 | StripKind::Rows2x16 => 2,
                        StripKind::SingleRow => 1,
                    };
                    for m in &l.mips {
                        let Some(tail) = m.tail else { continue };
                        checked_tails += 1;
                        assert_eq!(m.offset, 0);
                        assert_eq!(tail.z, 0);
                        assert!((tail.x as usize).is_multiple_of(table.run_elems));
                        assert!((tail.y as usize).is_multiple_of(strip_rows));
                        assert!(tail.x + m.width <= l.block[0]);
                        assert!(tail.y + m.height <= l.block[1]);
                    }
                }
            }
        }
    }
    // Keep lower bound tolerant of stacked validation PRs (e.g. #2037 1D BC checks).
    assert!(checked >= 350, "only {checked} layouts checked");
    assert!(checked_tails >= 350, "only {checked_tails} tail mips checked");
}

#[test]
fn formats_give_their_element_and_whether_stencil_is_a_plane() {
    let of = |bytes, block, stencil| {
        Some(Format {
            bytes,
            block,
            stencil,
        })
    };
    // R32G32B32A32_FLOAT, R8G8B8A8_UNORM, R8_UNORM, B5G6R5_UNORM.
    assert_eq!(format(2), of(16, 1, false));
    assert_eq!(format(28), of(4, 1, false));
    assert_eq!(format(61), of(1, 1, false));
    assert_eq!(format(85), of(2, 1, false));
    // D32_FLOAT_S8X24_UINT, D24_UNORM_S8_UINT; D32_FLOAT and D16_UNORM
    // have no stencil.
    assert_eq!(format(20), of(4, 1, true));
    assert_eq!(format(45), of(4, 1, true));
    assert_eq!(format(40), of(4, 1, false));
    assert_eq!(format(55), of(2, 1, false));
    // BC1, BC4 in 8-byte blocks; BC3, BC5, BC7 in 16-byte ones.
    assert_eq!(format(71), of(8, 4, false));
    assert_eq!(format(80), of(8, 4, false));
    assert_eq!(format(77), of(16, 4, false));
    assert_eq!(format(83), of(16, 4, false));
    assert_eq!(format(98), of(16, 4, false));
    // UNKNOWN, R32G32B32_FLOAT, R1_UNORM, R8G8_B8G8_UNORM, NV12.
    for dxgi in [0, 6, 66, 68, 103] {
        assert_eq!(format(dxgi), None);
    }
}

fn texture(dimension: Dimension, size: [u32; 3], mips: u32, format: u32) -> TextureDesc {
    TextureDesc {
        dimension,
        width: size[0],
        height: size[1],
        depth_or_array: size[2],
        mips,
        format,
        samples: 1,
        swizzle: Swizzle::SW_64KB_S,
    }
}

#[test]
fn a_stencil_plane_follows_the_depth_plane_at_its_own_alignment() {
    // D24_UNORM_S8_UINT: 4-byte depth in 128x128 blocks, 1-byte stencil
    // in 256x256 ones.
    let d = texture(Dimension::Tex2d, [200, 64, 1], 1, 45);

    let tiled = Texture::new(&d).unwrap();
    let linear = Texture::new(&TextureDesc {
        swizzle: Swizzle::LINEAR,
        ..d
    })
    .unwrap();

    let planes = |t: &Texture| -> Vec<(u64, bool, u32, u64)> {
        t.planes
            .iter()
            .map(|p| {
                (
                    p.offset,
                    p.stencil,
                    p.layout.desc.element_bytes,
                    p.layout.size,
                )
            })
            .collect()
    };
    assert_eq!(
        planes(&tiled),
        [(0, false, 4, 2 << 16), (2 << 16, true, 1, 1 << 16)]
    );
    assert_eq!((tiled.size, tiled.alignment), (3 << 16, 1 << 16));
    // Rows of 256 bytes or a multiple: 200 texels take 1024 and 256.
    assert_eq!(
        planes(&linear),
        [(0, false, 4, 64 * 1024), (64 * 1024, true, 1, 64 * 256)]
    );
    assert_eq!((linear.size, linear.alignment), (64 * 1280, 256));
    // D32_FLOAT is one plane.
    let depth_only = Texture::new(&TextureDesc { format: 40, ..d }).unwrap();
    assert_eq!(planes(&depth_only), [(0, false, 4, 2 << 16)]);
}

#[test]
fn no_mip_count_means_the_full_chain_of_the_largest_side() {
    let mips = |d: TextureDesc| Texture::new(&d).map(|t| t.planes[0].layout.desc.mips);

    assert_eq!(mips(texture(Dimension::Tex2d, [64, 5, 1], 0, 28)), Ok(7));
    assert_eq!(mips(texture(Dimension::Tex2d, [1, 1, 1], 0, 28)), Ok(1));
    assert_eq!(mips(texture(Dimension::Tex2d, [100, 300, 1], 0, 28)), Ok(9));
    // An array's size is no side; a 3D texture's depth is.
    assert_eq!(mips(texture(Dimension::Tex2d, [4, 4, 64], 0, 28)), Ok(3));
    assert_eq!(mips(texture(Dimension::Tex3d, [4, 4, 64], 0, 28)), Ok(7));
    assert_eq!(mips(texture(Dimension::Tex2d, [64, 64, 1], 3, 28)), Ok(3));
    // A format without a layout, and no size.
    assert_eq!(
        mips(texture(Dimension::Tex2d, [64, 64, 1], 1, 6)),
        Err(Error::Invalid)
    );
    assert_eq!(
        mips(texture(Dimension::Tex2d, [0, 64, 1], 0, 28)),
        Err(Error::Invalid)
    );
}

#[test]
fn descriptions_that_make_no_texture_are_refused() {
    let good = desc(Dimension::Tex2d, [64, 64, 1], 1, 4, 1, Swizzle::SW_64KB_S);
    assert!(Layout::new(&good).is_ok());
    let bad = [
        Desc { width: 0, ..good },
        Desc {
            height: MAX_EXTENT + 1,
            ..good
        },
        Desc { depth: 0, ..good },
        Desc { mips: 0, ..good },
        Desc {
            mips: MAX_MIPS + 1,
            ..good
        },
        Desc {
            element_bytes: 3,
            ..good
        },
        Desc {
            element_bytes: 32,
            ..good
        },
        Desc { block: 2, ..good },
        Desc { samples: 3, ..good },
        Desc {
            samples: 16,
            ..good
        },
        // Multisampling is for 2D textures without mips.
        Desc {
            samples: 4,
            mips: 2,
            ..good
        },
        Desc {
            samples: 4,
            dimension: Dimension::Tex3d,
            ..good
        },
        Desc {
            dimension: Dimension::Tex1d,
            ..good
        },
        // No such mode, and one a 3D texture cannot use.
        Desc {
            swizzle: Swizzle(3),
            ..good
        },
        Desc {
            dimension: Dimension::Tex3d,
            swizzle: Swizzle::SW_256B_S,
            ..good
        },
    ];
    for d in bad {
        assert_eq!(Layout::new(&d), Err(Error::Invalid), "{d:?}");
    }
}

#[test]
fn positions_outside_a_mip_and_xor_modes_have_no_offset() {
    let d = desc(Dimension::Tex2d, [64, 32, 2], 3, 4, 1, Swizzle::SW_64KB_S);
    let layout = Layout::new(&d).unwrap();

    assert!(layout.offset(2, 15, 7, 1).is_ok());
    assert_eq!(layout.offset(2, 16, 7, 1), Err(Error::Invalid));
    assert_eq!(layout.offset(2, 15, 8, 1), Err(Error::Invalid));
    assert_eq!(layout.offset(2, 15, 7, 2), Err(Error::Invalid));
    assert_eq!(layout.offset(3, 0, 0, 0), Err(Error::Invalid));
    assert_eq!(
        (layout.subresource_depth(2), layout.subresource_depth(3)),
        (1, 0)
    );

    let xor = Layout::new(&Desc {
        swizzle: Swizzle::SW_64KB_S_X,
        ..d
    })
    .unwrap();
    assert!(!xor.addressable());
    assert_eq!(xor.size, layout.size);
    assert_eq!(xor.offset(0, 0, 0, 0), Err(Error::Unsupported));
    assert_eq!(xor.offset(0, 64, 0, 0), Err(Error::Invalid));
    let mut linear = [0; 64 * 32 * 4];
    let tiled = vec![0; xor.size as usize];
    assert_eq!(
        xor.detile(&tiled, 0, 0, &mut linear, 256, 0),
        Err(Error::Unsupported)
    );
}

#[test]
fn copies_refuse_buffers_and_pitches_too_small_for_the_mip() {
    let d = desc(Dimension::Tex2d, [64, 32, 2], 1, 4, 1, Swizzle::SW_4KB_S);
    let layout = Layout::new(&d).unwrap();
    let mut tiled = vec![0; layout.size as usize];
    let mut linear = vec![0; 256 * 32];

    assert_eq!(layout.detile(&tiled, 0, 1, &mut linear, 256, 0), Ok(()));
    assert_eq!(layout.tile(&mut tiled, 0, 1, &linear, 256, 0), Ok(()));
    // No such mip or slice.
    assert_eq!(
        layout.detile(&tiled, 1, 0, &mut linear, 256, 0),
        Err(Error::Invalid)
    );
    assert_eq!(
        layout.detile(&tiled, 0, 2, &mut linear, 256, 0),
        Err(Error::Invalid)
    );
    // Rows closer than their bytes, and rows that leave the buffer: the
    // last one needs only its own bytes.
    let too_small = Err(Error::TooSmall);
    assert_eq!(layout.detile(&tiled, 0, 0, &mut linear, 255, 0), too_small);
    assert_eq!(layout.detile(&tiled, 0, 0, &mut linear, 257, 0), too_small);
    assert_eq!(
        layout.detile(&tiled, 0, 0, &mut linear, usize::MAX, 0),
        too_small
    );
    let last = 31 * 256 + 255;
    assert_eq!(
        layout.detile(&tiled, 0, 0, &mut linear[..last], 256, 0),
        too_small
    );
    assert_eq!(
        layout.tile(&mut tiled, 0, 0, &linear[..last], 256, 0),
        too_small
    );
    // Tiled memory short of the texture.
    let short = layout.size as usize - 1;
    assert_eq!(
        layout.detile(&tiled[..short], 0, 0, &mut linear, 256, 0),
        too_small
    );
    assert_eq!(
        layout.tile(&mut tiled[..short], 0, 0, &linear, 256, 0),
        too_small
    );
}

#[test]
#[ignore = "benchmark"]
fn texture_detile_tile_throughput() {
    use std::hint::black_box;
    use std::time::Instant;

    let cases: &[(&str, Desc, usize)] = &[
        (
            "4K BC7 SW_64KB_S (16B)",
            desc(Dimension::Tex2d, [4096, 4096, 1], 1, 16, 4, Swizzle::SW_64KB_S),
            32,
        ),
        (
            "4K BC1 SW_64KB_S (8B)",
            desc(Dimension::Tex2d, [4096, 4096, 1], 1, 8, 4, Swizzle::SW_64KB_S),
            64,
        ),
        (
            "2K RGBA8 SW_64KB_S (4B)",
            desc(Dimension::Tex2d, [2048, 2048, 1], 1, 4, 1, Swizzle::SW_64KB_S),
            32,
        ),
        (
            "2K R16 SW_64KB_S (2B)",
            desc(Dimension::Tex2d, [2048, 2048, 1], 1, 2, 1, Swizzle::SW_64KB_S),
            64,
        ),
        (
            "2K R8 SW_64KB_S (1B)",
            desc(Dimension::Tex2d, [2048, 2048, 1], 1, 1, 1, Swizzle::SW_64KB_S),
            64,
        ),
        (
            "4K BC7 SW_64KB_D (16B)",
            desc(Dimension::Tex2d, [4096, 4096, 1], 1, 16, 4, Swizzle::SW_64KB_D),
            32,
        ),
        (
            "2K RGBA8 SW_64KB_D (4B)",
            desc(Dimension::Tex2d, [2048, 2048, 1], 1, 4, 1, Swizzle::SW_64KB_D),
            32,
        ),
        (
            "1K BC7 SW_4KB_S (16B)",
            desc(Dimension::Tex2d, [1024, 1024, 1], 1, 16, 4, Swizzle::SW_4KB_S),
            256,
        ),
    ];

    for &(label, d, iters) in cases {
        let layout = Layout::new(&d).unwrap();
        let m = &layout.mips[0];
        let row_pitch = (m.width as usize * d.element_bytes as usize).next_multiple_of(256);
        let depth_pitch = row_pitch * m.height as usize;
        let bytes = m.width as usize * m.height as usize * d.element_bytes as usize;
        let mut tiled = vec![0u8; layout.size as usize];
        fill_pattern(&mut tiled, 0xCAFE_BABE);
        let mut linear = vec![0u8; depth_pitch];

        layout
            .detile(&tiled, 0, 0, &mut linear, row_pitch, depth_pitch)
            .unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            layout
                .detile(
                    black_box(&tiled),
                    0,
                    0,
                    black_box(&mut linear),
                    row_pitch,
                    depth_pitch,
                )
                .unwrap();
        }
        let dt_detile = t0.elapsed();

        layout
            .tile(&mut tiled, 0, 0, &linear, row_pitch, depth_pitch)
            .unwrap();
        let t1 = Instant::now();
        for _ in 0..iters {
            layout
                .tile(
                    black_box(&mut tiled),
                    0,
                    0,
                    black_box(&linear),
                    row_pitch,
                    depth_pitch,
                )
                .unwrap();
        }
        let dt_tile = t1.elapsed();

        let total_gb = (bytes * iters) as f64 / 1e9;
        eprintln!(
            "{label:<25} detile: {:6.2} GB/s ({:6.2} ms/tex) | tile: {:6.2} GB/s ({:6.2} ms/tex)",
            total_gb / dt_detile.as_secs_f64(),
            dt_detile.as_secs_f64() * 1e3 / iters as f64,
            total_gb / dt_tile.as_secs_f64(),
            dt_tile.as_secs_f64() * 1e3 / iters as f64,
        );
    }

    let d = desc(
        Dimension::Tex2d,
        [4096, 4096, 1],
        13,
        16,
        4,
        Swizzle::SW_64KB_S,
    );
    let t2 = Instant::now();
    for _ in 0..100_000 {
        black_box(Layout::new(black_box(&d)).unwrap());
    }
    eprintln!(
        "Layout::new (4K BC7 13m):  {:6.1} ns/call",
        t2.elapsed().as_secs_f64() * 1e9 / 100_000.0
    );
}
