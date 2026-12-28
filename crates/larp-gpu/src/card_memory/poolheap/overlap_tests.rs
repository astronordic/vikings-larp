use super::{allowed_overlap, clearable_uav_format, held, incompatible_float_alias, incompatible_tiled_2d_pair, tile_layout_all, PAGE};

#[test]
fn pooled_held_accepts_ok_and_more_data_with_nonzero_size() {
    use windows::Win32::Graphics::Dxgi::{DXGI_ERROR_MORE_DATA, DXGI_ERROR_NOT_FOUND};
    assert!(held(&Ok(()), 8));
    assert!(held(&Err(windows::core::Error::from(DXGI_ERROR_MORE_DATA)), 8));
    assert!(!held(&Ok(()), 0));
    assert!(!held(&Err(windows::core::Error::from(DXGI_ERROR_MORE_DATA)), 0));
    assert!(!held(&Err(windows::core::Error::from(DXGI_ERROR_NOT_FOUND)), 8));
}

#[test]
fn pooled_uav_promotion_requires_a_concrete_clearable_target_and_enabled_switch() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    let uav = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
    let mut desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: uav,
        ..Default::default()
    };
    for format in [
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        DXGI_FORMAT_R11G11B10_FLOAT,
        DXGI_FORMAT_R32_UINT,
    ] {
        desc.Format = format;
        assert!(clearable_uav_format(&desc, true), "{format:?}");
    }
    for format in [
        DXGI_FORMAT_R32_TYPELESS,
        DXGI_FORMAT_R8G8B8A8_TYPELESS,
        DXGI_FORMAT_D32_FLOAT,
        DXGI_FORMAT_D24_UNORM_S8_UINT,
        DXGI_FORMAT_BC1_UNORM,
        DXGI_FORMAT_BC7_UNORM,
        DXGI_FORMAT_NV12,
        DXGI_FORMAT_R32G32B32_FLOAT,
        DXGI_FORMAT_R10G10B10_XR_BIAS_A2_UNORM,
        DXGI_FORMAT_UNKNOWN,
    ] {
        desc.Format = format;
        assert!(!clearable_uav_format(&desc, true), "{format:?}");
    }
    desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
    for disabled in ["0", "OFF", " false ", "no"] {
        assert!(!clearable_uav_format(&desc, crate::perf_flags::flag_on_default_on(Some(disabled))));
    }
    desc.SampleDesc.Count = 2;
    assert!(!clearable_uav_format(&desc, true));
    desc.SampleDesc.Count = 1;
    desc.Flags = uav | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    assert!(!clearable_uav_format(&desc, true));
    desc.Flags = uav | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
    assert!(!clearable_uav_format(&desc, true));
    desc.Flags = D3D12_RESOURCE_FLAG_NONE;
    assert!(!clearable_uav_format(&desc, true));
    desc.Flags = uav;
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    assert!(!clearable_uav_format(&desc, true));
}

#[test]
fn shoreline_float_views_cannot_share_a_partial_allocation() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    let storage = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let target = D3D12_RESOURCE_DESC {
        Format: DXGI_FORMAT_R11G11B10_FLOAT,
        Flags: storage.Flags | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..storage
    };
    let full = 4 << 20;
    let part = 960 << 10;
    assert!(incompatible_float_alias((&storage, full), (&target, part), part));
    assert!(incompatible_float_alias((&target, part), (&storage, full), part));
    assert!(!incompatible_float_alias((&storage, full), (&target, full), full));
    assert!(incompatible_tiled_2d_pair((&storage, full), (&target, part), || part));
    assert!(!incompatible_tiled_2d_pair((&storage, full), (&target, full), || full));
    let mask = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8_UNORM, ..target };
    assert!(!incompatible_float_alias((&storage, full), (&mask, part), part));
    let sampled = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..target };
    assert!(!incompatible_float_alias((&storage, full), (&sampled, part), part));
}

#[test]
fn tiled_hdr_float_cross_format_pairs_cannot_partially_alias() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    let hdr16 = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let hdr11 = D3D12_RESOURCE_DESC {
        Format: DXGI_FORMAT_R11G11B10_FLOAT,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..hdr16
    };
    let hdr32 = D3D12_RESOURCE_DESC {
        Format: DXGI_FORMAT_R32G32B32A32_FLOAT,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..hdr16
    };
    let full = 4 << 20;
    let part = 1 << 20;
    assert!(incompatible_tiled_2d_pair((&hdr16, full), (&hdr11, part), || panic!("unequal sizes")));
    assert!(incompatible_tiled_2d_pair((&hdr11, part), (&hdr16, full), || part));
    assert!(incompatible_tiled_2d_pair((&hdr32, full), (&hdr16, part), || part));
    assert!(incompatible_tiled_2d_pair((&hdr32, full), (&hdr11, full), || part));
    // Full overlap or same-format pairs are still allowed to share tiles.
    assert!(!incompatible_tiled_2d_pair((&hdr16, full), (&hdr11, full), || full));
    assert!(!incompatible_tiled_2d_pair((&hdr16, full), (&hdr16, part), || part));
    // HDR paired with non-HDR UNORM stays shared to keep the tiled heap compact.
    let r8 = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8G8B8A8_UNORM, ..hdr11 };
    let sampled = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..hdr11 };
    let volume = D3D12_RESOURCE_DESC { Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D, ..hdr11 };
    for other in [r8, sampled, volume] {
        assert!(!incompatible_tiled_2d_pair((&hdr16, full), (&other, full), || panic!("unneeded page scan")));
    }
    // Placed heaps retain the narrower shoreline rule.
    assert!(!incompatible_float_alias((&hdr16, full), (&hdr11, part), part));
}

#[test]
fn detached_tiled_partner_gets_disjoint_tiles_when_shares_cleared() {
    let p = PAGE as u64;
    let sizes = [(4 * p, p), (2 * p, p)];
    let whole = [false, false];
    // Member 1 detached from shared guest page indices and `shares` cleared.
    let pages_of = vec![vec![[0, 0], [0, 1], [0, 2], [0, 3]], Vec::new()];
    let shares = vec![vec![false; 2]; 2];
    let (_offsets, maps, top) = tile_layout_all(&sizes, &whole, &pages_of, &shares);
    let a = maps[0].as_ref().unwrap();
    let b = maps[1].as_ref().unwrap();
    assert_eq!(a.len(), 4);
    assert_eq!(b.len(), 2);
    assert!(b.iter().all(|t| !a.contains(t)), "incompatible pair must not share tiles: {a:?} vs {b:?}");
    assert_eq!(top, 6);
}

/// Two members that share one page and have more tiles than pages
/// (the host's copies larger) never put their other pages or their
/// extra tiles on each other's tiles: only the shared page's tile holds
/// both.
#[test]
fn overflow_and_unshared_pages_get_disjoint_tiles() {
    let p = PAGE as u64;
    let page = |n: usize| [7, n];
    // 0 over pages 1, 2; 1 over pages 2, 3; each with two tiles past.
    let sizes = [(4 * p, p), (4 * p, p), (p, p)];
    let pages_of = vec![vec![page(1), page(2)], vec![page(2), page(3)], vec![page(9)]];
    let mut shares = vec![vec![false; 3]; 3];
    shares[0][1] = true;
    shares[1][0] = true;
    let (_, maps, top) = tile_layout_all(&sizes, &[false; 3], &pages_of, &shares);
    let (a, b) = (maps[0].as_ref().unwrap(), maps[1].as_ref().unwrap());
    assert_eq!((a.len(), b.len()), (4, 4));
    // Page 2 is a's second and b's first tile: the one tile they share.
    assert_eq!(a[1], b[0]);
    let common: Vec<_> = a.iter().filter(|t| b.contains(t)).collect();
    assert_eq!(common, [&a[1]]);
    assert!(maps[2].as_ref().unwrap().iter().all(|t| !a.contains(t) && !b.contains(t)));
    // Pages 1, 2, 3 and 9, then four tiles past the pages.
    assert_eq!(top, 8);
    // And with a whole member over page 1 laid out first, nothing else
    // lands on its tile past its pages.
    let sizes = [(2 * p, p), (2 * p, p)];
    let pages_of = vec![vec![page(1)], vec![page(1), page(5)]];
    let shares = vec![vec![false, true], vec![true, false]];
    let (offsets, maps, top) = tile_layout_all(&sizes, &[true, false], &pages_of, &shares);
    assert_eq!(offsets[0], 0);
    let b = maps[1].as_ref().unwrap();
    assert_eq!(b[0], 0, "the shared page's tile");
    assert!(!b.contains(&1), "the whole member's tile past its pages: {b:?}");
    assert_eq!(top, 3);
}

/// Tequila 0.3.0 feedback vs LMB v0.6.1: two members on disjoint bytes
/// of one page share that page but must never share its host tile.
#[test]
fn members_on_disjoint_bytes_of_one_page_never_share_its_tile() {
    use super::{Tiles, covered_pages, tile_layout};
    let t = PAGE as u64;
    let p = [4, 9];
    let half = PAGE / 2;
    let mut pages_of = vec![vec![p], vec![p]];
    let shares = vec![vec![false, true], vec![true, false]];
    let covered = vec![
        covered_pages(&mut pages_of[0], &[(0, p)], 0, half, 1),
        covered_pages(&mut pages_of[1], &[(0, p)], half, PAGE, 1),
    ];
    assert_eq!(covered, [[false], [false]]);
    let unbounded = vec![vec![u32::MAX; 2]; 2];
    let sizes = [(t, t), (t, t)];
    let rules = Tiles { whole: &[false, false], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &unbounded };
    let (_, maps, top) = tile_layout(&sizes, &rules);
    assert_ne!(maps[0], maps[1], "disjoint bytes of one page got one host tile");
    assert_eq!(top, 2);
    // Whole pages over both: one tile, as before.
    let covered: Vec<_> = pages_of.iter_mut().map(|pages| covered_pages(pages, &[(0, p)], 0, PAGE, 1)).collect();
    let rules = Tiles { whole: &[false, false], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &unbounded };
    let (_, maps, top) = tile_layout(&sizes, &rules);
    assert_eq!((maps[0].as_deref(), maps[1].as_deref(), top), (Some(&[0][..]), Some(&[0][..]), 1));
    // A zero budget (no common bytes) keeps them apart even then.
    let zero = vec![vec![0; 2]; 2];
    let rules = Tiles { whole: &[false, false], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &zero };
    let (_, maps, top) = tile_layout(&sizes, &rules);
    assert_ne!(maps[0], maps[1]);
    assert_eq!(top, 2);
}

#[test]
fn holes_and_repeated_mappings_never_shift_a_shared_tile() {
    use super::{Tiles, covered_pages, tile_layout};
    let (a, b) = ([3, 0], [3, 1]);
    let t = PAGE as u64;
    for repeat in [false, true] {
        let mut mapped = vec![(PAGE, a), (3 * PAGE, b)];
        if repeat {
            mapped.insert(1, (2 * PAGE, a));
        }
        let mut pages_of = [vec![a, b], vec![b]];
        let covered = [
            covered_pages(&mut pages_of[0], &mapped, PAGE, 4 * PAGE, 3),
            vec![true],
        ];
        assert_eq!(covered[0], [true, false, true]);
        for whole in [[false, false], [true, false]] {
            let rules = Tiles {
                whole: &whole,
                pages_of: &pages_of,
                covered: &covered,
                shares: &[vec![false, true], vec![true, false]],
                budget: &[vec![0, 1], vec![1, 0]],
            };
            let (_, maps, top) = tile_layout(&[(3 * t, t), (t, t)], &rules);
            assert_eq!(top, 3);
            assert_eq!(maps[1].as_deref(), Some(&[2][..]));
        }
        // A smaller host copy cannot borrow the later page at all.
        let mut short = vec![a, b];
        assert_eq!(covered_pages(&mut short, &mapped, PAGE, 4 * PAGE, 2), [true]);
        assert_eq!(short, [a]);
    }
}

#[test]
fn repeated_full_page_cannot_make_a_partial_first_mapping_shareable() {
    use super::covered_pages;
    let page = [4, 9];
    let mapped = [(0, page), (PAGE, page)];
    let mut distinct = vec![page];
    assert_eq!(covered_pages(&mut distinct, &mapped, PAGE / 2, 2 * PAGE, 2), [false]);
    assert!(covered_pages(&mut Vec::new(), &mapped, 0, 2 * PAGE, 2).is_empty());
}

/// A whole member (depth, a low-tier volume) joins another's tile only
/// where that tile stands for the whole member's own covered page.
#[test]
fn a_whole_member_joins_only_tiles_of_its_own_covered_pages() {
    use super::{Tiles, tile_layout};
    let t = PAGE as u64;
    let page = |n: usize| [1, n];
    // 0 in tiles over pages 1 and 2; 1 whole over pages 2 then 1: its
    // first tile is page 2, never 0's first tile (page 1).
    let sizes = [(2 * t, t), (2 * t, t)];
    let pages_of = vec![vec![page(1), page(2)], vec![page(2), page(1)]];
    let shares = vec![vec![false, true], vec![true, false]];
    let covered = vec![vec![true, true], vec![true, false]];
    let budget = vec![vec![u32::MAX; 2]; 2];
    let rules = Tiles { whole: &[false, true], pages_of: &pages_of, covered: &covered, shares: &shares, budget: &budget };
    let (offsets, maps, top) = tile_layout(&sizes, &rules);
    let whole: Vec<u32> = ((offsets[1] / t) as u32..((offsets[1] / t) as u32 + 2)).collect();
    let a = maps[0].as_ref().unwrap();
    // Page 2 is 1's first (covered) tile and 0's second.
    assert_eq!(a[1], whole[0]);
    assert!(!whole.contains(&a[0]), "0's page 1 on 1's tile for page 1, which 1 covers only in part");
    assert_eq!(top, 3);
}

#[test]
fn random_pools_respect_shares_covered_pages_and_budgets() {
    use super::{Tiles, tile_layout};
    let t = PAGE as u64;
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut rnd = |n: u64| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed % n
    };
    for _ in 0..200 {
        let n = 2 + rnd(24) as usize;
        let pool = 4 + rnd(40) as usize;
        let mut sizes = Vec::new();
        let mut whole = Vec::new();
        let mut pages_of: Vec<Vec<[usize; 2]>> = Vec::new();
        for _ in 0..n {
            let mut its: Vec<[usize; 2]> = Vec::new();
            for _ in 0..1 + rnd(8) {
                let page = [0, rnd(pool as u64) as usize];
                if !its.contains(&page) {
                    its.push(page);
                }
            }
            let tiles = (its.len() as u64 + rnd(4)).saturating_sub(1).max(1);
            sizes.push((tiles * t, t << rnd(2)));
            whole.push(rnd(4) == 0);
            pages_of.push(its);
        }
        let shares: Vec<Vec<bool>> = (0..n)
            .map(|i| (0..n).map(|j| i != j && pages_of[i].iter().any(|p| pages_of[j].contains(p))).collect())
            .collect();
        let covered: Vec<Vec<bool>> = pages_of.iter().map(|pages| pages.iter().map(|_| rnd(3) != 0).collect()).collect();
        let raw: Vec<Vec<u32>> = (0..n).map(|_| (0..n).map(|_| rnd(4) as u32).collect()).collect();
        let budget: Vec<Vec<u32>> = (0..n).map(|i| (0..n).map(|j| raw[i.min(j)][i.max(j)]).collect()).collect();
        let rules = Tiles { whole: &whole, pages_of: &pages_of, covered: &covered, shares: &shares, budget: &budget };
        let (offsets, maps, top) = tile_layout(&sizes, &rules);
        let mut on: Vec<Vec<usize>> = vec![Vec::new(); top as usize];
        for i in 0..n {
            if whole[i] {
                assert!(maps[i].is_none());
                assert_eq!(offsets[i] % sizes[i].1, 0);
                for tile in offsets[i] / t..(offsets[i] + sizes[i].0).div_ceil(t) {
                    on[tile as usize].push(i);
                }
            } else {
                let map = maps[i].as_ref().unwrap();
                assert_eq!(map.len() as u64, sizes[i].0 / t);
                for &tile in map {
                    on[tile as usize].push(i);
                }
            }
        }
        let covers = |m: usize, p: &[usize; 2]| pages_of[m].iter().zip(&covered[m]).any(|(q, &full)| full && q == p);
        let mut pair = vec![vec![0u32; n]; n];
        for there in &on {
            for &i in there {
                for &j in there {
                    assert!(i == j || shares[i][j], "members {i} and {j} share no page but a tile");
                    if i != j {
                        pair[i][j] += 1;
                    }
                }
            }
            if there.len() > 1 {
                assert!(
                    pages_of[there[0]].iter().any(|p| there.iter().all(|&m| covers(m, p))),
                    "a shared tile holds members with no fully covered common page: {there:?}"
                );
            }
        }
        for i in 0..n {
            for j in (i + 1)..n {
                assert!(pair[i][j] <= budget[i][j], "members {i} and {j} share more tiles than allowed");
            }
        }
    }
}

#[test]
fn same_format_hdr16_and_volume_writes_cannot_partly_alias_in_tiles() {
    use super::incompatible_tiled_pair;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;
    let hdr16 = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Format: DXGI_FORMAT_R16G16B16A16_FLOAT,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        Width: 3840,
        Height: 2160,
        DepthOrArraySize: 1,
        MipLevels: 1,
        ..Default::default()
    };
    let half = D3D12_RESOURCE_DESC { Width: 1920, Height: 1080, ..hdr16 };
    let full = 64 << 20;
    let part = 16 << 20;
    // Same shape over the very same bytes: still one allocation.
    assert!(!incompatible_tiled_pair((&hdr16, full), (&hdr16, full), || full));
    // Same format, other shape or a partial overlap: apart.
    assert!(incompatible_tiled_pair((&hdr16, full), (&half, part), || part));
    assert!(incompatible_tiled_pair((&hdr16, full), (&hdr16, full), || part));
    // Volumes against any writable texture.
    let volume = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        Format: DXGI_FORMAT_R11G11B10_FLOAT,
        DepthOrArraySize: 64,
        ..half
    };
    let mask = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R8_UNORM, ..half };
    assert!(incompatible_tiled_pair((&volume, part), (&mask, part), || part));
    assert!(!incompatible_tiled_pair((&volume, part), (&volume, part), || part));
    // Cross-format HDR keeps its rule; read-only and non-HDR 2D pairs share.
    let hdr11 = D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R11G11B10_FLOAT, ..half };
    assert!(incompatible_tiled_pair((&hdr16, full), (&hdr11, part), || part));
    let sampled = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..half };
    assert!(!incompatible_tiled_pair((&hdr16, full), (&sampled, part), || panic!("unneeded page scan")));
    assert!(!incompatible_tiled_pair((&hdr16, full), (&mask, part), || panic!("unneeded page scan")));
}

#[test]
fn allowed_overlap_scales_common_console_bytes_to_host_size() {
    // 1 MiB shared out of a 4 MiB (host 4 MiB) and 2 MiB (host 3 MiB) member -> min(1 MiB, 1.5 MiB) = 1 MiB.
    assert_eq!(allowed_overlap(1 << 20, 4 << 20, 4 << 20, 2 << 20, 3 << 20), 1 << 20);
    // Zero common bytes allows zero host overlap even if pages touch.
    assert_eq!(allowed_overlap(0, 4 << 20, 4 << 20, 2 << 20, 2 << 20), 0);
    // Full overlap caps at the smaller member's host size.
    assert_eq!(allowed_overlap(2 << 20, 4 << 20, 4 << 20, 2 << 20, 2 << 20), 2 << 20);
}
