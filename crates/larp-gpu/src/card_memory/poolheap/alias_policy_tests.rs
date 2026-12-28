use super::*;

#[test]
fn replacement_layout_with_draining_pool_retains_r11g11b10_isolation() {
    use crate::cardmem::Figures;
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
    let auto = AliasPolicy::new(None, None, None);
    assert!(auto.automatic);
    assert_eq!(auto.own, [DXGI_FORMAT_R11G11B10_FLOAT.0]);
    // A 12 GiB card whose WDDM `used` still counts a 600 MiB alias pool
    // draining from placement 1: ~100 MiB headroom below target - reserve.
    let draining_old = 600 << 20;
    let protected = 128 << 20;
    let base = Figures { system: 12 << 30, budget: 11 << 30, used: 0 };
    let memory = Figures { used: base.target() - base.reserve() - (100 << 20), ..base };
    assert!(!auto.fits(Some(memory), protected));
    // Placement 1: nothing drains, nothing credited.
    let credit_first = draining_alias_pool_bytes(1, draining_old, draining_old);
    assert_eq!(credit_first, 0);
    assert!(!auto.fits_isolation(Some(memory), protected, credit_first));
    // A replacement credits the draining pool and keeps isolation.
    let credit_replace = draining_alias_pool_bytes(2, draining_old, 0);
    assert_eq!(credit_replace, draining_old);
    assert!(auto.fits_isolation(Some(memory), protected, credit_replace));
    assert_eq!(draining_alias_pool_bytes(2, 0, draining_old), draining_old);
    // A truly starved card still refuses after the credit.
    let starved = Figures { used: base.target() + draining_old, ..base };
    assert!(!auto.fits_isolation(Some(starved), protected, credit_replace));
    assert!(!auto.fits_isolation(None, protected, credit_replace));
    // An explicit policy is never gated.
    assert!(AliasPolicy::new(Some("26"), None, None).fits_isolation(None, protected, 0));
}

#[test]
fn rr_guides_are_kept_apart_only_while_isolated() {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_DIMENSION_TEXTURE2D, D3D12_RESOURCE_FLAG_NONE};
    use windows::Win32::Graphics::Dxgi::Common::*;
    let guide = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: 3840,
        Height: 2160,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: DXGI_FORMAT_R8G8B8A8_UNORM_SRGB,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    assert!(rr_guide_target(&guide));
    assert!(!rr_guide_target(&D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..guide }));
    assert!(!rr_guide_target(&D3D12_RESOURCE_DESC { MipLevels: 2, ..guide }));
    assert!(!rr_guide_target(&D3D12_RESOURCE_DESC { Width: 320, ..guide }));
    assert!(!rr_guide_target(&D3D12_RESOURCE_DESC { Format: DXGI_FORMAT_R16G16B16A16_FLOAT, ..guide }));
    let mut policy = AliasPolicy::new(Some(""), None, None);
    assert!(!policy.isolates(&guide));
    policy.guides = true;
    assert!(policy.isolates(&guide));
    assert!(!policy.degraded().isolates(&guide));
}

/// CRITICAL INVARIANT: exact-page tiled isolation at 0.0. At 1.0 the
/// alias pool grew from 2.18 GiB to 5.62 GiB (+3.44 GiB).
#[test]
#[allow(clippy::float_cmp)]
fn tiled_min_stays_zero_and_unset_policy_keeps_it() {
    assert_eq!(TILED_MIN, 0.0);
    let unset = AliasPolicy::new(None, None, None);
    assert!(!unset.explicit_min);
    assert_eq!(unset.min_for(true), 0.0);
    assert_eq!(unset.min_for(false), 0.0);
    // Only an explicit LARP_ALIAS_SHARE_MIN raises it.
    assert_eq!(AliasPolicy::new(None, None, Some("1.0")).min_for(true), 1.0);
}

/// The retry for room keeps R11G11B10 from partial overlaps (whole
/// overlap only) instead of dropping its protection altogether.
#[test]
fn the_retry_for_room_keeps_r11g11b10_whole_overlap_only() {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R11G11B10_FLOAT;
    let auto = AliasPolicy::new(None, Some("10"), None);
    assert!(auto.automatic);
    assert_eq!(auto.own, [DXGI_FORMAT_R11G11B10_FLOAT.0]);
    let retry = auto.degraded();
    assert!(retry.own.is_empty() && !retry.automatic);
    assert_eq!(retry.whole, [10, DXGI_FORMAT_R11G11B10_FLOAT.0]);
    assert_eq!(retry.min, auto.min);
    assert_eq!(retry.explicit_min, auto.explicit_min);
    // Partial sharing with an R11G11B10 member is refused; whole is kept.
    let page = |n: usize| [0, n];
    let mut pages = vec![vec![page(0), page(1)], vec![page(1), page(2)], vec![page(5)], vec![page(5)]];
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for (i, its) in pages.iter().enumerate() {
        for &p in its {
            by_page.entry(p).or_default().push(i);
        }
    }
    let r11 = DXGI_FORMAT_R11G11B10_FLOAT.0;
    let shares = retry.sharing(&[r11, 28, r11, 28], &mut pages, &by_page, false);
    assert!(!shares[0][1] && !shares[1][0], "a partial overlap with R11G11B10");
    assert!(shares[2][3] && shares[3][2], "a whole overlap still shares");
}
use crate::cardmem::Figures;

fn fixture(policy: AliasPolicy, tiled: bool) -> (Vec<Vec<[usize; 2]>>, Vec<Vec<bool>>) {
    // The first two share all their pages. The third shares only
    // one, and the last is disjoint from all the others.
    let mut pages = vec![vec![[0, 1], [0, 2]], vec![[0, 1], [0, 2]], vec![[0, 2], [0, 3]], vec![[1, 2]]];
    let mut by_page = HashMap::new();
    for (i, here) in pages.iter().enumerate() {
        for &page in here {
            by_page.entry(page).or_insert_with(Vec::new).push(i);
        }
    }
    let shares = policy.sharing(&[26, 10, 28, 28], &mut pages, &by_page, tiled);
    (pages, shares)
}

#[test]
fn water_copy_is_disjoint_in_placed_and_tiled_layouts() {
    let policy = AliasPolicy::new(None, None, None);
    assert_eq!(policy.own, [26]);
    assert!(policy.automatic);
    let p = PAGE as u64;
    let (_, placed) = fixture(policy.clone(), false);
    assert!(placed[0].iter().all(|&v| !v));
    assert!(placed.iter().all(|row| !row[0]));
    assert!(placed[1][2] && placed[2][1]);
    let sizes = [(2 * p, p), (2 * p, p), (2 * p, p), (p, p)];
    let packed: Vec<_> = sizes
        .iter()
        .enumerate()
        .map(|(address, &(size, alignment))| Packed { size, alignment, heap: 0, address })
        .collect();
    let (offsets, _) = pack(&packed, &placed, 1);
    assert_eq!(offsets, [0, 2 * p, 2 * p, 4 * p]);
    let (pages, tiled) = fixture(policy, true);
    // Exact-page sharing keeps the tiled pool compact (~2.18 GiB) while
    // `tile_layout` guarantees only shared console pages share tiles.
    assert!(tiled[0].iter().all(|&v| !v) && tiled.iter().all(|row| !row[0]));
    assert!(tiled[1][2] && tiled[2][1]);
    for whole in [[false; 4], [false, true, false, false], [true, false, false, false]] {
        let (offsets, maps, _) = tile_layout_all(&sizes, &whole, &pages, &tiled);
        let tiles = |i: usize| {
            maps[i].clone().unwrap_or_else(|| {
                let from = (offsets[i] / p) as u32;
                (from..from + (sizes[i].0 / p) as u32).collect()
            })
        };
        let water = tiles(0);
        for i in 1..4 {
            assert!(tiles(i).iter().all(|t| !water.contains(t)));
        }
    }
}

/// An R11G11B10_FLOAT target whose guest pages are all shared with an
/// RGBA16F target still gets bytes of its own in the multi-order placed
/// packer, whatever the overlap allowance says, while the two others
/// that share keep overlapping.
#[test]
fn r11g11b10_targets_never_overlap_in_the_multi_order_packer() {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R16G16B16A16_FLOAT};
    let policy = AliasPolicy::new(None, None, None);
    // 0: R11G11B10, 1 and 2: RGBA16F, all three over the same pages.
    let mut pages = vec![vec![[0, 1], [0, 2]]; 3];
    let mut by_page: HashMap<[usize; 2], Vec<usize>> = HashMap::new();
    for (i, here) in pages.iter().enumerate() {
        for &page in here {
            by_page.entry(page).or_default().push(i);
        }
    }
    let formats = [DXGI_FORMAT_R11G11B10_FLOAT.0, DXGI_FORMAT_R16G16B16A16_FLOAT.0, DXGI_FORMAT_R16G16B16A16_FLOAT.0];
    for tiled in [false, true] {
        let shares = policy.sharing(&formats, &mut pages.clone(), &by_page, tiled);
        assert!(!shares[0][1] && !shares[0][2] && !shares[1][0] && !shares[2][0]);
        assert!(shares[1][2] && shares[2][1]);
    }
    let shares = policy.sharing(&formats, &mut pages, &by_page, false);
    let p = PAGE as u64;
    let ones: Vec<Packed> = (0..3).map(|address| Packed { size: 2 * p, alignment: p, heap: 0, address }).collect();
    let order = [0, 1, 2];
    let fallback = (vec![0, 2 * p, 2 * p], vec![vec![(0, 2 * p, 0), (2 * p, 4 * p, 1), (2 * p, 4 * p, 2)]]);
    // An allowance of everything: only `shares` keeps 0 apart.
    let (offsets, placed) =
        multi_order_pack(&ones, 1, &order, &[0, 0, 0], &[false; 3], &shares, |_, _| u64::MAX, false, fallback);
    assert!(layout_respects(&ones, &offsets, &placed, &shares, |_, _| u64::MAX));
    let span = |i: usize| offsets[i]..offsets[i] + 2 * p;
    for i in 1..3 {
        assert!(span(0).end <= span(i).start || span(i).end <= span(0).start, "R11G11B10 overlaps member {i}");
    }
    assert_eq!(offsets[1], offsets[2]);
}

#[test]
fn empty_own_restores_sharing_and_explicit_lists_override_the_default() {
    let (pages, baseline) = fixture(AliasPolicy::new(Some(""), None, None), false);
    assert!(pages.iter().all(|p| !p.is_empty()));
    assert!(baseline[0][1] && baseline[0][2] && baseline[1][2]);
    assert!(baseline[3].iter().all(|&v| !v));
    // The tiled packer shares exact console pages by default; explicit
    // `LARP_ALIAS_SHARE_MIN=1` opts into whole-overlap-only sharing.
    let (_, tiled) = fixture(AliasPolicy::new(Some(""), None, None), true);
    assert_eq!(tiled, baseline);
    let (_, whole_only) = fixture(AliasPolicy::new(Some(""), None, Some("1")), true);
    assert!(whole_only[0][1] && !whole_only[0][2] && !whole_only[1][2]);
    let (pages, asked) = fixture(AliasPolicy::new(Some(""), None, Some("0")), true);
    assert!(pages.iter().all(|p| !p.is_empty()));
    assert_eq!(asked, baseline);
    let policy = AliasPolicy::new(Some("10, 28  invalid"), Some("26"), None);
    assert_eq!(policy.own, [10, 28]);
    let (_, shares) = fixture(policy, true);
    assert!(shares.iter().flatten().all(|&v| !v));
    let (_, forced) = fixture(AliasPolicy::new(Some("26"), Some("26"), Some("0")), true);
    assert!(!forced[0][1] && forced[1][2]);
}

#[test]
fn whole_and_fraction_thresholds_use_the_original_guest_page_counts() {
    let (_, shares) = fixture(AliasPolicy::new(Some(""), Some("26"), None), false);
    assert!(shares[0][1] && !shares[0][2] && shares[1][2]);
    let (pages, shares) = fixture(AliasPolicy::new(Some(""), Some("26"), Some("0")), true);
    assert!(shares[0][1] && !shares[0][2] && shares[1][2]);
    assert!(pages[0].is_empty() || pages[2].is_empty());
    // (setting, partial overlap shares on the placed packer, on the
    // tiled one): a number asked for holds on both; none (or no
    // number) is 0 placed, whole overlap tiled.
    for (setting, placed, tiled) in [
        (Some("0.5"), true, true),
        (Some("0.51"), false, false),
        (Some("2"), false, false),
        (Some("-1"), true, true),
        (Some("NaN"), true, true),
        (None, true, true),
    ] {
        for (on_tiles, partial) in [(false, placed), (true, tiled)] {
            let (_, shares) = fixture(AliasPolicy::new(Some(""), None, setting), on_tiles);
            assert!(shares[0][1]);
            assert_eq!(shares[0][2], partial, "{setting:?} tiled {on_tiles}");
            assert_eq!(shares[1][2], partial, "{setting:?} tiled {on_tiles}");
            assert!(shares[3].iter().all(|&v| !v));
        }
    }
}

/// With `LARP_ALIAS_SHARE_MIN=1.0`, partially overlapping members of
/// the tiled pool get no tile of each other's: the smaller one's pages are
/// let go, so all its tiles are its own.
#[test]
fn tiled_partial_overlap_keeps_members_on_tiles_of_their_own() {
    let p = PAGE as u64;
    let (pages, shares) = fixture(AliasPolicy::new(Some(""), None, Some("1.0")), true);
    let sizes = [(2 * p, p), (2 * p, p), (2 * p, p), (p, p)];
    let (_, maps, _) = tile_layout_all(&sizes, &[false; 4], &pages, &shares);
    let tiles = |i: usize| maps[i].clone().unwrap();
    assert!(!shares[0][2] && !shares[1][2]);
    for i in 0..4 {
        assert_eq!(tiles(i).len() as u64, sizes[i].0 / p);
        for j in 0..4 {
            if i != j && !shares[i][j] {
                assert!(tiles(i).iter().all(|t| !tiles(j).contains(t)), "members {i} and {j} share a tile");
            }
        }
    }
}

#[test]
fn tight_headroom_covers_format_26_even_when_the_pool_is_larger() {
    let auto = AliasPolicy::new(None, None, None);
    let mut memory = Figures { system: 8 << 30, budget: 7 << 30, used: 0 };
    memory.used = memory.target() - memory.reserve() - (96 << 20);
    let members = [(26, 64u64 << 20), (28, 512 << 20)];
    let protected = members.iter().filter(|(f, _)| auto.own.contains(f)).map(|m| m.1).sum();
    assert_eq!(protected, 64 << 20);
    assert!(auto.fits(Some(memory), protected));
    assert!(!auto.fits(Some(memory), members.iter().map(|m| m.1).sum()));
}

#[test]
fn automatic_isolation_keeps_streaming_reserve_on_an_eight_gib_card() {
    let auto = AliasPolicy::new(None, None, None);
    let memory = Figures { system: 8 << 30, budget: 7 << 30, used: 5 << 30 };
    let room = memory.target() - memory.used - memory.reserve();
    assert!(auto.fits(Some(memory), room));
    assert!(!auto.fits(Some(memory), room + 1));
    assert!(!auto.fits(Some(Figures { used: 8 << 30, ..memory }), 1));
    assert!(!auto.fits(None, 1));
    let forced = AliasPolicy::new(Some("26"), None, None);
    assert!(forced.fits(None, 1));
}
