use super::*;

#[test]
fn tlsf_bucket_miss_still_checks_aligned_holes() {
    unsafe extern "C" {
        fn larp_d3d12ma_test_tlsf_best_fit() -> HRESULT;
    }
    // SAFETY: the test owns its virtual blocks and uses no device.
    unsafe { larp_d3d12ma_test_tlsf_best_fit() }.ok().expect("TLSF best fit");
}

#[test]
fn empty_reserve_tracks_headroom_and_pressure() {
    let b = BLOCK_COMPACT;
    let budget = 8 << 30;
    let card = |used| crate::cardmem::Figures { budget, system: budget, used };
    let limits = |used, large, kept, reclaiming| empty_limits(Some(card(used)), large, b, kept, reclaiming, false);
    let target = card(0).target();
    assert_eq!(empty_limits(None, false, b, 0, false, false), Some((2 * b, u64::MAX)));
    // Calm below target on 8-16 GB caps warm spare cushion to 4 blocks, shrinking to 2 near target or reclaiming.
    assert_eq!(limits(target - 1, false, 0, false), Some((2 * b, u64::MAX)));
    assert_eq!(limits(target / 2, false, 8 * b, false), Some((4 * b, u64::MAX)));
    assert_eq!(limits(target / 2, false, 8 * b, true), Some((2 * b, u64::MAX)));
    assert_eq!(limits(target, false, 8 * b, false), Some((2 * b, u64::MAX)));
    assert_eq!(limits(budget + 1, false, b, false), Some((2 * b, 1_000)));
    assert_eq!(limits(budget + 1, true, b, false), Some((2 * b, u64::MAX)));
    assert_eq!(limits(0, true, 0, false), Some((1 << 30, u64::MAX)));
    // 12 GB card above 80% target (trim_cold) tightens spare cushion down to 2 blocks before hitting target.
    let card12 = crate::cardmem::Figures { budget: 11 << 30, system: 11 << 30, used: 9 << 30 };
    assert!(card12.trim_cold());
    assert_eq!(empty_limits(Some(card12), false, b, 8 * b, false, false), Some((2 * b, u64::MAX)));
    assert_eq!(empty_limits(Some(card(target / 2)), false, b, 8 * b, false, true), Some((2 * b, u64::MAX)));
}

/// A 16 GB card keeps empty heaps for the next scene while it has room,
/// gives them back one by one in an idle rollback, and all but two at the
/// target and while it recovers from a spill.
#[test]
fn a_card_with_room_keeps_its_empty_heaps() {
    let b = BLOCK;
    let card = |used| crate::cardmem::Figures { budget: 15 << 30, system: 15 << 30, used };
    let target = card(0).target();
    let limits = |used, kept, reclaiming, recovering| {
        empty_limits(Some(card(used)), false, b, kept, reclaiming, recovering).map(|l| l.0)
    };
    assert_eq!(limits(target - (3 << 30), 6 * b, false, false), Some(1 << 30));
    // Half of what is left, their own bytes counted as left.
    assert_eq!(limits(target - (1 << 30), 0, false, false), Some(512 << 20));
    assert_eq!(limits(target - (1 << 30), 8 * b, false, false), Some(768 << 20));
    assert_eq!(limits(target - (3 << 30), 6 * b, true, false), Some(5 * b));
    assert_eq!(limits(target - (3 << 30), 2 * b, true, false), Some(2 * b));
    assert_eq!(limits(target - (3 << 30), 6 * b, false, true), Some(2 * b));
    assert_eq!(limits(target, 6 * b, false, false), Some(2 * b));
    assert_eq!(empty_limits(Some(card((15 << 30) + 1)), false, b, 6 * b, false, false), Some((2 * b, 1_000)));
}

#[test]
fn idle_scans_periodically_drain_half_full_heaps_without_an_extra_scan() {
    let pass = std::cell::Cell::new(0);
    for _ in 0..2 {
        for expected in [500, 500, 500, 625] {
            assert_eq!(idle_cutoff(&pass, 500), expected);
        }
    }
}

#[test]
fn preventive_scans_page_sources_without_starving_coalesced_wakes() {
    let last = AtomicU64::new(u64::MAX);
    let scan = |frame| sparse_limit(&last, frame, 64, true);
    assert_eq!(scan(1), Some(CALM_HEAPS));
    assert_eq!(scan(1), None);
    assert_eq!(scan(2), None);
    assert_eq!(sparse_limit(&last, 2, 64, false), Some(64));
    assert_eq!(scan(3), Some(CALM_HEAPS));
    assert_eq!(scan(7), Some(CALM_HEAPS));
    assert_eq!(sparse_limit(&last, 9, 2, true), Some(2));
}

#[test]
fn only_roomy_unpressured_cards_pace_sparse_evictions() {
    use crate::cardmem::Figures;
    let card = |budget| Figures { budget, system: budget, used: 0 };
    let f = card(16 << 30);
    let roomy = Figures { used: f.target() - 2 * f.reserve(), ..f };
    assert!(pace_sparse(Some(roomy), 0, false));
    assert!(!pace_sparse(Some(roomy), 1, false));
    assert!(!pace_sparse(Some(roomy), 0, true));
    assert!(!pace_sparse(Some(Figures { used: roomy.used + 1, ..f }), 0, false));
    assert!(!pace_sparse(Some(card(12 << 30)), 0, false));
    assert!(!pace_sparse(Some(card(0)), 0, false));
    assert!(!pace_sparse(None, 0, false));
}

/// The cache's key holds every field of a description: two that differ
/// in any one are two keys.
#[test]
fn every_field_of_a_description_is_in_its_key() {
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    let base = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Alignment: 0,
        Width: 512,
        Height: 256,
        DepthOrArraySize: 1,
        MipLevels: 10,
        Format: DXGI_FORMAT_BC7_UNORM,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_UNKNOWN,
        Flags: D3D12_RESOURCE_FLAG_NONE,
    };
    let equal = |a: &D3D12_RESOURCE_DESC, b: &D3D12_RESOURCE_DESC| {
        // SAFETY: two whole descriptions.
        unsafe { larp_d3d12ma_info_key_equal(a, b) == 1 }
    };
    assert!(equal(&base, &base.clone()));
    let changes: [fn(&mut D3D12_RESOURCE_DESC); 11] = [
        |d| d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE3D,
        |d| d.Alignment = 4096,
        |d| d.Width = 1024,
        |d| d.Height = 512,
        |d| d.DepthOrArraySize = 6,
        |d| d.MipLevels = 9,
        |d| d.Format = DXGI_FORMAT_R8G8B8A8_UNORM,
        |d| d.SampleDesc.Count = 4,
        |d| d.SampleDesc.Quality = 1,
        |d| d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
        |d| d.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
    ];
    for (i, change) in changes.iter().enumerate() {
        let mut other = base;
        change(&mut other);
        assert!(!equal(&base, &other), "field {i}");
    }
}

// LarpCity PR #5691: heap compaction.
#[test]
fn compaction_waits_for_stranded_space() {
    const B: u64 = 32 << 20;
    // Full heaps, or one heap's worth free: nothing to gain.
    assert!(!super::compaction_wanted(20 * B, 20 * B, B, false, 16 << 30, 0));
    assert!(!super::compaction_wanted(20 * B, 19 * B, B, false, 16 << 30, 0));
    // A drive on a 6 GB card: 37 heaps holding 16 heaps' worth.
    assert!(super::compaction_wanted(37 * B, 16 * B, B, false, 6 << 30, 0));
    // As many on a large card with room for them, and without.
    assert!(!super::compaction_wanted(37 * B, 16 * B, B, false, 16 << 30, 1 << 30));
    assert!(super::compaction_wanted(37 * B, 16 * B, B, false, 16 << 30, 512 << 20));
    assert!(super::compaction_wanted(37 * B, 16 * B, B, true, 16 << 30, 1 << 30));
    // Three heaps free of forty: under a quarter.
    assert!(!super::compaction_wanted(40 * B, 37 * B, B, false, 16 << 30, 0));
    // No heaps, or an allocator not made.
    assert!(!super::compaction_wanted(0, 0, B, false, 16 << 30, 0));
    assert!(!super::compaction_wanted(10 * B, 0, 0, false, 16 << 30, 0));
}

// LarpCity PR #5691: heap compaction.
#[test]
fn past_the_cards_target_the_slack_alone_decides() {
    const B: u64 = 32 << 20;
    // Less than a quarter of the pool is free.
    let (heaps, taken) = (31 * B, 26 * B);
    assert!(!super::compaction_wanted(heaps, taken, B, false, 16 << 30, 0));
    assert!(super::compaction_wanted(heaps, taken, B, true, 16 << 30, 0));
    // The allocator's own slack is never moved for.
    assert!(!super::compaction_wanted(40 * B, 38 * B + 1, B, true, 16 << 30, 0));
    assert!(!super::compaction_wanted(10 * B, 0, 0, true, 16 << 30, 0));
}

unsafe extern "C" {
    fn larp_d3d12ma_fail_growths(count: i32);
}

/// The growths the shim is asked to fail are all its allocators' together:
/// the tests that place textures with it take turns.
static SHIM: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// The shim's counts of its heaps grow a map and a list, which throw where
/// memory is short: the shim answers a failure and gives the allocator's
/// piece back, and nothing is thrown across to Rust (which would end the
/// process). On WARP, which every Windows has.
/// (LarpCity PR #5691.)
#[test]
fn a_failed_growth_of_the_shims_counts_is_an_answer_and_gives_the_piece_back() {
    use windows::Win32::Foundation::E_OUTOFMEMORY;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
    let _turn = SHIM.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain DXGI and D3D12 calls; the shim's on a device and
    // allocator made here, with pointers to live locals.
    unsafe {
        let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
            eprintln!("no WARP adapter: skipped");
            return;
        };
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
            eprintln!("no WARP device: skipped");
            return;
        }
        let device = device.expect("device");
        let mut heaps = std::ptr::null_mut();
        larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK_COMPACT, allocator_flags(), &mut heaps).ok().expect("allocator");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 64,
            Height: 64,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let place = |texture: &mut *mut c_void| {
            let (mut bytes, mut how, mut saved) = (0, 0, 0);
            larp_d3d12ma_texture(heaps, device.as_raw(), &desc, D3D12_RESOURCE_STATE_COMMON.0, 1, texture, &mut bytes, &mut how, &mut saved)
        };
        let taken = || {
            let (mut all, mut taken) = (0, 0);
            larp_d3d12ma_bytes(heaps, &mut all, &mut taken);
            taken
        };

        // Both tries (on 4 KiB, then at the default alignment) fail to count their piece.
        larp_d3d12ma_fail_growths(2);
        let mut texture = std::ptr::null_mut();
        assert_eq!(place(&mut texture), E_OUTOFMEMORY);
        assert!(texture.is_null());
        assert_eq!(taken(), 0, "the allocator's piece is given back");

        // And the shim works on: no lock is left taken, nothing is counted twice.
        larp_d3d12ma_fail_growths(0);
        place(&mut texture).ok().expect("placed once memory is there");
        let texture = ID3D12Resource::from_raw(texture);
        assert!(taken() > 0);

        // The sparse heaps' list cannot grow: none is found, nothing is free.
        let (mut sparse, mut count, mut free) = ([0u64; 4], 7, 7);
        larp_d3d12ma_fail_growths(1);
        larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
        assert_eq!((count, free), (0, 0));
        larp_d3d12ma_sparse(heaps, 1000, sparse.as_mut_ptr(), 4, &mut count, &mut free);
        assert_eq!(count, 1, "the heap the texture is in, once the list can grow");

        drop(texture);
        assert_eq!(taken(), 0);
        let empty = || larp_d3d12ma_empty_bytes(heaps);
        let trim = |limit, idle| larp_d3d12ma_keep_empty(heaps, limit, idle, 0);
        let kept = empty();
        assert!(kept > 0);
        assert_eq!(trim(kept, u64::MAX), 0);
        assert_eq!(trim(u64::MAX, 0), kept);
        assert_eq!(empty(), 0);

        // Four 4 MiB pieces fill a 16 MiB pool block. A fifth starts
        // another. Make a hole in the first and move the lone piece.
        let large = D3D12_RESOURCE_DESC { Width: 1024, Height: 1024, ..desc };
        let make = || {
            let (mut bytes, mut how, mut saved) = (0, 0, 0);
            let mut raw = std::ptr::null_mut();
            larp_d3d12ma_texture(
                heaps, device.as_raw(), &large, D3D12_RESOURCE_STATE_COMMON.0, 1,
                &mut raw, &mut bytes, &mut how, &mut saved,
            ).ok().expect("large texture");
            assert_eq!(bytes, 4 << 20);
            ID3D12Resource::from_raw(raw)
        };
        let mut dense = (0..4).map(|_| make()).collect::<Vec<_>>();
        let lone = make();
        drop(dense.pop());
        let mut moved = std::ptr::null_mut();
        let mut bytes = 0;
        larp_d3d12ma_relocate(
            heaps, device.as_raw(), lone.as_raw(), D3D12_RESOURCE_STATE_COPY_DEST.0, &mut moved, &mut bytes,
        ).ok().expect("denser placement");
        dense.push(ID3D12Resource::from_raw(moved));
        assert_eq!(empty(), 0);
        drop(lone);
        let block = BLOCK_COMPACT / 2;
        assert_eq!(empty(), block);
        let reuse = make();
        assert_eq!(empty(), 0);
        drop(reuse);
        drop(dense);
        assert_eq!(empty(), 2 * block, "both empty heaps survive texture drops");
        assert_eq!(trim(block, u64::MAX), block);
        assert_eq!(empty(), block);
        assert_eq!(trim(0, u64::MAX), block);
        assert_eq!(empty(), 0);
    }
}

/// On WARP, which every Windows has: a pool wants its next heap once none
/// it has is half free, the one made ahead takes the next texture with no
/// wait, one not used yet goes back only when those are asked for, and
/// threads that find no room at the same time make one heap.
#[test]
fn the_next_heap_stands_ready_and_those_who_miss_together_make_one() {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
    use windows::Win32::Graphics::Dxgi::CreateDXGIFactory1;
    // The pool of textures of 1 to 4 MiB, and its heap: four of 4 MiB.
    const LARGE: u32 = 3;
    const HEAP: u64 = BLOCK_COMPACT / 2;
    let _turn = SHIM.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain DXGI and D3D12 calls; the shim's on a device and
    // allocator made here, with pointers to live locals.
    unsafe {
        let Ok(adapter) = CreateDXGIFactory1::<IDXGIFactory4>().and_then(|f| f.EnumWarpAdapter::<IDXGIAdapter>()) else {
            eprintln!("no WARP adapter: skipped");
            return;
        };
        let mut device: Option<ID3D12Device> = None;
        if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
            eprintln!("no WARP device: skipped");
            return;
        }
        let device = device.expect("device");
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 1024,
            Height: 1024,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: DXGI_FORMAT_R8G8B8A8_UNORM,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        let shim = |flags| {
            let mut heaps = std::ptr::null_mut();
            larp_d3d12ma_create(device.as_raw(), adapter.as_raw(), BLOCK_COMPACT, flags, &mut heaps).ok().expect("allocator");
            Allocator { raw: heaps, block: BLOCK_COMPACT }
        };
        let place = |of: &Allocator, grow| {
            let (mut bytes, mut how, mut saved) = (0, 0, 0);
            let mut raw = std::ptr::null_mut();
            larp_d3d12ma_texture(
                of.raw, device.as_raw(), &desc, D3D12_RESOURCE_STATE_COMMON.0, grow,
                &mut raw, &mut bytes, &mut how, &mut saved,
            ).ok().expect("a texture");
            assert_eq!(bytes, 4 << 20);
            (ID3D12Resource::from_raw(raw), how)
        };
        let held = |of: &Allocator| {
            let (mut all, mut taken) = (0, 0);
            larp_d3d12ma_bytes(of.raw, &mut all, &mut taken);
            all
        };

        let ours = shim(HEAPS_AHEAD);
        let mut textures = Vec::new();
        let mut how = |grow| {
            let (texture, how) = place(&ours, grow);
            textures.push(texture);
            how
        };
        // Empty again, and made ahead and not used yet.
        let empty = || [larp_d3d12ma_empty_bytes(ours.raw), larp_d3d12ma_ahead_bytes(ours.raw)];
        assert_eq!(larp_d3d12ma_ahead(ours.raw, LARGE, 0), HEAP, "a pool with no heap wants one");
        assert_eq!(how(1), 16, "none was ready: made while it waited");
        assert_eq!(empty(), [0, 0]);
        assert_eq!(how(1), 0);
        assert_eq!(larp_d3d12ma_ahead(ours.raw, LARGE, 1), 0, "half of the heap is free");
        assert_eq!(how(1), 8, "a quarter is free: the next one is wanted");
        assert_eq!(larp_d3d12ma_ahead(ours.raw, LARGE, 1), HEAP);
        assert_eq!(larp_d3d12ma_ahead(ours.raw, LARGE, 1), 0, "it is there");
        assert_eq!((held(&ours), empty()), (2 * HEAP, [0, HEAP]));
        assert_eq!([how(1), how(1)], [0, 0], "into the heap that stands ready");
        assert_eq!((held(&ours), empty()), (2 * HEAP, [0, 0]));
        assert_eq!([how(1), how(0), how(0)], [0, 8, 8]);
        assert_eq!(how(0), 17, "past the target one is made all the same, and said");
        assert_eq!([how(0), how(0), how(0)], [0, 8, 8]);
        assert_eq!((larp_d3d12ma_ahead(ours.raw, LARGE, 1), empty()), (HEAP, [0, HEAP]));
        let trim = |ahead| larp_d3d12ma_keep_empty(ours.raw, 0, 0, ahead);
        assert_eq!((trim(0), empty()), (0, [0, HEAP]), "no part of what is trimmed");
        assert_eq!((trim(1), empty(), held(&ours)), (HEAP, [0, 0], 3 * HEAP));
        // The targets' pool never wants one; there is no sixth.
        assert_eq!([larp_d3d12ma_ahead(ours.raw, 1, 0), larp_d3d12ma_ahead(ours.raw, 5, 1)], [0, 0]);
        drop(textures);
        assert_eq!(empty(), [3 * HEAP, 0], "used once, the one made ahead is as the others");
        assert_eq!((trim(0), held(&ours)), (3 * HEAP, 0));

        // Four at once: one heap for all.
        let ours = shim(HEAPS_AHEAD);
        let start = std::sync::Barrier::new(4);
        let made: Vec<_> = std::thread::scope(|threads| {
            let all: Vec<_> = (0..4).map(|_| threads.spawn(|| {
                start.wait();
                place(&ours, 1)
            })).collect();
            all.into_iter().map(|t| t.join().expect("placed")).collect()
        });
        assert_eq!(held(&ours), HEAP);
        assert_eq!(made.iter().filter(|(_, how)| how & 16 != 0).count(), 1);
        assert_eq!(placed_in(&ours, &made[0].0).1, HEAP, "its pool's, not the largest there is");
        drop(made);

        // Heaps made ahead and given back while four place textures and
        // let them go: every heap is in one of the counts at the end.
        std::thread::scope(|threads| {
            let placing: Vec<_> = (0..4usize).map(|t| {
                let (ours, place) = (&ours, &place);
                threads.spawn(move || {
                    let mut live = Vec::new();
                    for i in 0..200 {
                        live.push(place(ours, 1).0);
                        if (i + t) % 5 > 1 || live.len() > 6 {
                            live.swap_remove(i % live.len());
                        }
                    }
                })
            }).collect();
            for turn in 0.. {
                larp_d3d12ma_ahead(ours.raw, LARGE, 1);
                larp_d3d12ma_keep_empty(ours.raw, HEAP, u64::MAX, i32::from(turn % 3 == 0));
                if placing.iter().all(|t| t.is_finished()) {
                    break;
                }
            }
        });
        let all = held(&ours);
        assert_eq!(larp_d3d12ma_empty_bytes(ours.raw) + larp_d3d12ma_ahead_bytes(ours.raw), all);
        assert_eq!((larp_d3d12ma_keep_empty(ours.raw, 0, u64::MAX, 1), held(&ours)), (all, 0));

        // Off, the allocator makes them as it did.
        let before = shim(0);
        let (texture, how) = place(&before, 1);
        assert_eq!((how, held(&before)), (0, HEAP));
        drop(texture);
    }
}

#[test]
fn constrained_cards_over_target_can_compact_with_two_blocks() {
    for b in [BLOCK_COMPACT, BLOCK, BLOCK_STREAMING] {
        for (budget, tight) in [(8 << 30, true), (10 << 30, true), (12 << 30, true), (16 << 30, false)] {
            assert!(!compaction_wanted(8 * b, 6 * b, b, false, budget, 0));
            assert!(compaction_wanted(12 * b, 9 * b, b, false, budget, 0));
            assert_eq!(compaction_wanted(12 * b + 1, 9 * b + 1, b, false, budget, 0), tight && 3 * b >= 192 << 20);
            assert!(compaction_wanted(40 * b, 37 * b, b, true, budget, 0));
            assert_eq!(compaction_wanted(40 * b, 38 * b, b, true, budget, 0), tight);
            assert!(!compaction_wanted(40 * b, 38 * b + 1, b, true, budget, 0));
        }
    }
    let pool = 3 << 30;
    assert!(!compaction_wanted(pool, pool - (560 << 20), BLOCK_STREAMING, false, 16 << 30, 0));
    assert!(compaction_wanted(pool, pool - (768 << 20), BLOCK_STREAMING, false, 16 << 30, 0));
    assert!(!compaction_wanted(pool, pool + 1, BLOCK_STREAMING, true, 16 << 30, 0));
}

#[test]
fn preventive_compaction_catches_large_fragmented_pools_before_a_spill() {
    let pool = 4 << 30;
    for budget in [8 << 30, 12 << 30, (12 << 30) + 1, 16 << 30, 24 << 30, 0] {
        let wanted = |slack| compaction_wanted_with(pool, pool - slack, BLOCK_COMPACT, false, budget, false, false);
        assert!(!wanted((192 << 20) - 1));
        for mb in [192, 383, 384, 691, 991] {
            assert_eq!(wanted(mb << 20), compact_budget(budget) || (budget > 12 << 30 && budget <= 16 << 30 && mb >= 384));
        }
    }
}

#[test]
fn a_spill_recovery_compacts_two_blocks_of_slack_on_any_card() {
    for b in [BLOCK_COMPACT, BLOCK, BLOCK_STREAMING] {
        for budget in [7 << 30, 10 << 30, 16 << 30] {
            let wanted = |heaps, taken, over, recovering| compaction_wanted_with(heaps, taken, b, over, budget, recovering, false);
            // Back under the target after the garage: two blocks free of
            // forty are stranded space worth whole heaps.
            assert!(!wanted(40 * b, 38 * b, false, false));
            assert!(wanted(40 * b, 38 * b, false, true));
            assert!(wanted(40 * b, 38 * b, true, true));
            // Never for less than two blocks, nor for an allocator not made.
            assert!(!wanted(40 * b, 38 * b + 1, false, true));
            assert!(!wanted(40 * b, 38 * b + 1, true, true));
            assert!(!compaction_wanted_with(10 * b, 0, 0, true, budget, true, false));
            // Outside a recovery, exactly as before.
            for (heaps, taken, over) in [(8 * b, 6 * b, false), (12 * b, 9 * b, false), (40 * b, 37 * b, true)] {
                assert_eq!(wanted(heaps, taken, over, false), compaction_wanted(heaps, taken, b, over, budget, 0));
            }
        }
    }
}

/// Idle rollback: three blocks of slack suffice while it runs,
/// whatever the share of the pool; never less (the warm reserve), never
/// without an allocator, and nothing changes once it ends.
#[test]
fn an_idle_rollback_compacts_three_blocks_of_slack_and_keeps_the_rest() {
    let pool = 6 << 30;
    for (b, budget) in [(BLOCK_COMPACT, 8 << 30), (BLOCK, 16 << 30), (BLOCK_STREAMING, 24 << 30)] {
        let wanted = |slack, idle| compaction_wanted_with(pool, pool - slack, b, false, budget, false, idle);
        // Stranded space a quarter of the pool would not reach on a large
        // card: only the rollback compacts it.
        assert!(!wanted(5 * b, false));
        assert!(wanted(3 * b, true));
        assert!(wanted(5 * b, true));
        // Under three blocks stays: the allocator's spares and the next
        // textures' room.
        assert!(!wanted(3 * b - 1, true));
        assert!(!wanted(0, true));
        assert!(!compaction_wanted_with(pool, 0, 0, false, budget, false, true));
        // Ended: as before.
        for slack in [3 * b - 1, 3 * b, 5 * b, pool / 4] {
            assert_eq!(wanted(slack, false), compaction_wanted(pool, pool - slack, b, false, budget, 0));
        }
    }
}

#[test]
fn streaming_blocks_require_budget_and_headroom() {
    const GIB: u64 = 1 << 30;
    let card = |budget, used| Some(crate::cardmem::Figures { budget, used, system: 16 * GIB });
    assert_eq!(select_block_size(None, None, 0), BLOCK);
    assert_eq!(select_block_size(None, None, 8 * GIB), BLOCK_COMPACT);
    assert_eq!(select_block_size(None, None, 10 * GIB), BLOCK_COMPACT);
    assert_eq!(select_block_size(None, None, 12 * GIB), BLOCK_COMPACT);
    assert_eq!(select_block_size(None, None, 12 * GIB + 1), BLOCK);
    assert_eq!(select_block_size(Some("128"), None, 8 * GIB), BLOCK_STREAMING);
    assert_eq!(select_block_size(None, card(7 * GIB, GIB), 0), BLOCK_COMPACT);
    assert_eq!(select_block_size(None, card(10 * GIB - 1, 0), 0), BLOCK_COMPACT);
    assert_eq!(select_block_size(None, card(10 * GIB, 0), 0), BLOCK_COMPACT);
    assert_eq!(select_block_size(None, card(12 * GIB, 0), 0), BLOCK_COMPACT);
    assert_eq!(select_block_size(None, card(12 * GIB + 1, 0), 0), BLOCK);
    assert_eq!(select_block_size(None, card(16 * GIB + 1, 0), 0), BLOCK_STREAMING);
    for (budget, expected) in [(11 * GIB, BLOCK_COMPACT), (16 * GIB, BLOCK), (24 * GIB, BLOCK_STREAMING)] {
        let used = card(budget, 0).unwrap().target() - 4 * GIB;
        assert_eq!(select_block_size(None, card(budget, used), 0), expected);
        assert_eq!(select_block_size(None, card(budget, used + 1), 0), BLOCK_COMPACT);
        assert_eq!(select_block_size(None, card(budget, budget + 1), 0), BLOCK_COMPACT);
    }
}

#[test]
fn launch_block_allows_compaction_after_a_budget_drop() {
    // #871: the budget fell to 9864 MiB with 10195 MiB in use.
    // 375 MiB clears the two-block gate even for 128 MiB launch blocks.
    let launch = crate::cardmem::Figures {
        budget: 11175 << 20,
        system: 11175 << 20,
        used: 1295 << 20,
    };
    let block = select_block_size(None, Some(launch), 0);
    assert_eq!(block, BLOCK_COMPACT);
    assert!(compaction_wanted(1408 << 20, 1033 << 20, block, true, 9864 << 20, 0));
    assert!(compaction_wanted(1408 << 20, 1033 << 20, BLOCK_STREAMING, true, 9864 << 20, 0));
    assert!(compaction_wanted(1408 << 20, 1033 << 20, BLOCK_STREAMING, true, launch.budget, 0));
    assert!(!compaction_wanted(1408 << 20, 1033 << 20, BLOCK_STREAMING, true, 16 << 30, 0));
}

#[test]
fn explicit_block_size_takes_precedence_over_budget() {
    let small = Some(crate::cardmem::Figures { budget: 5 << 30, used: 0, system: 16 << 30 });
    let roomy = Some(crate::cardmem::Figures { budget: 16 << 30, used: 0, system: 16 << 30 });
    assert_eq!(select_block_size(Some(" 8 "), roomy, 0), 8 << 20);
    assert_eq!(select_block_size(Some("256"), small, 0), 256 << 20);
    assert_eq!(select_block_size(Some("128"), None, 0), BLOCK_STREAMING);
    assert_eq!(select_block_size(Some("auto"), None, 0), BLOCK);
    assert_eq!(select_block_size(Some("7"), small, 0), BLOCK_COMPACT);
    assert_eq!(select_block_size(Some("257"), roomy, 0), BLOCK);
}
