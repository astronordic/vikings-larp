use super::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

fn texture(format: i32, [width, height]: [u32; 2], layers: u16, levels: u16) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(width),
        Height: height,
        DepthOrArraySize: layers,
        MipLevels: levels,
        Format: DXGI_FORMAT(format),
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL,
        ..Default::default()
    }
}

#[test]
fn a_batch_ends_when_nothing_more_is_sent_for_a_moment() {
    const LONG: Duration = Duration::from_secs(60);
    let (tx, rx) = mpsc::channel();
    (1..=3).for_each(|n| tx.send(n).unwrap());
    assert_eq!(batch(&rx, Duration::ZERO, LONG), Some(vec![1, 2, 3]));
    // Nor does it wait for ever while more is sent.
    (4..=5).for_each(|n| tx.send(n).unwrap());
    assert_eq!(batch(&rx, LONG, Duration::ZERO), Some(vec![4]));
    drop(tx);
    assert_eq!(batch(&rx, LONG, LONG), Some(vec![5]));
    assert_eq!(batch(&rx, LONG, LONG), None);
}

#[test]
fn nothing_is_taken_ahead_without_room_on_the_card() {
    let figures = |budget, used| Some(Figures { budget, system: budget, used });
    let budget = 14 << 30;
    assert!(room(figures(budget, budget - ROOM)));
    assert!(!room(figures(budget, budget - ROOM + 1)));
    assert!(!room(figures(budget, budget + ROOM)));
    // The system names no budget, or no figures at all.
    assert!(!room(figures(0, 0)) && !room(None));
}

#[test]
fn a_typeless_texture_is_viewed_as_the_depth_it_holds() {
    let both = D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL;
    // Typeless and typed alike; a stencil plane is cleared where there is one.
    for (own, view, planes) in [
        (39, 40, D3D12_CLEAR_FLAG_DEPTH),
        (40, 40, D3D12_CLEAR_FLAG_DEPTH),
        (53, 55, D3D12_CLEAR_FLAG_DEPTH),
        (19, 20, both),
        (20, 20, both),
        (44, 45, both),
    ] {
        let all = views(&texture(own, [1024, 1024], 1, 1));
        assert_eq!(all.len(), 1);
        assert_eq!((all[0].0.Format.0, all[0].1), (view, planes), "format {own}");
        assert_eq!(all[0].0.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2D);
    }
    // No depth format, several samples or no 2D texture: left alone.
    assert!(views(&texture(28, [64, 64], 1, 1)).is_empty());
    let mut other = texture(39, [64, 64], 1, 1);
    other.SampleDesc.Count = 4;
    assert!(views(&other).is_empty());
    other = texture(39, [64, 1], 1, 1);
    other.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE1D;
    assert!(views(&other).is_empty());
}

#[test]
fn every_level_and_layer_is_in_a_view() {
    let all = views(&texture(53, [512, 512], 6, 3));
    assert_eq!(all.len(), 3);
    for (level, (view, _)) in all.iter().enumerate() {
        assert_eq!(view.ViewDimension, D3D12_DSV_DIMENSION_TEXTURE2DARRAY);
        // SAFETY: the member the dimension names.
        let of = unsafe { view.Anonymous.Texture2DArray };
        assert_eq!((of.MipSlice, of.FirstArraySlice, of.ArraySize), (level as u32, 0, 6));
    }
}

/// What the driver takes for depth textures of some shapes, and that a
/// clear nobody sends is all it needs.
#[test]
#[ignore = "requires an NVIDIA D3D12 adapter that nothing else uses"]
fn a_clear_nobody_sends_takes_the_memory_once() {
    const EACH: i64 = 16;
    let host = crate::host::host().expect("D3D12 host");
    let used = || host.video_memory().expect("the card's figures")[1] as i64;
    let make = |desc: &D3D12_RESOURCE_DESC| {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let mut texture = None;
        // SAFETY: a whole description; the out pointer is ours.
        unsafe {
            host.device
                .CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, D3D12_RESOURCE_STATE_DEPTH_WRITE, None, &mut texture)
                .expect("depth texture");
        }
        texture.expect("depth texture")
    };
    // Binds one layer of a texture and draws nothing.
    let bind = |scratch: &Scratch, texture: &ID3D12Resource, layer: u32| {
        // SAFETY: as in `Scratch::clear`.
        unsafe {
            let slot = scratch.view.GetCPUDescriptorHandleForHeapStart();
            let one = D3D12_TEX2D_ARRAY_DSV { MipSlice: 0, FirstArraySlice: layer, ArraySize: 1 };
            let view = D3D12_DEPTH_STENCIL_VIEW_DESC {
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 { Texture2DArray: one },
                ..views(&texture.GetDesc())[0].0
            };
            scratch.list.Reset(&scratch.allocator, None).expect("open list");
            scratch.device.CreateDepthStencilView(texture, Some(&view), slot);
            scratch.list.OMSetRenderTargets(0, None, false, Some(&slot));
            scratch.list.Close().expect("closed list");
            scratch.allocator.Reset().expect("allocator");
        }
    };
    // What the lists themselves take is not counted.
    let [first, second] = [(); 2].map(|_| Scratch::new(&host.device).expect("list"));
    let other = make(&texture(39, [64, 64], 1, 1));
    for scratch in [&first, &second] {
        scratch.clear(&other, 0.0, 0).expect("recorded");
        bind(scratch, &other, 0);
    }
    let mut taken = 0;
    for (format, size, layers, levels) in [
        (53, [256, 256], 1, 1),
        (53, [512, 512], 1, 1),
        (53, [1024, 1024], 1, 1),
        (53, [2048, 2048], 1, 1),
        (53, [2048, 8192], 1, 1),
        (53, [1024, 1024], 6, 1),
        (39, [1024, 1024], 1, 1),
        (39, [1024, 1024], 1, 4),
        (19, [2560, 1440], 1, 1),
        (19, [3840, 2160], 1, 1),
    ] {
        let desc = texture(format, size, layers, levels);
        let start = used();
        let textures: Vec<ID3D12Resource> = (0..EACH).map(|_| make(&desc)).collect();
        let made = used();
        textures.iter().for_each(|t| first.clear(t, 0.0, 0).expect("recorded"));
        let cleared = used();
        textures.iter().for_each(|t| second.clear(t, 0.0, 0).expect("recorded"));
        textures.iter().for_each(|t| (0..u32::from(layers)).for_each(|layer| bind(&second, t, layer)));
        let again = used();
        drop(textures);
        eprintln!(
            "format {format} {size:?} layers {layers} levels {levels}: {} KiB each and {} KiB for a first clear; {} KiB more \
             for all of them cleared and bound again, {} KiB left when they are gone",
            (made - start) / EACH >> 10,
            (cleared - made) / EACH >> 10,
            (again - cleared) >> 10,
            (used() - start) >> 10
        );
        assert_eq!(again, cleared, "nothing more is taken for a texture once cleared");
        taken += cleared - made;
    }
    assert!(taken > 0, "the driver takes nothing at a clear nobody sends");
}
