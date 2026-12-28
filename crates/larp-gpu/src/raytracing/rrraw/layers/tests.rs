use super::*;
use crate::rrraw::energy::tests::{Fixture, READ, bytes_u32, packed, r11g11b10_power};
use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATE_UNORDERED_ACCESS as UAV;

#[test]
fn rrraw_layers_own_sample_masks_bounds_and_second_output() {
    let alloc = [5, 1];
    let extent = [4, 1];
    let sentinel = 0xdeadbeef;
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, PACKING, SOURCE);
    let unguarded = f.pass(
        ROOT,
        PACKING,
        &SOURCE.replace("    if (any(id.xy >= extent)) return;", ""),
    );
    let color = f.texture(
        alloc,
        DXGI_FORMAT_R11G11B10_FLOAT,
        4,
        &bytes_u32([r11g11b10_power(0); 5]),
        READ,
        false,
    );
    let owner = f.texture(
        alloc,
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([u32::MAX, 0x80000000, 0xa0000000, 0x40000000, 0x80000000]),
        READ,
        false,
    );
    let make_outputs = |f: &mut Fixture| {
        std::array::from_fn(|_| {
            f.texture(
                alloc,
                DXGI_FORMAT_R32_UINT,
                4,
                &bytes_u32([sentinel; 5]),
                UAV,
                true,
            )
        })
    };
    let dispatch =
        |f: &mut Fixture, pass: &ComputePass, layer, targets: &[ID3D12Resource; 2], mask| {
            let input = Inputs {
                samples: &color,
                sample_format: DXGI_FORMAT_R11G11B10_FLOAT,
                sample_srv: None,
                owners: &owner,
                owner_srv: None,
            };
            let (reads, writes, words) = bindings(
                layer,
                input,
                targets.each_ref().map(packed),
                extent,
                mask,
                1.0,
            )
            .unwrap();
            f.dispatch(
                pass,
                &reads,
                &writes,
                &words,
                groups(extent, 8),
                OutputState::Uav,
            );
        };
    let water = make_outputs(&mut f);
    dispatch(&mut f, &pass, Layer::Water, &water, 0x010);
    let alpha = make_outputs(&mut f);
    dispatch(&mut f, &pass, Layer::Alpha, &alpha, 0x010);
    let control = make_outputs(&mut f);
    dispatch(&mut f, &unguarded, Layer::Alpha, &control, 0x010);
    let read =
        |targets: &[ID3D12Resource; 2]| targets.each_ref().map(|out| f.read(out, 4, UAV));
    let (water, alpha, control) = (read(&water), read(&alpha), read(&control));
    f.run();
    let own = 0x84020100;
    let four_times_own = 0x94020100;
    for (water, alpha, control) in water
        .into_iter()
        .zip(alpha)
        .zip(control)
        .map(|((w, a), c)| (w, a, c))
    {
        assert_eq!(water.u32_words(), [sentinel, own, sentinel, own, sentinel]);
        assert_eq!(
            alpha.u32_words(),
            [sentinel, four_times_own, 0, own, sentinel]
        );
        assert_eq!(control.u32_words()[4], four_times_own);
    }
}

#[test]
fn rrraw_layers_keep_a_bright_sky_and_drop_only_non_finite_samples() {
    let size = [4, 1];
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, PACKING, SOURCE);
    // 32, 64, 32768 and infinity.
    let samples = f.texture(
        size,
        DXGI_FORMAT_R11G11B10_FLOAT,
        4,
        &bytes_u32([5, 6, 15, 16].map(r11g11b10_power)),
        READ,
        false,
    );
    let owners = f.texture(
        size,
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([0x80000000; 4]),
        READ,
        false,
    );
    let targets = std::array::from_fn(|_| {
        f.texture(size, DXGI_FORMAT_R32_UINT, 4, &bytes_u32([u32::MAX; 4]), UAV, true)
    });
    let mut results = Vec::new();
    for layer in [Layer::Water, Layer::Alpha] {
        let inputs = Inputs {
            samples: &samples,
            sample_format: DXGI_FORMAT_R11G11B10_FLOAT,
            sample_srv: None,
            owners: &owners,
            owner_srv: None,
        };
        let (reads, writes, words) =
            bindings(layer, inputs, targets.each_ref().map(packed), size, 0x444, 1.0).unwrap();
        f.dispatch(&pass, &reads, &writes, &words, [1, 1], OutputState::Uav);
        results.push(targets.each_ref().map(|out| f.read(out, 4, UAV)));
    }
    f.run();
    for read in results.iter().flatten() {
        assert_eq!(read.u32_words(), [0xac020100, 0xb4020100, 0xfc020100, 0]);
    }
}

#[test]
fn rrraw_layers_tint_red_at_the_requested_scale() {
    let size = [1, 1];
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, PACKING, SOURCE);
    let legacy_source = SOURCE.replace("color.r * tint_scale(flags)", "color.r * 1.3");
    assert_ne!(SOURCE, legacy_source);
    let legacy = f.pass(ROOT, PACKING, &legacy_source);
    let samples = f.texture(
        size,
        DXGI_FORMAT_R11G11B10_FLOAT,
        4,
        &bytes_u32([r11g11b10_power(0)]),
        READ,
        false,
    );
    let owners = f.texture(
        size,
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([0x80000000]),
        READ,
        false,
    );
    let targets = std::array::from_fn(|_| {
        f.texture(
            size,
            DXGI_FORMAT_R32_UINT,
            4,
            &bytes_u32([u32::MAX]),
            UAV,
            true,
        )
    });
    let inputs = || Inputs {
        samples: &samples,
        sample_format: DXGI_FORMAT_R11G11B10_FLOAT,
        sample_srv: None,
        owners: &owners,
        owner_srv: None,
    };
    assert_eq!(
        plan(
            Layer::Alpha,
            inputs(),
            targets.each_ref().map(packed),
            size,
            0x444,
            2.0
        )
        .err(),
        Some("raw reflection tint must be finite and in 1.0..=1.3"),
    );
    let mut results = Vec::new();
    for layer in [Layer::Water, Layer::Alpha] {
        for (pass, scale, expected) in [
            (&pass, 1.0, 0x84020100),
            (&pass, 1.125, 0x84020120),
            (&pass, 1.3, 0x8402014d),
            (&legacy, 1.0, 0x84020100),
            (&legacy, 1.125, 0x8402014d),
        ] {
            let (reads, writes, words) = bindings(
                layer,
                inputs(),
                targets.each_ref().map(packed),
                size,
                0x444,
                scale,
            )
            .unwrap();
            f.dispatch(pass, &reads, &writes, &words, [1, 1], OutputState::Uav);
            results.push((targets.each_ref().map(|out| f.read(out, 4, UAV)), expected));
        }
    }
    f.run();
    for (reads, expected) in results {
        assert!(reads.iter().all(|read| read.u32_words() == [expected]));
    }
}
