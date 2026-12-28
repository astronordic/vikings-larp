use super::*;

#[test]
fn quality_floor_stabilizes_dlaa_and_softens_lower_scales() {
    for (scale, expected) in [
        (1.0, 0.58),
        (2.0 / 3.0, 0.58),
        (0.58, 0.79),
        (0.5, 1.0),
        (1.0 / 3.0, 1.25),
    ] {
        assert_eq!(auto_offset_for_scale(scale, -2.0), expected);
    }
    for scale in [1.0f32, 0.77, 0.7, 2.0 / 3.0] {
        let on_screen = marked_bias(scale.log2() - 1.0, scale, false) - scale.log2();
        assert!((on_screen + 0.42).abs() < 0.001);
    }
    assert_eq!(marked_bias(-0.25, 0.5, false), 0.0);
    assert_eq!(marked_bias(-2.0, 0.0, false), -1.0);
    assert_eq!(softened(0.5, Some(0.5)), 0.5);
}

#[test]
fn nvidia_bias_is_opt_in_and_tracks_the_guide_below_the_console_limit() {
    for value in [None, Some(""), Some("auto"), Some("0.5"), Some("nv")] {
        assert!(!parse_nvidia_curve(value));
    }
    for value in ["nvidia", " NVIDIA ", "Nvidia\r\n"] {
        assert!(parse_nvidia_curve(Some(value)));
    }
    for (scale, guide) in [(0.5f32, -1.95), (0.58, -1.736), (2.0 / 3.0, -1.535), (1.0 / 3.0, -2.535)] {
        let second = (scale.log2() - 1.0).max(-2.0);
        let bias = marked_bias(second, scale, true);
        assert!((bias - guide).abs() < 0.002, "scale={scale} bias={bias}");
    }
    for scale in [1.0, 1.5, 0.0, f32::NAN, f32::INFINITY] {
        assert_eq!(marked_bias(-1.0, scale, true), 0.0);
    }
    assert_eq!(marked_bias(-2.0, 0.0, true), marked_bias(-2.0, 0.5, true));
    assert_eq!(marked_bias(-2.0, 0.21, true), -3.0);
    assert_eq!(marked_bias(-0.25, 0.99, true), 0.0);
    let ramp = marked_bias(0.92f32.log2() - 1.0, 0.92, true);
    assert!((ramp - (0.92f32.log2() - 0.475)).abs() < 1e-5);
}

#[test]
fn configured_texture_bias_only_changes_marked_samplers() {
    let asked = parse_nvidia_curve(std::env::var("LARP_TEXTURE_BIAS").ok().as_deref());
    let expected = if asked { -1.95 } else { -1.0 };
    assert!((softened(-2.0, Some(0.5)) - expected).abs() < 1e-5);
    for second in [0.0f32, -0.0, 0.5] {
        assert_eq!(softened(second, Some(0.5)).to_bits(), second.to_bits());
    }
}

#[test]
fn slot_reuse_tracks_stable_console_and_native_samplers_and_validates_heap_stride() {
    assert!(contains_slot(64, 16, 2, 64));
    assert!(contains_slot(64, 16, 2, 80));
    for ptr in [0, 63, 65, 96, usize::MAX] {
        assert!(!contains_slot(64, 16, 2, ptr));
    }
    assert!(!contains_slot(64, 0, 2, 64));
    let mut marked = Marked::default();
    // Mip-filtered linear console sampler (ordinary own=0.0, secondary=0.0 AND negative secondary).
    let mut w = [0u32; 27];
    w[1..4].copy_from_slice(&[1, 1, 2]);
    w[6..9].fill(1);
    w[10] = 12.0f32.to_bits();
    w[12] = (-2.585f32).to_bits();
    assert_eq!(secondary(&w), -2.0);
    marked.written(64, Some(&w));
    marked.written(80, Some(&w));
    marked.written(64, None);
    assert_eq!(marked.0.len(), 1);
    assert_eq!(marked.0[&80], Tracked::Console(w));
    // Ordinary Mode::Stable console samplers (secondary == 0.0, own >= 0.0) stay tracked!
    w[12] = 0.0f32.to_bits();
    w[16] = 8; // ALWAYS is unused on this ordinary filter.
    marked.written(80, Some(&w));
    assert_eq!(marked.0[&80], Tracked::Console(w));
    // Point or flat-LOD console samplers are not tracked and clear prior marks.
    let mut point = w;
    point[1..4].copy_from_slice(&[0, 0, 1]);
    marked.written(80, Some(&point));
    assert!(marked.0.is_empty());
    // Native CreateSampler descriptors (linear/aniso with mip range) are tracked too.
    let native_linear = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_ANISOTROPIC,
        MaxAnisotropy: 8,
        ComparisonFunc: D3D12_COMPARISON_FUNC_LESS, // unused on an ordinary native filter
        MinLOD: 0.0,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    marked.written_native(96, Some(&native_linear));
    assert_eq!(marked.0[&96], Tracked::Native(native_linear));
    let native_cmp = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_COMPARISON_MIN_MAG_MIP_LINEAR,
        ComparisonFunc: D3D12_COMPARISON_FUNC_LESS_EQUAL,
        ..native_linear
    };
    marked.written_native(96, Some(&native_cmp));
    assert!(marked.0.is_empty());
    w[12] = 3.0f32.to_bits();
    assert_eq!(secondary(&w), 31.0 / 16.0);
}

#[test]
fn aniso16_defaults_on_and_only_promotes_anisotropic_filters() {
    for raw in [None, Some(""), Some("1"), Some(" ON "), Some("true"), Some("Yes")] {
        assert!(parse_aniso16(raw));
    }
    for raw in ["0", " OFF ", "false", "no"] {
        assert!(!parse_aniso16(Some(raw)));
    }
    for (filter, expected) in [
        (D3D12_FILTER_MIN_MAG_MIP_LINEAR, 4),
        (D3D12_FILTER_MIN_MAG_MIP_POINT, 4),
        (D3D12_FILTER_ANISOTROPIC, 16),
        (D3D12_FILTER_COMPARISON_ANISOTROPIC, 4),
        (D3D12_FILTER_MINIMUM_ANISOTROPIC, 4),
        (D3D12_FILTER_MAXIMUM_ANISOTROPIC, 4),
    ] {
        let d = D3D12_SAMPLER_DESC {
            Filter: filter,
            MaxAnisotropy: 4,
            ..Default::default()
        };
        assert_eq!(promote(d, false).MaxAnisotropy, 4);
        assert_eq!(promote(d, true).MaxAnisotropy, expected);
        assert_eq!(promote(d, true).Filter, filter);
    }
}

#[test]
fn an_anisotropic_point_sampler_with_one_tap_reads_one_texel() {
    let mut words = [0; 27];
    words[10] = 12.0f32.to_bits();
    for (mip, compare, filter) in [
        (1, 0, D3D12_FILTER_MIN_MAG_MIP_POINT),
        (2, 0, D3D12_FILTER_MIN_MAG_POINT_MIP_LINEAR),
        (2, 4, D3D12_FILTER_COMPARISON_MIN_MAG_POINT_MIP_LINEAR),
    ] {
        words[1..4].copy_from_slice(&[2, 2, mip]);
        words[16] = compare;
        for taps in [0, 1] {
            words[13] = taps;
            // Its bias stays: it still picks the mip.
            let point = as_point(&words, D3D12_SAMPLER_DESC { MipLODBias: -0.75, ..console(&words) }).unwrap();
            assert_eq!((point.Filter, point.MaxAnisotropy), (filter, 1));
            assert_eq!((point.MipLODBias, point.MinLOD, point.MaxLOD), (-0.75, 0.0, 12.0));
        }
    }
    for (mag, min, taps) in [(2, 2, 2), (2, 1, 1), (1, 2, 1), (2, 3, 1), (3, 3, 1), (0, 0, 1), (1, 1, 1)] {
        (words[1], words[2], words[13]) = (mag, min, taps);
        assert!(as_point(&words, console(&words)).is_none(), "{mag} {min} {taps}");
    }
}

#[test]
fn console_passes_title_bias_to_the_shared_policy_unchanged() {
    let mut words = [0; 27];
    words[10] = 8.0f32.to_bits();
    for filters in [[1, 1, 2], [3, 3, 2], [0, 0, 1], [1, 1, 0]] {
        words[1..=3].copy_from_slice(&filters);
        for bias in [-1.5f32, -0.0, 0.5] {
            words[11] = bias.to_bits();
            assert_eq!(console(&words).MipLODBias.to_bits(), words[11]);
        }
    }
}
