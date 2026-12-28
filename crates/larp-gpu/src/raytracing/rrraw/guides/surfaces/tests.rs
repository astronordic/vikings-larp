use super::*;
use super::super::super::hit::Camera;
use crate::rrraw::energy::{
    GUIDES_READ,
    tests::{Fixture, READ},
};

const SHADER_RESOURCE: u32 = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;
const COMMON: u32 = barriers::LAYOUT_COMMON;
const UNORDERED: u32 = barriers::LAYOUT_UNORDERED_ACCESS;

fn facts(id: usize, usage: Use, layout: u32) -> Facts<'static> {
    Facts {
        id,
        usage,
        kind: match usage {
            Use::Read => Kind::Shader,
            Use::Write => Kind::Unordered,
        },
        counter: false,
        alias: Alias::None,
        plain: true,
        mip: 0,
        plane: 0,
        format: DXGI_FORMAT_R16G16_FLOAT,
        formats: RAY_FORMATS,
        size: [8, 4],
        extent: [8, 4],
        writable: true,
        layout: Some(layout),
    }
}

#[test]
fn rrraw_surfaces_ordered_layout_uses_a_proven_prefix_and_keeps_discards() {
    let host = crate::host::host().unwrap();
    let producer = host.new_list().unwrap();
    let evaluate = host.new_list().unwrap();
    let resource = crate::rrraw::stable_texture([8, 4], DXGI_FORMAT_R16G16_FLOAT).unwrap();
    let copy = Arc::new(HostTexture::new_for_test(resource, barriers::LAYOUT_UNDEFINED));
    let view = TitleView::of_copy(copy.clone(), Kind::Shader);
    let record = |list: &HostList, before, after| {
        let [mut barrier, _] = barriers::around(view.resource(), [0; 6], before, barriers::ACCESS_SHADER_RESOURCE);
        barrier.layout[1] = after;
        list.stated_all(std::slice::from_ref(&copy), &[barrier], &[(0, false)], false);
    };
    record(&producer, barriers::LAYOUT_UNDEFINED, SHADER_RESOURCE);
    let mut prefix = vec![(copy.clone(), None)];
    producer.raw_surface_prefix_layouts(&mut prefix);
    assert_eq!(prefix[0].1, Some(SHADER_RESOURCE));
    let key = FrameKey::Legacy(1);
    let request = Request::read(&view, RAY_FORMATS, [8, 4]);
    submitted(key, Arc::new(prefix.clone()), || {
        assert_eq!(request.facts(&evaluate).layout, Some(SHADER_RESOURCE));
    });
    record(&producer, SHADER_RESOURCE, barriers::LAYOUT_UNDEFINED);
    producer.raw_surface_prefix_layouts(&mut prefix);
    submitted(key, Arc::new(prefix), || {
        assert_eq!(request.facts(&evaluate).layout, Some(barriers::LAYOUT_UNDEFINED));
        assert!(plan_access(&[request.facts(&evaluate)]).is_err());
    });
    producer.close();
    evaluate.close();
}

#[test]
fn rrraw_pooled_surface_refuses_even_with_local_use() {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let resource = crate::rrraw::stable_texture([8, 4], DXGI_FORMAT_R16G16_FLOAT).unwrap();
    let copy = Arc::new(HostTexture::new_pooled_for_test(resource, SHADER_RESOURCE));
    list.uses(std::ptr::null_mut(), &copy, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32);
    let view = TitleView::of_copy(copy, Kind::Shader);
    let request = Request::read(&view, RAY_FORMATS, [8, 4]);
    assert!(matches!(planned(&list, &[request]), Err(crate::rrraw::SHARED_BINDING)));
    list.close();
}

#[test]
fn rrraw_surfaces_policy_is_on_for_raw_boots_unless_switched_off() {
    assert_eq!(boot_guide_policy(true, None), GuidePolicy::Surfaces);
    assert_eq!(
        boot_guide_policy(true, Some("surfaces")),
        GuidePolicy::Surfaces
    );
    for setting in [" OFF ", "none", "0", "false"] {
        assert_eq!(boot_guide_policy(true, Some(setting)), GuidePolicy::Off);
    }
    assert_eq!(boot_guide_policy(false, None), GuidePolicy::Off);
    assert_eq!(boot_guide_policy(false, Some("surfaces")), GuidePolicy::Off);
}

#[test]
fn rrraw_surfaces_access_plan_moves_only_what_the_layout_does_not_hold() {
    let subjects = [
        facts(1, Use::Read, SHADER_RESOURCE),
        facts(2, Use::Read, UNORDERED),
        facts(3, Use::Write, SHADER_RESOURCE),
        facts(4, Use::Write, UNORDERED),
        facts(5, Use::Write, D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_UNORDERED_ACCESS.0 as u32),
        facts(6, Use::Read, COMMON),
        facts(2, Use::Read, UNORDERED),
    ];
    assert_eq!(
        plan_access(&subjects).unwrap(),
        [
            Step {
                subject: 1,
                usage: Use::Read,
                before: UNORDERED
            },
            Step {
                subject: 2,
                usage: Use::Write,
                before: SHADER_RESOURCE
            },
        ],
    );
}

#[test]
fn rrraw_surfaces_access_plan_refuses_each_unsafe_view() {
    let fine = facts(1, Use::Write, SHADER_RESOURCE);
    assert!(plan_access(&[fine]).is_ok());
    let refused = |facts: Facts<'_>| plan_access(&[facts]).unwrap_err();
    assert_eq!(
        refused(Facts {
            alias: Alias::Stale,
            ..fine
        }),
        "a raw reflection surface is a placed view whose alias is not resolved",
    );
    assert!(
        plan_access(&[Facts {
            alias: Alias::Live,
            ..fine
        }])
        .is_ok()
    );
    assert_eq!(
        refused(Facts {
            counter: true,
            ..fine
        }),
        "a raw reflection surface view carries a counter",
    );
    assert_eq!(
        refused(Facts {
            kind: Kind::Shader,
            ..fine
        }),
        "a raw reflection surface is written through a shader-resource view",
    );
    assert_eq!(
        refused(Facts {
            writable: false,
            ..fine
        }),
        "a raw reflection surface does not allow unordered access",
    );
    for odd in [
        Facts { mip: 1, ..fine },
        Facts { plane: 1, ..fine },
        Facts {
            plain: false,
            ..fine
        },
    ] {
        assert_eq!(
            refused(odd),
            "a raw reflection surface view is not mip zero and plane zero of a 2D texture",
        );
    }
    assert_eq!(
        refused(Facts {
            format: DXGI_FORMAT_R16G16_UNORM,
            ..fine
        }),
        "a raw reflection surface view has an unexpected format",
    );
    assert_eq!(
        refused(Facts {
            size: [8, 3],
            ..fine
        }),
        "a raw reflection surface is smaller than the active extent",
    );
    assert!(
        plan_access(&[Facts {
            size: [16, 8],
            ..fine
        }])
        .is_ok()
    );
    for unknown in [None, Some(barriers::LAYOUT_UNDEFINED)] {
        assert_eq!(
            refused(Facts {
                layout: unknown,
                ..fine
            }),
            "a raw reflection surface has no defined layout",
        );
    }
    let read = facts(1, Use::Read, SHADER_RESOURCE);
    assert_eq!(
        plan_access(&[read, fine]).unwrap_err(),
        "a raw reflection surface is both read and written by one pass",
    );
    assert_eq!(
        plan_access(&[fine, read]).unwrap_err(),
        "a raw reflection surface is both read and written by one pass",
    );
    assert_eq!(
        plan_access(&[fine, fine]).unwrap_err(),
        "a raw reflection surface is written twice by one pass",
    );
    assert!(plan_access(&[read, Facts { id: 2, ..fine }]).is_ok());
}

#[test]
fn rrraw_surfaces_bracket_enters_unordered_access_and_restores_the_exact_layout() {
    let mut f = Fixture::new();
    let texture = f.texture([1, 1], DXGI_FORMAT_R32_UINT, 4, &[0; 4], READ, true);
    // Tequila keeps unscoped barriers by default (VODKA_SCOPED_BARRIERS),
    // so the resting access/sync come from barriers::around itself.
    let rest = |layout: u32| {
        let [e, l] = barriers::around(&texture, [0; 6], layout, barriers::ACCESS_SHADER_RESOURCE);
        (e.access[0], l.sync[1])
    };
    let (held, sync) = rest(SHADER_RESOURCE);
    let [enter, leave] = bracket(&texture, Use::Write, SHADER_RESOURCE);
    assert_eq!(enter.layout, [SHADER_RESOURCE, UNORDERED]);
    assert_eq!(enter.access, [held, barriers::ACCESS_UNORDERED_ACCESS]);
    assert_eq!(leave.layout, [UNORDERED, SHADER_RESOURCE]);
    assert_eq!(leave.access, [barriers::ACCESS_UNORDERED_ACCESS, held]);
    assert_eq!(enter.sync[1], barriers::SYNC_ALL_SHADING);
    assert_eq!(leave.sync, [barriers::SYNC_ALL_SHADING, sync]);
    assert_eq!(enter.sub, [0; 6]);
    assert_eq!(enter.resource(), texture.as_raw());
    assert_eq!(leave.resource(), texture.as_raw());
    let naive = barriers::around(
        &texture,
        [0; 6],
        SHADER_RESOURCE,
        barriers::ACCESS_UNORDERED_ACCESS,
    );
    assert_eq!(naive[0].layout[1], barriers::LAYOUT_COPY_SOURCE);
    let (held, _) = rest(UNORDERED);
    let [enter, leave] = bracket(&texture, Use::Read, UNORDERED);
    assert_eq!(enter.layout, [UNORDERED, SHADER_RESOURCE]);
    assert_eq!(enter.access[1], barriers::ACCESS_SHADER_RESOURCE);
    assert_eq!(leave.layout, [SHADER_RESOURCE, UNORDERED]);
    assert_eq!(leave.access, [barriers::ACCESS_SHADER_RESOURCE, held]);
}

struct Title {
    texture: ID3D12Resource,
    view: TitleView,
}

fn title(
    f: &mut Fixture,
    size: [u32; 2],
    format: DXGI_FORMAT,
    bpp: usize,
    layout: u32,
    kind: Kind,
) -> Title {
    let bytes = vec![0; size[0] as usize * size[1] as usize * bpp];
    let texture = f.texture(size, format, bpp, &bytes, READ, kind == Kind::Unordered);
    let copy = Arc::new(HostTexture::new_for_test(texture.clone(), layout));
    Title {
        texture,
        view: TitleView::of_copy(copy, kind),
    }
}

struct Stage {
    held: Held,
    depth: ID3D12Resource,
    albedo: ID3D12Resource,
    hit: ID3D12Resource,
    glass_owners: ID3D12Resource,
}

fn stage(f: &mut Fixture, surface_format: DXGI_FORMAT, owners_size: [u32; 2]) -> Stage {
    let render = [4, 2];
    let surface_bpp = if surface_format == DXGI_FORMAT_R8G8B8A8_UNORM {
        4
    } else {
        8
    };
    let surface = title(
        f,
        render,
        surface_format,
        surface_bpp,
        SHADER_RESOURCE,
        Kind::Shader,
    );
    let water_depth = title(
        f,
        render,
        DXGI_FORMAT_R32_FLOAT,
        4,
        SHADER_RESOURCE,
        Kind::Shader,
    );
    let hit = title(
        f,
        [2, 1],
        DXGI_FORMAT_R16G16_FLOAT,
        4,
        UNORDERED,
        Kind::Unordered,
    );
    let layer = title(
        f,
        render,
        DXGI_FORMAT_R32G32_UINT,
        8,
        SHADER_RESOURCE,
        Kind::Shader,
    );
    let distance = title(f, render, DXGI_FORMAT_R16G16_FLOAT, 4, COMMON, Kind::Shader);
    let owners = title(
        f,
        owners_size,
        DXGI_FORMAT_R32_UINT,
        4,
        SHADER_RESOURCE,
        Kind::Shader,
    );
    let depth = f.texture(render, DXGI_FORMAT_R32_FLOAT, 4, &[0; 32], READ, false);
    let albedo = f.texture(
        render,
        DXGI_FORMAT_R16G16B16A16_FLOAT,
        8,
        &[0; 64],
        GUIDES_READ,
        true,
    );
    Stage {
        held: Held {
            water: Some(WaterPrepass {
                surface: surface.view,
                depth: water_depth.view,
                hit: hit.view,
                bias: Bias::Cpu(0.25),
            }),
            water_owners: None,
            glass: Some(GlassResolve {
                layer: layer.view,
                distance: distance.view,
                owners: Some(owners.view),
            }),
            water_seen: true,
            water_owners_seen: true,
        },
        depth,
        albedo,
        hit: hit.texture,
        glass_owners: owners.texture,
    }
}

fn scene(stage: &Stage, policy: GuidePolicy) -> Scene<'_> {
    Scene {
        depth: &stage.depth,
        render: [4, 2],
        grid: [4, 2],
        diffuse_albedo: &stage.albedo,
        policy,
    }
}

#[test]
fn rrraw_surfaces_layers_bracket_only_the_title_texture_left_in_unordered_access() {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut f = Fixture::on_device(host.device.clone());
    let stage = stage(&mut f, DXGI_FORMAT_R8G8B8A8_UNORM, [4, 2]);
    let off = stage.held.layers(&list, scene(&stage, GuidePolicy::Off));
    assert!(off.water.is_none() && off.glass.is_none());
    drop(off);
    assert!(list.untouched(), "a switched-off guide stack recorded work");
    let layers = stage
        .held
        .layers(&list, scene(&stage, GuidePolicy::Surfaces));
    let water = layers.water.as_ref().expect("the water layer was dropped");
    let glass = layers.glass.as_ref().expect("the glass layer was dropped");
    assert_eq!(water.grid, [2, 1]);
    assert!(water.distance == &stage.hit);
    assert!(water.scene_depth == &stage.depth && glass.scene_depth == &stage.depth);
    assert!(matches!(water.roughness_bias, Constants::Cpu(bias) if bias == 0.25));
    assert_eq!(glass.grid, [4, 2]);
    assert!(glass.owners == Some(&stage.glass_owners));
    assert_eq!(layers.transitions(), 1);
    assert!(!list.untouched());
    drop(layers);
    list.close();
}

#[test]
fn rrraw_surfaces_layers_drop_a_bad_layer_and_mismatched_owners_without_failing() {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut f = Fixture::on_device(host.device.clone());
    let before = counts();
    let stage = stage(&mut f, DXGI_FORMAT_R32G32_UINT, [3, 2]);
    let layers = stage
        .held
        .layers(&list, scene(&stage, GuidePolicy::Surfaces));
    assert!(
        layers.water.is_none(),
        "a water surface of the wrong format was kept"
    );
    let glass = layers.glass.as_ref().expect("the glass layer was dropped");
    assert!(glass.owners.is_none(), "owners of another grid were kept");
    assert_eq!(layers.transitions(), 0);
    let after = counts();
    assert!(after.water_dropped > before.water_dropped);
    assert!(after.owners_dropped > before.owners_dropped);
    drop(layers);
    list.close();
}

#[test]
fn rrraw_surfaces_boot_sequence_records_the_captured_water_and_glass() {
    // The real chain reserves a slot in the process-wide stamp feedback ring.
    // Keep the synthetic GPU submission and its deferred hook in a child process.
    const CASE: &str = "LARP_TEST_RR_RAW_SURFACE_SEQUENCE";
    if std::env::var_os(CASE).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CASE, "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(
            output.status.success() && stdout.contains("1 passed;"),
            "{stdout}{}",
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    use crate::rrraw::{
        boot_hit_trace,
        energy::tests::{bytes_u16, bytes_u32},
        record_surface_chain, surface_capture_frame,
    };

    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut f = Fixture::on_device(host.device.clone());
    let render = [4, 2];
    let mut source = |format, bytes: &[u8], kind| {
        let texture = f.texture(
            render,
            format,
            bytes.len() / 8,
            bytes,
            READ,
            kind == Kind::Unordered,
        );
        TitleView::of_copy(
            Arc::new(HostTexture::new_for_test(texture, SHADER_RESOURCE)),
            kind,
        )
    };
    let wet = [0xff, 0xf7, 0xbf, 31];
    let surface = source(
        DXGI_FORMAT_R8G8B8A8_UNORM,
        &[wet, [0; 4], wet, [0; 4]].repeat(2).concat(),
        Kind::Shader,
    );
    let water_depth = source(
        DXGI_FORMAT_R32_FLOAT,
        &bytes_u32([0.8f32.to_bits(); 8]),
        Kind::Shader,
    );
    let water_hit = source(
        DXGI_FORMAT_R16G16_FLOAT,
        &bytes_u16([0x4000, 0].repeat(8)),
        Kind::Unordered,
    );
    let pane = [0x0f7f_fbff, 0.8f32.to_bits()];
    let glass_layer = source(
        DXGI_FORMAT_R32G32_UINT,
        &bytes_u32([[0; 2], pane, pane, [0; 2]].repeat(2).concat()),
        Kind::Shader,
    );
    let glass_hit = source(
        DXGI_FORMAT_R16G16_FLOAT,
        &bytes_u16([0x4400, 0].repeat(8)),
        Kind::Shader,
    );

    let token = state::Token {
        title_frame: 23,
        serial: 17,
        raw: true,
        issued: true,
        knobs: state::Knobs::BOOT,
    };
    let frame = state::BootFrame {
        sequence: 70_001,
        generation: state::boot_generation(),
        id: 17,
        token,
    };
    let key = FrameKey::Boot { generation: frame.generation, sequence: frame.sequence };
    // Bind the producer's key before translation. Evaluate can obtain the
    // same key while the preceding present advances the submission counter.
    let captured = translating(Some(key), None, || surface_capture_frame(Some(frame), &|_, _| {
        panic!("Beer must not read the title frame")
    }));
    assert_eq!(captured, Some(key));
    assert!(take(key).water.is_none());
    assert!(note_views(
        key,
        state::WATER_SSR,
        |slot, _| match slot {
            WATER_SURFACE => Some(surface.clone()),
            WATER_DEPTH => Some(water_depth.clone()),
            WATER_HIT => Some(water_hit.clone()),
            _ => None,
        },
        || Some(Bias::Cpu(0.0))
    ));
    assert!(note_views(
        key,
        state::ALPHA_RESOLVE,
        |slot, _| match slot {
            GLASS_LAYER => Some(glass_layer.clone()),
            GLASS_DISTANCE => Some(glass_hit.clone()),
            _ => None,
        },
        || panic!("glass has no water bias")
    ));
    for wrong in [
        FrameKey::Legacy(u64::from(token.serial)),
        FrameKey::Legacy(u64::from(token.title_frame)),
        FrameKey::Boot { generation: frame.generation + 1, sequence: frame.sequence },
        FrameKey::Boot { generation: frame.generation, sequence: frame.sequence + 1 },
    ] {
        let held = take(wrong);
        assert!(held.water.is_none() && held.glass.is_none());
    }

    let depth = f.texture(
        render,
        DXGI_FORMAT_R32_FLOAT,
        4,
        &bytes_u32([0.5f32.to_bits(); 8]),
        READ,
        false,
    );
    let guide = |f: &mut Fixture, word| {
        f.texture(
            render,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            8,
            &bytes_u16([word; 32]),
            GUIDES_READ,
            true,
        )
    };
    let albedo = guide(&mut f, 0x3c00);
    let specular = guide(&mut f, 0);
    let normals = guide(&mut f, 0);
    let hit = f.texture(
        render,
        DXGI_FORMAT_R16_FLOAT,
        2,
        &[0; 16],
        GUIDES_READ,
        true,
    );
    let targets = super::super::Targets {
        specular: &specular,
        normals: &normals,
        hit: &hit,
    };
    let prior_present = crate::queue::presented();
    crate::queue::record_present_for_test();
    assert_eq!(crate::queue::presented(), prior_present + 1);
    let evaluated = state::BootFrame { sequence: frame.sequence + 1, ..frame };
    let trace = boot_hit_trace(evaluated, &depth, render, super::super::tests::camera()).unwrap();
    record_surface_chain(&list, &trace, &depth, &albedo, targets, [0.0; 2], token, Some(key)).unwrap();
    let upload = std::mem::replace(&mut f.list, list.list.clone());
    let read = f.read(&hit, 2, GUIDES_READ);
    f.run_lists(&[&upload, &f.list]);
    let distances = read.u16_words();
    assert_eq!(distances[0], 0x4000, "water-only pixel");
    assert_eq!(distances[1], 0x4400, "glass-only pixel");
    assert_eq!(
        distances[2], 0x4400,
        "glass runs after water on the same pixel"
    );
    frames().retain(|(frame, _)| *frame != key);
}

#[test]
fn rrraw_surfaces_hold_each_frame_apart_and_forget_the_oldest() {
    let base = 0x5afe_0000_0000u64;
    for frame in 0..=FRAMES_KEPT as u64 {
        held_of(&mut frames(), FrameKey::Legacy(base + frame)).water_owners = None;
    }
    let kept: Vec<u64> = frames()
        .iter()
        .filter_map(|(key, _)| match key {
            FrameKey::Legacy(key) if (base..=base + FRAMES_KEPT as u64).contains(key) => Some(*key),
            _ => None,
        })
        .collect();
    assert!(!kept.contains(&base));
    assert!(kept.contains(&(base + FRAMES_KEPT as u64)));
    let absent = take(FrameKey::Legacy(base));
    assert!(absent.water.is_none() && absent.glass.is_none());
}

#[test]
fn rrraw_surfaces_bias_reads_the_frame_word_or_keeps_the_card_slice() {
    let mut bytes = [0u8; BIAS_BYTES];
    bytes[0x264..].copy_from_slice(&0.375f32.to_le_bytes());
    assert!(matches!(Bias::of_bytes(&bytes), Some(Bias::Cpu(bias)) if bias == 0.375));
    assert!(Bias::of_bytes(&bytes[..BIAS_BYTES - 1]).is_none());
    let f = Fixture::new();
    let buffer = buffer(&f.device, 0x400);
    let slice = |offset, size| BufferSlice {
        resource: &buffer,
        offset,
        size,
    };
    let kept = Bias::of_slice(slice(0x100, BIAS_BYTES as u32)).unwrap();
    assert!(matches!(
        kept.constants(),
        Constants::Gpu(BufferSlice {
            offset: 0x100,
            size: 0x268,
            ..
        })
    ));
    assert!(Bias::of_slice(slice(0x100, 0x264)).is_none());
    assert!(Bias::of_slice(slice(0x102, BIAS_BYTES as u32)).is_none());
    assert!(Bias::of_slice(slice(0x200, BIAS_BYTES as u32)).is_none());
}

fn buffer(device: &ID3D12Device, bytes: u64) -> ID3D12Resource {
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_UPLOAD,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    };
    let mut resource = None;
    unsafe {
        device
            .CreateCommittedResource(
                &heap,
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_GENERIC_READ,
                None,
                &mut resource,
            )
            .unwrap();
    }
    resource.unwrap()
}

const NEAR: f32 = 0.25;
const FAR: f32 = 4000.0;
const EYE: [f32; 3] = [123.5, -67.25, 9.0];

fn trace_camera(position: [f32; 3], jitter: [f32; 2]) -> Camera {
    let (yaw, pitch) = (0.7f32, -0.3f32);
    let right = [yaw.cos(), yaw.sin(), 0.0];
    let back = [
        -yaw.sin() * pitch.cos(),
        yaw.cos() * pitch.cos(),
        pitch.sin(),
    ];
    let up = [
        back[1] * right[2] - back[2] * right[1],
        back[2] * right[0] - back[0] * right[2],
        back[0] * right[1] - back[1] * right[0],
    ];
    let view_to_world = [
        [right[0], right[1], right[2], 0.0],
        [up[0], up[1], up[2], 0.0],
        [back[0], back[1], back[2], 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    let world_to_view: [[f32; 4]; 4] =
        std::array::from_fn(|r| std::array::from_fn(|c| view_to_world[c][r]));
    let (a, b) = (NEAR / (FAR - NEAR), NEAR * FAR / (FAR - NEAR));
    let projection = [
        [1.2, 0.0, 0.0, 0.0],
        [0.0, 2.1333334, 0.0, 0.0],
        [0.0, 0.0, a, -1.0],
        [0.0, 0.0, b, 0.0],
    ];
    let mut words = [0u32; 120];
    for (at, matrix) in [(0, world_to_view), (16, projection), (32, view_to_world)] {
        for (i, value) in matrix.into_iter().flatten().enumerate() {
            words[at + i] = value.to_bits();
        }
    }
    for (word, at) in words[48..51].iter_mut().zip(position) {
        *word = (-at).to_bits();
    }
    words[24] = jitter[0].to_bits();
    words[25] = jitter[1].to_bits();
    let bytes: [u8; 480] = std::array::from_fn(|i| words[i / 4].to_le_bytes()[i % 4]);
    Camera::of_bytes(&bytes).unwrap()
}

fn row_times(v: [f32; 4], m: &[[f32; 4]; 4]) -> [f32; 4] {
    std::array::from_fn(|c| (0..4).map(|r| v[r] * m[r][c]).sum())
}

fn fov() -> f32 {
    2.0 * (1.0f32 / 2.1333334).atan()
}

#[test]
fn rrraw_trace_camera_projects_a_known_world_point_like_the_title() {
    let camera = trace_camera(EYE, [0.0; 2]);
    let [world_to_view, view_to_clip] = crate::dlss::raw_trace_camera_matrices(
        camera,
        [1920, 1080],
        [NEAR, FAR],
        fov(),
        true,
    )
    .unwrap();
    let [right, up, back, _] = camera.view_to_world;
    let at = |along: f32, across: f32, above: f32| -> [f32; 4] {
        std::array::from_fn(|i| {
            if i == 3 {
                1.0
            } else {
                EYE[i] - back[i] * along + right[i] * across + up[i] * above
            }
        })
    };
    let ndc = |clip: [f32; 4]| [clip[0] / clip[3], clip[1] / clip[3], clip[2] / clip[3]];
    for (along, across, above) in [(NEAR, 0.0, 0.0), (10.0, 3.0, -2.0), (FAR, 0.0, 0.0)] {
        let world = at(along, across, above);
        let view = row_times(world, &world_to_view);
        assert!((view[2] - along).abs() <= along * 1e-3 + 2e-3, "{view:?}");
        let ours = ndc(row_times(view, &view_to_clip));
        let relative = [world[0] - EYE[0], world[1] - EYE[1], world[2] - EYE[2], 0.0];
        let mut title_view = row_times(relative, &camera.world_to_view);
        title_view[3] = 1.0;
        assert!((title_view[2] + along).abs() <= along * 1e-3 + 2e-3);
        let theirs = ndc(row_times(title_view, &camera.projection));
        for axis in 0..3 {
            assert!(
                (ours[axis] - theirs[axis]).abs() <= 2e-3,
                "{ours:?} vs {theirs:?}"
            );
        }
    }
    let depth = |along: f32| {
        let view = row_times(at(along, 0.0, 0.0), &world_to_view);
        ndc(row_times(view, &view_to_clip))[2]
    };
    assert!((depth(NEAR) - 1.0).abs() <= 2e-3);
    assert!(depth(FAR).abs() <= 2e-3);
    assert!(depth(1.0) > depth(2.0));
}
