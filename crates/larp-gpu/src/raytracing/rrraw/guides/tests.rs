use super::*;

pub(super) fn camera() -> Camera {
    let identity =
        std::array::from_fn(|r| std::array::from_fn(|c| f32::from(u8::from(r == c))));
    Camera {
        world_to_view: identity,
        view_to_world: identity,
        position: [0.0; 3],
        projection: [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        jitter: [0.0; 2],
    }
}

#[test]
fn rrraw_record_chain_refuses_each_late_plan_before_recording() {
    use super::super::{
        energy::{
            Constants,
            tests::{Fixture, READ},
        },
        hit::{Matched, View, buffer},
    };

    let host = crate::host::host().unwrap();
    let mut f = Fixture::on_device(host.device.clone());
    let list = host.new_list().unwrap();
    let render = [1, 1];
    let mut tex = |format, bpp, writable| {
        let state = if writable { GUIDES_READ } else { READ };
        f.texture(render, format, bpp, &[0; 8][..bpp], state, writable)
    };
    let distance = tex(DXGI_FORMAT_R16G16_FLOAT, 4, false);
    let owners = tex(DXGI_FORMAT_R32_UINT, 4, false);
    let depth = tex(DXGI_FORMAT_R32_FLOAT, 4, false);
    let specular = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, 8, true);
    let normals = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, 8, true);
    let albedo = tex(DXGI_FORMAT_R16G16B16A16_FLOAT, 8, true);
    let hit = tex(DXGI_FORMAT_R16_FLOAT, 2, true);
    let surface = tex(DXGI_FORMAT_R8G8B8A8_UNORM, 4, false);
    let layer = tex(DXGI_FORMAT_R32G32_UINT, 8, false);
    let trace = Matched {
        distance,
        owners,
        grid: render,
        camera: camera(),
        view: View {
            frame: 71,
            depth_serial: 3,
            render,
        },
        stamp: buffer(&f.device).unwrap(),
        clock: buffer(&f.device).unwrap(),
    };
    let targets = Targets {
        specular: &specular,
        normals: &normals,
        hit: &hit,
    };
    for rejected in ["water", "glass"] {
        let water = water::Inputs {
            surface: &surface,
            surface_depth: &depth,
            scene_depth: &depth,
            distance: &trace.distance,
            owners: None,
            grid: if rejected == "water" { [2, 2] } else { render },
            roughness_bias: Constants::Cpu(0.0),
        };
        let glass = glass::Inputs {
            layer: if rejected == "glass" { &depth } else { &layer },
            scene_depth: &depth,
            distance: &trace.distance,
            owners: None,
            grid: render,
            diffuse_albedo: &albedo,
        };
        let outcome = record_chain(
            &list,
            Chain {
                trace: &trace,
                depth: &depth,
                targets,
                render,
                jitter: [0.0; 2],
                serial: 30,
                water: Some(water),
                glass: Some(glass),
            },
        );
        let expected = match rejected {
            "water" => "raw reflection guide ray grid is neither full nor half size",
            _ => "raw reflection glass layer format is invalid",
        };
        assert_eq!(outcome.err(), Some(expected));
        assert!(list.untouched(), "{rejected} preflight recorded GPU work");
    }
    list.close();
}

fn chain_guides(with_water: bool, with_glass: bool) -> [Vec<u16>; 3] {
    use super::super::energy::{
        Constants,
        tests::{Fixture, READ, bytes_u16, bytes_u32},
    };

    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut f = Fixture::on_device(host.device.clone());
    let render = [4, 1];
    let rays = |f: &mut Fixture, distance: u16| {
        let words = bytes_u16([distance, 0].repeat(4));
        f.texture(render, DXGI_FORMAT_R16G16_FLOAT, 4, &words, READ, false)
    };
    let depths = |f: &mut Fixture, depth: f32| {
        let words = bytes_u32([depth.to_bits(); 4]);
        f.texture(render, DXGI_FORMAT_R32_FLOAT, 4, &words, READ, false)
    };
    let guide = |f: &mut Fixture, word: u16| {
        let words = bytes_u16([word; 16]);
        let format = DXGI_FORMAT_R16G16B16A16_FLOAT;
        f.texture(render, format, 8, &words, GUIDES_READ, true)
    };
    let depth = depths(&mut f, 0.5);
    let water_depth = depths(&mut f, 0.8);
    let water_rays = rays(&mut f, 0x4000);
    let glass_rays = rays(&mut f, 0x4400);
    let (wet, dry) = ([0xff, 0xf7, 0xbf, 31], [0; 4]);
    let surface = [wet, dry, wet, dry].concat();
    let surface = f.texture(render, DXGI_FORMAT_R8G8B8A8_UNORM, 4, &surface, READ, false);
    let pane = [0x0f7f_fbff, 0.8f32.to_bits()];
    let layer = bytes_u32([[0; 2], pane, pane, [0; 2]].concat());
    let layer = f.texture(render, DXGI_FORMAT_R32G32_UINT, 8, &layer, READ, false);
    let specular = guide(&mut f, 0);
    let normals = guide(&mut f, 0);
    let albedo = guide(&mut f, 0x3c00);
    let hit = bytes_u16([0x3c00; 4]);
    let hit = f.texture(render, DXGI_FORMAT_R16_FLOAT, 2, &hit, GUIDES_READ, true);
    let water = with_water.then(|| water::Inputs {
        surface: &surface,
        surface_depth: &water_depth,
        scene_depth: &depth,
        distance: &water_rays,
        owners: None,
        grid: render,
        roughness_bias: Constants::Cpu(0.0),
    });
    let glass = with_glass.then(|| glass::Inputs {
        layer: &layer,
        scene_depth: &depth,
        distance: &glass_rays,
        owners: None,
        grid: render,
        diffuse_albedo: &albedo,
    });
    let camera = camera();
    let targets = Targets {
        specular: &specular,
        normals: &normals,
        hit: &hit,
    };
    let reflector = glass::output(render).unwrap();
    let water = water.map(|water| water::plan(water, targets, render, &camera).unwrap());
    let glass = glass
        .map(|glass| glass::plan_into(glass, targets, render, &camera, &reflector).unwrap());
    record_layers(&list, water, glass);
    let upload = std::mem::replace(&mut f.list, list.list.clone());
    let read = [
        f.read(&specular, 8, GUIDES_READ),
        f.read(&normals, 8, GUIDES_READ),
        f.read(&hit, 2, GUIDES_READ),
    ];
    f.run_lists(&[&upload, &f.list]);
    read.map(|words| words.u16_words())
}

#[test]
fn rrraw_record_chain_layers_water_then_glass_and_keeps_other_pixels() {
    let texel = |guides: &[Vec<u16>; 3], pixel: usize| {
        [
            guides[0][pixel * 4..][..4].to_vec(),
            guides[1][pixel * 4..][..4].to_vec(),
            vec![guides[2][pixel]],
        ]
    };
    let control = chain_guides(false, false);
    let water = chain_guides(true, false);
    let glass = chain_guides(false, true);
    let both = chain_guides(true, true);
    assert_eq!(texel(&both, 3), texel(&control, 3));
    assert_eq!(texel(&water, 1), texel(&control, 1));
    assert_eq!(texel(&glass, 0), texel(&control, 0));
    assert_eq!(texel(&both, 0), texel(&water, 0));
    assert_ne!(texel(&water, 0)[1], texel(&control, 0)[1]);
    assert_eq!(texel(&both, 1), texel(&glass, 1));
    assert_ne!(texel(&glass, 1)[1], texel(&control, 1)[1]);
    assert_eq!(texel(&both, 2), texel(&glass, 2));
    assert_ne!(texel(&water, 2), texel(&glass, 2));
    assert_eq!(texel(&water, 2)[2], [0x4000]);
    assert_eq!(texel(&both, 2)[2], [0x4400]);
}
