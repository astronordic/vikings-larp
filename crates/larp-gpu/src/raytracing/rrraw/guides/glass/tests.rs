use super::*;
use crate::rrraw::energy::{
    GUIDES_READ,
    tests::{Fixture, READ, bytes_u16, bytes_u32},
};
use crate::rrraw::guides::tests::camera;

#[test]
fn rrraw_glass_writes_front_reflector_depth_and_rejects_geometry_behind_scene() {
    let mut f = Fixture::new();
    let pass = f.pass(ROOT, SURFACE, SOURCE);
    let no_occlusion = SOURCE.replace(" || glass_depth < scene_depth * 0.999", "");
    assert_ne!(no_occlusion, SOURCE);
    let control = f.pass(ROOT, SURFACE, &no_occlusion);
    let size = [2, 1];
    let word = 0x0f7ffbff;
    let layer = f.texture(
        size,
        DXGI_FORMAT_R32G32_UINT,
        8,
        &bytes_u32([word, 0.8f32.to_bits(), word, 0.3f32.to_bits()]),
        READ,
        false,
    );
    let depth = f.texture(
        size,
        DXGI_FORMAT_R32_FLOAT,
        4,
        &bytes_u32([0.5f32.to_bits(); 2]),
        READ,
        false,
    );
    let distance = f.texture(
        size,
        DXGI_FORMAT_R16G16_FLOAT,
        4,
        &bytes_u16([0x4400, 0, 0x4000, 0]),
        READ,
        false,
    );
    let owners = f.texture(
        size,
        DXGI_FORMAT_R32_UINT,
        4,
        &bytes_u32([0x80000000; 2]),
        READ,
        false,
    );
    let guide = |f: &mut Fixture| {
        f.texture(
            size,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            8,
            &bytes_u16([0; 8]),
            GUIDES_READ,
            true,
        )
    };
    let (specular, normals) = (guide(&mut f), guide(&mut f));
    let hit = f.texture(
        size,
        DXGI_FORMAT_R16_FLOAT,
        2,
        &bytes_u16([0x3c00; 2]),
        GUIDES_READ,
        true,
    );
    let reflector = f.texture(
        size,
        REFLECTOR_FORMAT,
        4,
        &bytes_u32([0; 2]),
        GUIDES_READ,
        true,
    );
    let [spec, norm, hit_view] = Targets {
        specular: &specular,
        normals: &normals,
        hit: &hit,
    }
    .views(size)
    .unwrap();
    let [distance_view, owners_view] = ray_views(&distance, Some(&owners), size, size).unwrap();
    let reads = [
        ReadView::texture(&layer, DXGI_FORMAT_R32G32_UINT),
        depth_view(&depth, size).unwrap(),
        distance_view,
        owners_view,
    ];
    let writes = [
        spec,
        norm,
        hit_view,
        WriteView::texture(&reflector, size, REFLECTOR_FORMAT).unwrap(),
    ];
    let constants = words(&camera(), size, size, true);
    f.dispatch(
        &pass,
        &reads,
        &writes,
        &constants,
        [1, 1],
        OutputState::Read,
    );
    let glass = f.read(&reflector, 4, GUIDES_READ);
    let hits = f.read(&hit, 2, GUIDES_READ);
    let decoded = f.read(&normals, 8, GUIDES_READ);
    f.dispatch(
        &control,
        &reads,
        &writes,
        &constants,
        [1, 1],
        OutputState::Read,
    );
    let rejected = f.read(&reflector, 4, GUIDES_READ);
    f.run();
    assert_eq!(glass.u32_words(), [0.8f32, 0.5].map(f32::to_bits));
    assert_eq!(rejected.u32_words(), [0.8f32, 0.3].map(f32::to_bits));
    assert_eq!(hits.u16_words(), [0x4400, 0x3c00]);
    let decoded = decoded.u16_words();
    assert!(decoded[0] > 0x3800 && decoded[1] & 0x7fff < 0x1600);
}

const ROOM: [u16; 4] = [0x3c00, 0x3800, 0x3400, 0x3555];

fn read_albedo(panes: &[[u32; 2]], setting: Option<&str>, expect_albedo: bool) -> Vec<u16> {
    read_panes(panes, setting, expect_albedo).0
}

fn read_panes(
    panes: &[[u32; 2]],
    setting: Option<&str>,
    expect_albedo: bool,
) -> (Vec<u16>, Vec<u16>, Vec<u32>) {
    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut f = Fixture::on_device(host.device.clone());
    let size = [panes.len() as u32, 1];
    let layer = f.texture(
        size,
        DXGI_FORMAT_R32G32_UINT,
        8,
        &bytes_u32(panes.iter().flatten().copied()),
        READ,
        false,
    );
    let depth = f.texture(
        size,
        DXGI_FORMAT_R32_FLOAT,
        4,
        &bytes_u32(panes.iter().map(|_| 0.5f32.to_bits())),
        READ,
        false,
    );
    let distance = f.texture(
        size,
        DXGI_FORMAT_R16G16_FLOAT,
        4,
        &bytes_u32(panes.iter().map(|_| 0x4000)),
        READ,
        false,
    );
    let guide = |f: &mut Fixture, words| {
        f.texture(
            size,
            DXGI_FORMAT_R16G16B16A16_FLOAT,
            8,
            &bytes_u16(panes.iter().flat_map(|_| words)),
            GUIDES_READ,
            true,
        )
    };
    let specular = guide(&mut f, [0; 4]);
    let normals = guide(&mut f, [0; 4]);
    let diffuse_albedo = guide(&mut f, ROOM);
    let hit = f.texture(
        size,
        DXGI_FORMAT_R16_FLOAT,
        2,
        &bytes_u16(panes.iter().map(|_| 0)),
        GUIDES_READ,
        true,
    );
    let reflector = f.texture(
        size,
        REFLECTOR_FORMAT,
        4,
        &bytes_u32(panes.iter().map(|_| 0)),
        GUIDES_READ,
        true,
    );
    let inputs = Inputs {
        layer: &layer,
        scene_depth: &depth,
        distance: &distance,
        owners: None,
        grid: size,
        diffuse_albedo: &diffuse_albedo,
    };
    let targets = Targets {
        specular: &specular,
        normals: &normals,
        hit: &hit,
    };
    let plan = bindings(inputs, targets, size, &camera(), albedo_enabled(setting))
        .unwrap()
        .plan_into(&reflector)
        .unwrap();
    assert_eq!(matches!(plan, Plan::Albedo(_)), expect_albedo);
    plan.record(&list);
    let upload = std::mem::replace(&mut f.list, list.list.clone());
    let got = f.read(&diffuse_albedo, 8, GUIDES_READ);
    let decoded = f.read(&normals, 8, GUIDES_READ);
    let depths = f.read(&reflector, 4, GUIDES_READ);
    f.run_lists(&[&upload, &f.list]);
    (got.u16_words(), decoded.u16_words(), depths.u32_words())
}

#[test]
fn rrraw_glass_attenuates_room_albedo_at_two_roughnesses() {
    let panes = [
        [0x077ff7ff, 0.8f32.to_bits()],
        [0x1a7ff7ff, 0.8f32.to_bits()],
    ];
    assert_eq!(
        read_albedo(&panes, None, true),
        [
            0x3906, 0x3506, 0x3106, ROOM[3], 0x3b1f, 0x371f, 0x331f, ROOM[3]
        ],
    );
}

#[test]
fn rrraw_glass_preserves_room_albedo_without_a_pane() {
    assert_eq!(read_albedo(&[[0, 0]], None, true), ROOM);
}

#[test]
fn rrraw_glass_off_keeps_albedo_out_of_the_descriptor_table() {
    assert!(!albedo_enabled(Some(" 0 ")));
    assert!(!albedo_enabled(Some("false")));
    let pane = [[0x037ff7ff, 0.8f32.to_bits()]];
    assert_eq!(read_albedo(&pane, Some("off"), false), ROOM);
}

#[test]
fn rrraw_glass_roughness_reads_five_bits_above_the_low_x_normal() {
    let pane = |high: u32| [high << 24 | 0x7f_fbff, 0.8f32.to_bits()];
    let panes = [pane(0xff), pane(0xe0), pane(0x0f), [0, 0]];
    let (_, normals, reflector) = read_panes(&panes, None, true);
    assert_eq!(normals[3], 0x3c00);
    assert_eq!(normals[7], 0);
    assert!((0x37bd..=0x37be).contains(&normals[11]), "{normals:x?}");
    for pixel in 0..3 {
        let [x, y] = [normals[pixel * 4], normals[pixel * 4 + 1]];
        assert!((0x39a0..=0x39b0).contains(&x), "{normals:x?}");
        assert!(y & 0x7fff < 0x1600, "{normals:x?}");
    }
    assert_eq!(normals[12..], [0; 4]);
    assert_eq!(reflector, [0.8f32, 0.8, 0.8, 0.5].map(f32::to_bits));
}
