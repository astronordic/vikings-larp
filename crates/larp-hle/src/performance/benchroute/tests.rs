use super::*;

fn length(path: &[[f32; 3]]) -> f64 {
    path.windows(2)
        .map(|p| f64::from(distance(p[0], p[1])))
        .sum()
}

fn distance(a: [f32; 3], b: [f32; 3]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f32>()
        .sqrt()
}

#[test]
fn a_lap_is_three_legs_with_a_wait_before_each() {
    let at = |s: f64| {
        let (Stage { lap, leg, flying }, _) = stage_at(s);
        (lap, leg, flying)
    };
    assert_eq!(
        [at(0.0), at(4.0), at(6.0)],
        [(1, 0, false), (1, 0, false), (1, 0, true)]
    );
    assert_eq!([at(26.0), at(74.0)], [(1, 1, false), (1, 2, true)]);
    // From the second lap on.
    assert_eq!(
        [at(76.0), at(94.0), at(96.0)],
        [(2, 0, false), (2, 0, false), (2, 0, true)]
    );
    assert_eq!([at(156.0), at(314.0)], [(2, 1, false), (2, 2, true)]);
    assert_eq!(
        [at(316.0), at(554.0), at(556.0)],
        [(3, 0, false), (3, 2, true), (4, 0, false)]
    );
    // The way depends on the time alone.
    assert_eq!(stage_at(94.0).1, 0.0);
    assert!((stage_at(105.0).1 - 300.0).abs() < 1e-6);
}

#[test]
fn the_time_into_a_lap_names_the_same_place_in_every_lap_after_the_first() {
    assert_eq!([lap_at(-1.0), lap_at(74.0), lap_at(75.0)], [(1, 0.0), (1, 74.0), (2, 0.0)]);
    for tenth in 0..9_000 {
        let seconds = f64::from(tenth) / 10.0;
        let ((lap, into), (stage, metres)) = (lap_at(seconds), stage_at(seconds));
        // (within a rounding of the lap's end both are right)
        if into > 1e-6 && into < 240.0 - 1e-6 {
            assert_eq!(lap, stage.lap, "{seconds} s");
        }
        if lap > 1 && into > 1e-6 {
            let (same, there) = stage_at(75.0 + into);
            assert_eq!((same.leg, same.flying), (stage.leg, stage.flying), "{seconds} s");
            assert!((there - metres).abs() < 1e-3, "{seconds} s: {there} and {metres}");
        }
    }
}

#[test]
fn the_first_lap_goes_the_whole_way_and_the_second_ends_before_the_save_is_loaded_again() {
    for (i, leg) in LEGS.iter().enumerate() {
        let whole = leg.speed * FLY;
        let (stage, metres) = stage_at(25.0 * (i as f64 + 1.0) - 1e-6);
        assert_eq!((stage.lap, stage.leg, stage.flying), (1, i, true));
        assert!((metres - whole).abs() < 0.01, "{metres} of {whole}");
    }
    // The mission of the boat save ended 330 s after the start at the earliest.
    assert_eq!(stage_at(320.0).0.lap, 3);
}

#[test]
fn every_path_is_longer_than_its_leg() {
    for leg in &LEGS {
        assert!(
            length(leg.path) >= leg.speed * FLY + LOOK_AHEAD,
            "{}: {}",
            leg.name,
            length(leg.path)
        );
    }
}

#[test]
fn the_camera_moves_evenly_and_never_jumps_within_a_leg() {
    for leg in &LEGS {
        let mut before = pose(leg, 0.0);
        for frame in 1..=(FLY * 60.0) as u32 {
            let now = pose(leg, f64::from(frame) / 60.0 * leg.speed);
            let moved = f64::from(distance(before.at, now.at)) * 60.0;
            assert!(
                moved > leg.speed * 0.9 && moved < leg.speed * 1.01,
                "{} at {frame}: {moved}",
                leg.name
            );
            let turn: f32 = before
                .forward
                .iter()
                .zip(now.forward)
                .map(|(a, b)| a * b)
                .sum();
            assert!(
                turn > 0.995,
                "{} turns too fast at {frame}: {turn}",
                leg.name
            );
            before = now;
        }
    }
}

#[test]
fn a_position_is_packed_in_sectors_cut_towards_zero() {
    // VIrage's own example.
    let [x, y, z, sectors] = packed([-432.0, 737.0, 5.5]);
    assert_eq!([x, y, z], [-16.0, 1.0, 5.5]);
    assert_eq!(
        (
            sectors.to_bits() as u16 as i16,
            (sectors.to_bits() >> 16) as u16 as i16
        ),
        (-13, 23)
    );
}

#[test]
fn the_frame_gets_the_pose_and_only_our_flags_change() {
    let mut bytes = [0xaau8; frame::SIZE];
    bytes[frame::FLAGS..frame::FLAGS + 2].copy_from_slice(&0x012cu16.to_le_bytes());
    let north = Pose {
        at: [-432.0, 737.0, 5.5],
        forward: [0.0, 1.0, 0.0],
    };
    // SAFETY: a whole frame of our own.
    unsafe { write(bytes.as_mut_ptr(), north, false) };
    let f = |o: usize| f32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
    assert_eq!([f(0x00), f(0x04), f(0x08)], [1.0, 0.0, 0.0]);
    assert_eq!([f(0x10), f(0x14), f(0x18)], [0.0, 1.0, 0.0]);
    assert_eq!([f(0x20), f(0x24), f(0x28)], [0.0, 0.0, 1.0]);
    assert_eq!(
        [f(0x30), f(0x34), f(0x38), f(0x50), f(0x60)],
        [-16.0, 1.0, 5.5, FOV, 1.5]
    );
    assert_eq!(u16::from_le_bytes([bytes[0xa4], bytes[0xa5]]), 0x0101);
    // What lies between and after the fields is the title's.
    assert!(
        bytes[0x40..0x50]
            .iter()
            .chain(&bytes[0x54..0x60])
            .chain(&bytes[0xa6..])
            .all(|&b| b == 0xaa)
    );
    // SAFETY: as above.
    unsafe { write(bytes.as_mut_ptr(), north, true) };
    assert_eq!(u16::from_le_bytes([bytes[0xa4], bytes[0xa5]]), 0x010d);
}

#[test]
fn the_log_has_each_leg_by_the_clock() {
    let start = Instant::now();
    let mut flight = Flight::new(start);
    let mut at = |s: f64, paused| {
        let (_, cut, say) = flight.step(
            start + Duration::from_secs_f64(s),
            (s * 1000.0) as u64,
            paused,
        );
        (cut, say)
    };
    assert_eq!(
        at(0.0, false),
        (true, vec!["lap 1 open hold unix_ms=0".to_owned()])
    );
    assert_eq!(
        (at(0.1, false), at(0.2, false).0, at(0.3, false).0),
        ((true, vec![]), true, false)
    );
    for s in 1..5 {
        at(f64::from(s), true);
    }
    assert_eq!(
        at(5.0, false),
        (false, vec!["lap 1 open start unix_ms=5000".to_owned()])
    );
    for s in 6..25 {
        assert_eq!(at(f64::from(s), s == 10), (false, vec![]));
    }
    // The pause of the wait does not count, that of the leg does.
    assert_eq!(
        at(25.0, false),
        (
            true,
            vec![
                "lap 1 open end unix_ms=25000 paused=1".to_owned(),
                "lap 1 city hold unix_ms=25000".to_owned()
            ]
        )
    );
    assert_eq!(at(29.0, false).1, ["gap from_ms=25000 to_ms=29000"]);
}

struct Folder(PathBuf);

impl Folder {
    fn new(name: &str) -> Folder {
        let at =
            std::env::temp_dir().join(format!("larp-benchroute-{name}-{}", std::process::id()));
        std::fs::create_dir_all(at.join("data/7952987A/saves")).unwrap();
        Folder(at)
    }

    fn data(&self) -> PathBuf {
        self.0.join("data")
    }

    fn mark(&self, path: &Path) {
        std::fs::write(self.data().join(MARKER), path.to_str().unwrap()).unwrap();
    }
}

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn only_a_folder_marked_with_its_own_path_is_a_copy() {
    let folder = Folder::new("marked");
    // A player's folder has no marker.
    assert!(
        check_copy(&folder.data())
            .unwrap_err()
            .contains("is no copy")
    );
    folder.mark(&folder.data());
    assert_eq!(check_copy(&folder.data()), Ok(()));
    // One made from a run's copy brings the marker of that copy.
    folder.mark(&folder.0);
    assert!(
        check_copy(&folder.data())
            .unwrap_err()
            .contains("another folder")
    );
    folder.mark(&folder.0.join("gone"));
    assert!(check_copy(&folder.data()).is_err());
}

#[test]
fn a_link_out_of_the_copy_is_refused() {
    let folder = Folder::new("link");
    folder.mark(&folder.data());
    let real = folder.0.join("real-saves");
    std::fs::create_dir(&real).unwrap();
    // A junction needs no rights.
    let link = folder.data().join("7952987A").join("storage");
    let made = std::process::Command::new("cmd")
        .args(["/c", "mklink", "/J"])
        .args([&link, &real])
        .output()
        .unwrap();
    assert!(made.status.success(), "{made:?}");
    assert!(
        check_copy(&folder.data())
            .unwrap_err()
            .contains("is a link")
    );
    std::fs::remove_dir(&link).unwrap();
    assert_eq!(check_copy(&folder.data()), Ok(()));
}

#[test]
fn another_build_is_not_touched() {
    // SAFETY: refused before the image is read.
    assert!(unsafe { hook("00", 0, Path::new("")) }.is_err());
}
