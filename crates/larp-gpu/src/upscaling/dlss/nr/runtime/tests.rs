use super::*;

#[test]
fn retired_handles_release_through_their_creator_before_shutdown() {
    use crate::dlss::{LAYOUTS, Params};
    use std::cell::RefCell;
    thread_local! { static EVENTS: RefCell<Vec<(&'static str, usize)>> = const { RefCell::new(Vec::new()) }; }
    fn event(name: &'static str, id: usize) {
        EVENTS.with_borrow_mut(|v| v.push((name, id)));
    }
    struct Owner;
    impl Drop for Owner {
        fn drop(&mut self) {
            event("shutdown", 0);
        }
    }
    unsafe extern "C" fn create(
        _: *mut c_void,
        _: i32,
        _: *mut Params,
        _: *mut *mut c_void,
    ) -> u32 {
        1
    }
    unsafe extern "C" fn eval(
        _: *mut c_void,
        _: *const c_void,
        _: *const Params,
        _: *const c_void,
    ) -> u32 {
        1
    }
    unsafe extern "C" fn signed(handle: *mut c_void) -> u32 {
        event("signed", handle as usize);
        1
    }
    unsafe extern "C" fn direct(handle: *mut c_void) -> u32 {
        event("direct", handle as usize);
        1
    }
    unsafe extern "C" fn destroy(map: *mut Params) -> u32 {
        event("destroy", map as usize);
        1
    }
    let calls = |release| Calls {
        create,
        evaluate: eval,
        release,
    };
    let ngx = Arc::new(Backend::<Owner>::SignedNgx(calls(signed)));
    let compat = Arc::new(Backend::OpenNrDirect(calls(direct), Owner));
    // Opaque IDs, never dereferenced. The retirement queue owns the
    // last reference to both sessions after the presenter lets go.
    let feature = |session: &Arc<Backend<Owner>>, id: usize| Feature {
        session: session.clone(),
        handle: id,
        params: Parameters {
            map: Map {
                params: (100 + id) as _,
                layout: LAYOUTS[0],
            },
            destroy,
        },
    };
    let mut retiring = vec![
        (1, feature(&compat, 1)),
        (2, feature(&ngx, 2)),
        (3, feature(&compat, 3)),
    ];
    drop((ngx, compat));
    EVENTS.with_borrow(|v| assert!(v.is_empty()));
    retiring.retain(|(fence, _)| *fence > 2);
    EVENTS.with_borrow(|v| {
        assert_eq!(
            v,
            &[
                ("direct", 1),
                ("destroy", 101),
                ("signed", 2),
                ("destroy", 102)
            ]
        )
    });
    drop(retiring);
    EVENTS.with_borrow(|v| {
        assert_eq!(&v[4..], &[("direct", 3), ("destroy", 103), ("shutdown", 0)])
    });
}

#[test]
fn compatibility_rejects_redirected_directory_and_dll() {
    // Exercise both kinds of final component without requiring permission
    // to create reparse points. The system junction test walks a real link.
    assert_eq!(check_component(0x410, true, true), Err(NOT_LOCAL));
    assert_eq!(check_component(0x420, false, false), Err(NOT_LOCAL));
    assert_eq!(check_component(0x10, true, false), Err(NOT_LOCAL));
    assert_eq!(check_component(0x20, false, true), Err(NOT_LOCAL));
    assert_eq!(check_component(0x10, true, true), Ok(()));
    assert_eq!(check_component(0x20, false, false), Ok(()));
}

#[test]
fn direct_conflict_tracks_live_dlss_fg_and_residency_only() {
    let mut evidence = Evidence {
        model: "RTX A4500".into(),
        card: Card::Legacy,
        driver: Some(MIN_DRIVER),
        route: Route::OpenNrDirect,
    };
    for (wanted, running, active, blocked) in [
        (0, false, 0, false),
        (1, false, 0, true),
        (0, true, 1, true),
        (0, false, 3, false), // A stale count of a stopped generator.
    ] {
        let fg = || dlss_fg_count(wanted, running, active);
        assert_eq!(evidence.conflict(false, true, fg), blocked);
        assert!(!evidence.conflict(false, false, fg));
        assert!(!evidence.conflict(true, true, fg));
    }
    let description = evidence.describe();
    for field in ["RTX A4500", "Legacy", "61088", "OpenNrDirect"] {
        assert!(description.contains(field));
    }
    evidence.route = Route::SignedNgx;
    assert!(!evidence.conflict(false, true, || 3));
    evidence.route = Route::OpenNrDirect;
    evidence.card = Card::Blackwell;
    assert!(!evidence.conflict(false, true, || 3));
}

#[test]
fn ada_is_told_from_rtx_20_and_30_by_its_name() {
    for name in [
        "NVIDIA GeForce RTX 4070 Ti",
        "NVIDIA GeForce RTX 4090D",
        "NVIDIA GeForce RTX 4060 Laptop GPU",
        "GeForce RTX 4080 SUPER\0",
        "NVIDIA RTX 5000 Ada Generation",
        "NVIDIA RTX 4000 SFF Ada Generation",
    ] {
        assert_eq!(card(name).map(|_| ada(name)), Some(true), "{name}");
    }
    for name in ["NVIDIA GeForce RTX 3080", "NVIDIA GeForce RTX 2080 Ti", "NVIDIA RTX A4500", "NVIDIA GeForce RTX 5090"] {
        assert!(!ada(name), "{name}");
    }
}

#[test]
fn ada_keeps_native_2x_dlss_fg_with_open_nr_and_pauses_unlocked_3x_4x() {
    let mut evidence = Evidence {
        model: "NVIDIA GeForce RTX 4070 Ti".into(),
        card: Card::Legacy,
        driver: Some(MIN_DRIVER),
        route: Route::OpenNrDirect,
    };
    // Native 2x (one generated frame) runs with openNR, unlocker or not.
    assert!(!evidence.conflict(false, true, || dlss_fg_count(1, true, 1)));
    assert!(!evidence.conflict(false, false, || dlss_fg_count(3, true, 3)));
    // 3x/4x through the unlocker pause openNR, also while switching up.
    assert!(evidence.conflict(false, true, || dlss_fg_count(2, true, 2)));
    assert!(evidence.conflict(false, true, || dlss_fg_count(3, true, 1)));
    assert!(evidence.conflict(false, true, || dlss_fg_count(1, true, 3)));
    // LARP_NR_DIRECT_LEGACY=1 forces it at the player's risk.
    assert!(!evidence.conflict(true, true, || 3));
    // RTX 20/30 have no native DLSS FG: any unlocked count pauses.
    evidence.model = "NVIDIA GeForce RTX 3080".into();
    assert!(evidence.conflict(false, true, || dlss_fg_count(1, true, 1)));
}

#[test]
fn only_rtx_candidates_reach_the_ngx_probe() {
    for name in [
        "NVIDIA GeForce RTX 2050 Laptop GPU",
        "GeForce RTX 2080Ti",
        "nvidia geforce rtx 3060",
        "GeForce RTX 3070 Ti Laptop GPU",
        "NVIDIA GeForce RTX 4080 SUPER",
        "NVIDIA GeForce RTX 4090D",
        "NVIDIA GeForce RTX 5090 Laptop GPU",
        "GeForce RTX 5070 Ti",
        "NVIDIA GeForce RTX 5080\0",
    ] {
        assert!(card(name).is_some());
    }
    for name in [
        "NVIDIA GeForce GTX 1080 Ti",
        "GeForce GTX 1660 SUPER",
        "GeForce GTX 2080",
        "GeForce RTX 1090",
        "GeForce RTX 2000",
        "GeForce RTX 6090",
        "GeForce RTX 4090fake",
        "GeForce RTX 5000",
        "GeForce RTX 50900",
        "RTX 5000",
        "RTX 4000 SFF",
        "GeForce RTX 5000 Ada",
        "NVIDIA Quadro RTX 5000",
        "NVIDIA XRTX A4500",
        "RTX A4500fake",
        "RTX A45000",
        "RTX A9999",
        "RTX A4500 Laptop GPU extra",
        "RTX A4500 Blackwell",
        "RTX 5000 SFF Ada Generation",
        "RTX 5000 AdaFake",
        "RTX 5000 Ada GenerationX",
        "RTX 9000 Ada Generation",
        "RTX PRO 6000",
        "RTX PRO 6000 Ada Generation",
        "RTX PRO 6000 BlackwellFake",
        "RTX PRO 6000 Blackwell Server Edition",
        "RTX PRO 6000 Blackwell Workstation Edition Laptop GPU",
        "RTX PRO 60000 Blackwell",
        "RTX PRO 7000 Blackwell",
        "RTX 5000 Blackwell",
        "RTX PRO 5000 72 GB Blackwell",
        "RTX PRO 5000 96GB Blackwell",
        "RTX PRO 4000 72GB Blackwell",
        "",
    ] {
        assert_eq!(card(name), None, "{name}");
    }
}

#[test]
fn workstation_models_identify_the_architecture() {
    let legacy = [
        "RTX A400",
        "RTX A500 Laptop GPU",
        "RTX A1000 6GB Laptop GPU",
        "RTX A2000",
        "RTX A2000 8GB Laptop GPU",
        "RTX A2000 12GB",
        "RTX A3000 12GB Laptop GPU",
        "RTX A4000 Mobile",
        "NVIDIA RTX A4500",
        "  nViDia  rTx\ta4500 Laptop GPU\0\0",
        "RTX A5000",
        "RTX A5500 Mobile GPU",
        "RTX A6000",
        "RTX 2000 Ada Generation",
        "RTX 3000 Ada Generation Laptop GPU",
        "RTX 3500 Ada Laptop GPU",
        "NVIDIA RTX 4000 Ada Generation",
        "RTX 4000 SFF Ada Generation",
        "RTX 5000 Ada",
        "RTX 6000 ADA GENERATION",
    ];
    let blackwell = [
        "RTX PRO 500 Blackwell Generation Laptop GPU",
        "RTX PRO 1000 Blackwell Mobile",
        "RTX PRO 2000 Blackwell",
        "RTX PRO 3000 Blackwell Laptop GPU",
        "RTX PRO 4000 Blackwell SFF Edition",
        "RTX PRO 4500 Blackwell",
        " nvidia RTX pro  5000 Blackwell Generation Laptop GPU ",
        "NVIDIA RTX PRO 5000 48GB Blackwell",
        "NVIDIA RTX PRO 5000 72GB Blackwell",
        "NVIDIA RTX PRO 6000 Blackwell Workstation Edition",
        "RTX PRO 6000 Blackwell Max-Q Workstation Edition",
    ];
    for (names, expected) in [
        (&legacy[..], Card::Legacy),
        (&blackwell[..], Card::Blackwell),
    ] {
        for name in names {
            assert_eq!(card(name), Some(expected), "{name}");
        }
    }
}

#[test]
fn signed_discovery_uses_only_ngx_search_paths_and_checks_every_copy() {
    let program = Path::new(r"F:\program");
    let model = r"F:\custom\models";
    let extra = [String::from(r"F:\latewarp"), String::from(r"F:\streamline")];
    let mut searched = Vec::new();
    let copies = signed_copies(program, None, &[], |dir| {
        searched.push(dir.to_owned());
        Ok((dir == program).then_some(()))
    })
    .unwrap();
    assert_eq!(searched, [program]);
    assert_eq!(copies.len(), 1);
    let ready = Capabilities {
        available: Some(1),
        ..Default::default()
    };
    assert_eq!(
        select(Card::Blackwell, !copies.is_empty(), Some(MIN_DRIVER), ready),
        Ok(Route::SignedNgx)
    );

    let copies =
        signed_copies(program, Some(model), &extra, |dir| Ok(Some(dir.to_owned()))).unwrap();
    assert_eq!(
        copies,
        [
            program,
            Path::new(model),
            Path::new(&extra[0]),
            Path::new(&extra[1])
        ]
    );
    assert_eq!(
        signed_copies(program, Some(model), &extra, |dir| {
            if dir == Path::new(&extra[1]) {
                Err(INVALID)
            } else {
                Ok(Some(()))
            }
        }),
        Err(INVALID)
    );
}

#[test]
fn signed_ngx_wins_and_compatibility_is_limited_to_eligible_cards() {
    const UNSUPPORTED: u32 = 0xBAD0_0001;
    let ready = Capabilities {
        available: Some(1),
        ..Default::default()
    };
    for (name, expected) in [
        ("GeForce RTX 2080", Card::Legacy),
        ("GeForce RTX 3070", Card::Legacy),
        ("GeForce RTX 4090", Card::Legacy),
        ("GeForce RTX 5090", Card::Blackwell),
        ("NVIDIA RTX A4500", Card::Legacy),
        ("RTX 5000 Ada Generation", Card::Legacy),
        (
            "RTX PRO 6000 Blackwell Workstation Edition",
            Card::Blackwell,
        ),
        (
            "RTX PRO 5000 Blackwell Generation Laptop GPU",
            Card::Blackwell,
        ),
    ] {
        let adapter = card(name).unwrap();
        assert_eq!(adapter, expected, "{name}");
        assert_eq!(
            select(adapter, false, Some(MIN_DRIVER), ready),
            match expected {
                Card::Blackwell => Err(MISSING),
                Card::Legacy => Ok(Route::OpenNrDirect),
            },
            "{name}"
        );
        assert!(select(adapter, false, None, ready).is_err(), "{name}");
        assert_eq!(
            select(adapter, true, Some(61664), ready),
            Ok(Route::SignedNgx)
        );
        let unsupported = Capabilities {
            available: Some(0),
            init_result: Some(UNSUPPORTED),
            ..Default::default()
        };
        for signed in [false, true] {
            for caps in [Capabilities::default(), unsupported] {
                let fallback = select(adapter, signed, Some(61088), caps);
                if expected == Card::Blackwell {
                    assert!(fallback.is_err(), "{name} must stay signed-NGX-only");
                } else {
                    assert_eq!(fallback, Ok(Route::OpenNrDirect));
                }
            }
        }
    }
}

#[test]
fn old_drivers_never_reach_either_backend() {
    for adapter in [Card::Legacy, Card::Blackwell] {
        for signed in [false, true] {
            for available in [Some(1), Some(0), None] {
                let caps = Capabilities {
                    available,
                    ..Default::default()
                };
                for version in [57688, 61087] {
                    assert_eq!(select(adapter, signed, Some(version), caps), Err(UPDATE));
                }
                for driver in [None, Some(62147)] {
                    assert_eq!(
                        select(
                            adapter,
                            signed,
                            driver,
                            Capabilities {
                                needs_driver: Some(1),
                                ..caps
                            }
                        ),
                        Err(UPDATE)
                    );
                    assert_eq!(
                        select(
                            adapter,
                            signed,
                            driver,
                            Capabilities {
                                init_result: Some(OUT_OF_DATE),
                                ..caps
                            }
                        ),
                        Err(UPDATE)
                    );
                }
            }
        }
    }
}

#[test]
fn missing_or_tampered_compatibility_gives_f10_guidance() {
    let root = std::env::temp_dir().join(format!("larp-nr-compat-{}", std::process::id()));
    let compat = root.join("dlss-nr-compat");
    std::fs::create_dir_all(&compat).unwrap();
    assert!(matches!(compatibility(&root), Err(MISSING)));
    let dll = compat.join(RUNTIME);
    std::fs::write(&dll, b"not an allowlisted runtime").unwrap();
    // A compatibility copy next to a relocated model is never a
    // candidate for a program installed in a different directory.
    let program = root.join("bin");
    std::fs::create_dir(&program).unwrap();
    assert!(matches!(compatibility(&program), Err(MISSING)));
    std::fs::remove_dir(program).unwrap();
    assert!(matches!(compatibility(&root), Err(BAD_HASH)));
    for why in [MISSING, BAD_HASH] {
        let status = super::super::failure_status(why);
        assert!(status.contains("Runtimes tab") && status.len() <= 74);
    }
    std::fs::remove_file(dll).unwrap();
    std::fs::remove_dir(compat).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn reject_nonlocal_folders() {
    assert!(!local(Path::new(r"\\server\share")));
    assert!(!local(Path::new("relative")));
    assert!(!local(Path::new(r"F:\models\..\other")));
}

#[test]
fn model_walk_rejects_redirected_paths() {
    let exe = std::env::current_exe().unwrap();
    let opened = open_component(&exe, false).unwrap().unwrap();
    let resolved = resolved_path(&opened).unwrap();
    assert!(same_location(&exe, &resolved));
    assert!(!same_location(&exe.with_file_name(RUNTIME), &resolved));
    assert!(!same_location(
        &exe,
        Path::new(r"\\?\UNC\server\share\nvngx_dlssnr.dll")
    ));
    // Windows normally supplies this compatibility junction. Exercise
    // it read-only, including systems denying directory listing on it.
    if let Some(drive) = std::env::var_os("SystemDrive") {
        let link = PathBuf::from(drive).join(r"\Users\All Users");
        if std::fs::symlink_metadata(&link).is_ok_and(|m| m.file_attributes() & 0x400 != 0) {
            assert!(local_copy(&link.join("missing-nr-child")).is_err());
            assert!(compatibility(&link).is_err());
        }
    }
}

#[test]
fn model_pins_reject_a_file_as_a_directory_at_open_and_recheck() {
    let exe = std::env::current_exe().unwrap();
    assert!(matches!(open_component(&exe, true), Err(NOT_LOCAL)));

    // Supply a wrong-type handle after a valid one to exercise the second
    // check without racing a filesystem change or requiring symlink rights.
    let parent = open_component(exe.parent().unwrap(), true)
        .unwrap()
        .unwrap();
    let wrong = File::open(&exe).unwrap();
    assert!(matches!(
        open_pinned_model(&exe, &[parent, wrong]),
        Err(NOT_LOCAL)
    ));
}

#[test]
fn pinned_directory_allows_bindings_replacement_but_keeps_the_model_read_only() {
    let root = std::env::temp_dir().join(format!("larp-nr-bindings-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let model = root.join(RUNTIME);
    let bindings = root.join("bindings.ini");
    let tmp = root.join("bindings.ini.new");
    std::fs::write(&model, b"test model").unwrap();
    std::fs::write(&bindings, b"old").unwrap();

    let parent = open_component(&root, true).unwrap().unwrap();
    let file = open_pinned_model(&model, std::slice::from_ref(&parent))
        .unwrap()
        .unwrap();
    // Match the F10 save path: replace the old file while NR still holds both handles.
    std::fs::write(&tmp, b"new").unwrap();
    std::fs::rename(&tmp, &bindings).unwrap();
    assert_eq!(std::fs::read(&bindings).unwrap(), b"new");
    assert!(OpenOptions::new().write(true).open(&model).is_err());
    assert!(std::fs::rename(&model, root.join("moved.dll")).is_err());
    drop(file);
    assert!(std::fs::rename(&root, root.with_extension("moved")).is_err());

    drop(parent);
    std::fs::remove_file(bindings).unwrap();
    std::fs::remove_file(model).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn ordinary_local_model_is_pinned_and_still_requires_a_signature() {
    let root = std::env::temp_dir().join(format!("larp-nr-path-{}", std::process::id()));
    std::fs::create_dir(&root).unwrap();
    let path = root.join(RUNTIME);
    std::fs::write(&path, b"unsigned model").unwrap();
    let direct = local_copy(&root).unwrap().unwrap();
    assert_eq!(
        file_id(&direct.model).unwrap(),
        file_id(&File::open(&path).unwrap()).unwrap()
    );
    let other = root.join("other.dll");
    std::fs::write(&other, b"unsigned model").unwrap();
    assert_eq!(direct.recheck(&other), Err(UNVERIFIED));
    std::fs::remove_file(other).unwrap();
    assert!(std::fs::rename(&root, root.with_extension("moved")).is_err());
    assert!(matches!(verify_copy(&root), Err(INVALID)));
    drop(direct);
    std::fs::remove_file(path).unwrap();
    std::fs::remove_dir(root).unwrap();
}

#[test]
fn unsigned_executable_is_rejected_offline() {
    let unsigned = std::env::current_exe().unwrap();
    assert!(crate::streamline::verify_signed_by(&unsigned, SIGNER).is_err());
}
