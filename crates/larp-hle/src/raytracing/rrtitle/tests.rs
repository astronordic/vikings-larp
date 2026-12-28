use super::*;

const BEER_TABLE: [(usize, &[u8], &[u8]); 7] = [
    (0x15e_b674, &[0x0f, 0x97, 0x05, 0xdd, 0x28, 0x56, 0x05], &[0xc6, 0x05, 0xdd, 0x28, 0x56, 0x05, 0x00]),
    (0x1ee_d726, &[0x8b, 0x8d, 0x38, 0x01, 0x00, 0x00], &[0x31, 0xc9, 0x0f, 0x1f, 0x40, 0x00]),
    (0x22_af09, &[0x0f, 0x84, 0x03, 0x01, 0x00, 0x00], &[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00]),
    (0x6b4_d780, &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], &[0; 12]),
    (0x6b4_d880, &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], &[0; 12]),
    (0x6b4_d980, &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0], &[0; 12]),
    (0x359_2879, &[0x0f, 0x93, 0xc0], &[0xb0, 0x00, 0x90]),
];

struct Image {
    bytes: Vec<u8>,
    slots: Vec<(usize, usize)>,
}

impl Image {
    fn stock(sites: &[Site]) -> Self {
        let mut bytes = Vec::new();
        let mut slots = Vec::new();
        for s in sites {
            slots.push((s.rva, bytes.len()));
            bytes.extend_from_slice(s.expect);
            bytes.extend_from_slice(&[0xcc; 4]);
        }
        Image { bytes, slots }
    }

    fn offset(&self, rva: usize) -> usize {
        self.slots.iter().find(|(r, _)| *r == rva).map(|(_, o)| *o).expect("a site")
    }

    fn arm(&mut self, sites: &[Site], fail: Option<&str>, fail_undo: Option<&str>) -> (ArmOutcome, usize) {
        let start = self.bytes.as_mut_ptr() as usize;
        let slots = self.slots.clone();
        let addr = |rva: usize| start + slots.iter().find(|(r, _)| *r == rva).map(|(_, o)| *o).expect("a site");
        let mut writes = 0;
        let mut changed = 0;
        let outcome = unsafe {
            arm_sites(
                sites,
                &addr,
                |_, live| live.to_vec(),
                |s, at| {
                    if fail == Some(s.name) {
                        return Err("refused".to_owned());
                    }
                    let here = std::slice::from_raw_parts_mut(at as *mut u8, s.expect.len());
                    match s.place {
                        Place::Check => {}
                        Place::Write(new) => here.copy_from_slice(new),
                    }
                    writes += 1;
                    Ok(())
                },
                |s, at, _placed: &[u8]| {
                    if fail_undo == Some(s.name) {
                        return Err("refused".to_owned());
                    }
                    let here = std::slice::from_raw_parts_mut(at as *mut u8, s.expect.len());
                    here.copy_from_slice(s.expect);
                    changed += 1;
                    Ok(())
                },
            )
        };
        (outcome, writes + changed)
    }
}

fn write_of(s: &Site) -> &'static [u8] {
    match s.place {
        Place::Write(w) => w,
        other => panic!("{} is {other:?}", s.name),
    }
}

#[test]
fn the_site_table_is_beers_byte_for_byte() {
    assert_eq!(BEER_SITES.len(), BEER_TABLE.len());
    for (i, (s, (rva, expect, write))) in BEER_SITES.iter().zip(BEER_TABLE).enumerate() {
        assert_eq!((s.rva, s.expect, write_of(s)), (rva, expect, write), "{}", s.name);
        assert_eq!(s.expect.len(), write.len(), "{}", s.name);
        assert_eq!(usize::from(s.beer_site), i + 1, "{}", s.name);
    }
    let beer: Vec<Site> = plan(TitleMode::Beer).into_iter().filter(|s| s.beer_site > 0).collect();
    assert_eq!(beer, BEER_SITES.to_vec());
    assert!(ROUTE_SITES.iter().all(|s| s.place == Place::Check && s.beer_site == 0));
}

#[test]
fn the_beer_plan_checks_the_route_first_and_off_plans_nothing() {
    let sites = plan(TitleMode::Beer);
    assert_eq!(&sites[..ROUTE_SITES.len()], ROUTE_SITES.as_slice());
    assert!(plan(TitleMode::Off).is_empty());
}

#[test]
fn the_beer_sites_do_not_touch_the_rtultra_upscale_switch() {
    const SR_UPSCALE: usize = 0x06B4_DF58;
    for s in plan(TitleMode::Beer) {
        assert!(!(s.rva..s.rva + s.expect.len()).contains(&SR_UPSCALE), "{}", s.name);
    }
}

#[test]
fn a_stock_image_is_armed_at_every_site() {
    let sites = plan(TitleMode::Beer);
    let mut image = Image::stock(&sites);
    let (outcome, writes) = image.arm(&sites, None, None);
    assert!(outcome.ok, "{}", outcome.reason);
    assert_eq!(outcome.reason, "armed");
    assert_eq!(bits(outcome.sites_mask(&sites), 7), "1111111");
    assert_eq!(writes, sites.len());
    for s in &sites {
        let at = image.offset(s.rva);
        let now = &image.bytes[at..at + s.expect.len()];
        assert_eq!(now, if s.place == Place::Check { s.expect } else { write_of(s) }, "{}", s.name);
    }
    let report = outcome.report(TitleMode::Beer, &sites);
    assert_eq!((report.sites, report.hooks, report.reason), (0x7f, 0, "ok"));
    assert!(report.complete());
}

#[test]
fn one_flipped_byte_at_any_site_writes_nothing() {
    let sites = plan(TitleMode::Beer);
    for (i, s) in sites.iter().enumerate() {
        let mut image = Image::stock(&sites);
        let at = image.offset(s.rva) + s.expect.len() - 1;
        image.bytes[at] ^= 0x01;
        let before = image.bytes.clone();
        let (outcome, touched) = image.arm(&sites, None, None);
        assert!(!outcome.ok, "{}", s.name);
        assert_eq!(touched, 0, "{}", s.name);
        assert_eq!(image.bytes, before, "{}", s.name);
        assert_eq!(outcome.matched.iter().filter(|m| !**m).count(), 1, "{}", s.name);
        assert!(!outcome.matched[i], "{}", s.name);
        assert_eq!(outcome.reason, format!("{}_bytes_differ", s.name));
        let report = outcome.report(TitleMode::Beer, &sites);
        assert_eq!(report.reason, "bytes_differ");
        assert!(!report.complete(), "{}", s.name);
    }
}

#[test]
fn a_failed_placement_puts_back_every_site_already_placed() {
    let sites = plan(TitleMode::Beer);
    for (i, s) in sites.iter().enumerate() {
        let mut image = Image::stock(&sites);
        let before = image.bytes.clone();
        let (outcome, touched) = image.arm(&sites, Some(s.name), None);
        assert!(!outcome.ok, "{}", s.name);
        assert_eq!(touched, 2 * i, "{}", s.name);
        assert_eq!(image.bytes, before, "{}", s.name);
        assert!(outcome.placed.iter().all(|p| !p), "{}", s.name);
        assert!(outcome.reason.ends_with(&format!("_put_back_{i}_of_{i}")), "{}", outcome.reason);
        assert_eq!(outcome.startup_error(), Ok(()), "{}", s.name);
        let report = outcome.report(TitleMode::Beer, &sites);
        assert_eq!(report.reason, "not_placed");
        assert!(!report.complete(), "{}", s.name);
    }
}

#[test]
fn a_failed_placement_whose_undo_also_fails_is_a_startup_error() {
    let sites = plan(TitleMode::Beer);
    let stuck_at = sites.iter().position(|s| s.place != Place::Check).expect("a placed site");
    let failing_at = sites.len() - 1;
    let (stuck, failing) = (&sites[stuck_at], &sites[failing_at]);
    let mut image = Image::stock(&sites);
    let (outcome, _) = image.arm(&sites, Some(failing.name), Some(stuck.name));
    assert!(!outcome.ok);
    assert!(outcome.partly_patched);
    let want: Vec<bool> = (0..sites.len()).map(|i| i == stuck_at).collect();
    assert_eq!(outcome.placed, want);
    let err = outcome.startup_error().expect_err("partly patched");
    assert!(err.starts_with("LARP_RR_RAW_TITLE left the title partly patched: "), "{err}");
}

#[test]
fn the_title_mode_is_beer_or_off() {
    for value in [None, Some(""), Some("0"), Some("off"), Some("hook"), Some("1"), Some("arm")] {
        assert_eq!(parse_title_mode(value), TitleMode::Off, "{value:?}");
    }
    for value in ["beer", " Beer ", "BEER"] {
        assert_eq!(parse_title_mode(Some(value)), TitleMode::Beer, "{value}");
    }
    for value in ["hooks", "full"] {
        assert_eq!(parse_title_mode(Some(value)), TitleMode::Off, "{value} is not ported");
    }
}

#[test]
fn the_backend_must_be_rr_from_the_start_and_answering() {
    let never = || -> bool { panic!("asked whether RR answers when it did not boot") };
    assert_eq!(backend_for(false, never), Err("boot_upscaler_not_rr"));
    assert_eq!(backend_for(true, || false), Err("rr_not_there"));
    assert_eq!(backend_for(true, || true), Ok(()));
}

#[test]
fn the_boot_mode_needs_the_raw_flag_and_the_backend() {
    for title in [TitleMode::Off, TitleMode::Beer] {
        assert_eq!(boot_mode(title, false, Ok(())), Err("rr_raw_unset"));
        assert_eq!(boot_mode(title, true, Err("rr_not_there")), Err("rr_not_there"));
        assert_eq!(boot_mode(title, true, Ok(())), Ok(TitleMode::Beer));
        assert!(raw_asked(title, true));
        assert_eq!(raw_asked(title, false), title != TitleMode::Off);
    }
}

#[test]
fn the_arm_line_names_the_mode_sites_and_reason() {
    let sites = plan(TitleMode::Beer);
    let mut image = Image::stock(&sites);
    let (outcome, _) = image.arm(&sites, None, None);
    assert_eq!(
        arm_line(TitleMode::Beer, &sites, &outcome),
        "LARP_RR_RAW_TITLE mode=beer ok=1 sites=1111111 held=grid,upscale_off,reflection_quality_ultra reason=armed"
    );
    assert_eq!(
        arm_line(TitleMode::Beer, &[], &ArmOutcome::refused("settings_hook_missing")),
        "LARP_RR_RAW_TITLE mode=beer ok=0 sites=0000000 held=none reason=settings_hook_missing"
    );
    assert!(!ArmOutcome::refused("no_image_base").report(TitleMode::Beer, &[]).complete());
}

/// What one boot reported, whether it asked the backend and whether it tried the sites.
fn boot_with(
    base: usize,
    asked: Asked,
    backend: Result<(), &'static str>,
    settings_hooked: bool,
    armed: bool,
) -> (Option<&'static str>, bool, bool) {
    let reported = Cell::new(None);
    let backend_asked = Cell::new(false);
    let tried = Cell::new(false);
    let result = arm_asked(
        base,
        asked,
        || {
            backend_asked.set(true);
            Boot { backend, settings_hooked }
        },
        |sites| {
            tried.set(true);
            assert_eq!(sites, plan(TitleMode::Beer).as_slice());
            if armed {
                let mut image = Image::stock(sites);
                image.arm(sites, None, None).0
            } else {
                ArmOutcome::refused("bytes_differ")
            }
        },
        |r| {
            assert_eq!(r.complete(), armed && r.reason == "ok", "{r:?}");
            reported.set(Some(r.reason));
        },
    );
    assert_eq!(result, Ok(()));
    (reported.get(), backend_asked.get(), tried.get())
}

fn boot(base: usize, asked: Asked, backend: Result<(), &'static str>) -> (Option<&'static str>, bool) {
    let (reported, backend_asked, _) = boot_with(base, asked, backend, true, true);
    (reported, backend_asked)
}

#[test]
fn an_asked_boot_is_armed_only_past_every_refusal() {
    let on = Asked { title: TitleMode::Beer, requested: true };
    assert_eq!(boot_with(0x1_4000_0000, on, Ok(()), true, true), (Some("ok"), true, true));
    assert_eq!(boot_with(0x1_4000_0000, on, Ok(()), true, false), (Some("bytes_differ"), true, true));
    assert_eq!(boot_with(0x1_4000_0000, on, Ok(()), false, true), (Some("settings_hook_missing"), true, false));
    for why in ["unknown_build", "boot_upscaler_not_rr", "rr_not_there", "alias_pool_shared"] {
        assert_eq!(boot_with(0x1_4000_0000, on, Err(why), true, true), (Some(why), true, false), "{why}");
    }
    assert_eq!(boot_with(0, on, Ok(()), true, true), (Some("no_image_base"), false, false));
}

#[test]
fn a_checked_site_also_matches_its_bytes_from_before_the_tls_rewrite() {
    let sites = plan(TitleMode::Beer);
    let mut image = Image::stock(&sites);
    let route = &ROUTE_SITES[4];
    let at = image.offset(route.rva);
    image.bytes[at + 10] ^= 0xff;
    let start = image.bytes.as_mut_ptr() as usize;
    let slots = image.slots.clone();
    let addr = |rva: usize| start + slots.iter().find(|(r, _)| *r == rva).map(|(_, o)| *o).expect("a site");
    let flipped = start + at + 10;
    let undo_tls = |live_at: usize, live: &[u8]| {
        let mut v = live.to_vec();
        if (live_at..live_at + live.len()).contains(&flipped) {
            v[flipped - live_at] ^= 0xff;
        }
        v
    };
    let place = |_: &Site, _: usize| Ok(());
    let undo = |_: &Site, _: usize, _: &[u8]| Ok(());
    let strict = unsafe { arm_sites(&sites, addr, |_, live| live.to_vec(), place, undo) };
    assert_eq!(strict.reason, "route_fidelityfx_once_bytes_differ");
    let tolerant = unsafe { arm_sites(&sites, addr, undo_tls, place, undo) };
    assert!(tolerant.ok, "{}", tolerant.reason);
}

#[test]
fn a_route_other_than_fidelityfx_disarms_the_host_once() {
    let said = Cell::new(None);
    route_picked_with(false, 6, |r| said.set(Some(r.reason)));
    assert_eq!(said.get(), None, "an unarmed boot says nothing");
    route_picked_with(true, FIDELITYFX_PICK, |r| said.set(Some(r.reason)));
    assert_eq!(said.get(), None);
}

#[test]
fn an_unrequested_boot_reports_nothing_and_skips_the_backend() {
    for title in [TitleMode::Off, TitleMode::Beer] {
        let off = Asked { title, requested: false };
        assert_eq!(boot(0x1_4000_0000, off, Ok(())), (None, false));
    }
    let reported = Cell::new(false);
    refuse_asked(Asked { title: TitleMode::Beer, requested: false }, "unknown_build", |_| reported.set(true));
    assert!(!reported.get());
    let reason = Cell::new(None);
    refuse_asked(Asked { title: TitleMode::Beer, requested: true }, "unknown_build", |r| reason.set(Some(r.reason)));
    assert_eq!(reason.get(), Some("unknown_build"));
}

#[test]
fn route_pick_matches_with_the_ultrawide_fsr4_nop() {
    let s = &ROUTE_SITES[0];
    assert_eq!(s.name, "route_pick");
    let mut live = s.expect.to_vec();
    assert!(!uw_route_pick(s, &live));
    live[UW_ROUTE_PICK_AT..UW_ROUTE_PICK_AT + 3].copy_from_slice(&[0x90; 3]);
    assert!(uw_route_pick(s, &live));
    live[0] ^= 1;
    assert!(!uw_route_pick(s, &live));
    assert!(!uw_route_pick(&ROUTE_SITES[1], ROUTE_SITES[1].expect));
}
