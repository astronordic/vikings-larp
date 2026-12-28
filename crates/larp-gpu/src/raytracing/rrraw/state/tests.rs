use super::*;

#[test]
fn cull_has_its_own_role_but_keeps_the_sibling_bit() {
    assert_eq!(role_in(CULL, &STOCK_ONLY), Some(Role::Cull));
    assert_eq!(role_in(CULL, &[]), Some(Role::Cull));
    assert_eq!(role_in(CULL, &[CULL]), Some(Role::StockOnly));
    assert_eq!(program_bit(CULL), 1 << 3);
}

#[test]
fn beer_present_row_takes_word_counts_when_enabled() {
    const CASE: &str = "LARP_TEST_RR_RAW_BOOT_WORDS";
    if std::env::var_os(CASE).is_none() {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", std::thread::current().name().unwrap(), "--nocapture"])
            .env(CASE, "1")
            .env("LARP_RR_RAW", "1")
            .env("LARP_RR_RAW_TITLE", "beer")
            .env("LARP_RR_RAW_WORDS", "1")
            .output()
            .unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(output.status.success() && stdout.contains("1 passed;"),
            "{stdout}{}", String::from_utf8_lossy(&output.stderr));
        return;
    }

    assert!(arm(ArmReport {
        sites: ArmReport::ALL_SITES,
        hooks: 0,
        title: TitleMode::Beer,
        reason: "ok",
    }));
    assert!(boot_mode());
    assert!(words_asked());
    let frame = beer().frame(crate::queue::presented(), Knobs::BOOT);
    let words = Words { serial: frame.token.serial, sentinel: 12, canon_nan: 0 };
    note_words(words);
    let row = present_row().unwrap();
    assert!(row.token);
    assert_eq!(row.words, Some(words));
    assert!(row.to_string().contains("raw_sentinel_words=12 raw_canon_nan_words=0"));
    assert_eq!(present_row().unwrap().words, None);
}

const STEADY: Inputs = Inputs { presents: 0, rr_denoising: true, rr_broken: false };

fn at(presents: u64) -> Inputs {
    Inputs { presents, ..STEADY }
}

fn ready_ledger(chain: &mut Chain) {
    for pass in HostPass::ALL {
        chain.ledger.host(pass, true);
    }
    let keep = chain.boot_keep;
    for hash in [OPAQUE, MATERIAL, CULL] {
        chain.ledger.sibling(hash, keep, keep, Ok(()));
    }
}

fn armed_chain(wanted: bool) -> Chain {
    let mut chain = Chain::new();
    chain.arm(true, wanted, Knobs::BOOT);
    chain.confirm = 0;
    chain
}

fn confirming_chain() -> Chain {
    let mut chain = armed_chain(true);
    chain.confirm = CONFIRM_FRAMES;
    ready_ledger(&mut chain);
    chain
}

fn clean_frame(chain: &mut Chain, entry: u32) -> Token {
    let token = chain.issue(entry, at(u64::from(entry)));
    chain.sight(Some(entry), Sight::Prepass);
    chain.sight(Some(entry), Sight::Resolve);
    chain.seen[usize::from(token.serial) % RING].evaluated = token.raw;
    token
}

fn evaluate(chain: &mut Chain, token: Token) {
    chain.begin_eval(token);
    chain.evaluated(Some(true));
}

fn engaged_chain() -> Chain {
    let mut chain = armed_chain(true);
    ready_ledger(&mut chain);
    assert!(chain.issue(1, STEADY).raw);
    chain
}

#[test]
fn rr_raw_beer_boot_uses_host_sequence_without_title_bytes() {
    let mut beer = Beer::new();
    let first = beer.frame(70_001, Knobs::BOOT);
    assert!(first.token.raw);
    assert_eq!(beer.frame(70_001, Knobs::BOOT), first);
    assert_ne!(beer.frame(70_002, Knobs::BOOT), first);
    beer.generation += 1;
    let resized = beer.frame(70_002, Knobs::BOOT);
    assert_eq!(resized.generation, first.generation + 1);
    assert!(resized.token.raw);
}

#[test]
fn a_pooled_binding_refuses_the_opaque_pass_and_taints_the_frame() {
    use super::super::{Bound, ConstantSlice, Opaque, SHARED_BINDING, boot_opaque, energy, output_view, trace_grid};
    use crate::descriptor::View;
    use crate::resource::HostTexture;
    use std::sync::Arc;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let host = crate::host::host().unwrap();
    let mut fixture = energy::tests::Fixture::on_device(host.device.clone());
    let extent = [4, 4];
    let read_layout = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE.0 as u32;
    let uav_layout = crate::barriers::LAYOUT_UNORDERED_ACCESS;
    let bind = |texture, layout, pooled| Bound {
        copy: Arc::new(if pooled {
            HostTexture::new_pooled_for_test(texture, layout)
        } else {
            HostTexture::new_for_test(texture, layout)
        }),
        words: None,
        title: std::ptr::null(),
    };
    let samples = fixture.texture(extent, DXGI_FORMAT_R11G11B10_FLOAT, 4, &[0; 64], energy::GUIDES_READ, false);
    let exposure = fixture.texture([1, 1], DXGI_FORMAT_R32_FLOAT, 4, &[0; 4], energy::GUIDES_READ, false);
    let material = fixture.texture(extent, DXGI_FORMAT_R8G8B8A8_UNORM, 4, &[0; 64], energy::GUIDES_READ, false);
    let ray_grid = trace_grid(extent);
    let ray_bytes = vec![0; (ray_grid[0] * ray_grid[1] * 4) as usize];
    let rays = fixture.texture(ray_grid, DXGI_FORMAT_R32_UINT, 4, &ray_bytes, energy::GUIDES_READ, false);
    let output = fixture.texture(extent, DXGI_FORMAT_R32_UINT, 4, &[0; 64], D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true);

    for (i, (input, pooled_output)) in [(true, false), (false, true), (false, false)].into_iter().enumerate() {
        let frame = {
            let mut beer = beer();
            let frame = beer.frame(u64::MAX - i as u64, Knobs::BOOT);
            let work = beer.work(frame).unwrap();
            work.completed.energy = 1;
            work.completed.siblings = program_bit(OPAQUE) | program_bit(MATERIAL);
            work.stamp = Some(true);
            work.hit = true;
            work.reconstructed = true;
            assert!(work.raw());
            frame
        };
        let list = host.new_list().unwrap();
        let pooled = input || pooled_output;
        let result = boot_opaque(&list, frame, || {
            let samples = bind(samples.clone(), read_layout, input).into_input(crate::resource::host_copy)?;
            let output = |pooled| {
                output_view(&list, View::Unordered(1, 0, None),
                    |_| Some(bind(output.clone(), uav_layout, pooled)), false).map(|(output, _)| output)
            };
            Ok(Opaque {
                samples, rays: rays.clone(), title_rays: None,
                material: bind(material.clone(), read_layout, false),
                exposure: bind(exposure.clone(), read_layout, false),
                outputs: [output(pooled_output)?, output(false)?],
                scales: ConstantSlice::Cpu([0; 8]),
                frame: ConstantSlice::Cpu([0; super::super::FRAME_BYTES]),
                extent,
            })
        });
        assert_eq!(result, if pooled { Err(SHARED_BINDING) } else { Ok(()) });
        assert_eq!(list.untouched(), pooled);
        assert_eq!(beer().work(frame).unwrap().raw(), !pooled);
        list.close();
    }
}

#[test]
fn own_layer_outputs_record_water_and_alpha_successes() {
    // It submits, and what other tests let go of meanwhile would wait for that.
    if crate::texevents::registry_tests::run_isolated(
        "raytracing::rrraw::state::tests::own_layer_outputs_record_water_and_alpha_successes",
    ) {
        return;
    }
    use super::super::{Bound, LAYER_OUTPUTS, Layered, boot_layer, energy, layer_outputs, layers, output_view};
    use crate::descriptor::View;
    use crate::resource::HostTexture;
    use std::sync::Arc;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::Common::*;

    let host = crate::host::host().unwrap();
    let list = host.new_list().unwrap();
    let mut fixture = energy::tests::Fixture::on_device(host.device.clone());
    let extent = [4, 4];
    let mut bind = |format, write| {
        let (state, layout) = if write {
            (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS)
        } else {
            (energy::GUIDES_READ, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)
        };
        let texture = fixture.texture(extent, format, 4, &[0; 64], state, write);
        Bound {
            copy: Arc::new(HostTexture::new_for_test(texture, layout.0 as u32)),
            words: None, title: std::ptr::null(),
        }
    };
    let samples = bind(DXGI_FORMAT_R11G11B10_FLOAT, false);
    let owners = bind(DXGI_FORMAT_R32_UINT, false);
    let outputs = layer_outputs(LAYER_OUTPUTS.map(|(_, slot)| {
        output_view(&list, View::Unordered(slot as usize, 0, None),
            |_| Some(bind(DXGI_FORMAT_R32_UINT, true)), true)
    })).unwrap();
    fixture.run();

    let frame = beer().frame(u64::MAX - 10, Knobs::BOOT);
    for layer in [layers::Layer::Water, layers::Layer::Alpha] {
        boot_layer(&list, frame, layer, Ok(Layered {
            samples: samples.clone(), owners: owners.clone(), outputs: outputs.clone(), extent,
        })).unwrap();
    }
    assert!(!list.untouched());
    list.close();
    host.wait_for_t4_test(&[&list]);
    let mut beer = beer();
    let submitted = submitted_boot_frame(&mut beer, frame);
    let work = beer.work(submitted).unwrap();
    assert_eq!(work.layer_counts(), (2, 2));
}

#[test]
fn the_verdict_reports_blocked_layers() {
    let mut beer = Beer::new();
    let frame = beer.frame(123, Knobs::BOOT);
    let work = beer.work(frame).unwrap();
    work.hit = true;
    work.reconstructed = true;
    work.stamp = Some(true);
    work.completed.energy = 1;
    work.completed.siblings = program_bit(OPAQUE) | program_bit(MATERIAL);
    for recorded in [true, false] {
        assert_eq!(work.completed.note(BootNote::Producer(Producer::Layer { recorded })), None);
    }
    let mut said = None;
    work.log_stamp_verdict(&mut said);
    assert_eq!(work.stamp_logged, Some((true, true, 1, 2)));
    assert_eq!(said, Some(Verdict { matched: true, raw: true, failure: None }));
}

#[test]
fn a_frame_still_waiting_for_its_reports_says_no_verdict() {
    let mut beer = Beer::new();
    let frame = beer.frame(123, Knobs::BOOT);
    let work = beer.work(frame).unwrap();
    let mut said = None;
    work.log_stamp_verdict(&mut said);
    work.stamp = Some(true);
    work.pending_reports = 1;
    work.log_stamp_verdict(&mut said);
    assert_eq!((work.stamp_logged, said), (None, None));
    work.pending_reports = 0;
    work.failure = Some(Taint::Stamp);
    work.log_stamp_verdict(&mut said);
    assert_eq!(said, Some(Verdict { matched: true, raw: false, failure: Some(Taint::Stamp) }));
}

#[test]
fn rr_raw_beer_frame_collects_inverted_reports_without_early_credit() {
    let mut beer = Beer::new();
    let frame = beer.frame(123, Knobs::BOOT);
    let work = beer.work(frame).unwrap();
    work.hit = true;
    work.reconstructed = true;
    assert!(!work.raw());
    work.completed.energy = 1;
    work.completed.siblings = program_bit(OPAQUE) | program_bit(MATERIAL);
    assert!(!work.raw());
    assert!(beer.completed_stamp(frame.id, true).unwrap().raw());
}

#[test]
fn rr_raw_beer_present_reports_recorded_work_while_stamp_is_pending() {
    let mut beer = Beer::new();
    let frame = beer.frame(14376, Knobs::BOOT);
    let work = beer.work(frame).unwrap();
    work.completed.energy = 1;
    work.completed.layers = 2;
    work.completed.siblings = program_bit(OPAQUE) | program_bit(MATERIAL);
    work.hit = true;
    work.reconstructed = true;

    work.recorded = work.completed;
    let row = work.present_row();
    assert_eq!(row.reason, Reason::StampPending);
    assert!(row.token && row.hit_bound && !row.engaged);
    assert_eq!((row.siblings_bound, row.energy_dispatches, row.layer_dispatches), (2, 1, 2));
    assert_eq!(row.stamp_mismatch, 0);

    let mut refused = *work;
    refused.completed.energy = 0;
    assert_eq!(refused.present_row().reason, Reason::RrRefused);
    let mut tainted = *work;
    tainted.failure = Some(Taint::Refused("the exposure is not bound"));
    assert_eq!(tainted.present_row().reason, Reason::Tainted(tainted.failure.unwrap()));
    assert!(!tainted.present_row().engaged);

    let mut indirect = *work;
    indirect.recorded = indirect.completed;
    indirect.completed = BeerPasses::default();
    indirect.pending_reports = 1;
    let row = indirect.present_row();
    assert_eq!(row.reason, Reason::StampPending);
    assert_eq!((row.siblings_bound, row.energy_dispatches, row.layer_dispatches), (2, 1, 2));
    assert!(!row.engaged);

    let matched = beer.completed_stamp(frame.id, true).unwrap().present_row();
    assert_eq!(matched.reason, Reason::None);
    assert!(matched.engaged);
    let mismatch = beer.completed_stamp(frame.id, false).unwrap().present_row();
    assert_eq!(mismatch.reason, Reason::Tainted(Taint::Stamp));
    assert!(mismatch.token && mismatch.hit_bound && !mismatch.engaged);
    assert_eq!(mismatch.stamp_mismatch, 1);
}

#[test]
fn rr_raw_beer_never_credits_missing_energy_hit_or_ngx_result() {
    for (energy, hit, reconstructed) in [(0, true, true), (1, false, true), (1, true, false)] {
        let mut beer = Beer::new();
        let frame = beer.frame(124, Knobs::BOOT);
        let work = beer.work(frame).unwrap();
        work.completed.energy = energy;
        work.hit = hit;
        work.reconstructed = reconstructed;
        work.completed.siblings = program_bit(OPAQUE) | program_bit(MATERIAL);
        assert!(!beer.completed_stamp(frame.id, true).unwrap().raw());
    }
}

#[test]
fn rr_raw_beer_late_stamp_never_taints_the_current_frame() {
    let mut beer = Beer::new();
    let old = beer.frame(124, Knobs::BOOT);
    beer.generation += 1;
    let new = beer.frame(125, Knobs::BOOT);
    assert_eq!(beer.completed_stamp(old.id, false).unwrap().failure, Some(Taint::Stamp));
    assert_eq!(beer.work(new).unwrap().failure, None);
    assert_eq!(beer.work(new).unwrap().stamp, None);
}

#[test]
fn rr_raw_programs_are_the_translator_set() {
    let mut ours = PROGRAMS;
    let mut theirs = larp_shader::emit::RR_RAW;
    ours.sort_unstable();
    theirs.sort_unstable();
    assert_eq!(ours, theirs);
    assert_eq!(DEFAULT_KEEP, larp_shader::emit::RrRaw::default().keep);
}

#[test]
fn rr_raw_flag_parses_only_its_three_values() {
    for off in [None, Some(""), Some("0"), Some("on"), Some("true"), Some("2"), Some("raw")] {
        assert_eq!(parse_mode(off), Mode::Off, "{off:?}");
    }
    assert_eq!(parse_mode(Some("1")), Mode::Wanted);
    assert_eq!(parse_mode(Some(" 1 ")), Mode::Wanted);
    assert_eq!(parse_mode(Some("arm")), Mode::Arm);
    assert_eq!(parse_mode(Some("ARM")), Mode::Arm);
}

#[test]
fn the_beer_title_alone_asks_for_a_wanted_boot_unless_rr_raw_says_otherwise() {
    assert_eq!(mode_from(None, None), Mode::Off);
    assert_eq!(mode_from(None, Some("beer")), Mode::Wanted);
    assert_eq!(mode_from(Some(""), Some(" BEER ")), Mode::Wanted);
    assert_eq!(mode_from(None, Some("hooks")), Mode::Off);
    assert_eq!(mode_from(Some("0"), Some("beer")), Mode::Off);
    assert_eq!(mode_from(Some("arm"), Some("beer")), Mode::Arm);
    assert_eq!(mode_from(Some("1"), None), Mode::Wanted);
}

#[test]
fn rr_raw_keep_parses_twelve_bit_hex_only() {
    assert_eq!(parse_keep("444"), Ok(0x444));
    assert_eq!(parse_keep("0x244"), Ok(0x244));
    assert_eq!(parse_keep(" 0X744 "), Ok(0x744));
    assert_eq!(parse_keep("0x440"), Ok(0x440));
    assert_eq!(parse_keep("1"), Ok(1));
    for bad in ["", "0x", "1444", "0x1000", "44g", "-1", "+44", "0x+4"] {
        assert_eq!(parse_keep(bad), Err(KeepError::NotHex12), "{bad:?}");
    }
    for zero in ["0", "000", "0x000", " 0X0 "] {
        assert_eq!(parse_keep(zero), Err(KeepError::AllZero), "{zero:?}");
    }
    assert_eq!(KeepError::AllZero.to_string(), "all_zero");
    assert_eq!(KeepError::NotHex12.to_string(), "not_12_bit_hex");
    assert_eq!(KeepError::NeedsDiagnostics.to_string(), "needs_diagnostics_build");
    assert_eq!(parse_guides("surfaces"), Some(true));
    assert_eq!(parse_guides("none"), Some(false));
    assert_eq!(parse_guides("on"), None);
    assert_eq!(parse_switch("1"), Some(true));
    assert_eq!(parse_switch("0"), Some(false));
    assert_eq!(parse_switch("yes"), None);
    let knobs = Knobs::from_env(true, Some("0x244"), Some("surfaces"), Some("1"));
    assert_eq!(knobs, (Knobs { keep: 0x244, guides: true, specmv: true }, None));
    assert_eq!(Knobs::from_env(true, Some("zz"), Some("?"), None), (Knobs::BOOT, Some(KeepError::NotHex12)));
    assert_eq!(Knobs::from_env(true, None, None, None), (Knobs::BOOT, None));
}

#[test]
fn rr_raw_keep_mask_that_can_make_no_sibling_is_refused_by_name() {
    assert_eq!(Knobs::from_env(true, Some("0x000"), None, None), (Knobs::BOOT, Some(KeepError::AllZero)));
    assert_eq!(Knobs::from_env(false, Some("000"), None, None), (Knobs::BOOT, Some(KeepError::AllZero)));
    assert_eq!(
        keep_refused_line("0x000 \n", KeepError::AllZero, DEFAULT_KEEP),
        "LARP_RR_RAW_KEEP_REFUSED asked=0x000 reason=all_zero keep=444"
    );
    let mut chain = armed_chain(true);
    ready_ledger(&mut chain);
    assert_eq!(chain.ledger.readiness(DEFAULT_KEEP), Reason::None);
    assert_eq!(chain.ledger.readiness(0), Reason::SiblingPending, "which is where a zero mask would leave the boot were it accepted");
}

#[test]
fn rr_raw_build_without_diagnostics_selects_only_the_boot_settings() {
    assert_eq!(Knobs::from_env(false, Some("0x244"), Some("surfaces"), Some("1")), (Knobs::BOOT, Some(KeepError::NeedsDiagnostics)));
    assert_eq!(Knobs::from_env(false, Some("444"), Some("surfaces"), Some("1")), (Knobs::BOOT, None));
    assert_eq!(Knobs::from_env(true, Some("0x244"), None, None).0.keep, 0x244, "the same value is taken by a diagnostics build");
    for setting in ["off", "none", "0", "false", " OFF "] {
        let (knobs, refused) = Knobs::from_env(false, None, Some(setting), None);
        assert_eq!(knobs, Knobs { guides: false, ..Knobs::BOOT });
        assert_eq!(refused, None);
        assert!(knobs.selectable(false, Request { guides: Some(false), ..Request::default() }));
        assert!(!knobs.selectable(false, Request { guides: Some(true), ..Request::default() }));
    }
    let boot = Knobs::from_env(false, None, None, None).0;
    assert!(boot.guides);
    assert!(boot.selectable(false, Request::default()));
    assert!(boot.selectable(false, Request { keep: Some(DEFAULT_KEEP), guides: Some(true), specmv: Some(false), ..Request::default() }));
    let diagnostic = Request { keep: Some(0x244), guides: Some(false), specmv: Some(true), ..Request::default() };
    assert!(!boot.selectable(false, Request { keep: diagnostic.keep, ..Request::default() }));
    assert!(!boot.selectable(false, Request { guides: diagnostic.guides, ..Request::default() }));
    assert!(!boot.selectable(false, Request { specmv: diagnostic.specmv, ..Request::default() }));
    assert!(boot.selectable(true, diagnostic));
}

#[test]
fn rr_raw_token_packs_and_unpacks_every_field() {
    let token = Token {
        title_frame: 0xfffe_1234,
        serial: 0xbeef,
        raw: true,
        issued: true,
        knobs: Knobs { keep: 0x744, guides: true, specmv: true },
    };
    assert_eq!(Token::unpack(token.pack()), token);
    let plain = Token { title_frame: 63, serial: 1, raw: false, issued: true, knobs: Knobs::BOOT };
    assert_eq!(Token::unpack(plain.pack()), plain);
    assert_eq!(Token::unpack(0), Token::STOCK);
    assert!(!Token::STOCK.raw);
}

#[test]
fn rr_raw_precedence_follows_the_table_row_by_row() {
    let mut unarmed = Chain::new();
    ready_ledger(&mut unarmed);
    assert!(!unarmed.issue(1, STEADY).raw);
    assert_eq!(unarmed.reason, Reason::NotArmed);

    let mut failed_arm = Chain::new();
    failed_arm.arm(false, true, Knobs::BOOT);
    ready_ledger(&mut failed_arm);
    assert!(!failed_arm.issue(1, STEADY).raw);
    assert_eq!(failed_arm.reason, Reason::NotArmed);

    let mut not_wanted = armed_chain(false);
    ready_ledger(&mut not_wanted);
    assert!(!not_wanted.issue(1, STEADY).raw);
    assert_eq!(not_wanted.reason, Reason::NotWanted);

    let mut pending = armed_chain(true);
    for pass in HostPass::ALL {
        pending.ledger.host(pass, true);
    }
    assert!(!pending.issue(1, STEADY).raw);
    assert_eq!(pending.reason, Reason::SiblingPending);

    let mut not_ready = armed_chain(true);
    ready_ledger(&mut not_ready);
    not_ready.ledger.sibling(WATER, 0, DEFAULT_KEEP, Err(Refusal::Abi("user_data")));
    assert!(!not_ready.issue(1, STEADY).raw);
    assert_eq!(not_ready.reason.to_string(), "not_ready:sibling:049459e0c78e0d50:abi:user_data");

    let mut not_denoising = armed_chain(true);
    ready_ledger(&mut not_denoising);
    assert!(!not_denoising.issue(1, Inputs { rr_denoising: false, ..STEADY }).raw);
    assert_eq!(not_denoising.reason, Reason::RrNotDenoising);

    let mut broken = armed_chain(true);
    ready_ledger(&mut broken);
    assert!(!broken.issue(1, Inputs { rr_broken: true, ..STEADY }).raw);
    assert_eq!(broken.reason, Reason::RrBroken);

    let mut dwelling = engaged_chain();
    assert!(!dwelling.issue(2, Inputs { rr_denoising: false, ..at(10) }).raw);
    assert!(!dwelling.issue(3, at(11)).raw);
    assert_eq!(dwelling.reason, Reason::Dwell);

    let mut raw = armed_chain(true);
    ready_ledger(&mut raw);
    let token = raw.issue(7, STEADY);
    assert!(token.raw);
    assert_eq!(raw.reason, Reason::None);
    assert_eq!(token.knobs, Knobs::BOOT);
    assert_eq!(token.title_frame, 7);
}

#[test]
fn rr_raw_not_ready_outranks_rr_state_and_rr_state_outranks_dwell() {
    let mut chain = armed_chain(true);
    for pass in HostPass::ALL {
        chain.ledger.host(pass, true);
    }
    chain.issue(1, Inputs { rr_denoising: false, rr_broken: true, ..STEADY });
    assert_eq!(chain.reason, Reason::SiblingPending);

    let mut chain = engaged_chain();
    chain.issue(2, Inputs { rr_denoising: false, ..at(5) });
    chain.issue(3, Inputs { rr_denoising: false, ..at(6) });
    assert_eq!(chain.reason, Reason::RrNotDenoising);
    chain.issue(4, Inputs { rr_broken: true, ..at(7) });
    assert_eq!(chain.reason, Reason::RrBroken);
}

#[test]
fn rr_raw_energy_pass_absent_means_ready_is_false() {
    let mut chain = armed_chain(true);
    for pass in [HostPass::Water, HostPass::Alpha, HostPass::Distance] {
        chain.ledger.host(pass, true);
    }
    for hash in PROGRAMS {
        chain.ledger.sibling(hash, DEFAULT_KEEP, DEFAULT_KEEP, Ok(()));
    }
    for frame in 0..300 {
        assert!(!chain.issue(frame, at(u64::from(frame))).raw, "frame {frame}");
    }
    assert_eq!(chain.reason.to_string(), "not_ready:host_pso:energy");
    assert_eq!(chain.counters.raw_tokens, 0);

    chain.ledger.host(HostPass::Energy, false);
    assert!(!chain.issue(300, at(300)).raw);
    chain.ledger.host(HostPass::Energy, true);
    assert!(!chain.issue(301, at(301)).raw, "a failed host pass keeps the boot stock");

    let mut with_energy = armed_chain(true);
    ready_ledger(&mut with_energy);
    assert!(with_energy.issue(0, STEADY).raw, "positive control: the same ledger with the energy pass is ready");
}

#[test]
fn rr_raw_own_compaction_off_stands_down_with_its_own_reason() {
    let mut chain = armed_chain(true);
    ready_ledger(&mut chain);
    chain.ledger.unavailable(Piece::OwnCompactionOff);
    for frame in 0..300 {
        assert!(!chain.issue(frame, at(u64::from(frame))).raw, "frame {frame}");
        assert!(!chain.asked, "the title is never asked for the raw state");
    }
    assert_eq!(chain.reason.to_string(), "not_ready:own_compaction_off");
    assert_eq!(chain.counters.raw_tokens, 0);
    assert_eq!(chain.counters.tainted_frames, 0, "a stand-down, not a frame tainted forever");

    let mut with_compaction = armed_chain(true);
    ready_ledger(&mut with_compaction);
    assert!(with_compaction.issue(0, STEADY).raw, "positive control: the same ledger with own compaction on is ready");
}

#[test]
fn rr_raw_refused_sibling_keeps_the_boot_stock_and_pending_says_so() {
    for refused in PROGRAMS {
        let mut chain = armed_chain(true);
        for pass in HostPass::ALL {
            chain.ledger.host(pass, true);
        }
        assert_eq!(chain.ledger.readiness(DEFAULT_KEEP), Reason::SiblingPending);
        for hash in PROGRAMS {
            let result = if hash == refused { Err(Refusal::PsoRefused) } else { Ok(()) };
            chain.ledger.sibling(hash, DEFAULT_KEEP, DEFAULT_KEEP, result);
        }
        assert!(!chain.issue(1, STEADY).raw, "{refused:016x}");
        assert_eq!(chain.reason, Reason::NotReady(Piece::Sibling(refused, Refusal::PsoRefused)));
        chain.ledger.sibling(refused, DEFAULT_KEEP, DEFAULT_KEEP, Ok(()));
        assert!(!chain.issue(2, at(500)).raw, "{refused:016x}: a later success does not undo a refusal");
    }
}

#[test]
fn rr_raw_water_program_made_later_and_refused_ends_raw() {
    let mut chain = engaged_chain();
    assert!(chain.issue(2, at(1)).raw);
    chain.ledger.sibling(WATER_SSR, 0, DEFAULT_KEEP, Err(Refusal::NoDxil));
    assert!(!chain.issue(3, at(2)).raw);
    assert_eq!(chain.reason.to_string(), "not_ready:sibling:11276d0c8bbe180a:no_dxil");
    assert_eq!(chain.counters.falls, 1);
    assert!(!chain.issue(4, at(10_000)).raw);
}

#[test]
fn rr_raw_ring_keeps_the_last_four_tokens_by_title_frame() {
    let mut chain = engaged_chain();
    for frame in 2..=6 {
        chain.issue(frame, at(u64::from(frame)));
    }
    let entries = |chain: &Chain| {
        let mut kept: Vec<(u16, u32)> = chain.ring.iter().filter(|token| token.issued).map(|token| (token.serial, token.title_frame)).collect();
        kept.sort_unstable();
        kept
    };
    assert_eq!(entries(&chain), vec![(3, 3), (4, 4), (5, 5), (6, 6)]);
    assert_eq!(chain.slot_of(2), None, "the fifth token back is gone");
    assert_eq!(chain.slot_of(3).map(|slot| chain.ring[slot].serial), Some(3));
    chain.issue(3, at(7));
    assert_eq!(entries(&chain), vec![(4, 4), (5, 5), (6, 6), (7, 3)]);
}

#[test]
fn rr_raw_repeated_entry_value_is_the_same_frame() {
    let mut chain = engaged_chain();
    let first = chain.issue(9, at(1));
    let (transitions, streak, raw_tokens) = (chain.counters.transitions, chain.streak, chain.counters.raw_tokens);
    for present in 2..40 {
        assert_eq!(chain.issue(9, at(present)), first, "present {present}");
    }
    assert_eq!(chain.serial, first.serial);
    assert_eq!((chain.counters.transitions, chain.streak, chain.counters.raw_tokens), (transitions, streak, raw_tokens));
    assert!(!chain.probe().settled(true), "a counter that stands still never settles a request");

    let next = chain.issue(10, at(40));
    assert_eq!(next.serial, first.serial.wrapping_add(1), "the negative control: a new value is a new frame");
    assert_eq!(chain.streak, streak + 1);
}

#[test]
fn rr_raw_repeated_entry_value_still_stands_down_when_rr_is_lost() {
    let mut chain = engaged_chain();
    let raw = chain.issue(9, at(1));
    assert!(raw.raw);
    let stock = chain.issue(9, Inputs { rr_denoising: false, ..at(2) });
    assert!(!stock.raw, "a frozen counter must not freeze a raw decision");
    assert_eq!(stock.serial, raw.serial.wrapping_add(1));
    assert_eq!(chain.counters.transitions, 1);
    assert_eq!(chain.counters.falls, 1);
    assert_eq!(chain.slot_of(9).map(|slot| chain.ring[slot].serial), Some(stock.serial), "the newer token replaces the older one for that value");
    assert_eq!(chain.check_prepass(9), TokenCheck::Match);
    assert_eq!(chain.counters.token_mismatches, 0);
}

#[test]
fn rr_raw_prepass_counter_matches_only_the_value_its_token_was_issued_with() {
    let mut chain = engaged_chain();
    chain.issue(20, at(1));
    assert_eq!(chain.check_prepass(20), TokenCheck::Match);
    assert_eq!((chain.counters.token_lags, chain.counters.token_mismatches), (0, 0));
    assert_eq!(chain.check_prepass(21), TokenCheck::Mismatch, "the negative control: one ahead belongs to no token");
    assert_eq!(chain.counters.token_mismatches, 1);
    assert_eq!(chain.counters.tainted_frames, 1);

    let mut chain = engaged_chain();
    chain.issue(20, at(1));
    assert_eq!(chain.check_prepass(19), TokenCheck::Mismatch, "one behind belongs to no token either");
    assert_eq!(stray_line(1, Some(19), chain.ring_values()), "LARP_RR_RAW_UNEXPLAINED n=1 value=19 ring=-,-,1,20");
}

#[test]
fn rr_raw_prepass_of_an_older_token_in_the_ring_is_late_not_wrong() {
    let mut chain = engaged_chain();
    chain.issue(30, at(1));
    chain.issue(31, at(2));
    assert_eq!(chain.check_prepass(31), TokenCheck::Match);
    assert_eq!(chain.check_prepass(30), TokenCheck::Lagged);
    assert_eq!((chain.counters.token_lags, chain.counters.token_mismatches, chain.counters.tainted_frames), (1, 0, 0));
}

#[test]
fn rr_raw_frame_values_are_matched_as_published_without_a_mask() {
    let mut chain = engaged_chain();
    for value in [63, 0, 234, 235, 64, 0xffff, 0] {
        chain.issue(value, at(1));
        assert_eq!(chain.check_prepass(value), TokenCheck::Match, "{value}");
    }
    assert_eq!(chain.counters.token_mismatches, 0);
    assert_eq!(chain.check_prepass(0x1_0000), TokenCheck::Mismatch, "the negative control: a value never published");
}

#[test]
fn rr_raw_resolve_without_its_prepass_taints_as_unverified_when_the_token_leaves_the_ring() {
    let mut chain = engaged_chain();
    let first = chain.issue(100, at(1));
    assert!(first.raw);
    assert_eq!(chain.sight(Some(100), Sight::Resolve), first, "the resolve carries the counter its own frame published");
    for frame in 101..104 {
        assert!(chain.issue(frame, at(1)).raw, "the token is still in the ring of {RING}");
    }
    assert_eq!(chain.counters.tainted_frames, 0);
    assert!(!chain.issue(104, at(1)).raw, "the unverified token left the ring");
    assert_eq!(chain.reason, Reason::Tainted(Taint::Unverified));
    assert_eq!(chain.judged, Some(Taint::Unverified));

    let mut verified = engaged_chain();
    let first = verified.issue(100, at(1));
    assert_eq!(verified.sight(Some(100), Sight::Resolve), first);
    for frame in 101..103 {
        verified.issue(frame, at(1));
    }
    assert_eq!(verified.check_prepass(100), TokenCheck::Lagged, "the prepass arrives two tokens late and still pairs by value");
    evaluate(&mut verified, first);
    for frame in 103..108 {
        assert!(verified.issue(frame, at(1)).raw, "the control: a prepass seen before ring exit keeps the chain raw");
    }
    assert_eq!(verified.counters.tainted_frames, 0);
}

#[test]
fn rr_raw_prepass_without_the_opaque_resolve_taints_as_disobeyed() {
    let mut chain = engaged_chain();
    chain.issue(100, at(1));
    assert_eq!(chain.check_prepass(100), TokenCheck::Match);
    for frame in 101..104 {
        assert!(chain.issue(frame, at(1)).raw);
    }
    assert!(!chain.issue(104, at(1)).raw);
    assert_eq!(chain.reason, Reason::Tainted(Taint::TitleDisobeyed));

    let mut idle = engaged_chain();
    for frame in 100..110 {
        assert!(idle.issue(frame, at(1)).raw, "the control: a token with neither pass seen is not judged");
    }
}

#[test]
fn rr_raw_token_is_found_by_the_value_a_pass_carries_not_by_record_order() {
    let mut chain = engaged_chain();
    let a = chain.issue(62, at(1));
    let b = chain.issue(63, at(1));
    let c = chain.issue(0, at(1));
    assert_eq!(chain.token_of(Some(62)), a);
    assert_eq!(chain.token_of(Some(63)), b);
    assert_eq!(chain.token_of(Some(0)), c);
    assert_eq!(chain.token_of(Some(900)), c, "a value no token has falls back to the latest token");
    assert_eq!(chain.token_of(None), c);
    assert_eq!(chain.counters.token_mismatches, 0, "looking a token up counts nothing");
    assert_eq!(chain.sight(Some(900), Sight::Resolve), Token::STOCK, "an unexplained resolve marks no token");
    assert_eq!(chain.counters.token_mismatches, 1, "and is counted");
}

#[test]
fn rr_raw_refusal_reason_prints_as_one_word() {
    let reason = Reason::Tainted(Taint::Refused("no raw trace matches this frame, depth and jitter"));
    assert_eq!(reason.to_string(), "tainted:no_raw_trace_matches_this_frame__depth_and_jitter");
    assert_eq!(Reason::Tainted(Taint::Unverified).to_string(), "tainted:unverified");
}

#[test]
fn rr_raw_prepass_of_the_frame_before_a_flip_keeps_its_own_decision() {
    let mut chain = armed_chain(false);
    ready_ledger(&mut chain);
    let stock = chain.issue(40, STEADY);
    chain.set_wanted(true).unwrap();
    let raw = chain.issue(41, at(1));
    assert!(raw.raw && !stock.raw);
    assert_eq!(chain.check_prepass(41), TokenCheck::Match);
    assert_eq!(chain.sight(Some(41), Sight::Resolve), raw);
    evaluate(&mut chain, raw);
    assert_eq!(chain.token_of(Some(40)), stock, "a pass of frame 40 recorded after the next hook call keeps the stock decision");
    assert_eq!(chain.check_prepass(40), TokenCheck::Lagged, "and is late, not half raw");
    assert_eq!((chain.counters.tainted_frames, chain.counters.token_mismatches), (0, 0));
    for frame in 42..50 {
        let token = chain.issue(frame, at(1));
        assert!(token.raw, "the flip settles with one lagged prepass");
        chain.sight(Some(frame), Sight::Prepass);
        chain.sight(Some(frame), Sight::Resolve);
        evaluate(&mut chain, token);
    }
    assert!(chain.probe().settled(true));
    assert_eq!(chain.check_prepass(900), TokenCheck::Mismatch, "the negative control: a value no token explains");
    assert_eq!(chain.counters.tainted_frames, 1);
}

#[test]
fn rr_raw_token_stays_stock_until_three_clean_frames_were_seen_in_the_asked_state() {
    let mut chain = confirming_chain();
    let mut raw_at = None;
    for entry in 10..30 {
        let token = clean_frame(&mut chain, entry);
        assert!(chain.asked, "the title is asked for the raw state from the first ready token");
        if token.raw {
            raw_at = Some(entry);
            break;
        }
        assert_eq!(chain.reason, Reason::Confirming);
    }
    assert_eq!(raw_at, Some(10 + CONFIRM_FRAMES + RING as u32 - 1), "three clean frames, each judged when it leaves the ring of four");
    assert_eq!(chain.epoch, 1);

    let mut silent = confirming_chain();
    for entry in 10..40 {
        assert!(!silent.issue(entry, at(u64::from(entry))).raw, "the negative control: asked, nothing observed, never raw");
    }
    assert_eq!(silent.reason, Reason::Confirming);
}

#[test]
fn rr_raw_mixed_frame_restarts_the_confirmation_run() {
    for mixed in [Sight::StockOnly, Sight::SsrVariant, Sight::PartialTrace, Sight::Blocked] {
        let mut chain = confirming_chain();
        clean_frame(&mut chain, 10);
        clean_frame(&mut chain, 11);
        clean_frame(&mut chain, 12);
        chain.sight(Some(12), mixed);
        for entry in 13..(13 + CONFIRM_FRAMES + RING as u32 - 1) {
            assert!(!clean_frame(&mut chain, entry).raw, "{mixed:?} on frame 12 voids the run at entry {entry}");
        }
        assert!(clean_frame(&mut chain, 13 + CONFIRM_FRAMES + RING as u32 - 1).raw);
        assert_eq!(chain.counters.mixed_frames, 1);
    }

    let mut no_prepass = confirming_chain();
    for entry in 10..30 {
        let token = no_prepass.issue(entry, at(u64::from(entry)));
        no_prepass.sight(Some(entry), Sight::Resolve);
        assert!(!token.raw, "a frame whose opaque prepass never showed is the screen-space variant, not a clean frame");
    }
}

#[test]
fn rr_raw_blocked_frames_never_engage_and_stand_down_at_the_limit() {
    let mut chain = confirming_chain();
    for entry in 0..MIXED_LIMIT + RING as u32 {
        assert!(!chain.issue(entry, at(u64::from(entry))).raw, "entry {entry}");
        chain.sight(Some(entry), Sight::Prepass);
        chain.sight(Some(entry), Sight::Resolve);
        chain.sight(Some(entry), Sight::Blocked);
    }
    assert_eq!(chain.counters.mixed_frames, u64::from(MIXED_LIMIT));
    assert!(!chain.issue(1000, at(1000)).raw);
    assert_eq!(chain.reason.to_string(), "not_ready:unconfirmed");
    assert!(!chain.asked, "the title is no longer held in the raw state");
    assert_eq!(chain.counters.tainted_frames, 0);

    assert!(chain.set_wanted(true).is_ok());
    chain.issue(1001, at(1001));
    assert!(chain.asked, "asking for rr_raw again retries");

    let mut valued = confirming_chain();
    let engaged = (0..MIXED_LIMIT + RING as u32).any(|entry| clean_frame(&mut valued, entry).raw);
    assert!(engaged, "positive control: the same frames without the blocked sight engage");
}

#[test]
fn rr_raw_three_short_raw_runs_stand_down_instead_of_tainting_forever() {
    let run = |raw_tokens: u32, falls: u32| {
        let mut chain = engaged_chain();
        let (mut entry, mut present) = (2, 10);
        for _ in 0..falls {
            for _ in 1..raw_tokens {
                assert!(chain.issue(entry, at(present)).raw);
                entry += 1;
                present += 1;
            }
            assert!(chain.taint(Taint::Refused("no rays")));
            assert!(!chain.issue(entry, at(present)).raw);
            present += DWELL_PRESENTS;
            chain.issue(entry + 1, at(present));
            entry += 2;
            present += 1;
        }
        chain
    };
    let short = run(1, SHORT_FALLS);
    assert!(!short.current.raw);
    assert_eq!(short.reason.to_string(), "not_ready:refusing:no_rays");
    assert!(!short.asked);
    assert_eq!(short.counters.falls, u64::from(SHORT_FALLS));

    let almost = run(1, SHORT_FALLS - 1);
    assert!(almost.current.raw, "one fall fewer returns to raw after the dwell");

    let long = run(SETTLE_TOKENS, SHORT_FALLS + 2);
    assert!(long.current.raw, "positive control: falls after settled raw runs keep returning");
}

#[test]
fn rr_raw_frame_numbers_do_not_wrap_with_the_serial() {
    let mut chain = armed_chain(false);
    chain.serial = u16::MAX - 1;
    let tokens = [1, 2, 3].map(|entry| chain.issue(entry, STEADY));
    assert_eq!(tokens.map(|token| token.serial), [u16::MAX, 0, 1]);
    assert_eq!(tokens.map(|token| chain.frame_of(token)), [1, 2, 3]);
}

#[test]
fn rr_raw_frames_of_an_older_epoch_do_not_confirm_the_new_one() {
    let mut chain = confirming_chain();
    clean_frame(&mut chain, 10);
    clean_frame(&mut chain, 11);
    clean_frame(&mut chain, 12);
    chain.set_wanted(false).unwrap();
    assert!(!chain.issue(13, at(13)).raw);
    assert!(!chain.asked);
    chain.set_wanted(true).unwrap();
    let mut raw_at = None;
    for entry in 14..40 {
        if clean_frame(&mut chain, entry).raw {
            raw_at = Some(entry);
            break;
        }
    }
    assert_eq!(chain.epoch, 3);
    assert_eq!(raw_at, Some(14 + CONFIRM_FRAMES + RING as u32 - 1), "only frames issued after the last change count");
}

#[test]
fn rr_raw_stock_only_program_on_a_raw_frame_taints_it_at_once() {
    let mut chain = engaged_chain();
    let token = chain.issue(50, at(1));
    assert_eq!(chain.sight(Some(50), Sight::StockOnly), token);
    assert!(chain.seen[usize::from(token.serial) % RING].stock_only);
    for entry in 51..54 {
        chain.issue(entry, at(1));
    }
    assert!(!chain.issue(54, at(1)).raw, "judged as disobeyed when it leaves the ring");
    assert_eq!(chain.reason, Reason::Tainted(Taint::TitleDisobeyed));
}

#[test]
fn rr_raw_compute_form_frame_is_counted_and_not_disobeyed() {
    let mut chain = engaged_chain();
    let token = chain.issue(50, at(1));
    for sight in [Sight::Prepass, Sight::Resolve, Sight::ComputeForm] {
        assert_eq!(chain.sight(Some(50), sight), token);
    }
    evaluate(&mut chain, token);
    let raw_token = chain.issue(51, at(1));
    for sight in [Sight::Prepass, Sight::Resolve] {
        chain.sight(Some(51), sight);
    }
    evaluate(&mut chain, raw_token);
    for entry in 52..55 {
        clean_frame(&mut chain, entry);
    }
    assert!(chain.current.raw, "frame 50 left the ring raw");
    assert_eq!((chain.counters.compute_form_frames, chain.counters.mixed_frames), (1, 0));
    assert!(raw_token.raw);
    let mut control = engaged_chain();
    control.issue(50, at(1));
    for sight in [Sight::Prepass, Sight::Resolve, Sight::StockOnly] {
        control.sight(Some(50), sight);
    }
    for entry in 51..55 {
        clean_frame(&mut control, entry);
    }
    assert_eq!(control.reason, Reason::Tainted(Taint::TitleDisobeyed), "the same program listed stock-only taints the frame");
    assert_eq!(control.counters.compute_form_frames, 0);
}

#[test]
fn rr_raw_stock_only_list_is_data_amended_without_a_code_change() {
    assert_eq!(role_in(COMPUTE_TRACE, &STOCK_ONLY), Some(Role::ComputeTrace));
    assert_eq!(role_in(SPATIAL_FILTER, &STOCK_ONLY), Some(Role::ComputeForm));
    assert_eq!(role_in(0x7188_3e40_620a_567a, &STOCK_ONLY), Some(Role::StockOnly));
    assert_eq!(role_in(SSR_VARIANT, &STOCK_ONLY), Some(Role::SsrVariant));
    assert_eq!(role_in(OPAQUE, &STOCK_ONLY), Some(Role::Prepass));
    assert_eq!(role_in(RESOLVE, &STOCK_ONLY), Some(Role::Resolve));
    assert_eq!(role_in(WATER_RESOLVE, &STOCK_ONLY), Some(Role::Water));
    assert_eq!(role_in(ALPHA_RESOLVE, &STOCK_ONLY), Some(Role::Alpha));
    assert_eq!(role_in(WATER, &STOCK_ONLY), Some(Role::Sibling));
    assert_eq!(role_in(0x5701_473f_4641_b30f, &STOCK_ONLY), None);
    let amended = amend_stock_only(&STOCK_ONLY, "+63381c3250b287fa, ff6fdf23ce0b9048,-71883e40620a567a").unwrap();
    assert_eq!(role_in(COMPUTE_TRACE, &amended), Some(Role::StockOnly));
    assert_eq!(role_in(SPATIAL_FILTER, &amended), Some(Role::StockOnly));
    assert_eq!(role_in(0x7188_3e40_620a_567a, &amended), None);
    assert_eq!(amended.len(), STOCK_ONLY.len() + 1);
    assert_eq!(amend_stock_only(&STOCK_ONLY, "").unwrap(), STOCK_ONLY);
    assert_eq!(amend_stock_only(&STOCK_ONLY, "+63381c32"), Err("63381c32".to_owned()));
    assert!(amend_stock_only(&STOCK_ONLY, "zz381c3250b287fa").is_err());
    assert_eq!(
        stock_only_line(&[COMPUTE_TRACE, SPATIAL_FILTER]),
        "LARP_RR_RAW_STOCK_ONLY n=2 list=63381c3250b287fa,ff6fdf23ce0b9048"
    );
}

#[test]
fn rr_raw_repeated_hook_entry_judges_no_frame_still_in_the_ring() {
    let mut chain = engaged_chain();
    let first = chain.issue(100, at(1));
    chain.sight(Some(100), Sight::Resolve);
    for frame in 101..104 {
        chain.issue(frame, at(1));
    }
    for _ in 0..5 {
        assert!(chain.issue(103, at(1)).raw, "the same entry again issues no token, so nothing leaves the ring");
    }
    assert!(!chain.seen[usize::from(first.serial) % RING].judged);
    assert!(!chain.issue(104, at(1)).raw);
}

#[test]
fn rr_raw_fault_parses_its_four_forms_and_refuses_only_the_named_sibling() {
    assert_eq!(parse_fault("energy"), Some(Fault::Energy));
    assert_eq!(parse_fault("tint"), Some(Fault::Tint));
    assert_eq!(parse_fault(" stamp\n"), Some(Fault::Stamp));
    let opaque = parse_fault("sibling:fd8393c7");
    assert_eq!(opaque, Some(Fault::Sibling { prefix: 0xfd83_93c7, digits: 8 }));
    for bad in ["", "sibling:", "sibling:xyz", "sibling:+1", "sibling:00000000000000000", "cut", "Energy"] {
        assert_eq!(parse_fault(bad), None, "{bad:?}");
    }
    assert_eq!(faulted(opaque, OPAQUE, Ok(())), Err(Refusal::Fault));
    assert_eq!(faulted(opaque, WATER, Ok(())), Ok(()), "the negative control: another program is left alone");
    assert_eq!(faulted(parse_fault("sibling:fd8393c7f4e0e3da"), OPAQUE, Ok(())), Err(Refusal::Fault));
    assert_eq!(faulted(Some(Fault::Energy), OPAQUE, Ok(())), Ok(()));
    assert_eq!(faulted(None, OPAQUE, Err(Refusal::NoDxil)), Err(Refusal::NoDxil));

    let mut chain = armed_chain(true);
    ready_ledger(&mut chain);
    chain.ledger.sibling(OPAQUE, 0, DEFAULT_KEEP, faulted(opaque, OPAQUE, Ok(())));
    assert!(!chain.issue(1, STEADY).raw);
    assert_eq!(chain.reason.to_string(), "not_ready:sibling:fd8393c7f4e0e3da:fault");
}

#[test]
fn rr_raw_prepass_check_matches_lags_and_taints_on_mismatch() {
    let mut chain = engaged_chain();
    chain.issue(2, at(1));
    assert_eq!(chain.check_prepass(2), TokenCheck::Match);
    assert_eq!(chain.check_prepass(1), TokenCheck::Lagged);
    assert_eq!(chain.counters.token_lags, 1);
    assert_eq!(chain.counters.tainted_frames, 0);

    assert_eq!(chain.check_prepass(40), TokenCheck::Mismatch);
    assert_eq!(chain.counters.token_mismatches, 1);
    assert_eq!(chain.counters.tainted_frames, 1);
    assert!(chain.begin_eval(chain.current).reset, "a tainted frame resets RR on the next evaluate");
    assert!(!chain.issue(3, at(2)).raw);
    assert_eq!(chain.reason, Reason::Tainted(Taint::TokenMismatch));

    let mut stock_then_raw = armed_chain(false);
    ready_ledger(&mut stock_then_raw);
    stock_then_raw.issue(1, STEADY);
    stock_then_raw.set_wanted(true).unwrap();
    stock_then_raw.issue(2, at(1));
    assert_eq!(stock_then_raw.check_prepass(1), TokenCheck::Lagged, "the stock frame's own prepass recorded under a raw token belongs to the stock frame");
    assert_eq!(stock_then_raw.counters.tainted_frames, 0);

    let mut unissued = armed_chain(true);
    assert_eq!(unissued.check_prepass(5), TokenCheck::Match, "before the first token every frame is stock and nothing is compared");
    assert_eq!(unissued.counters.token_mismatches, 0);
}

#[test]
fn rr_raw_taint_is_counted_once_per_frame_and_ignored_on_stock_frames() {
    let mut chain = engaged_chain();
    assert!(chain.taint(Taint::TitleDisobeyed));
    assert!(chain.taint(Taint::Stamp));
    assert_eq!(chain.counters.tainted_frames, 1);
    assert!(!chain.issue(2, at(1)).raw);
    assert_eq!(chain.reason, Reason::Tainted(Taint::TitleDisobeyed));
    assert!(!chain.taint(Taint::Binding), "a stock frame has nothing raw to taint");
    assert_eq!(chain.counters.tainted_frames, 1);
    assert_eq!(chain.falls, vec![(Reason::Tainted(Taint::TitleDisobeyed), 1)]);
}

#[test]
fn rr_raw_dwell_holds_stock_for_120_presents_after_an_automatic_fall() {
    let mut chain = engaged_chain();
    assert!(!chain.issue(2, Inputs { rr_denoising: false, ..at(100) }).raw);
    for present in 101..100 + DWELL_PRESENTS {
        assert!(!chain.issue(3, at(present)).raw, "present {present}");
        assert_eq!(chain.reason, Reason::Dwell);
    }
    assert!(chain.issue(4, at(100 + DWELL_PRESENTS)).raw);
    assert_eq!(chain.counters.falls, 1);
    assert_eq!(chain.counters.transitions, 2);
}

fn transitions_while_rr_flaps(chain: &mut Chain) -> Vec<u64> {
    let mut transitions = Vec::new();
    let mut was = chain.current.raw;
    let mut note = |present: u64, raw: bool, transitions: &mut Vec<u64>| {
        if raw != was {
            transitions.push(present);
            was = raw;
        }
    };
    for present in 1..200u64 {
        let raw = chain.issue(present as u32, at(present)).raw;
        note(present, raw, &mut transitions);
    }
    for present in 200..800u64 {
        let rr_denoising = (present / 5) % 2 == 1;
        let raw = chain.issue(present as u32, Inputs { rr_denoising, ..at(present) }).raw;
        note(present, raw, &mut transitions);
    }
    for present in 800..1200u64 {
        let raw = chain.issue(present as u32, at(present)).raw;
        note(present, raw, &mut transitions);
    }
    transitions
}

#[test]
fn rr_raw_flapping_rr_gives_at_most_one_transition_per_120_presents() {
    let mut chain = engaged_chain();
    let transitions = transitions_while_rr_flaps(&mut chain);
    assert_eq!(transitions.first(), Some(&200), "the chain falls on the first frame RR is not denoising");
    for pair in transitions.windows(2) {
        assert!(pair[1] - pair[0] >= DWELL_PRESENTS, "transitions at presents {} and {}", pair[0], pair[1]);
    }
    assert_eq!(transitions, vec![200, 794 + DWELL_PRESENTS], "one fall, one return 120 presents after RR was last off");
    assert!(chain.current.raw);
}

#[test]
fn rr_raw_requested_transitions_skip_the_dwell() {
    let mut chain = engaged_chain();
    chain.issue(2, Inputs { rr_denoising: false, ..at(10) });
    assert!(!chain.issue(3, at(11)).raw);
    chain.set_wanted(false).unwrap();
    assert!(!chain.issue(4, at(12)).raw);
    assert_eq!(chain.reason, Reason::NotWanted);
    chain.set_wanted(true).unwrap();
    assert!(chain.issue(5, at(13)).raw, "a requested return does not wait out the dwell");
    chain.set_wanted(false).unwrap();
    assert!(!chain.issue(6, at(14)).raw);
    assert_eq!(chain.counters.falls, 1, "a requested stand-down is not a fall");
}

#[test]
fn rr_raw_rr_broken_latches_for_the_boot() {
    let mut chain = engaged_chain();
    assert!(!chain.issue(2, Inputs { rr_broken: true, ..at(1) }).raw);
    for present in 2..2000u64 {
        assert!(!chain.issue(present as u32, at(present)).raw, "present {present}");
        assert_eq!(chain.reason, Reason::RrBroken);
    }
    chain.set_wanted(false).unwrap();
    chain.set_wanted(true).unwrap();
    assert!(!chain.issue(1, at(3000)).raw, "a request does not clear the latch");
}

#[test]
fn rr_raw_refused_evaluate_stands_down_from_the_next_token() {
    let mut chain = engaged_chain();
    assert_eq!(chain.begin_eval(chain.current), Eval { raw: true, reset: false });
    assert!(chain.evaluated(Some(true)));
    assert!(chain.issue(2, at(1)).raw);

    assert!(chain.begin_eval(chain.current).raw);
    assert!(chain.evaluated(Some(false)), "a genuine refusal counts toward the RR fallback run");
    assert_eq!(chain.counters.raw_frames_without_rr, 1);
    assert!(!chain.issue(3, at(2)).raw);
    assert_eq!(chain.reason, Reason::RrRefused);
    assert!(!chain.issue(4, at(3)).raw);
    assert_eq!(chain.reason, Reason::Dwell);
    assert!(chain.issue(5, at(2 + DWELL_PRESENTS)).raw);

    chain.begin_eval(chain.current);
    chain.evaluated(None);
    assert_eq!(chain.counters.raw_frames_without_rr, 1, "an evaluate that ran nothing showed no raw colour through SR");
    assert!(!chain.issue(6, at(3 + DWELL_PRESENTS)).raw);
}

#[test]
fn rr_raw_evaluate_runs_under_the_token_its_resolve_consumed() {
    let mut chain = engaged_chain();
    let first = chain.current;
    chain.set_wanted(false).unwrap();
    assert!(!chain.issue(2, at(1)).raw);
    assert_eq!(chain.begin_eval(first), Eval { raw: true, reset: true }, "frame 1 is evaluated after token 2 exists");
    assert_eq!(chain.shown, Some((true, Reason::None)));
    assert!(!chain.evaluated(Some(true)));
    assert!(chain.seen[usize::from(first.serial) % RING].evaluated);

    assert!(!chain.begin_eval(chain.current).raw, "the control: the stock frame after it is evaluated as stock");
    assert_eq!(chain.shown, Some((false, Reason::NotWanted)));
    chain.evaluated(Some(true));
    for entry in 3..=5 {
        chain.issue(entry, at(u64::from(entry)));
    }
    assert!(!chain.begin_eval(first).raw, "a token that left the ring explains no evaluate");
}

#[test]
fn rr_raw_token_retired_without_an_evaluate_report_is_tainted_unevaluated() {
    let run = |report: bool| {
        let mut chain = engaged_chain();
        for entry in 1..=4 {
            let token = if entry == 1 { chain.current } else { chain.issue(entry, at(u64::from(entry))) };
            assert!(token.raw, "entry {entry}");
            chain.sight(Some(entry), Sight::Prepass);
            chain.sight(Some(entry), Sight::Resolve);
            if report || entry != 1 {
                assert!(chain.begin_eval(token).raw);
                chain.evaluated(Some(true));
            }
        }
        let raw = chain.issue(5, at(5)).raw;
        (chain.judged, raw, chain.reason)
    };
    assert_eq!(run(false), (Some(Taint::Unevaluated), false, Reason::Tainted(Taint::Unevaluated)));
    assert_eq!(run(true), (None, true, Reason::None), "the control: the same frames with the report stay raw");
    assert_eq!(Reason::Tainted(Taint::Unevaluated).to_string(), "tainted:unevaluated");
}

#[test]
fn rr_raw_every_evaluate_outcome_but_a_reconstruction_stands_a_raw_token_down_and_shown_colour_is_counted() {
    #[derive(Clone, Copy, Debug)]
    enum Exit {
        Reconstructed,
        SuperResolution,
        Nothing,
        OtherUpscaler,
    }
    let run = |chain: &mut Chain, exit: Exit| {
        let token = chain.current;
        match exit {
            Exit::OtherUpscaler => chain.other_upscaler_ran(token),
            Exit::Reconstructed | Exit::SuperResolution | Exit::Nothing => {
                chain.begin_eval(token);
                chain.evaluated(match exit {
                    Exit::Reconstructed => Some(true),
                    Exit::SuperResolution => Some(false),
                    _ => None,
                });
            }
        }
    };
    for (exit, stays_raw, counted) in [
        (Exit::Reconstructed, true, 0),
        (Exit::SuperResolution, false, 1),
        (Exit::Nothing, false, 0),
        (Exit::OtherUpscaler, false, 1),
    ] {
        let mut chain = engaged_chain();
        run(&mut chain, exit);
        assert_eq!(chain.counters.raw_frames_without_rr, counted, "{exit:?}: raw colour shown without RR");
        assert_eq!(chain.issue(2, at(1)).raw, stays_raw, "{exit:?}");
        assert_eq!(chain.reason == Reason::RrRefused, !stays_raw, "{exit:?}");
        assert_eq!(chain.reset_pending || chain.reset_in_eval, !stays_raw, "{exit:?}: the next evaluate owes a reset");

        let mut stock = armed_chain(false);
        ready_ledger(&mut stock);
        stock.issue(1, STEADY);
        run(&mut stock, exit);
        assert_eq!(stock.counters.raw_frames_without_rr, 0, "{exit:?}: the control, a stock token counts nothing");
        stock.issue(2, at(1));
        assert_eq!(stock.reason, Reason::NotWanted, "{exit:?}: and nothing stands down");
    }
}

#[test]
fn rr_raw_colour_through_another_upscaler_is_counted_and_stands_down() {
    let mut chain = engaged_chain();
    let raw = chain.current;
    chain.other_upscaler_ran(raw);
    assert_eq!(chain.counters.raw_frames_without_rr, 1);
    assert_eq!(chain.shown, Some((true, Reason::None)), "the row says the colour of that frame was raw");
    assert!(!chain.issue(2, at(1)).raw);
    assert_eq!(chain.reason, Reason::RrRefused);

    let mut control = armed_chain(false);
    ready_ledger(&mut control);
    let stock = control.issue(1, STEADY);
    control.other_upscaler_ran(stock);
    assert_eq!(control.counters.raw_frames_without_rr, 0, "the control: a stock frame through another upscaler counts nothing");
    assert_eq!(control.shown, Some((false, Reason::NotWanted)));
}

#[test]
fn rr_raw_own_reset_survives_an_evaluate_that_ran_nothing() {
    let mut chain = armed_chain(false);
    ready_ledger(&mut chain);
    chain.issue(1, STEADY);
    chain.set_wanted(true).unwrap();
    chain.issue(2, at(1));
    assert!(chain.begin_eval(chain.current).reset);
    assert!(!chain.evaluated(None));
    assert_eq!(chain.counters.own_resets, 0);
    assert!(chain.begin_eval(chain.current).reset, "the reset is asked again until an evaluate carries it");
    assert!(chain.begin_eval(chain.current).reset, "a dispatch that never reported keeps the reset owed");
    assert!(!chain.evaluated(Some(true)));
    assert_eq!(chain.counters.own_resets, 1);
    assert!(!chain.begin_eval(chain.current).reset);
}

#[test]
fn rr_raw_own_reset_is_not_counted_as_an_rr_fallback() {
    let mut chain = armed_chain(false);
    ready_ledger(&mut chain);
    chain.issue(1, STEADY);
    assert_eq!(chain.begin_eval(chain.current), Eval { raw: false, reset: false });
    assert!(chain.evaluated(Some(false)), "with no reset of our own the fallback counts");

    chain.set_wanted(true).unwrap();
    assert!(chain.issue(2, at(1)).raw);
    assert_eq!(chain.begin_eval(chain.current), Eval { raw: true, reset: true });
    assert!(!chain.evaluated(Some(false)), "the evaluate that carries our reset is excluded");
    assert_eq!(chain.counters.own_resets, 1);

    chain.issue(3, at(2));
    let eval = chain.begin_eval(chain.current);
    assert!(eval.reset, "standing down is a transition and resets once more");
    assert!(!chain.evaluated(Some(false)));
    chain.issue(4, at(3));
    assert_eq!(chain.begin_eval(chain.current), Eval { raw: false, reset: false });
    assert!(chain.evaluated(Some(false)), "later fallbacks count again");
}

#[test]
fn rr_raw_settles_after_eight_clean_tokens_in_the_asked_state() {
    let mut chain = armed_chain(false);
    ready_ledger(&mut chain);
    chain.issue(0, STEADY);
    chain.set_wanted(true).unwrap();
    for frame in 1..SETTLE_TOKENS {
        chain.issue(frame, at(u64::from(frame)));
        assert!(chain.probe().engaged);
        assert!(!chain.probe().settled(true), "token {frame}");
    }
    chain.issue(SETTLE_TOKENS, at(u64::from(SETTLE_TOKENS)));
    assert!(chain.probe().settled(true));
    assert!(!chain.probe().settled(false));

    chain.taint(Taint::Stamp);
    assert!(!chain.probe().settled(true), "a tainted frame restarts the count");
}

#[test]
fn rr_raw_requests_fail_closed_on_an_unarmed_boot() {
    let mut chain = Chain::new();
    chain.diagnostics = true;
    assert!(chain.set_wanted(true).is_err());
    for request in [
        Request { wanted: Some(true), ..Request::default() },
        keep_request(0x244),
        Request { guides: Some(true), ..Request::default() },
    ] {
        assert_eq!(chain.stage(request), Err(StageRefusal::NotArmed));
    }
    assert!(!chain.wanted);
    assert_eq!((chain.knobs, chain.keep_asked, chain.staged), (Knobs::BOOT, None, None));
    assert!(!Probe::UNARMED.settled(false), "an unarmed boot never settles an rr_raw request, even for 0");
}

fn keep_request(mask: u16) -> Request {
    Request { keep: Some(mask), ..Request::default() }
}

#[test]
fn rr_raw_staged_request_takes_effect_whole_at_the_next_distinct_title_frame() {
    let mut chain = armed_chain(false);
    chain.diagnostics = true;
    ready_ledger(&mut chain);
    let first = chain.issue(1, STEADY);
    chain.stage(Request { wanted: Some(true), keep: Some(0x244), guides: Some(false), specmv: Some(true) }).unwrap();
    assert_eq!(chain.keep_asked, Some(0x244), "the cull program of the new mask is prepared from now on");
    assert_eq!((chain.wanted, chain.knobs), (false, Knobs::BOOT), "nothing of a staged request is in effect");
    assert_eq!(chain.issue(1, at(1)), first, "a repeat of the same title frame publishes nothing");
    assert_eq!((chain.wanted, chain.knobs, chain.asked), (false, Knobs::BOOT, false));
    assert!(chain.probe().staged && !chain.probe().settled(false), "a request that is not published is not settled");

    chain.issue(2, at(2));
    assert_eq!((chain.wanted, chain.knobs), (false, Knobs::BOOT), "the whole request waits for the cull program of its mask");
    chain.ledger.sibling(CULL, 0x244, DEFAULT_KEEP, Ok(()));
    assert_eq!(chain.issue(2, at(3)).knobs, Knobs::BOOT, "still the same title frame");
    let published = chain.issue(3, at(4));
    let knobs = Knobs { keep: 0x244, guides: false, specmv: true };
    assert_eq!((chain.wanted, chain.knobs, chain.asked), (true, knobs, true), "every setting lands in one title frame");
    assert_eq!((published.knobs, published.raw, chain.staged, chain.keep_asked), (knobs, true, None, None));
    assert!(chain.begin_eval(published).reset, "the frame that publishes the request carries its reset");

    let mut direct = armed_chain(false);
    ready_ledger(&mut direct);
    direct.issue(1, STEADY);
    direct.set_wanted(true).unwrap();
    direct.issue(1, at(1));
    assert!(direct.asked, "the control: a setting written past the stage changes the decision inside the title frame");

    let mut refused = armed_chain(false);
    refused.diagnostics = true;
    ready_ledger(&mut refused);
    refused.issue(1, STEADY);
    refused.stage(Request { wanted: Some(true), keep: Some(0x744), ..Request::default() }).unwrap();
    refused.ledger.sibling(CULL, 0x744, DEFAULT_KEEP, Err(Refusal::PsoRefused));
    refused.issue(2, at(1));
    assert_eq!(
        (refused.wanted, refused.staged, refused.probe().keep_refused),
        (false, None, Some((0x744, Refusal::PsoRefused))),
        "a refused mask drops the whole request"
    );
}

#[test]
fn rr_raw_request_is_refused_whole_by_an_unarmed_boot_its_title_mode_and_its_build() {
    let on = Request { wanted: Some(true), ..Request::default() };
    let off = Request { wanted: Some(false), ..Request::default() };
    let boot = |title| Probe { armed: true, title, diagnostics: false, ..Probe::UNARMED };
    assert_eq!(Probe::UNARMED.refusal(off), Some(StageRefusal::NotArmed));
    assert_eq!((boot(TitleMode::Hooks).refusal(on), boot(TitleMode::Hooks).refusal(off)), (None, None), "the control: a hooked boot takes both");
    assert_eq!((boot(TitleMode::Full).refusal(on), boot(TitleMode::Full).refusal(off)), (Some(StageRefusal::TitleFull), None));
    assert_eq!(
        (boot(TitleMode::Beer).refusal(on), boot(TitleMode::Beer).refusal(off)),
        (Some(StageRefusal::TitleBeer), Some(StageRefusal::TitleBeer)),
        "refused in both directions"
    );
    assert_eq!(boot(TitleMode::Beer).refusal(keep_request(DEFAULT_KEEP)), None);
    assert_eq!(boot(TitleMode::Hooks).refusal(keep_request(0x244)), Some(StageRefusal::Diagnostics));
    assert_eq!(Probe { diagnostics: true, ..boot(TitleMode::Hooks) }.refusal(keep_request(0x244)), None);
    assert_eq!(
        [StageRefusal::NotArmed, StageRefusal::Diagnostics, StageRefusal::TitleFull, StageRefusal::TitleBeer].map(|refusal| refusal.to_string()),
        ["not_armed", "diagnostics", "title_full", "title_beer"]
    );

    for title in [TitleMode::Full, TitleMode::Beer] {
        let mut chain = armed_chain(false);
        chain.title = title;
        assert!(chain.stage(on).is_err(), "{title}");
        assert_eq!((chain.staged, chain.wanted), (None, false), "{title}: a refused request stages nothing");
    }
}

#[test]
fn rr_raw_keep_change_waits_for_its_cull_program() {
    let mut chain = engaged_chain();
    chain.diagnostics = true;
    chain.stage(keep_request(0x244)).unwrap();
    let token = chain.issue(2, at(1));
    assert!(token.raw);
    assert_eq!(token.knobs.keep, DEFAULT_KEEP, "the old mask stays until the new cull program exists");

    chain.ledger.sibling(CULL, 0x244, DEFAULT_KEEP, Ok(()));
    let token = chain.issue(3, at(2));
    assert!(token.raw);
    assert_eq!(token.knobs.keep, 0x244);
    assert!(chain.begin_eval(chain.current).reset, "a mask change resets RR");

    chain.stage(keep_request(0x744)).unwrap();
    chain.ledger.sibling(CULL, 0x744, DEFAULT_KEEP, Err(Refusal::PsoRefused));
    let token = chain.issue(4, at(3));
    assert!(token.raw, "a refused extra mask does not end raw");
    assert_eq!(token.knobs.keep, 0x244);
    assert_eq!(chain.probe().keep_refused, Some((0x744, Refusal::PsoRefused)));
}

#[test]
fn rr_raw_arm_report_is_complete_only_with_the_hooks_its_title_mode_places() {
    let report = |title, hooks| ArmReport { sites: ArmReport::ALL_SITES, hooks, title, reason: "ok" };
    for title in [TitleMode::Hooks, TitleMode::Full] {
        assert!(report(title, 0b11).complete(), "{title}");
        for hooks in [0b00, 0b01, 0b10] {
            assert!(!report(title, hooks).complete(), "{title} without both hook bits ({hooks:02b})");
        }
    }
    assert!(report(TitleMode::Beer, 0).complete());
    for hooks in [0b01, 0b10, 0b11] {
        assert!(!report(TitleMode::Beer, hooks).complete(), "beer with a hook bit set ({hooks:02b})");
    }
    for title in TitleMode::ALL {
        let missing = ArmReport { sites: 0b101_1111, ..report(title, title.hooks()) };
        assert!(!missing.complete(), "{title} with a site that did not match");
        let kept = ArmReport::from_bits(report(title, title.hooks()).bits());
        assert_eq!((kept.title, kept.hooks, kept.sites), (title, title.hooks(), ArmReport::ALL_SITES));
    }
    assert_eq!(TitleMode::ALL.map(|title| title.to_string()), ["hooks", "full", "beer"]);
}

#[test]
fn rr_raw_arm_and_sibling_lines_keep_their_field_names() {
    let report = ArmReport { sites: 0x7f, hooks: 0b11, title: TitleMode::Hooks, reason: "ok" };
    assert_eq!(
        arm_line(true, report, 0, 4, "ok"),
        "LARP_RR_RAW_ARM ok=1 sites=1111111 hooks=11 title=hooks siblings=0/5 host_pso=4/4 reason=ok"
    );
    let failed = ArmReport { sites: 0b101_1111, hooks: 0, title: TitleMode::Beer, reason: "site 6 bytes differ" };
    assert_eq!(
        arm_line(false, failed, 0, 0, failed.reason),
        "LARP_RR_RAW_ARM ok=0 sites=1011111 hooks=00 title=beer siblings=0/5 host_pso=0/4 reason=site_6_bytes_differ"
    );
    assert!(!failed.complete());
    assert_eq!(sibling_line(OPAQUE, 0, Ok(())), "LARP_RR_RAW_SIBLING hash=fd8393c7f4e0e3da result=ok");
    assert_eq!(
        sibling_line(CULL, 0x444, Err(Refusal::Abi("user_data"))),
        "LARP_RR_RAW_SIBLING hash=03e3e26783a5799b keep=444 result=abi:user_data"
    );
    for (refusal, text) in [
        (Refusal::CachedOnly, "cached_only"),
        (Refusal::NoDxil, "no_dxil"),
        (Refusal::PsoRefused, "pso_refused"),
        (Refusal::SameAsStock, "same_as_stock"),
    ] {
        assert_eq!(refusal.to_string(), text);
    }
}

struct Title {
    chain: Chain,
    rays: PerToken<u32>,
    newest_only: Option<(u16, u32)>,
    lost_by_newest_only: u32,
    rays_missing: u32,
}

impl Title {
    fn engaged() -> Self {
        Self { chain: engaged_chain(), rays: PerToken::new(), newest_only: None, lost_by_newest_only: 0, rays_missing: 0 }
    }

    fn issue(&mut self, entry: u32) -> Token {
        self.chain.issue(entry, at(u64::from(entry)))
    }

    fn dither(&mut self, value: Option<u32>) -> Token {
        let token = self.chain.bind_dither(value);
        if token.raw {
            self.chain.bound(MATERIAL, token);
        }
        token
    }

    fn prepass(&mut self, entry: u32) -> Token {
        let token = self.chain.bind(OPAQUE, entry);
        if token.raw {
            self.chain.bound(OPAQUE, token);
        }
        if token.issued {
            self.rays.put(token, entry);
            self.newest_only = Some((token.serial, entry));
        }
        token
    }

    fn resolve(&mut self, entry: u32) -> Eval {
        let token = self.chain.resolved(entry, true);
        if self.rays.get(token) != Some(&entry) {
            self.rays_missing += 1;
        }
        if self.newest_only != Some((token.serial, entry)) {
            self.lost_by_newest_only += 1;
        }
        let consumed = self.chain.consumed.take().unwrap_or(Token::STOCK);
        let eval = self.chain.begin_eval(consumed);
        self.chain.evaluated(Some(true));
        eval
    }

    fn masks_of(&self, entry: u32) -> (u8, u8) {
        let seen = self.chain.seen[self.chain.slot_of(entry).expect("in the ring")];
        (seen.programs, seen.siblings)
    }

    fn verdict(&self) -> [u64; 6] {
        let counters = &self.chain.counters;
        [
            counters.tainted_frames,
            counters.mixed_frames,
            counters.dither_splits,
            counters.token_mismatches,
            counters.falls,
            u64::from(self.rays_missing),
        ]
    }
}

const CLEAN: [u64; 6] = [0; 6];
const BOTH: u8 = program_bit(OPAQUE) | program_bit(MATERIAL);

#[test]
fn rr_raw_two_prepasses_in_one_present_interval_and_none_in_the_next_stay_clean() {
    let run = |second_prepass: bool| {
        let mut title = Title::engaged();
        title.dither(Some(1));
        title.prepass(1);
        title.issue(2);
        title.dither(Some(2));
        if second_prepass {
            assert!(title.prepass(2).raw);
        }
        assert!(title.resolve(1).raw, "the resolve of frame 1 follows the prepass of frame 2");
        assert!(title.chain.current.raw);
        assert_eq!(title.chain.clock(), Some(2));
        assert!(title.resolve(2).raw, "the next interval holds a resolve and no prepass");
        assert_eq!(title.chain.clock(), Some(3));
        if second_prepass {
            assert_eq!((title.masks_of(1), title.masks_of(2)), ((BOTH, BOTH), (BOTH, BOTH)));
        }
        for entry in 3..=7 {
            title.issue(entry);
            title.dither(Some(entry));
            title.prepass(entry);
            title.resolve(entry);
        }
        (title.verdict(), title.lost_by_newest_only)
    };
    let (verdict, lost_by_newest_only) = run(true);
    assert_eq!(verdict, CLEAN);
    assert_eq!(lost_by_newest_only, 1, "the control: one slot for the newest prepass would have lost the rays of frame 1");
    let (without, _) = run(false);
    assert_eq!((without[0], without[4], without[5]), (1, 1, 1), "the control: frame 2 without its own prepass has no rays, is tainted and falls");
}

#[test]
fn rr_raw_resolve_of_one_frame_before_the_dither_and_prepass_of_the_next_stays_clean() {
    let run = |skipped_resolve: Option<u32>| {
        let mut title = Title::engaged();
        title.dither(Some(1));
        title.prepass(1);
        for entry in 1..=7 {
            if skipped_resolve != Some(entry) {
                assert!(title.resolve(entry).raw || skipped_resolve.is_some(), "frame {entry}");
                assert_eq!(title.chain.clock(), Some(u64::from(entry) + 1));
            }
            title.issue(entry + 1);
            title.dither(Some(entry + 1));
            title.prepass(entry + 1);
            assert_eq!(title.chain.clock(), Some(u64::from(entry) + 1), "the present between prepass and trace of frame {}", entry + 1);
            if skipped_resolve.is_none() {
                assert_eq!(title.masks_of(entry + 1), (BOTH, BOTH));
            }
        }
        title.verdict()
    };
    assert_eq!(run(None), CLEAN);
    let without = run(Some(2));
    assert_eq!((without[0], without[1], without[4]), (1, 1, 1), "the control: a frame whose resolve never ran is mixed, tainted and falls");
}

#[test]
fn rr_raw_prepass_before_the_trace_and_resolve_of_its_own_interval_stays_clean() {
    let run = |stray: Option<u32>| {
        let mut title = Title::engaged();
        for entry in 1..=7 {
            if entry != 1 {
                title.issue(entry);
            }
            title.dither(Some(entry));
            title.prepass(entry);
            if stray == Some(entry) {
                title.chain.bind(OPAQUE, 900);
            }
            assert_eq!(title.chain.clock(), Some(u64::from(entry)), "the trace of frame {entry} is recorded next");
            assert!(title.resolve(entry).raw || stray.is_some());
            assert_eq!(title.chain.clock(), Some(u64::from(entry) + 1));
        }
        title.verdict()
    };
    assert_eq!(run(None), CLEAN);
    let strayed = run(Some(3));
    assert_eq!((strayed[0], strayed[3], strayed[4]), (1, 1, 1), "the control: a prepass value no token explains taints and falls");
}

const RAW_FRAMES: std::ops::RangeInclusive<u32> = 3..=5;

fn transition_run(lead: u32, by_value: bool) -> (Title, [u32; 2], Vec<(u8, u8)>) {
    let mut title = Title { chain: armed_chain(false), ..Title::engaged() };
    ready_ledger(&mut title.chain);
    let mut issued = 0;
    let mut raw_dither_on_stock = [0; 2];
    let mut raw_masks = Vec::new();
    for entry in 1..=8 {
        while issued < entry + lead {
            issued += 1;
            if issued == *RAW_FRAMES.start() {
                title.chain.set_wanted(true).unwrap();
            }
            if issued == *RAW_FRAMES.end() + 1 {
                title.chain.set_wanted(false).unwrap();
            }
            assert_eq!(title.issue(issued).raw, RAW_FRAMES.contains(&issued), "token {issued}");
        }
        let newest_alone = title.chain.current.raw;
        let dither = title.dither(by_value.then_some(entry));
        let frame = title.prepass(entry);
        assert_eq!(frame.raw, RAW_FRAMES.contains(&entry), "frame {entry}");
        raw_dither_on_stock[0] += u32::from(dither.raw && !frame.raw);
        raw_dither_on_stock[1] += u32::from(newest_alone && !frame.raw);
        if frame.raw {
            raw_masks.push(title.masks_of(entry));
        }
        title.resolve(entry);
    }
    (title, raw_dither_on_stock, raw_masks)
}

#[test]
fn rr_raw_guessed_dither_is_raw_only_under_two_raw_tokens_and_never_on_a_stock_frame() {
    let dither = program_bit(MATERIAL);
    for (lead, split_frame, timing) in [(0, 3, [8, 0]), (1, 5, [0, 8])] {
        let (title, raw_dither_on_stock, raw_masks) = transition_run(lead, false);
        let counters = title.chain.counters;
        assert_eq!(raw_dither_on_stock[0], 0, "lead {lead}: no stock frame got the raw dither");
        assert_eq!(
            (counters.dither_transition_splits, counters.dither_splits, counters.falls, counters.tainted_frames),
            (1, 0, 0, 0),
            "lead {lead}: one stock dither on a raw frame per cycle, counted apart and not a fall"
        );
        assert_eq!(title.chain.short_falls, 0, "lead {lead}");
        assert_eq!([counters.dither_lead[1], counters.dither_lead[2]], timing, "lead {lead}: the counters name the timing");
        assert_eq!((counters.dither_keyed, counters.dither_guessed), (0, 8));
        for (entry, (programs, siblings)) in RAW_FRAMES.zip(raw_masks) {
            assert_eq!(programs & dither, dither);
            assert_eq!(siblings & dither == 0, entry == split_frame, "lead {lead}: frame {entry} shows the split in its masks");
        }
        assert_eq!(raw_dither_on_stock[1], lead, "the control: the newest token alone puts a raw dither on a stock frame when the hook leads");
    }
}

#[test]
fn rr_raw_dither_that_reads_its_frame_value_binds_that_token_and_a_wrong_value_is_distrusted() {
    for lead in [0, 1] {
        let (title, raw_dither_on_stock, raw_masks) = transition_run(lead, true);
        assert_eq!(raw_masks, [(BOTH, BOTH); 3]);
        assert_eq!((title.chain.counters.dither_keyed, title.chain.counters.dither_guessed), (8, 0));
        let counters = title.chain.counters;
        assert_eq!(raw_dither_on_stock[0], 0);
        assert_eq!(
            (counters.dither_transition_splits, counters.dither_splits, counters.dither_value_misses, counters.falls),
            (0, 0, 0, 0),
            "lead {lead}: a read value leaves no guess to split"
        );
    }

    let mut stale = Title::engaged();
    for entry in 2..=4 {
        stale.issue(entry);
        let bound = stale.dither(Some(entry - 1));
        assert_eq!(bound.title_frame, if entry == 2 { 1 } else { entry }, "the value of the frame before is believed once");
        stale.prepass(entry);
        stale.resolve(entry);
    }
    assert_eq!(stale.chain.counters.dither_value_misses, 1, "the first disagreement with the prepass ends the trust");
    assert!(stale.chain.dither_by_guess);
    assert_eq!((stale.chain.counters.dither_splits, stale.chain.counters.falls), (0, 0));

    let mut unexplained = Title::engaged();
    unexplained.issue(2);
    assert_eq!(unexplained.dither(Some(900)), unexplained.chain.current, "a value no token explains falls back to the guess");
    unexplained.prepass(2);
    assert_eq!((unexplained.chain.counters.dither_value_misses, unexplained.chain.counters.token_mismatches), (0, 0));
    assert!(!unexplained.chain.dither_by_guess);
}

#[test]
fn rr_raw_dither_lead_counters_say_where_the_newest_token_stood() {
    let mut title = Title::engaged();
    title.issue(2);
    title.dither(None);
    title.prepass(2);
    title.issue(3);
    title.issue(4);
    title.dither(Some(3));
    title.prepass(3);
    title.issue(5);
    title.issue(6);
    title.dither(None);
    title.prepass(4);
    title.dither(None);
    title.issue(7);
    title.prepass(7);
    title.dither(Some(7));
    title.prepass(4);
    let counters = title.chain.counters;
    assert_eq!(counters.dither_lead, [1, 1, 1, 1, 1], "one behind, same, one ahead, two ahead, three ahead");
    assert_eq!((counters.dither_keyed, counters.dither_guessed), (2, 3));
    assert_eq!(counters.dither_value_misses, 1, "the keyed dither of frame 7 before the prepass of frame 4");
    let mut period = (counters, counters);
    period.0.dither_lead[1] = DITHER_PERIOD - 5;
    period.1.dither_lead[1] = DITHER_PERIOD - 4;
    assert!(dither_line(period.0, period.1).unwrap().starts_with("LARP_RR_RAW_DITHER kind=count keyed=2 guessed=3 "));
    period.0.dither_lead[1] += 1;
    period.1.dither_lead[1] += 1;
    assert_eq!(dither_line(period.0, period.1), None, "the control: no line between the periods");
    assert_eq!(dither_line(counters, counters), None);
}

#[test]
fn rr_raw_unreadable_or_unexplained_frame_value_binds_stock_is_counted_and_taints_a_raw_frame() {
    for program in [OPAQUE, WATER, WATER_SSR, CULL] {
        let mut chain = engaged_chain();
        let raw = chain.current;
        assert!(chain.bind_unreadable(program), "{program:016x}: the raw frame is tainted");
        assert_eq!((chain.counters.unreadable_binds, chain.counters.tainted_frames), (1, 1));
        assert_eq!(chain.seen[usize::from(raw.serial) % RING].programs, 0, "nothing is recorded as bound under the token");
        assert!(!chain.issue(2, at(1)).raw);
        assert_eq!(chain.reason, Reason::Tainted(Taint::Binding));

        let mut chain = engaged_chain();
        assert_eq!(chain.bind(program, 900), Token::STOCK, "{program:016x}: a value no token explains");
        assert_eq!((chain.counters.token_mismatches, chain.counters.tainted_frames), (1, 1));
        assert!(!chain.issue(2, at(1)).raw);

        let mut control = engaged_chain();
        assert_eq!(control.bind(program, 1), raw, "the control: the value of the token binds it");
        assert_eq!((control.counters.unreadable_binds, control.counters.token_mismatches, control.counters.tainted_frames), (0, 0, 0));
    }
    let mut stock = armed_chain(false);
    ready_ledger(&mut stock);
    stock.issue(1, STEADY);
    assert!(!stock.bind_unreadable(OPAQUE), "a stock frame is counted and not tainted");
    assert_eq!((stock.counters.unreadable_binds, stock.counters.tainted_frames), (1, 0));
    assert!(stock.seen[1].blocked, "and never counts toward the confirmation run");
    assert!(!stock.bind_unreadable(RESOLVE), "a program outside the five is not a bind");
    assert_eq!(stock.counters.unreadable_binds, 1);
}

/// Waits long for one that finishes: a busy PC may not run the thread for half a second.
fn finishes_while_the_chain_is_held(run: impl FnOnce() + Send + 'static) -> bool {
    finishes_within(std::time::Duration::from_secs(20), run)
}

fn finishes_within(limit: std::time::Duration, run: impl FnOnce() + Send + 'static) -> bool {
    let held = chain();
    let (done, finished) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        run();
        done.send(()).ok();
    });
    let finished = finished.recv_timeout(limit).is_ok();
    drop(held);
    worker.join().unwrap();
    finished
}

#[test]
fn rr_raw_arm_on_an_unset_flag_takes_no_lock_writes_nothing_and_returns_false() {
    let report = ArmReport { sites: ArmReport::ALL_SITES, hooks: ArmReport::ALL_HOOKS, title: TitleMode::Hooks, reason: "ok" };
    assert!(!requested(), "the test process runs with LARP_RR_RAW unset");
    let before = (ARM_BITS.load(Relaxed), ARM_DECIDED.load(Relaxed), ARMED.load(Relaxed));
    assert!(finishes_while_the_chain_is_held(move || assert!(!arm(report))));
    assert!(finishes_while_the_chain_is_held(move || assert!(!arm_when(false, report))));
    assert_eq!((ARM_BITS.load(Relaxed), ARM_DECIDED.load(Relaxed), ARMED.load(Relaxed)), before);
    assert_eq!(before, (0, false, false));
    assert!(!finishes_within(std::time::Duration::from_millis(500), || drop(chain())), "the control: an entry that takes the chain lock waits for it");
}

#[test]
fn rr_raw_dither_bound_under_another_decision_than_its_prepass_is_a_counted_split() {
    let run = |value: Option<u32>, prepass: u32| {
        let mut chain = armed_chain(false);
        ready_ledger(&mut chain);
        let stock = chain.issue(1, STEADY);
        chain.set_wanted(true).unwrap();
        chain.issue(2, at(1));
        let raw = chain.issue(3, at(2));
        assert!(raw.raw && !stock.raw);
        let before = chain.counters;
        let dither = chain.bind_dither(value);
        assert!(dither.raw, "both newest tokens are raw");
        chain.bound(MATERIAL, dither);
        let frame = chain.bind(OPAQUE, prepass);
        let line = dither_line(before, chain.counters);
        let partial = chain.seen[usize::from(frame.serial) % RING].partial;
        let next = chain.issue(4, at(3)).raw;
        (chain.counters.dither_splits, chain.counters.dither_transition_splits, partial, next, chain.reason, line)
    };
    let split = run(None, 1);
    assert_eq!(
        (split.0, split.1, split.2, split.3, split.4),
        (1, 0, true, false, Reason::Tainted(Taint::Split)),
        "a raw dither before the prepass of a stock frame is a split: that frame never counts as clean and the chain stands down"
    );
    assert_eq!(
        split.5.as_deref(),
        Some(
            "LARP_RR_RAW_DITHER kind=split keyed=0 guessed=1 behind1=0 same=0 ahead1=0 ahead2=1 other=0 splits=1 \
             transition_splits=0 value_misses=0"
        )
    );
    let clean = run(None, 3);
    assert_eq!((clean.0, clean.1, clean.2, clean.3, clean.4), (0, 0, false, true, Reason::None), "the control: the prepass of the newest frame");
    assert_eq!(
        clean.5.as_deref(),
        Some(
            "LARP_RR_RAW_DITHER kind=first keyed=0 guessed=1 behind1=0 same=1 ahead1=0 ahead2=0 other=0 splits=0 \
             transition_splits=0 value_misses=0"
        )
    );
    let valued = run(Some(2), 1);
    assert_eq!((valued.0, valued.2, valued.3), (1, true, false), "a read value that the prepass contradicts across decisions is the same split");
    assert_eq!(Reason::Tainted(Taint::Split).to_string(), "tainted:split");
}

#[test]
fn rr_raw_row_masks_are_those_of_the_token_the_present_shows() {
    let mut chain = engaged_chain();
    let first = chain.current;
    for (program, sibling) in [(OPAQUE, true), (CULL, true), (WATER_SSR, false)] {
        assert_eq!(chain.bind(program, 1), first);
        if sibling {
            chain.bound(program, first);
        }
    }
    chain.resolved(1, true);
    let consumed = chain.consumed.take().unwrap();
    assert!(chain.begin_eval(consumed).raw);
    chain.evaluated(Some(true));
    let seen = program_bit(OPAQUE) | program_bit(CULL) | program_bit(WATER_SSR);
    assert_eq!(chain.masks(), (seen, program_bit(OPAQUE) | program_bit(CULL)), "a program without its sibling shows as a difference");

    let second = chain.issue(2, at(1));
    chain.bind(OPAQUE, 2);
    chain.bound(OPAQUE, second);
    assert_eq!(chain.masks().0, seen, "the present still shows frame 1 while frame 2 is being recorded");
    chain.resolved(2, true);
    let consumed = chain.consumed.take().unwrap();
    chain.begin_eval(consumed);
    assert_eq!(chain.masks(), (program_bit(OPAQUE), program_bit(OPAQUE)), "the control: the next evaluate moves the row to frame 2");

    let mut stock = armed_chain(false);
    ready_ledger(&mut stock);
    let token = stock.issue(1, STEADY);
    stock.bind(WATER_SSR, 1);
    stock.bound(WATER_SSR, Token { raw: true, ..token });
    stock.bind(OPAQUE, 1);
    assert_eq!(stock.masks(), (program_bit(OPAQUE) | program_bit(WATER_SSR), 0), "a stock token of an armed boot fills the programs and no sibling");
    assert_eq!(
        [OPAQUE, WATER, WATER_SSR, CULL, MATERIAL].map(program_bit),
        [1, 2, 4, 8, 16],
        "the documented bit order of both masks"
    );
    assert_eq!(program_bit(RESOLVE), 0);
}

#[test]
fn rr_raw_clock_follows_the_newest_prepass_or_the_frame_after_the_last_resolve() {
    assert_eq!(next_clock(0, 0), None);
    assert_eq!(next_clock(7, 7), Some(8), "present of frame 7 before frame 8 was recorded");
    assert_eq!(next_clock(8, 7), Some(8), "the prepass of frame 8 was recorded before the present of frame 7");
    assert_eq!(next_clock(0, 3), Some(4));
    assert_eq!(next_clock(5, 0), Some(5));
    assert_ne!(next_clock(8, 7), next_clock(9, 7), "the control: a different prepass frame gives a different clock");
}

#[test]
fn rr_raw_row_is_one_space_free_token_per_design_field() {
    let row = Row {
        token: true,
        reason: Reason::None,
        programs_seen: 0b11101,
        siblings_mask: 0b11101,
        siblings_bound: 4,
        energy_dispatches: 1,
        hit_bound: true,
        ..Row::UNARMED
    };
    assert_eq!(
        row.to_string(),
        "raw_token=1 raw_reason=none raw_siblings_bound=4 raw_energy_dispatches=1 raw_layer_dispatches=0 raw_hit_bound=1 \
         raw_stamp_mismatch=0 raw_token_mismatch=0 raw_title_disobeyed=0 raw_tainted=0 raw_ssr_variant=0 raw_frames_without_rr=0 \
         raw_sentinel_words=none raw_canon_nan_words=none raw_words_serial=none raw_programs_seen=29 raw_siblings_mask=29 \
         raw_engaged=0 raw_taint=none raw_transitions_total=0 raw_tainted_total=0 raw_frames_without_rr_total=0 \
         raw_dither_keyed=0 raw_dither_guessed=0 raw_dither_behind1=0 raw_dither_same=0 raw_dither_ahead1=0 \
         raw_dither_ahead2=0 raw_dither_other=0 raw_dither_splits=0 raw_dither_transition_splits=0 raw_dither_value_misses=0 \
         raw_held_title_stock_total=0"
    );
    let counted = Row { words: Some(Words { serial: 41, sentinel: 12, canon_nan: 0 }), ..row };
    assert!(counted.to_string().contains(" raw_sentinel_words=12 raw_canon_nan_words=0 raw_words_serial=41 "));
    let stock = Row { reason: Reason::NotReady(Piece::HostPso(HostPass::Energy)), ..Row::UNARMED };
    assert!(stock.to_string().starts_with("raw_token=0 raw_reason=not_ready:host_pso:energy "));
    for field in Row::UNARMED.to_string().split(' ') {
        let (name, value) = field.split_once('=').expect("name=value");
        assert!(name.starts_with("raw_") && !value.is_empty(), "{field}");
    }
}

#[test]
fn rr_raw_row_carries_the_engaged_state_the_taint_name_and_the_counters_of_the_boot() {
    let mut chain = armed_chain(false);
    ready_ledger(&mut chain);
    chain.issue(1, STEADY);
    let stock = chain.row();
    assert_eq!((stock.engaged, stock.totals), (false, chain.counters), "the control: a stock boot so far");
    assert_eq!(stock.totals.transitions, 0);

    chain.set_wanted(true).unwrap();
    assert!(chain.issue(2, at(1)).raw);
    chain.taint(Taint::Refused("no hit distance target"));
    let raw = chain.row();
    assert_eq!((raw.engaged, raw.totals.transitions, raw.totals.tainted_frames), (true, 1, 1));

    let totals = Counters {
        transitions: 3,
        tainted_frames: 2,
        raw_frames_without_rr: 1,
        dither_keyed: 40,
        dither_guessed: 5,
        dither_lead: [6, 7, 8, 9, 10],
        dither_splits: 11,
        dither_transition_splits: 12,
        dither_value_misses: 13,
        held_title_stock_frames: 14,
        ..Counters::ZERO
    };
    let shown = Row { engaged: true, taint: Some(Taint::Refused("no hit distance target")), totals, ..Row::UNARMED }.to_string();
    assert!(
        shown.ends_with(
            " raw_engaged=1 raw_taint=no_hit_distance_target raw_transitions_total=3 raw_tainted_total=2 \
             raw_frames_without_rr_total=1 raw_dither_keyed=40 raw_dither_guessed=5 raw_dither_behind1=6 raw_dither_same=7 \
             raw_dither_ahead1=8 raw_dither_ahead2=9 raw_dither_other=10 raw_dither_splits=11 raw_dither_transition_splits=12 \
             raw_dither_value_misses=13 raw_held_title_stock_total=14"
        ),
        "{shown}"
    );
    assert!(Row { taint: Some(Taint::Split), ..Row::UNARMED }.to_string().contains(" raw_taint=split "));
    for field in shown.split(' ') {
        let (name, value) = field.split_once('=').expect("name=value");
        assert!(name.starts_with("raw_") && !value.is_empty() && !value.contains('='), "{field}");
    }
}

fn title_chain(title: TitleMode, mode: Mode) -> Chain {
    let mut chain = Chain::new();
    chain.title = title;
    chain.arm(true, wanted_at_boot(mode, title), Knobs::BOOT);
    ready_ledger(&mut chain);
    chain
}

fn self_issued_frame(chain: &mut Chain, entry: u32) -> Token {
    chain.self_issue(entry, at(u64::from(entry)), true);
    let dither = chain.bind_dither(Some(entry));
    chain.self_issue(entry, at(u64::from(entry)), false);
    let token = chain.bind(OPAQUE, entry);
    assert_eq!(dither, token, "entry {entry}: the dither and the prepass bind under one token");
    chain.sight(Some(entry), Sight::Prepass);
    chain.resolved(entry, true);
    let consumed = chain.consumed.take().unwrap_or(Token::STOCK);
    chain.begin_eval(consumed);
    chain.evaluated(Some(true));
    token
}

#[test]
fn rr_raw_request_at_boot_follows_the_title_mode() {
    for mode in [Mode::Off, Mode::Arm, Mode::Wanted] {
        assert_eq!(wanted_at_boot(mode, TitleMode::Hooks), mode == Mode::Wanted, "{mode:?}");
        assert!(!wanted_at_boot(mode, TitleMode::Full), "{mode:?}: a full title replacement is never asked");
        assert_eq!(wanted_at_boot(mode, TitleMode::Beer), mode != Mode::Off, "{mode:?}: a held title is asked on every armed boot");
    }
}

#[test]
fn rr_raw_full_title_boot_is_never_asked_and_never_gets_a_raw_token() {
    let on = Request { wanted: Some(true), ..Request::default() };
    let mut chain = title_chain(TitleMode::Full, Mode::Wanted);
    assert_eq!(chain.stage(on), Err(StageRefusal::TitleFull));
    assert_eq!(chain.set_wanted(true), Err("title_full"));
    for entry in 1..40 {
        let token = clean_frame(&mut chain, entry);
        assert!(!chain.asked && !token.raw, "entry {entry}");
        assert!(!chain.bind(OPAQUE, entry).raw && !chain.bind(CULL, entry).raw, "entry {entry}: no program binds a sibling");
    }
    assert_eq!((chain.counters.raw_tokens, chain.counters.held_title_stock_frames), (0, 0));

    let mut hooked = title_chain(TitleMode::Hooks, Mode::Wanted);
    let engaged = (1..40).any(|entry| clean_frame(&mut hooked, entry).raw);
    assert!(hooked.asked && engaged, "the control: the same boot with a hooked title is asked and engages");
}

#[test]
fn rr_raw_held_title_issues_its_own_token_on_first_sight_and_engages_after_the_confirmation_run() {
    let mut chain = title_chain(TitleMode::Beer, Mode::Arm);
    assert!(chain.wanted);
    assert_eq!(chain.set_wanted(false), Err("title_beer"));
    assert_eq!(chain.stage(Request { wanted: Some(false), ..Request::default() }), Err(StageRefusal::TitleBeer));

    let first = chain.self_issue(100, at(100), true).expect("a frame value no token explains is issued on first sight");
    assert_eq!((first.title_frame, first.raw, first.issued), (100, false, true));
    assert_eq!(chain.self_issue(100, at(100), false), None, "a value the ring explains is not issued again");
    assert_eq!(chain.counters.stock_tokens, 1);

    let mut raw_at = None;
    for entry in 100..140 {
        if self_issued_frame(&mut chain, entry).raw {
            raw_at = Some(entry);
            break;
        }
    }
    let engaged = 100 + CONFIRM_FRAMES + RING as u32 - 1;
    assert_eq!(raw_at, Some(engaged), "raw after the same confirmation run a hooked title needs");
    assert_eq!(chain.counters.held_title_stock_frames, u64::from(engaged - 100), "every frame bound stock before that is a shown mix");
    assert_eq!((chain.counters.token_mismatches, chain.counters.tainted_frames), (0, 0));
    assert!(self_issued_frame(&mut chain, engaged + 1).raw);
    assert_eq!(chain.counters.held_title_stock_frames, u64::from(engaged - 100), "a raw frame is not counted");

    chain.dither_by_guess = true;
    assert_eq!(chain.self_issue(900, at(900), true), None, "a dither whose value has proved unreliable issues nothing");
    assert!(chain.self_issue(900, at(900), false).is_some(), "the prepass of that frame still does");

    let mut hooked = title_chain(TitleMode::Hooks, Mode::Wanted);
    hooked.issue(1, STEADY);
    assert_eq!(hooked.self_issue(100, at(100), false), None, "the control: a hooked title issues nothing on its own");
    assert_eq!(hooked.bind(CULL, 100), Token::STOCK);
    assert_eq!(hooked.counters.token_mismatches, 1, "there an unexplained value binds stock and is counted");
    assert_eq!(hooked.counters.held_title_stock_frames, 0);
}

#[test]
fn the_variable_wins_over_the_beer_option() {
    let text = |t: &str| Some(t.to_owned());
    assert_eq!(title_from(None, false), None);
    assert_eq!(title_from(None, true), text("beer"));
    assert_eq!(title_from(text(" "), true), text("beer"), "an empty variable asks for nothing");
    assert_eq!(title_from(text("off"), true), text("off"));
    assert_eq!(title_from(text("beer"), false), text("beer"));
    assert_eq!(mode_from(None, title_from(None, true).as_deref()), Mode::Wanted);
    assert_eq!(mode_from(None, title_from(text("off"), true).as_deref()), Mode::Off);
}

#[test]
fn the_menu_line_says_what_is_missing() {
    assert!(status_of(true, Reason::None).starts_with("Active"));
    for reason in [Reason::RrNotDenoising, Reason::RrRefused, Reason::RrBroken] {
        assert!(status_of(false, reason).contains("Ray Reconstruction"), "{reason}");
    }
    assert!(status_of(false, Reason::Confirming).contains("confirming"));
}

#[test]
fn rr_raw_programs_are_prepared_only_while_the_flag_can_still_arm() {
    assert!(!preparing_for(false, false, false));
    assert!(!preparing_for(false, false, true));
    assert!(preparing_for(true, false, false), "a program made before the title-state report still gets its sibling");
    assert!(preparing_for(true, true, true));
    assert!(!preparing_for(true, false, true), "a boot whose arming failed makes no more siblings");
}

#[test]
fn rr_raw_unset_flag_leaves_every_global_entry_stock() {
    assert!(!requested(), "the test process runs with LARP_RR_RAW unset");
    assert!(!preparing());
    assert_eq!(boot_keep(), DEFAULT_KEEP);
    assert!(!armed(), "no test arms the process-wide chain");
    assert!(!issue_token(5));
    assert_eq!(frame_token(), Token::STOCK);
    assert_eq!(begin_eval(true), Eval::STOCK);
    assert!(evaluated(Some(false)));
    assert_eq!(check_prepass(9), TokenCheck::Match);
    taint(Taint::Stamp);
    note_sibling(OPAQUE, 0, Err(Refusal::PsoRefused));
    note_host_pso(HostPass::Energy, false);
    note_own_compaction_off();
    assert_eq!(role_of(OPAQUE), None);
    assert_eq!(role_of(RESOLVE), None);
    assert_eq!(note_sight(Some(7), Sight::StockOnly), Token::STOCK);
    assert_eq!(token_of(Some(7)), Token::STOCK);
    assert_eq!(frame_of(Token::STOCK), 0);
    note_bound(OPAQUE, Token::STOCK);
    assert_eq!(bind(OPAQUE, Some(9)), Token::STOCK);
    assert_eq!(bind(OPAQUE, None), Token::STOCK);
    assert_eq!(bind_dither(Some(9)), Token::STOCK);
    assert_eq!(resolved(9, true), Token::STOCK);
    assert_eq!(clock(), None);
    assert_eq!(evaluating(), Token::STOCK);
    note_energy();
    note_layer();
    note_hit_bound(true);
    assert_eq!(PRESENT.energy.load(Relaxed), 0);
    assert_eq!(PRESENT.layers.load(Relaxed), 0);
    assert_eq!(PRESENT.hit_bound.load(Relaxed), 0);
    note_words(Words { serial: 1, sentinel: 2, canon_nan: 3 });
    assert!(!words_asked());
    assert_eq!(present_row(), None);
    assert_eq!(probe(), Probe::UNARMED);
    assert_eq!(stage(Request { wanted: Some(true), keep: Some(0x244), ..Request::default() }), Err(StageRefusal::NotArmed));
    assert_eq!(keep_asked(), None);
    assert_eq!(chain().counters, Counters::default());
    assert_eq!(chain().ledger, Ledger::new());
}
