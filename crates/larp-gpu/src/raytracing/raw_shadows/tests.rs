use super::{Chain, Chains, Group, Mode, Part, Run, SUN_BLURS, all, goes_on, ready, sun_leaf_shadows_of};

/// What a dispatch does under `draw.rs`'s `skip()` -> `bind()/pipeline()` flow.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Action {
    /// Skipped before `bind()` and indirect-arg clamping.
    Skipped,
    /// Bound and dispatched; `true` selects raw PSO (if present), `false` normal PSO.
    Run(bool),
}

/// Runs `parts` of one group in one list through `try_skip` then `step` (if not skipped),
/// matching `State::dispatch` / `State::execute_indirect` + `State::bind`.
fn run_dispatch(parts: &[Part], answers: &[bool], last: (bool, bool)) -> Vec<Action> {
    let mut answers = answers.iter();
    let mut chain = Chain::default();
    let went = parts
        .iter()
        .map(|&part| {
            let (next, skipped) = chain.try_skip(part, || last);
            chain = next;
            if skipped {
                return Action::Skipped;
            }
            let (next, raw) = chain.step(part, || *answers.next().expect("asked once a chain"), || last);
            chain = next;
            Action::Run(raw)
        })
        .collect();
    assert!(answers.next().is_none(), "every answer was asked for");
    went
}

#[test]
fn the_programs_have_their_groups_parts_and_a_bit_each() {
    use Part::{First, Last, Packed, Skip, SkipAfter, SkipLast, Trace};
    let sun = ["ffd9788ba9fec033", "693d1d787d4a22eb", "7ec122fc9eedf367", "c256ba4a5ae07ebe", "58eaf4a171102e0a"];
    let lamps =
        ["96ccb14ef981fd85", "0e64f14fae060d04", "002e93a6cc2aa355", "dbdbf36298727135", "b1eb5db361c10621", "c07823591d4c66c0"];
    let of = |hashes: &[&str], group: Group| {
        let found: Vec<_> = hashes.iter().map(|hash| Part::of(hash).expect("one of the group's")).collect();
        assert!(found.iter().all(|&(g, _, _)| g == group), "{group:?}");
        assert_eq!(found.iter().fold(0u8, |bits, &(_, _, bit)| bits | bit), all(group));
        assert_eq!(found.iter().map(|(_, _, bit)| bit.count_ones()).sum::<u32>() as usize, hashes.len());
        assert_eq!(Group::hashes(group).collect::<Vec<_>>(), hashes);
        found.into_iter().map(|(_, part, _)| part).collect::<Vec<_>>()
    };
    assert_eq!(of(&sun, Group::Sun), [Trace, Trace, Trace, First, Last]);
    assert_eq!(of(&lamps, Group::Lamps), [Trace, Trace, Trace, Trace, SkipLast, Last]);
    assert_eq!((all(Group::Sun), all(Group::Lamps)), (0x1f, 0x3f));
    // The sun's blurs are its First and Last.
    assert_eq!(SUN_BLURS, Part::of(sun[3]).unwrap().2 | Part::of(sun[4]).unwrap().2);

    // Non-raw-compiled extras: bit 0, not in Group::hashes().
    let extras = [
        ("7f2808ba4a8ce8ad", Group::Sun, Skip),
        ("07c93bfb77fecebb", Group::Lamps, Packed),
        ("2818f3c910f74e70", Group::Lamps, Skip),
        ("03546d9c50d82518", Group::Lamps, Skip),
        ("2f0101814913d7df", Group::Lamps, Skip),
        ("16a299aaa23d8bfb", Group::Lamps, SkipAfter),
    ];
    let all_raw: Vec<_> = Group::ALL.into_iter().flat_map(Group::hashes).collect();
    for (hash, group, part) in extras {
        assert_eq!(Part::of(hash), Some((group, part, 0)), "{hash}");
        assert!(!all_raw.contains(&hash), "{hash} must not be in Group::hashes()");
    }
    assert!(Part::of("191ecaed66eea3b1").is_none());
}

#[test]
fn the_sun_waits_for_its_two_blurs_and_the_lamps_for_none() {
    for made in [0x1f, 0x18, 0x19, 0x1e] {
        assert!(ready(Group::Sun, made), "{made:#x}");
    }
    for made in [0, 0x07, 0x0f, 0x17, 0x0b] {
        assert!(!ready(Group::Sun, made), "{made:#x}");
    }
    for made in [0, 0x01, 0x0f, 0x2f, 0x3f] {
        assert!(ready(Group::Lamps, made), "{made:#x}");
    }
}

#[test]
fn refused_or_pending_programs_hold_their_group_as_before() {
    use std::sync::atomic::Ordering::{AcqRel, Acquire};
    let sun = Run::new();
    sun.record_build(1, true);
    assert!(!sun.allowed(Group::Sun), "no blur made");
    sun.record_build(SUN_BLURS, true);
    assert!(sun.allowed(Group::Sun));
    // A trace met later and still being made holds the group until made.
    sun.pending.fetch_add(1, AcqRel);
    assert!(!sun.allowed(Group::Sun));
    sun.pending.fetch_sub(1, AcqRel);
    assert!(sun.allowed(Group::Sun));
    // A refused program never sets its bit and holds the group for the run.
    sun.record_build(1 << 2, false);
    assert_eq!(sun.made.load(Acquire), 0x19);
    assert!(!sun.allowed(Group::Sun));

    let lamps = Run::new();
    assert!(lamps.allowed(Group::Lamps));
    lamps.record_build(1 << 2, false);
    assert_eq!(lamps.made.load(Acquire), 0);
    assert!(!lamps.allowed(Group::Lamps));
}

#[test]
fn sun_chain_skips_dilate_and_runs_raw_blurs_when_raw() {
    use Action::{Run, Skipped};
    use Part::{First, Last, Skip, Trace};
    let frame = [Trace, Trace, Trace, Skip, Skip, Skip, First, Last];
    assert_eq!(
        run_dispatch(&frame, &[true], (false, false)),
        [Run(true), Run(true), Run(true), Skipped, Skipped, Skipped, Run(true), Run(true)]
    );
    assert_eq!(run_dispatch(&frame, &[false], (true, true)), [Run(false); 8]);

    // Two frames in one list: raw then non-raw; repeated Last does not ask anew.
    let two = [Trace, Skip, First, Last, Last, Trace, Skip, First, Last];
    assert_eq!(
        run_dispatch(&two, &[true, false], (false, false)),
        [Run(true), Skipped, Run(true), Run(true), Run(true), Run(false), Run(false), Run(false), Run(false)]
    );
}

#[test]
fn lamps_unpacked_chain_skips_all_seven_post_passes_when_raw() {
    use Action::{Run, Skipped};
    use Part::{Skip, SkipAfter, SkipLast, Trace};
    let frame = [
        Trace, Trace, Trace, Trace, // 96cc, 0e64, 002e, dbdb
        Skip, Skip, Skip, Skip, Skip, // 2818, 3x 0354, 2f01
        SkipLast,  // b1eb5db3
        SkipAfter, // 16a299aa
    ];
    assert_eq!(
        run_dispatch(&frame, &[true], (false, false)),
        [Run(true), Run(true), Run(true), Run(true), Skipped, Skipped, Skipped, Skipped, Skipped, Skipped, Skipped]
    );
    assert_eq!(run_dispatch(&frame, &[false], (true, true)), [Run(false); 11]);

    // Next frame starts with Trace and asks anew.
    let two = [Trace, Skip, SkipLast, SkipAfter, Trace, Skip, SkipLast, SkipAfter];
    assert_eq!(
        run_dispatch(&two, &[true, false], (false, false)),
        [Run(true), Skipped, Skipped, Skipped, Run(false), Run(false), Run(false), Run(false)]
    );
}

/// A frame with both groups raw (unpacked lamps): the sun's three radius dilates (`7f2808ba`)
/// and the lamps' seven post-passes (`2818f3c9`, three `03546d9c`, `2f010181`, `b1eb5db3`,
/// `16a299aa`) are skipped; the sun's two blurs (`c256ba4a`, `58eaf4a1`) still run, as their
/// compact raw passthrough in place of the game's taps (NEAT skipped them too before
/// `001cc92`, twelve then).
#[test]
fn both_groups_raw_skip_ten_passes_a_frame_and_thin_two() {
    use Part::{First, Last, Skip, SkipAfter, SkipLast, Trace};
    let sun = [Trace, Skip, Skip, Skip, First, Last];
    let lamps = [Trace, Skip, Skip, Skip, Skip, Skip, SkipLast, SkipAfter];
    let went = |parts: &[Part]| run_dispatch(parts, &[true], (false, false));
    let count = |parts: &[Part], what: Action| went(parts).iter().filter(|&&a| a == what).count();
    assert_eq!(count(&sun, Action::Skipped) + count(&lamps, Action::Skipped), 10);
    assert_eq!(went(&sun)[4..], [Action::Run(true), Action::Run(true)]);
}

#[test]
fn packed_sentinel_disables_post_pass_skipping_while_keeping_c0782359_raw() {
    use Action::Run;
    use Part::{Last, Packed, Skip, SkipAfter, SkipLast, Trace};
    // Packed trace starts the chain: helpers and 16a299aa run; c0782359 still uses raw PSO.
    let packed = [Packed, Skip, Skip, Skip, Skip, Skip, Last, SkipAfter];
    assert_eq!(run_dispatch(&packed, &[true], (true, true)), [Run(true); 8]);
    assert_eq!(run_dispatch(&packed, &[false], (true, true)), [Run(false); 8]);

    // Packed trace after an unpacked trace in the same chain: disables skip_post without re-asking.
    let mixed = [Trace, Packed, Skip, SkipLast, Last, SkipAfter];
    assert_eq!(run_dispatch(&mixed, &[true], (false, false)), [Run(true); 6]);
}

#[test]
fn split_list_post_passes_follow_last_chain_state() {
    use Action::{Run, Skipped};
    use Part::{First, Last, Skip, SkipAfter, SkipLast, Trace};
    // Raw unpacked from previous list -> Skip/SkipLast/SkipAfter skipped, First/Last run raw.
    assert_eq!(run_dispatch(&[Skip, First, Last], &[], (true, true)), [Skipped, Run(true), Run(true)]);
    assert_eq!(run_dispatch(&[SkipLast, SkipAfter], &[], (true, true)), [Skipped; 2]);
    assert_eq!(run_dispatch(&[SkipAfter], &[], (true, true)), [Skipped]);
    assert_eq!(
        run_dispatch(&[First, Last, Trace, First, Last], &[false], (true, true)),
        [Run(true), Run(true), Run(false), Run(false), Run(false)]
    );

    // Non-raw from previous list -> run normally.
    assert_eq!(run_dispatch(&[Skip, First, Last], &[], (false, false)), [Run(false); 3]);
    assert_eq!(run_dispatch(&[SkipLast, SkipAfter], &[], (false, false)), [Run(false); 2]);
    assert_eq!(run_dispatch(&[SkipAfter], &[], (false, false)), [Run(false)]);

    // Raw packed from previous list -> do not skip helpers, keep Last raw.
    assert_eq!(run_dispatch(&[Skip, Last, SkipAfter], &[], (true, false)), [Run(true); 3]);
}

#[test]
fn the_sun_and_the_lamps_chain_apart() {
    use Action::{Run, Skipped};
    use Part::{First, Last, Skip, SkipAfter, SkipLast, Trace};
    let mut chains = Chains::default();
    let mut asked = Vec::new();
    let mut dispatch = |group, part| {
        if chains.try_skip(group, part, |_| panic!("every post-pass follows a trace")) {
            return Skipped;
        }
        let raw = chains.step(
            group,
            part,
            |group| {
                asked.push(group);
                group == Group::Sun
            },
            |_| panic!("every post-pass follows a trace"),
        );
        Run(raw)
    };
    let went = [
        dispatch(Group::Sun, Trace),
        dispatch(Group::Lamps, Trace),
        dispatch(Group::Sun, Skip),
        dispatch(Group::Lamps, Skip),
        dispatch(Group::Sun, First),
        dispatch(Group::Lamps, SkipLast),
        dispatch(Group::Sun, Last),
        dispatch(Group::Lamps, SkipAfter),
    ];
    assert_eq!(went, [Run(true), Run(false), Skipped, Run(false), Run(true), Run(false), Run(true), Run(false)]);
    assert_eq!(asked, [Group::Sun, Group::Lamps]);
}

#[test]
fn larp_raw_shadows_names_the_groups() {
    for (value, mode) in [
        (None, Mode::Off),
        (Some(""), Mode::Off),
        (Some("false"), Mode::Off),
        (Some("no"), Mode::Off),
        (Some("1"), Mode::Both),
        (Some("both"), Mode::Both),
        (Some("on"), Mode::Both),
        (Some("lamps"), Mode::Both),
        (Some("0"), Mode::Off),
        (Some(" 0 "), Mode::Off),
        (Some("off"), Mode::Off),
        (Some("OFF"), Mode::Off),
        (Some("sun"), Mode::Sun),
        (Some("Sun "), Mode::Sun),
    ] {
        assert_eq!(Mode::of(value), mode, "{value:?}");
    }
    let covered = |mode: Mode| Group::ALL.map(|group| mode.covers(group));
    assert_eq!(covered(Mode::Off), [false, false]);
    assert_eq!(covered(Mode::Sun), [true, false]);
    assert_eq!(covered(Mode::Both), [true, true]);
}

#[test]
fn larp_sun_leaf_shadows_parses_env_values() {
    for (value, expected) in [
        (None, true),
        (Some(""), true),
        (Some("1"), true),
        (Some("on"), true),
        (Some("true"), true),
        (Some("0"), false),
        (Some(" 0 "), false),
        (Some("off"), false),
        (Some("OFF"), false),
        (Some(" Off "), false),
    ] {
        assert_eq!(sun_leaf_shadows_of(value), expected, "{value:?}");
    }
}

#[test]
fn raw_input_waits_for_a_frame_by_ray_reconstruction_and_a_fresh_gbuffer() {
    // It took the frame before, and the G-buffer is this frame's.
    assert!(goes_on(100, 99, Some(100), 4));
    // Nothing yet, or DLSS SR took the last frame (no RR at all: never raw).
    assert!(!goes_on(100, 0, Some(100), 4));
    assert!(!goes_on(100, 0, None, 4));
    // Another upscaler took over without a word.
    assert!(goes_on(100, 98, Some(100), 4) && !goes_on(100, 97, Some(100), 4));
    // The limit `gather` falls back by, and no G-buffer at all.
    assert!(goes_on(100, 99, Some(96), 4) && !goes_on(100, 99, Some(95), 4));
    assert!(!goes_on(100, 99, None, 4));
    // Noted by another thread after `now` was read.
    assert!(goes_on(100, 101, Some(101), 4));
}

#[test]
fn split_list_rr_toggle_between_sun_blur_x_and_y_keeps_raw_decision_pinned() {
    use std::sync::atomic::Ordering::Relaxed;
    use Action::{Run as ActRun, Skipped};
    use Part::{First, Last, Trace};

    let dispatch = |chains: &mut Chains, run: &Run, part: Part, rr_on: bool| -> Action {
        if chains.skip_with(Group::Sun, part, run) {
            return Skipped;
        }
        let raw = chains.step_with(Group::Sun, part, run, |_, skip_post| {
            run.last.store(Run::encode_state(rr_on, skip_post), Relaxed);
            rr_on
        });
        ActRun(raw)
    };

    // Case 1: RR is ON when blur X (First) runs on list 1 -> X runs raw.
    // RR toggles OFF before blur Y (Last) runs on list 2 -> Y must ALSO run raw.
    let run = Run::new();
    let mut list1 = Chains::default();
    let mut list2 = Chains::default();
    assert_eq!(dispatch(&mut list1, &run, Trace, true), ActRun(true));
    assert_eq!(dispatch(&mut list1, &run, First, true), ActRun(true));
    run.last.store(super::AS_BEFORE, Relaxed);
    assert_eq!(dispatch(&mut list2, &run, Last, false), ActRun(true));
    assert_eq!(run.blur_skip.load(Relaxed), 0, "pin is consumed after Last");

    // Case 2: RR is OFF when blur X runs on list 1 -> X runs non-raw.
    // RR toggles ON before blur Y runs on list 2 -> Y must ALSO run non-raw.
    let mut list3 = Chains::default();
    let mut list4 = Chains::default();
    assert_eq!(dispatch(&mut list3, &run, Trace, false), ActRun(false));
    assert_eq!(dispatch(&mut list3, &run, First, false), ActRun(false));
    run.last.store(super::RAW, Relaxed);
    assert_eq!(dispatch(&mut list4, &run, Last, true), ActRun(false));
    assert_eq!(run.blur_skip.load(Relaxed), 0, "pin is consumed after Last runs");
}
