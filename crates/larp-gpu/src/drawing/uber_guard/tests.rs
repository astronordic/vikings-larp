use super::*;

#[test]
fn only_the_four_watched_bytes_are_tainted() {
    assert!(!range_overlaps_word(100, 96, 4));
    assert!(range_overlaps_word(100, 99, 2));
    assert!(range_overlaps_word(100, 103, 1));
    assert!(!range_overlaps_word(100, 104, 8));
    assert!(!range_overlaps_word(100, 100, 0));
    assert!(range_overlaps_word(u64::MAX, 0, 1));
    assert!(range_overlaps_word(100, u64::MAX, 2));
}

fn words() -> ConstAssumptions {
    let ud = ConstAssumption {
        kind: ConstKind::Ud,
        table_slot: 2,
        ud_index: 7,
        entry_idx: 0,
        byte_off: 1,
        value: 9,
    };
    let cbv = ConstAssumption {
        kind: ConstKind::Cbv,
        table_slot: 1,
        entry_idx: 4,
        byte_off: 4,
        value: 12,
        ..ud
    };
    ConstAssumptions::new(vec![
        ud,
        cbv,
        ConstAssumption {
            byte_off: 8,
            value: 13,
            ..cbv
        },
    ])
    .unwrap()
}

#[test]
fn guard_and_translator_agree_on_the_exact_w11_key() {
    let a = words();
    let lowered = HostShader::const_assumptions([
        (1, 7, Some(4), 8, 13),
        (2, 7, None, 1, 9),
        (1, 7, Some(4), 4, 12),
    ])
    .unwrap();
    assert_eq!(a.cache_key(), lowered.cache_key());
    assert!(ConstAssumptions::new(vec![]).is_none());
    let mut conflict = a.words.clone();
    conflict.push(ConstAssumption {
        value: 0,
        ..conflict[0]
    });
    assert!(ConstAssumptions::new(conflict).is_none());
}

#[test]
fn missing_or_changed_words_never_select_the_twin() {
    let a = words();
    let roots = |slot| (slot == 2).then_some([7, 9].as_slice());
    assert_eq!(capture(&a, |_| None, |_| Some(())), Err(Outcome::Unmapped));
    assert_eq!(
        capture(&a, |_| Some(&[9]), |_| Some(())),
        Err(Outcome::Unmapped)
    );
    assert_eq!(
        capture(&a, |_| Some(&[9, 0]), |_| Some(())),
        Err(Outcome::Mismatch)
    );
    assert_eq!(
        capture(&a, roots, |w| (w.byte_off == 4).then_some(())),
        Err(Outcome::Unmapped)
    );
    let sources = capture(&a, roots, |w| {
        assert_eq!((w.table_slot, w.entry_idx), (1, 4));
        Some((100 + u64::from(w.byte_off), w.value))
    })
    .unwrap();
    assert_eq!(sources, [(104, 12), (108, 13)]);
    let mut h = Hazards {
        repeated: false,
        unknown_writes: false,
        gpu_writes: &[],
        copies: &[],
    };
    let run = |h: &Hazards<'_>, last| {
        evaluate(
            &sources,
            h,
            |s| h.check(s.0),
            |s| (if s.0 == 108 { last } else { Some(12) }, s.1),
        )
    };
    assert_eq!(run(&h, Some(13)), Outcome::Hit);
    assert_eq!(run(&h, Some(12)), Outcome::Mismatch);
    assert_eq!(run(&h, None), Outcome::Unmapped);
    h.gpu_writes = &[(111, 1)];
    assert_eq!(
        evaluate(
            &sources,
            &h,
            |s| h.check(s.0),
            |_| panic!("hazard must precede reads")
        ),
        Outcome::GpuWritten
    );
    h.gpu_writes = &[(100, 4)];
    h.copies = &[(108, 1)];
    assert_eq!(run(&h, Some(13)), Outcome::CopyOverlap);
    h.copies = &[];
    h.unknown_writes = true;
    assert_eq!(run(&h, Some(13)), Outcome::GpuWritten);
    h.repeated = true;
    assert_eq!(run(&h, Some(13)), Outcome::Repeat);
}

#[test]
fn only_complete_dwords_inside_the_bound_view_are_readable() {
    assert_eq!(word_address(100, 8, 4), Some(104));
    for (base, len, off) in [
        (0, 4, 0),
        (100, 7, 4),
        (100, 8, 1),
        (u64::MAX - 3, 4, 0),
        (100, u64::MAX, 0),
    ] {
        assert_eq!(word_address(base, len, off), None);
    }
}

#[test]
fn a_profile_enables_the_guard_unless_it_is_turned_off() {
    assert!(!enabled_from(None, false));
    assert!(enabled_from(None, true));
    assert!(enabled_from(Some(" on "), false));
    assert!(enabled_from(Some("1"), true));
    for off in ["0", "OFF", " false ", "no"] {
        assert!(!enabled_from(Some(off), true), "{off}");
        assert!(!enabled_from(Some(off), false), "{off}");
    }
    // Unrecognised values neither force it on nor veto a profile.
    assert!(!enabled_from(Some("maybe"), false));
    assert!(enabled_from(Some("maybe"), true));
}

#[test]
fn gpu_written_words_are_rejected_before_any_read() {
    let a = words();
    let sources = capture(&a, |_| Some(&[0, 9]), |w| Some((100 + u64::from(w.byte_off), w.value))).unwrap();
    let written: [(u64, u64); 1] = [(104, 4)];
    let h = Hazards { repeated: false, unknown_writes: false, gpu_writes: &written, copies: &[] };
    assert_eq!(
        evaluate(&sources, &h, |s| h.check(s.0), |_| panic!("a GPU-written word is never read")),
        Outcome::GpuWritten
    );
    // A write ending right before the word leaves it readable.
    let before: [(u64, u64); 1] = [(96, 8)];
    let h = Hazards { gpu_writes: &before, ..h };
    assert_eq!(evaluate(&sources, &h, |s| h.check(s.0), |s| (Some(s.1), s.1)), Outcome::Hit);
}

#[test]
fn root_only_predicate_publishes_base_for_replays() {
    let a = ConstAssumptions::new(vec![words().words[0]]).unwrap();
    let predicate = Predicate::capture(&a, |_| Some(&[0, 9]), |_, _| None).unwrap();
    let mut h = Hazards {
        repeated: false,
        unknown_writes: true,
        gpu_writes: &[],
        copies: &[],
    };
    let mut slot = 1;
    predicate.publish(&mut slot, &h);
    assert_eq!(slot, 0);
    h.repeated = true;
    predicate.publish(&mut slot, &h);
    assert_eq!(slot, 1);
}
