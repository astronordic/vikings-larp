use super::*;
use larp_shader::emit::UserData;

fn location(word: Word) -> Location {
    Location { hash: 0x0123_4567_89ab_cdef, stage: ProgramStage::Cs, word }
}

fn cbv(byte_off: u32) -> Word {
    Word { kind: ConstKind::Cbv, table_slot: 2, ud_index: 7, entry_idx: 1, byte_off }
}

const CLEAN: Hazards<'static> = Hazards { repeated: false, unknown_writes: false, gpu_writes: &[], copies: &[] };

#[test]
fn capture_reads_the_title_address_and_byte_offset_of_a_table_cbv() {
    let data = [0xdead_beefu32, 7, 0x1234_5678, 99];
    let address = data[1..].as_ptr() as u64;
    let mut table = [[0u32; 8]; 2];
    let handle = table[1].as_mut_ptr() as u64;
    let desc = [address as u32, (address >> 32) as u32, 10, 0];
    crate::descriptor::create_cbv(std::ptr::null(), &desc, handle);
    let seen = resolve_words(
        &[cbv(0), cbv(4), cbv(8)],
        |_| None,
        |_, entry, end| {
            assert_eq!(end, 12);
            let handle = table.as_ptr() as u64 + u64::from(entry) * 32;
            let crate::descriptor::View::Constant(base, size) = crate::descriptor::view(handle)? else {
                return None;
            };
            assert_eq!(base, address);
            Some(Snapshot::capture(base, size.into(), &CLEAN, |_, _| false))
        },
        Snapshot::word,
    );
    assert_eq!(seen, [(cbv(0), Seen::Value(7)), (cbv(4), Seen::Value(0x1234_5678)), (cbv(8), Seen::Unmapped)]);
}

#[test]
fn ring_writes_and_copy_destinations_only_exclude_overlapping_words() {
    let data = [1u32, 2, 3, 4, 5];
    let base = data.as_ptr() as u64;
    let hazards = Hazards { gpu_writes: &[(base + 7, 1)], copies: &[(base + 12, 1)], ..CLEAN };
    let view = Snapshot::capture(base, 20, &hazards, |at, len| at + len > base as usize + 16);
    assert_eq!(view.word(0), Seen::Value(1));
    assert_eq!(view.word(4), Seen::GpuWritten);
    assert_eq!(view.word(8), Seen::Value(3));
    assert_eq!(view.word(12), Seen::GpuWritten);
    assert_eq!(view.word(16), Seen::GpuWritten);
    assert_eq!(view.word(1), Seen::Unmapped);
    assert_eq!(view.word(20), Seen::Unmapped);
    for hazards in [
        Hazards { repeated: true, ..CLEAN },
        Hazards { unknown_writes: true, ..CLEAN },
        Hazards { copies: &[(u64::MAX, 2)], ..CLEAN },
    ] {
        assert_eq!(Snapshot::capture(base, 4, &hazards, |_, _| false).word(0), Seen::GpuWritten);
    }
    for (at, size) in [(0, 4), (base + 1, 4), (base, 3), (u64::MAX - 3, 4)] {
        assert_eq!(Snapshot::capture(at, size, &CLEAN, |_, _| false).word(0), Seen::Unmapped);
    }
}

#[test]
fn gpu_written_and_unmapped_words_are_counted_never_valued() {
    let mut c = Counts::default();
    c.add(Seen::GpuWritten);
    c.add(Seen::Unmapped);
    c.add(Seen::Value(3));
    c.add(Seen::Value(3));
    assert_eq!((c.draws, c.gpu_written, c.unmapped), (4, 1, 1));
    assert_eq!(c.values, [(3, 2)]);
}

#[test]
fn values_are_capped_at_eight_and_the_rest_overflow() {
    let mut c = Counts::default();
    for v in 0..12 {
        c.add(Seen::Value(v));
    }
    c.add(Seen::Value(0));
    assert_eq!(c.values.len(), VALUES);
    assert_eq!(c.values[0], (0, 2));
    assert_eq!(c.overflow, 4);
    assert_eq!(c.draws, 13);
}

#[test]
fn the_dump_is_a_profile_the_spec_reader_admits() {
    let mut o = Observed::default();
    for _ in 0..99 {
        o.add(location(cbv(8)), Seen::Value(5));
    }
    o.add(location(cbv(8)), Seen::Value(6));
    let ud = Word { kind: ConstKind::Ud, table_slot: 3, ud_index: 4, entry_idx: 0, byte_off: 1 };
    for _ in 0..50 {
        o.add(location(ud), Seen::Value(11));
    }
    // A word the GPU wrote even once is never admitted.
    for _ in 0..50 {
        o.add(location(cbv(12)), Seen::Value(1));
    }
    o.add(location(cbv(12)), Seen::GpuWritten);
    let text = o.render();
    assert_eq!(text.lines().count(), 3);
    assert!(text.lines().all(|l| l.starts_with("{\"schema\":\"larp-w11-v1\",\"hash\":\"0123456789abcdef\"")));
    let profile = crate::uber_spec::profile_of_capped(&text, 10, 8).unwrap();
    assert_eq!((profile.records, profile.rejected), (3, 1));
    let words = profile.assumptions("0123456789abcdef").unwrap().as_slice();
    assert_eq!(words.len(), 2);
    assert!(words.iter().any(|w| w.kind == ConstKind::Cbv && w.byte_off == 8 && w.value == 5 && w.entry_idx == 1));
    assert!(words.iter().any(|w| w.kind == ConstKind::Ud && w.byte_off == 1 && w.value == 11 && w.table_slot == 3));
}

#[test]
fn locations_past_the_cap_are_dropped_not_grown() {
    let mut o = Observed::default();
    for n in 0..LOCATIONS as u32 {
        o.at.insert(location(cbv(n * 4)), Counts::default());
    }
    o.add(location(cbv(u32::MAX - 3)), Seen::Value(1));
    assert_eq!((o.at.len(), o.dropped), (LOCATIONS, 1));
    o.add(location(cbv(0)), Seen::Value(1));
    assert_eq!(o.at[&location(cbv(0))].draws, 1);
}

#[test]
fn watched_words_are_root_constants_and_fixed_view_dwords() {
    let mut host = crate::pipeline::cs_canon::shader(larp_shader::HwStage::Cs, 0);
    host.user_data = vec![
        UserData { index: 4, slot: 3, root: larp_shader::RootType::Constants, dword: 1 },
        UserData { index: 7, slot: 2, root: larp_shader::RootType::Table, dword: 0 },
    ];
    // Table 2, view at dword 8 (entry 1): 10 bytes read at fixed places.
    host.constant_reads = vec![(2, 8, 10, 0), (2, 9, 128, 0), (2, 16, 4096, 3)];
    let words = words_of(&host);
    let ud = words.iter().filter(|w| w.kind == ConstKind::Ud).collect::<Vec<_>>();
    assert_eq!(ud.len(), 1);
    assert_eq!((ud[0].table_slot, ud[0].ud_index, ud[0].byte_off), (3, 4, 1));
    let first: Vec<u32> = words.iter().filter(|w| w.entry_idx == 1 && w.kind == ConstKind::Cbv).map(|w| w.byte_off).collect();
    assert_eq!(first, [0, 4, 8]);
    assert!(words.iter().filter(|w| w.kind == ConstKind::Cbv).all(|w| w.ud_index == 7));
    // A large view is watched up to its first VIEW_DWORDS dwords.
    assert_eq!(words.iter().filter(|w| w.entry_idx == 2).count(), VIEW_DWORDS as usize);
}

#[test]
fn the_file_is_replaced_whole() {
    let dir = std::env::temp_dir().join(format!("larp-uber-dump-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("w11.jsonl");
    write_whole(&path, b"first\n").unwrap();
    write_whole(&path, b"second\n").unwrap();
    assert_eq!(std::fs::read(&path).unwrap(), b"second\n");
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 1, "no partial file left");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_command_resolves_each_constant_view_once_and_reads_roots_directly() {
    let ud = Word { kind: ConstKind::Ud, table_slot: 3, ud_index: 4, entry_idx: 0, byte_off: 1 };
    let missing_root = Word { byte_off: 5, ..ud };
    let mut words = vec![ud, missing_root, cbv(0), cbv(4), cbv(8), Word { entry_idx: 2, ..cbv(0) }];
    words.sort_unstable();
    let mut asked = Vec::new();
    let seen = resolve_words(
        &words,
        |slot| (slot == 3).then_some(&[10u32, 11][..]),
        |slot, entry, end| {
            asked.push((slot, entry, end));
            // Entry 2 is not bound: its words are unmapped.
            (entry == 1).then_some(100u64)
        },
        // A word the guard refuses (the GPU writes it) is never valued.
        |base, off| if off == 8 { Seen::GpuWritten } else { Seen::Value((*base + u64::from(off)) as u32) },
    );
    assert_eq!(asked, [(2, 1, 12), (2, 2, 4)], "one resolution per bound view");
    let at = |w: Word| seen.iter().find(|(x, _)| *x == w).map(|(_, s)| *s).unwrap();
    assert_eq!(at(ud), Seen::Value(11));
    assert_eq!(at(missing_root), Seen::Unmapped);
    assert_eq!(at(cbv(0)), Seen::Value(100));
    assert_eq!(at(cbv(4)), Seen::Value(104));
    assert_eq!(at(cbv(8)), Seen::GpuWritten);
    assert_eq!(at(Word { entry_idx: 2, ..cbv(0) }), Seen::Unmapped);
    assert_eq!(seen.len(), words.len());
}

#[test]
fn a_minute_long_run_is_written_several_times() {
    assert!(FLUSH_EVERY <= Duration::from_secs(15));
    // Nothing observed of an unknown stage or a hash that is not one.
    observe_all("0123456789abcdef", "vertex", &[(cbv(0), Seen::Value(1))]);
    observe_all("not hex", "compute", &[(cbv(0), Seen::Value(1))]);
    observe_all("0123456789abcdef", "compute", &[]);
    assert!(OBSERVED.lock().unwrap().is_none());
}
