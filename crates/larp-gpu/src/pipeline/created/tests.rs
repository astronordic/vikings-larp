use super::*;

#[test]
fn only_profiled_compute_and_pixel_stages_count_as_twin_candidates() {
    let listed = |shaders: &[(&'static str, &str)]| Listed {
        shaders: shaders.iter().map(|&(stage, hash)| (stage, hash.to_owned())).collect(),
        state: None,
    };
    let list = [
        listed(&[("vertex", "aaaaaaaaaaaaaaaa"), ("pixel", "bbbbbbbbbbbbbbbb")]),
        listed(&[("compute", "bbbbbbbbbbbbbbbb")]),
        // A vertex stage is never specialized, even if its hash is named.
        listed(&[("vertex", "bbbbbbbbbbbbbbbb"), ("pixel", "cccccccccccccccc")]),
        listed(&[("compute", "dddddddddddddddd")]),
    ];
    assert_eq!(profiled_by(&list, |h| h == "bbbbbbbbbbbbbbbb"), 2);
    assert_eq!(profiled_by(&list, |_| false), 0);
    assert_eq!(profiled_by(&list, |_| true), 4);
}

#[test]
fn saving_indexes_the_same_complete_shaders_as_replay() {
    for (count, len) in [(2, 8), (256, 2048)] {
        let mut bytes = SHADERS_TAG.to_vec();
        for i in 0..count {
            bytes.extend_from_slice(&(len as u32).to_le_bytes());
            bytes.extend_from_slice(&vec![i as u8; len]);
        }
        let whole = bytes.len() as u64;
        bytes.extend_from_slice(&[255, 255, 255, 255, 1, 2]);
        let (keys, saved) = index_records(bytes.as_slice(), SHADERS_TAG, |body| {
            Some(blake3::hash(body).to_hex()[..16].to_owned())
        }).unwrap();
        let (replay, read) = parse_shaders(bytes.as_slice(), None).unwrap();
        assert_eq!((saved, read), (whole, whole));
        assert_eq!((keys.len(), replay.len()), (count, count));
        for i in 0..count {
            let body = vec![i as u8; len];
            let hash = blake3::hash(&body).to_hex();
            assert!(keys.contains(&hash[..16]));
            let StoredShader::Bytes(full, container) = &replay[&hash[..16]] else {
                panic!("parsing should leave the container unresolved");
            };
            assert_eq!(*full, blake3::hash(&body));
            assert_eq!(container, &body);
        }
    }
}

#[test]
fn saving_stops_at_the_same_invalid_pipeline_as_replay() {
    let mut bytes = TAG.to_vec();
    for body in [Record::new(false).body(), vec![1, 255], Record::new(true).body()] {
        bytes.extend_from_slice(&(body.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&body);
    }
    let (records, whole) = parse(&bytes);
    let (keys, saved) = index_records(bytes.as_slice(), TAG, indexed_key).unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(keys, HashSet::from([records[0].key()]));
    assert_eq!(saved, whole);
}

#[test]
fn pipeline_hints_accept_a_utf8_signature_only_at_byte_zero() {
    let a = "0123456789abcdef0123456789abcdef";
    let b = "fedcba9876543210fedcba9876543210";
    for ending in ["", "\n", "\r\n"] {
        let text = format!("\u{feff}{a}{ending}");
        let reader = BufReader::with_capacity(1, text.as_bytes());
        assert_eq!(read_key_lines(reader), HashSet::from([a.to_owned()]));
    }
    for prefix in ["", "\u{feff}", "\u{feff}\u{feff}"] {
        let text = format!("{prefix}{a}0\n\u{feff}{a}\n{b}");
        assert_eq!(read_key_lines(text.as_bytes()), HashSet::from([b.to_owned()]));
    }
}

#[test]
fn embedded_signatures_reject_only_the_affected_hint() {
    let a = "0123456789abcdef0123456789abcdef";
    let b = "fedcba9876543210fedcba9876543210";
    let c = "11111111111111111111111111111111";
    for bad in [format!("\u{feff}{b}"), format!("{}\u{feff}{}", &b[..16], &b[16..])] {
        let text = format!("{a}\r\n{bad}\r\n{c}");
        assert_eq!(read_key_lines(text.as_bytes()), HashSet::from([a.to_owned(), c.to_owned()]));
    }
}

#[test]
fn malformed_pipeline_hints_cannot_hide_later_drawn_or_quad_keys() -> io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("larp-hints-{}-{nonce}", std::process::id()));
    let a = "0123456789abcdef0123456789abcdef";
    let b = "fedcba9876543210fedcba9876543210";
    let mut bytes = format!("{a}\r\n{a}\nshort\n{}\n", a.to_uppercase()).into_bytes();
    bytes.extend([0xff, b'\n']);
    bytes.extend(std::iter::repeat_n(b'1', 64 * 1024));
    bytes.extend_from_slice(format!("{a}\n{a}{b}\n{b}").as_bytes());
    std::fs::write(&path, &bytes)?;
    let keys = read_keys(&path);
    assert_eq!(std::fs::read(&path)?, bytes);
    std::fs::remove_file(path)?;
    assert!(keys.contains(b), "a valid final line after invalid UTF-8 was lost");
    assert_eq!(keys, HashSet::from([a.to_owned(), b.to_owned()]));
    Ok(())
}

#[test]
fn hint_scan_stops_on_a_read_error_without_accepting_the_incomplete_line() {
    struct Failed;
    impl Read for Failed {
        fn read(&mut self, _: &mut [u8]) -> io::Result<usize> {
            Err(io::Error::other("read stopped"))
        }
    }

    let a = "0123456789abcdef0123456789abcdef";
    let b = "fedcba9876543210fedcba9876543210";
    // The error arrives after 32 bytes but before an actual delimiter or EOF.
    for suffix in [b, &"x".repeat(128)] {
        let input = format!("{a}\n{suffix}");
        let reader = BufReader::with_capacity(3, input.as_bytes().chain(Failed));
        assert_eq!(read_key_lines(reader), HashSet::from([a.to_owned()]));
    }
}

#[test]
fn packed_keys_round_trip_the_hex_the_files_hold() {
    let text = "0123456789abcdef00112233445566ff";
    let key = Key::of(text);
    assert_eq!(key.0[0], 0x01);
    assert_eq!(key.0[15], 0xff);
    assert_eq!(key.to_string(), text);
    assert_eq!(std::mem::size_of::<Key>(), 16, "no heap block per key");
    assert_eq!(std::mem::size_of::<ShaderKey>(), 8);
    // Every key `make` gives packs back to the same text.
    let made = super::super::make::key_of(std::iter::once(("vertex", "0123456789abcdef")), None);
    assert_eq!(Key::of(&made).to_string(), made);
    // Anything else still meets itself, and not a hex key.
    for odd in ["", "short", "0123456789ABCDEF0123456789ABCDEF", "0123456789abcdef0123456789abcdeg"] {
        assert_eq!(Key::of(odd), Key::of(odd));
        assert!(Key::of(odd) != Key::of("0123456789abcdef0123456789abcdef"), "{odd:?}");
    }
    // A container's packed hash is the one its logged hash packs to.
    let container = b"some container bytes";
    let logged = &blake3::hash(container).to_hex()[..16];
    assert!(ShaderKey::of_container(container) == ShaderKey::of(logged));
}

#[test]
fn packed_key_files_read_as_the_text_ones() -> io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("larp-packed-keys-{}-{nonce}", std::process::id()));
    let one = Key::of(&format!("{:032x}", 1));
    let two = Key::of(&format!("{:032x}", 2));
    append_keys(&path, &[one, two, one])?;
    assert_eq!(std::fs::read_to_string(&path)?, format!("{one}\n{two}\n{one}\n"));
    assert_eq!(read_packed_keys(&path), HashSet::from([one, two]));
    assert_eq!(read_keys(&path), HashSet::from([one.to_string(), two.to_string()]));
    std::fs::remove_file(path)
}

#[test]
fn text_keys_append_once_per_line_and_read_as_a_set() -> io::Result<()> {

    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("larp-keys-{}-{nonce}", std::process::id()));
    let one = format!("{:032x}", 1);
    let two = format!("{:032x}", 2);
    append_keys(&path, &[one.clone(), two.clone()])?;
    append_keys(&path, std::slice::from_ref(&one))?;
    assert_eq!(std::fs::read_to_string(&path)?, format!("{one}\n{two}\n{one}\n"));
    assert_eq!(read_keys(&path), HashSet::from([one, two]));
    std::fs::remove_file(path)
}

#[test]
fn a_key_appended_after_a_torn_last_line_is_read_back() -> io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let path = std::env::temp_dir().join(format!("larp-keys-torn-{}-{nonce}", std::process::id()));
    let whole = "0123456789abcdef0123456789abcdef";
    let last = "00112233445566778899aabbccddeeff";
    let next = "fedcba9876543210fedcba9876543210".to_owned();
    // Cut after the first newline, anywhere in the second key, or just before its newline.
    for end in 0..=last.len() {
        let prefix = format!("{whole}\n{}", &last[..end]);
        std::fs::write(&path, &prefix)?;
        append_keys(&path, std::slice::from_ref(&next))?;
        let after = read_keys(&path);
        let bytes = std::fs::read(&path)?;
        std::fs::remove_file(&path)?;
        assert!(after.contains(whole));
        assert!(after.contains(&next), "new key lost after {end} bytes of the last key");
        if end == last.len() {
            assert!(after.contains(last));
        }
        let separator = if end == 0 { "" } else { "\n" };
        assert_eq!(bytes, format!("{prefix}{separator}{next}\n").as_bytes());
    }
    Ok(())
}

#[test]
fn an_unreadable_cache_is_not_treated_as_empty() -> std::io::Result<()> {
    use std::os::windows::fs::OpenOptionsExt;

    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-locked-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&dir)?;
    assert_eq!(load_disk(&dir)?.shaders_whole, 0);
    let shader = dir.join(SHADERS_FILE);
    let pipeline = dir.join(FILE);
    let shaders_whole = append(&shader, 0, SHADERS_TAG, [b"first".as_slice()].into_iter())?;
    let body = Record::new(false).body();
    let whole = append(&pipeline, 0, TAG, [body.as_slice()].into_iter())?;
    for path in [&pipeline, &shader] {
        let lock = std::fs::OpenOptions::new().read(true).share_mode(0).open(path)?;
        assert!(load_disk(&dir).is_err());
        drop(lock);
        let disk = load_disk(&dir)?;
        assert_eq!((disk.whole, disk.shaders_whole), (whole, shaders_whole));
        assert_eq!((disk.keys.len(), disk.shaders.len()), (1, 1));
    }
    std::fs::remove_file(shader)?;
    std::fs::remove_file(pipeline)?;
    std::fs::remove_dir(dir)
}

#[test]
fn append_replaces_an_incomplete_tail_and_writes_the_tag_once() -> std::io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-created-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&dir)?;
    let path = dir.join(SHADERS_FILE);
    let large = vec![3; 2 * 1024 * 1024];
    let whole = append(&path, 0, SHADERS_TAG, [large.as_slice()].into_iter())?;
    let mut expected = SHADERS_TAG.to_vec();
    expected.extend_from_slice(&(large.len() as u32).to_le_bytes());
    expected.extend_from_slice(&large);
    assert_eq!(whole, expected.len() as u64);
    std::fs::OpenOptions::new().append(true).open(&path)?.write_all(&[20, 0, 0, 0, 1, 2, 3, 4])?;
    let indexed = load_disk(&dir)?;
    assert_eq!(indexed.shaders_whole, whole);
    assert_eq!(indexed.shaders.len(), 1);
    let end = append(&path, indexed.shaders_whole, SHADERS_TAG, [b"ok".as_slice()].into_iter())?;
    expected.extend_from_slice(&[2, 0, 0, 0, b'o', b'k']);
    assert_eq!(end, expected.len() as u64);
    assert_eq!(std::fs::read(&path)?, expected);
    std::fs::remove_file(path)?;
    std::fs::remove_dir(dir)
}

fn hex_key(n: u32) -> String {
    format!("{n:032x}")
}

#[test]
fn run_lines_keep_each_keys_last_run_and_pass_over_corrupt_lines() {
    let one = hex_key(1);
    let two = hex_key(2);
    let text = format!(
        "{one} 3\n{two} 1\r\n{one} 7\n{one} 5\nnot a key 9\n{two}\n{two} x1\n{two}  2\n{} 4\n{two} 99999999999\n{two} 4",
        "A".repeat(32)
    );
    let (runs, lines) = read_run_lines(io::Cursor::new(text.into_bytes()));
    assert_eq!(lines, 5);
    assert_eq!(runs.len(), 2);
    assert_eq!(runs[&Key::of(&one)], 7);
    assert_eq!(runs[&Key::of(&two)], 4, "an unterminated last line reads too");
    // A line too long to be one is passed over without ending the scan.
    let long = format!("{one} 1{}\n{two} 6\n", "9".repeat(4096));
    let (runs, lines) = read_run_lines(io::Cursor::new(long.into_bytes()));
    assert_eq!((runs.len(), lines), (1, 1));
    assert_eq!(runs[&Key::of(&two)], 6);
}

#[test]
fn only_tight_cards_trim_the_drawn_preload_and_it_can_be_turned_off() {
    const GIB: u64 = 1 << 30;
    // An RTX 4060 (7.0 GB budget) and a 12 GB card trim; a 16 GB RTX 4080 never.
    assert_eq!(keep_runs(Some(7 * GIB), None), Some(DRAWN_KEEP_RUNS));
    assert_eq!(keep_runs(Some(DRAWN_TRIM_CARD), None), Some(DRAWN_KEEP_RUNS));
    assert_eq!(keep_runs(Some(DRAWN_TRIM_CARD + 1), None), None);
    assert_eq!(keep_runs(Some(15 * GIB), Some("3")), None);
    // No figures (offline preparation) or no usable budget: every key.
    assert_eq!(keep_runs(None, None), None);
    assert_eq!(keep_runs(Some(0), None), None);
    // LARP_DRAWN_KEEP_RUNS.
    for off in ["0", " off ", "false", "no"] {
        assert_eq!(keep_runs(Some(7 * GIB), Some(off)), None, "{off:?}");
    }
    assert_eq!(keep_runs(Some(7 * GIB), Some(" 3 ")), Some(3));
    assert_eq!(keep_runs(Some(7 * GIB), Some("lots")), Some(DRAWN_KEEP_RUNS));
}

#[test]
fn the_drawn_preload_keeps_the_last_runs_and_old_keys_age_out() {
    let keys: HashSet<String> = (0..5).map(hex_key).collect();
    // Key 0 has no run (drawn before runs were kept); key 4 was drawn in this run.
    let runs = HashMap::from([
        (Key::of(&hex_key(1)), 2),
        (Key::of(&hex_key(2)), 9),
        (Key::of(&hex_key(3)), 10),
        (Key::of(&hex_key(4)), 12),
    ]);
    let keep = 3;
    // Early runs keep even the keys with no run.
    let (kept, trimmed) = trim_drawn(keys.clone(), &runs, keep, keep);
    assert_eq!((kept.len(), trimmed), (5, 0));
    // Run 12: the last three runs are 9 to 11 (and this one).
    let (kept, trimmed) = trim_drawn(keys.clone(), &runs, 12, keep);
    assert_eq!(trimmed, 2);
    assert_eq!(kept, HashSet::from([hex_key(2), hex_key(3), hex_key(4)]));
    assert!(recent(Some(9), 12, 3) && !recent(Some(8), 12, 3));
    assert!(recent(None, 3, 3) && !recent(None, 4, 3));
    assert!(recent(Some(u32::MAX), 1, 0), "a run from the future is never trimmed");
}

#[test]
fn the_runs_file_appends_reads_back_and_is_rewritten_without_the_forgotten() -> io::Result<()> {
    let nonce = std::time::UNIX_EPOCH.elapsed().unwrap().as_nanos();
    let dir = std::env::temp_dir().join(format!("larp-drawn-runs-{}-{nonce}", std::process::id()));
    std::fs::create_dir_all(&dir)?;
    let path = dir.join(DRAWN_RUNS_FILE);
    let (a, b, c) = (Key::of(&hex_key(10)), Key::of(&hex_key(11)), Key::of(&hex_key(12)));
    append_keys(&path, &[RunLine(a, 1), RunLine(b, 1)])?;
    append_keys(&path, &[RunLine(a, 70), RunLine(c, 2)])?;
    assert_eq!(std::fs::read_to_string(&path)?, format!("{a} 1\n{b} 1\n{a} 70\n{c} 2\n"));
    let (runs, lines) = read_runs(&path);
    assert_eq!(lines, 4);
    assert_eq!(runs, HashMap::from([(a, 70), (b, 1), (c, 2)]));
    // Run 66: `b` (run 1) is past the 64 forgotten runs, `c` (run 2) not quite.
    rewrite_runs(&path, &runs, 66)?;
    let (rewritten, lines) = read_runs(&path);
    assert_eq!(lines, 2);
    assert_eq!(rewritten, HashMap::from([(a, 70), (c, 2)]));
    assert!(!dir.join("drawn-runs.txt.new").exists());
    std::fs::remove_file(path)?;
    std::fs::remove_dir(dir)
}

use super::cold::{
    COLD_AFTER_S, Cold, LEAST_AFTER_S, OVER_COLD_AFTER_S, SWEEP_EVERY_US, SWEEP_MOST, When,
    after_us_from, when_from,
};

const MINUTE_US: u64 = 60_000_000;
const AFTER_US: u64 = 2 * MINUTE_US;

#[test]
fn no_cold_pipeline_is_let_go_without_memory_pressure() {
    let mut cold = Cold::default();
    for n in 0..100 {
        cold.made(&hex_key(n), n, 0);
    }
    // Level 0 on a card with room: an hour later, nothing.
    let mut retired = Vec::new();
    assert_eq!(cold.sweep(60 * MINUTE_US, AFTER_US, SWEEP_MOST, false, |h| retired.push(h)), 0);
    assert!(retired.is_empty());
    assert_eq!(cold.len(), 100);
}

#[test]
fn under_pressure_only_stale_pipelines_go_and_to_the_retire_queue() {
    let mut cold = Cold::default();
    let now = 20 * MINUTE_US;
    // A cutscene's pipeline drawn 15 minutes ago, an interior's 6.
    cold.made(&hex_key(1), "cutscene", 5 * MINUTE_US);
    cold.made(&hex_key(2), "interior", 0);
    cold.drawn(&hex_key(2), 14 * MINUTE_US);
    // Drawn exactly the cold age ago, or a minute ago: hot.
    cold.made(&hex_key(3), "street", 0);
    cold.drawn(&hex_key(3), now - AFTER_US);
    cold.made(&hex_key(4), "car", now - MINUTE_US);
    // A draw never moves a last draw back.
    cold.drawn(&hex_key(1), 0);
    // The retire queue holds what goes until the submissions finish.
    let mut retiring = Vec::new();
    assert_eq!(cold.sweep(now, AFTER_US, SWEEP_MOST, true, |h| retiring.push(h)), 2);
    retiring.sort_unstable();
    assert_eq!(retiring, ["cutscene", "interior"]);
    assert_eq!(cold.len(), 2);
    // Drawn again, made again from its blob: tracked anew.
    assert!(cold.made(&hex_key(1), "cutscene again", now).is_none());
    assert_eq!(cold.len(), 3);
    // A shorter age lets the street's go a second later.
    assert_eq!(cold.sweep(now + SWEEP_EVERY_US, AFTER_US - MINUTE_US / 2, SWEEP_MOST, true, |h| retiring.push(h)), 1);
    assert_eq!(retiring.last(), Some(&"street"));
}

#[test]
fn a_sweep_lets_go_of_the_oldest_first_at_most_once_a_second() {
    let mut cold = Cold::default();
    let count = SWEEP_MOST as u32 + 44;
    for n in 0..count {
        cold.made(&hex_key(n), n, u64::from(n));
    }
    let now = AFTER_US + 10 * MINUTE_US;
    let mut retired = Vec::new();
    assert_eq!(cold.sweep(now, AFTER_US, SWEEP_MOST, true, |h| retired.push(h)), SWEEP_MOST);
    retired.sort_unstable();
    assert_eq!(retired, (0..SWEEP_MOST as u32).collect::<Vec<_>>(), "the oldest draws first");
    // Within a second of the last look: nothing, whatever the pressure.
    assert_eq!(cold.sweep(now + SWEEP_EVERY_US - 1, AFTER_US, SWEEP_MOST, true, |_| unreachable!()), 0);
    assert_eq!(cold.sweep(now + SWEEP_EVERY_US, AFTER_US, SWEEP_MOST, true, |h| retired.push(h)), 44);
    assert_eq!(cold.len(), 0);
    // A sweep with no pressure does not count as a look.
    let mut cold = Cold::default();
    cold.made(&hex_key(0), 0, 0);
    assert_eq!(cold.sweep(now, AFTER_US, SWEEP_MOST, false, |_| unreachable!()), 0);
    assert_eq!(cold.sweep(now, AFTER_US, SWEEP_MOST, true, |_| {}), 1);
}

#[test]
fn dusk_lets_the_days_pipelines_go_in_bounded_sweeps_and_keeps_every_night_one() {
    let mut cold = Cold::default();
    let dusk = 30 * MINUTE_US;
    // The afternoon's: 3,000 pipelines last drawn between minutes 5 and 15.
    let day = 3000u32;
    for n in 0..day {
        cold.made(&hex_key(n), n, 5 * MINUTE_US + u64::from(n) * 200_000);
    }
    // Dusk: 800 night pipelines made over the last 40 s, 200 drawn all day
    // long (the HUD, roads), and one last drawn 20 s inside the cold age
    // (longer than the sweeps take).
    for n in day..day + 800 {
        cold.made(&hex_key(n), n, dusk - 40_000_000 + u64::from(n - day) * 50_000);
    }
    for n in day + 800..day + 1000 {
        cold.made(&hex_key(n), n, 0);
        cold.drawn(&hex_key(n), dusk);
    }
    let edge = day + 1000;
    cold.made(&hex_key(edge), edge, dusk - AFTER_US + 20 * SWEEP_EVERY_US);
    // Under pressure, a sweep a second, each at most SWEEP_MOST, oldest first.
    let mut retired = Vec::new();
    let mut now = dusk;
    let mut sweeps = 0;
    loop {
        let before = retired.len();
        let gone = cold.sweep(now, AFTER_US, SWEEP_MOST, true, |h| retired.push(h));
        assert!(gone <= SWEEP_MOST);
        assert_eq!(cold.sweep(now + SWEEP_EVERY_US / 2, AFTER_US, SWEEP_MOST, true, |_| unreachable!()), 0);
        if gone == 0 {
            break;
        }
        let swept = &retired[before..];
        assert!(swept.iter().all(|&n| n < day), "only the day's go");
        let oldest = swept.iter().min().unwrap();
        assert!(retired[..before].iter().all(|n| n < oldest), "the older ones went first");
        sweeps += 1;
        now += SWEEP_EVERY_US;
    }
    assert_eq!(sweeps, (day as usize).div_ceil(SWEEP_MOST));
    retired.sort_unstable();
    assert_eq!(retired, (0..day).collect::<Vec<_>>());
    // Every night, hot and just-drawn pipeline stays: nothing made again.
    assert_eq!(cold.len(), 1001);
}

#[test]
fn the_cold_switches_read_their_settings() {
    // LARP_COLD_PSO_EVICT: nothing goes by itself.
    for never in [None, Some(""), Some(" "), Some("0"), Some("off"), Some(" FALSE "), Some("no")] {
        assert_eq!(when_from(never), When::Never, "{never:?}");
    }
    for short in ["1", "on", " TRUE "] {
        assert_eq!(when_from(Some(short)), When::Short, "{short}");
    }
    assert_eq!(when_from(Some(" Always")), When::Always);
    // LARP_COLD_PSO_AFTER_S: 20 minutes, 5 past the budget, at least 30 s.
    assert_eq!(after_us_from(None, false), COLD_AFTER_S * 1_000_000);
    assert_eq!(after_us_from(None, true), OVER_COLD_AFTER_S * 1_000_000);
    assert_eq!(after_us_from(Some("600"), true), 600_000_000);
    assert_eq!(after_us_from(Some(" 240 "), false), 240_000_000);
    assert_eq!(after_us_from(Some("5"), false), LEAST_AFTER_S * 1_000_000);
    assert_eq!(after_us_from(Some("soon"), false), COLD_AFTER_S * 1_000_000);
}
