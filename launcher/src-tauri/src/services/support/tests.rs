use super::*;

fn anon() -> Anonymizer {
    Anonymizer::new(Some(r"C:\Users\Jane.Doe"), Some("Jane.Doe"))
}

#[test]
fn user_folder_and_name_become_user_in_both_slash_styles() {
    let a = anon();
    assert_eq!(
        a.clean(r"C:\Users\jane.doe\AppData\Roaming\x.log"),
        r"<USER>\AppData\Roaming\x.log"
    );
    assert_eq!(a.clean("c:/users/JANE.DOE/Desktop"), "<USER>/Desktop");
    assert_eq!(
        a.clean(r#"{"p":"C:\\Users\\Jane.Doe\\x"}"#),
        r#"{"p":"<USER>\\x"}"#
    );
    assert_eq!(a.clean("logged in as Jane.Doe today"), "logged in as <USER> today");
    assert_eq!(a.clean(r"D:\Games\jane.doe\x"), r"D:\Games\<USER>\x");
}

#[test]
fn a_letter_that_changes_length_in_lower_case_hides_nothing() {
    let a = Anonymizer::new(Some("C:\\Users\\\u{130}brahim"), Some("\u{130}brahim"));
    assert_eq!(a.clean("c:\\users\\\u{130}BRAHIM\\x.log of \u{130}brahim"), "<USER>\\x.log of <USER>");
    assert_eq!(anon().clean("\u{130} C:\\Users\\Jane.Doe\\x, jane.doe"), "\u{130} <USER>\\x, <USER>");
    let greek = Anonymizer::new(None, Some("\u{39d}\u{3af}\u{3ba}\u{3bf}\u{3c2}"));
    assert_eq!(greek.clean("\u{39d}\u{38a}\u{39a}\u{39f}\u{3a3}"), "<USER>");
}

#[test]
fn user_name_is_replaced_only_as_a_whole_word() {
    let a = Anonymizer::new(None, Some("al"));
    assert_eq!(a.clean("normal value al"), "normal value <USER>");
}

#[test]
fn secrets_are_redacted() {
    let a = anon();
    assert_eq!(a.clean("token=abc123 next=1"), "token=<REDACTED> next=1");
    assert_eq!(
        a.clean(r#"{"apiKey": "zzz", "ok": "yes"}"#),
        r#"{"apiKey": <REDACTED>, "ok": "yes"}"#
    );
    assert_eq!(a.clean("Authorization: Bearer abc.def"), "Authorization: <REDACTED>");
    assert_eq!(a.clean("header Bearer xyz end"), "header Bearer <REDACTED> end");
    assert!(
        !a.clean("posting to https://discord.com/api/webhooks/1/abc")
            .contains("abc")
    );
    assert_eq!(a.clean("LARP_PASSWORD=hunter2"), "LARP_PASSWORD=<REDACTED>");
}

#[test]
fn ordinary_lines_are_untouched() {
    let a = anon();
    for line in [
        r"D:\Games\GTA\vikings-larp.exe",
        "fps: 60 frame time: 16.6 ms",
        "https://github.com/recompdev/tequila",
        "LARP_SUBRENDER_WORKERS=5",
    ] {
        assert_eq!(a.clean(line), line);
    }
}

#[test]
fn the_digest_covers_the_last_session_only() {
    let mut log = String::from("[launcher] Play \u{2022} D:\\old\\vikings-larp.exe\n[stderr] 2026-12-18T10:00:00.000000Z  WARN a: old warning\n");
    log.push_str("[launcher] Play \u{2022} D:\\new\\vikings-larp.exe\n");
    log.push_str("[stderr] 2026-12-19T01:28:44.550079Z  INFO vikings_larp: vikings-larp build version=\"0.4.3\"\n");
    for i in 0..30 {
        log.push_str(&format!("[stderr] 2026-12-19T01:30:{:02}.000000Z  INFO larp_gpu::t4: P78 counters n={i}\n", i % 60));
    }
    for i in 0..5 {
        log.push_str(&format!("[stderr] 2026-12-19T01:31:0{i}.000000Z  WARN larp_gpu::host: hitch: dt_ms={}.2\n", 60 + i));
    }
    log.push_str("[stderr] 2026-12-19T01:32:00.000000Z ERROR larp_gpu::streamline: missing tag\n");
    log.push_str("[stdout] settings       menu: neural_rendering off -> on, at once\n");
    log.push_str("[launcher] Play finished\n");
    let d = digest(&log, 300, &anon());
    assert!(!d.warnings.iter().any(|(_, l)| l.contains("old warning")));
    assert_eq!(d.warnings[0].0, 1);
    assert!(d.warnings[0].1.contains("missing tag"));
    assert_eq!(d.warnings[1].0, 5);
    assert!(d.key_lines.iter().any(|l| l.contains("build version")));
    assert!(d.key_lines.iter().any(|l| l.contains("neural_rendering off -> on")));
    assert!(d.key_lines.iter().any(|l| l.contains("Play finished")));
    assert_eq!(d.periodic_left_out, 30);
    assert!(!d.tail.contains("P78"));
    assert!(d.tail.contains("hitch"));
}

#[test]
fn a_failure_keeps_its_end_and_a_cut_line_keeps_no_part_of_the_user_folder() {
    let filler = "x".repeat(LINE_CUT - 65);
    // The cut falls inside the user folder.
    let path = format!("[stderr] 2026-12-19T01:28:44.550079Z  WARN larp: {filler} {}", r"C:\Users\Jane.Doe\AppData\Roaming\x.log");
    assert!(path.chars().count() > LINE_CUT && path.find("Jane").unwrap() < LINE_CUT);
    let reason = "dxgi_removal_reason=0x887a0007";
    let failure = format!("[stderr] larp: host GPU failure: {filler}{filler}; device removed: gone; {reason}");
    let d = digest(&format!("[launcher] Play \u{2022} x\n{path}\n{failure}\n"), 300, &anon());
    assert!(d.key_lines.iter().any(|l| l.ends_with(reason)));
    assert!(d.tail.ends_with(reason));
    for text in [&d.warnings[0].1, &d.tail] {
        assert!(!text.to_lowercase().contains("jane"), "{text}");
    }
    let long = format!("[stderr] larp: {}", "y".repeat(3 * FAILURE_CUT));
    assert!(cut(&long, &anon()).len() < FAILURE_CUT + 20);
}

/// `TEQUILA_BUNDLE_SAMPLE=<launcher.log> cargo test -- --ignored print_a_real_digest --nocapture`
#[test]
#[ignore = "reads a real launcher.log named by TEQUILA_BUNDLE_SAMPLE"]
fn print_a_real_digest() {
    let path = std::env::var("TEQUILA_BUNDLE_SAMPLE").expect("TEQUILA_BUNDLE_SAMPLE");
    let log = read_end(Path::new(&path)).expect("log");
    let d = digest(&log, LOG_TAIL_LINES, &Anonymizer::from_env());
    println!("lines={} kinds={} key={} periodic_out={}", d.lines, d.warning_kinds, d.key_lines.len(), d.periodic_left_out);
    for l in &d.key_lines {
        println!("K {l}");
    }
    for (n, l) in &d.warnings {
        println!("W {n:>6}x {}", l.chars().take(160).collect::<String>());
    }
    println!("TAIL {} bytes", d.tail.len());
}

#[test]
fn shapes_ignore_numbers_and_the_time() {
    assert_eq!(
        shape("[stderr] 2026-12-19T01:31:01.000000Z  WARN larp_gpu::host: hitch: dt_ms=61.2"),
        shape("[stderr] 2026-12-19T01:39:55.123456Z  WARN larp_gpu::host: hitch: dt_ms=79.8")
    );
}

#[test]
fn env_values_drop_personal_paths_and_secrets() {
    let mut s = String::new();
    write_env(
        &mut s,
        &[
            ("LARP_CACHE_DIR".into(), r"D:\Somewhere\cache".into()),
            ("LARP_TOKEN".into(), "x".into()),
            ("LARP_ASYNC_COMPUTE".into(), "0".into()),
        ],
        "",
    );
    assert!(s.contains(r"LARP_CACHE_DIR=<path>\cache"));
    assert!(s.contains("LARP_TOKEN=<REDACTED>"));
    assert!(s.contains("LARP_ASYNC_COMPUTE=0"));
    assert!(!s.contains("Somewhere"));
}
