use super::*;

const FAULT: &str = "larp: unhandled exception 0xc0000005 at nvwgf2umx.dll+0x460b97 (read 0x444: nothing mapped there)";
const REPORTER: &str = "larp: unhandled exception 0x80000003 at larp-image-b99f876b74d4a77f.dll+0x22106e0";

#[test]
fn only_the_last_report_of_the_process_counts() {
    let e = evidence(&[
        "larp: first-chance exception 0xc0000005 at other.dll+0x1\n  #0  other.dll+0x1",
        "larp: unhandled exception 0xc0000005 at other.dll+0x2\n  #0  other.dll+0x2",
        "  title said: unhandled exception 0xc0000005 at quoted.dll+0x3",
        FAULT,
        "  rax 0x0 rbx 0x444",
        "  #0  nvwgf2umx.dll+0x460b97\n  #1  vikings-larp.exe+0x10\n  #2  0x7ff612340000",
        "  title said: frame 12",
        "  #3  late.dll+0x1",
    ]);
    let fault = e.cause(ACCESS_VIOLATION).unwrap();
    assert_eq!((fault.module.as_str(), fault.offset), ("nvwgf2umx.dll", 0x460b97));
    assert_eq!(fault.stack, ["nvwgf2umx.dll", "vikings-larp.exe", "0x7ff612340000"]);
    assert_eq!(fault.lines.len(), 2);
    assert!(fault.in_nvidia_compiler() && !fault.in_game());
    assert!(!evidence(&[&FAULT.replace("460b97", "460b98")]).cause(ACCESS_VIOLATION).unwrap().in_nvidia_compiler());
    // A place without a module still has its code.
    let e = evidence(&["larp: unhandled exception 0xc00000fd at 0x7ff612340000 (rsp 0x10)"]);
    assert!(e.cause(0xC000_00FD).is_some_and(|fault| fault.module.is_empty()));
}

#[test]
fn a_fail_fast_and_the_crash_reporter_only_follow_the_fault() {
    let e = evidence(&[FAULT, REPORTER, "  #0  larp-image-b99f876b74d4a77f.dll+0x22106e0"]);
    for exit in [BREAKPOINT, FAIL_FAST, ACCESS_VIOLATION, 1] {
        assert_eq!(e.cause(exit).map(|fault| fault.code), Some(ACCESS_VIOLATION), "{exit:x}");
    }
    assert!(e.cause(ACCESS_VIOLATION).unwrap().stack.is_empty());
    // Another breakpoint, or another exception, is not explained by an earlier report.
    assert!(evidence(&[FAULT]).cause(BREAKPOINT).is_none());
    assert!(evidence(&[FAULT]).cause(0xE06D_7363).is_none());
    assert!(evidence(&[FAULT]).cause(FAIL_FAST).is_some());
    let own = REPORTER.replace("22106e0", "2219650");
    assert_eq!(evidence(&[FAULT, &own]).cause(BREAKPOINT).unwrap().offset, 0x2219650);
    assert_eq!(evidence(&[REPORTER]).cause(BREAKPOINT).unwrap().offset, 0x22106e0);
}

#[test]
fn a_panic_a_thread_recovered_from_does_not_explain_a_later_crash() {
    let panic = "thread 'mips' (12) panicked at crates\\larp-gpu\\src\\mips.rs:42:5:";
    let e = evidence(&[panic, "index out of bounds"]);
    for exit in [1, 101, FAIL_FAST] {
        assert_eq!(e.fatal_panic(exit), Some("panicked at crates\\larp-gpu\\src\\mips.rs:42:5:"));
    }
    for exit in [ACCESS_VIOLATION, 0x887A_0005, 78] {
        assert_eq!(e.fatal_panic(exit), None, "{exit:x}");
    }
    assert_eq!(evidence(&[panic, FAULT]).fatal_panic(FAIL_FAST), None);
    // The last one counts, unless it is Rust's own about the one before.
    let last = "thread 'main' (1) panicked at apps\\larp\\src\\run.rs:7:1:";
    let own = "thread 'main' (1) panicked at /rustc/ab/library/core\\src\\panicking.rs:225:5:";
    let e = evidence(&[panic, last, own, "panic in a function that cannot unwind"]);
    assert!(e.fatal_panic(FAIL_FAST).unwrap().contains("run.rs:7"));
}

#[test]
fn a_memory_refusal_explains_a_crash_soon_after() {
    let refusal = "larp: Windows commit limit reached while committing 65536 bytes of physical pages: The paging file is too small for this operation to complete. (os error 1455).";
    let mut e = Evidence::default();
    e.observe(refusal, 100);
    assert!(e.out_of_commit(130) && !e.out_of_commit(131));
    e.observe(FAULT, 120);
    assert!(e.out_of_commit(500), "the crash report took long");
    e.observe(FAULT, 200);
    assert!(!e.out_of_commit(200));
    assert!(!evidence(&[FAULT]).out_of_commit(100));
}

#[test]
fn mods_and_rtss_are_named_by_the_stack_of_the_fault_only() {
    let loaded = "Mod LV NativeUI loaded (C:\\Game\\mods\\LV NativeUI.dll).";
    let stack = "larp: unhandled exception 0xc0000005 at larp-image-b99f876b74d4a77f.dll+0x1234\n  #0  larp-image-b99f876b74d4a77f.dll+0x1234\n  #1  lv nativeui.dll+0x20";
    let e = evidence(&[loaded, stack]);
    assert_eq!(e.mod_near(e.cause(ACCESS_VIOLATION).unwrap()), Some("LV NativeUI.dll"));
    for lines in [&[stack][..], &[loaded, FAULT]] {
        let e = evidence(lines);
        assert_eq!(e.mod_near(e.cause(ACCESS_VIOLATION).unwrap()), None);
    }
    let frames = ["NvPresent64.dll+0x1", "RTSSHooks64.dll+0x2", "sl.dlss_g.dll+0x3"];
    let report = |frames: &[&str]| {
        let frames = frames.iter().enumerate().map(|(i, frame)| format!("\n  #{i:<2} {frame}"));
        evidence(&[&format!("{FAULT}{}", frames.collect::<String>())])
    };
    assert!(report(&frames).cause(ACCESS_VIOLATION).unwrap().through_rtss());
    assert!(!report(&frames[1..]).cause(ACCESS_VIOLATION).unwrap().through_rtss());
}

#[test]
fn a_game_file_that_cannot_be_read_is_named_only_with_two_reasons() {
    let stop = REPORTER.replace("22106e0", "4da6315");
    let read = |archive: &str, offset: u32, why: &str| {
        format!("2026-12-12T12:06:13.169408Z  WARN larp_hle::modules::dstorage: dstorage: request failed: {why} options=0x1 archive=\"{archive}\" offset={offset} source_size=426 read=426 destination_size=672 intermediate_size=0 tag=0 name=\"\" hr=0x8007000d")
    };
    let bad = |offset| read("levels.rpf", offset, "zlib (incorrect header check)");
    let why = |lines: &[&str]| evidence(lines).cause(BREAKPOINT).unwrap().read.clone();
    assert_eq!(why(&[&bad(1), &bad(2), &stop]), Some((BadRead::Damaged, "levels.rpf".into())));
    let zeros = read("levels.rpf", 1, "zlib (archive record was all zeros on both reads)");
    assert_eq!(why(&[&zeros, &zeros, &stop]), Some((BadRead::Zeros, "levels.rpf".into())));
    let gone = read("levels.rpf", 1, "reading the source").replace("read=426", "read=0").replace("0x8007000d", "0x800701b1");
    let other = gone.replace("levels", "packs");
    assert_eq!(why(&[&gone, &other, &stop]), Some((BadRead::DriveLost, "packs.rpf".into())));
    // The crash reporter's own breakpoint comes last.
    assert!(why(&[&bad(1), &bad(2), &stop, REPORTER]).is_some());

    let good = "WARN larp_hle::modules::dstorage::inflate_cache: dstorage: retried archive read with zlib-rs archive=\"levels.rpf\" offset=2 requested=426 read=426 suffix_read=0 digest=ab changed=true written=672 recovered=true";
    assert!(why(&[&bad(1), &bad(2), &good.replace("offset=2", "offset=3"), &stop]).is_some());
    for lines in [
        vec![bad(1), stop.clone()],
        vec![bad(1), bad(2), good.to_owned(), stop.clone()],
        vec![bad(1), bad(2), REPORTER.replace("22106e0", "1234")],
        vec![bad(1), zeros.clone(), stop.clone()],
        // Two archives: rather the memory than the files.
        vec![bad(1), read("anim.rpf", 2, "zlib (incorrect header check)"), stop.clone()],
        vec![bad(1), bad(2).replace("read=426", "read=425"), stop.clone()],
        vec![bad(1), read("levels.rpf", 2, "zlib (no memory for retry)"), stop.clone()],
        vec![gone.clone(), gone.replace("0x800701b1", "0x8007045d"), stop.clone()],
    ] {
        assert_eq!(why(&lines.iter().map(String::as_str).collect::<Vec<_>>()), None, "{lines:?}");
    }
    let mut late = evidence(&[&bad(1), &bad(2)]);
    late.observe(&stop, 104);
    assert_eq!(late.cause(BREAKPOINT).unwrap().read, None);
}

#[test]
fn the_file_is_read_for_this_process_and_start_only() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("crashes.log");
    let other = FAULT.replace("nvwgf2umx", "other");
    let frames: String = (0..40).map(|i| format!("  #{i:<2} vikings-larp.exe+0x{i:x}\n")).collect();
    let text = format!(
        "unix time 16, process 42\n{other}\nunix time 18, process 142\n{other}\n\
         unix time 19, process 42\n{FAULT}\n{frames}  title said: unix time 20, process 43\n\n\
         unix time 20, process 42\n{REPORTER}\nunix time 21, process 142\n{other}\n"
    );
    std::fs::write(&file, text).unwrap();
    let e = Evidence::from_file(&file, 42, 17);
    let fault = e.cause(BREAKPOINT).unwrap();
    assert_eq!((fault.module.as_str(), fault.stack.len(), fault.at), ("nvwgf2umx.dll", 40, 19));
    for (file, process, started) in [(&file, 42, 21), (&file, 4, 0), (&temp.path().join("none.log"), 42, 0)] {
        assert!(Evidence::from_file(file, process, started).fault.is_none());
    }
    // Stderr keeps its own report and takes the fault it lost.
    let mut lost = evidence(&[REPORTER]);
    lost.complete(Evidence::from_file(&file, 42, 17));
    assert_eq!(lost.cause(BREAKPOINT).unwrap().module, "nvwgf2umx.dll");
    let mut whole = evidence(&[&other]);
    whole.complete(Evidence::from_file(&file, 42, 17));
    assert_eq!(whole.cause(ACCESS_VIOLATION).unwrap().module, "other.dll");
}

#[test]
fn a_report_cut_short_on_stderr_is_completed_from_the_file() {
    let frames: Vec<String> = (0..12).map(|i| format!("  #{i:<2} module{i}.dll+0x{i:x}")).collect();
    let (first, rest) = (frames[..4].join("\n"), frames[4..].join("\n"));
    let report = |module: &str| format!("{FAULT}\n  rax 0x0\n{}\n{REPORTER}", frames.join("\n").replace("module2.", module));
    // The log's thread writes to stderr while the report is printed: after a line of it, or before
    // the end of that line, which is written on its own.
    for log in ["\n2026-12-25T20:52:00Z  INFO larp: frame 12\n", "2026-12-25T20:52:00Z  INFO larp: frame 12\n\n"] {
        let mut cut = evidence(&[FAULT, "  rax 0x0", &format!("{first}{log}{rest}")]);
        assert_eq!(cut.cause(ACCESS_VIOLATION).unwrap().stack.len(), 4);
        assert!(cut.cause(BREAKPOINT).is_none());
        cut.complete(evidence(&[&report("module2.")]));
        assert_eq!(cut.cause(ACCESS_VIOLATION).unwrap().stack.len(), 12);
        // That the crash reporter followed can be lost as well.
        assert_eq!(cut.cause(BREAKPOINT).unwrap().code, ACCESS_VIOLATION);
    }
    // Another report: stderr keeps its own.
    for file in [report("other."), report("module2.").replace("0x444", "0x448")] {
        let mut cut = evidence(&[FAULT, &first]);
        cut.complete(evidence(&[&file]));
        assert_eq!(cut.cause(ACCESS_VIOLATION).unwrap().stack.len(), 4);
        assert!(cut.cause(BREAKPOINT).is_none());
    }
}
