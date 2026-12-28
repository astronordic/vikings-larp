use super::*;

#[test]
fn a_curly_apostrophe_does_not_end_a_quoted_path() {
    // PowerShell takes each of these for a single quote.
    assert_eq!(
        ps_single_quote("a'b\u{2018}c\u{2019}d\u{201a}e\u{201b}f"),
        "'a''b\u{2018}\u{2018}c\u{2019}\u{2019}d\u{201a}\u{201a}e\u{201b}\u{201b}f'"
    );
}

/// A refused prompt ends `Start-Process` as a missing program does, without asking anybody.
#[test]
fn an_elevated_call_that_did_not_start_is_no_success() {
    let missing = Path::new(r"C:\nowhere\vikings-larp-missing.exe");
    let run = |script: &str| {
        command("powershell.exe").args(["-NoProfile", "-NonInteractive", "-Command", script]).stderr(Stdio::null()).status().unwrap()
    };
    assert_eq!(run(&nvprofile_script(missing, Path::new(r"C:\"), None).replace("-Verb RunAs ", "")).code(), Some(1));
    let fix = crate::pcsetup::elevated_script("exit 0").replace("powershell.exe -Verb RunAs", r"C:\nowhere\missing.exe");
    assert!(fix.contains("nowhere"));
    assert_eq!(run(&fix).code(), Some(1));
}

/// The administrator's password can be another account's: the program then
/// runs as that account and must be told the player's folder.
#[test]
fn the_elevated_profile_is_written_for_the_player_s_account() {
    let (exe, root) = (Path::new(r"C:\O'Neil\vikings-larp.exe"), Path::new(r"C:\O'Neil"));
    let script = nvprofile_script(exe, root, Some(Path::new(r"C:\Users\O'Neil Doe\AppData\Local")));
    assert!(
        script.contains(r#"-ArgumentList 'nvprofile --dxcache "C:\Users\O''Neil Doe\AppData\Local\vikings-larp\dxcache"' "#),
        "{script}"
    );
    assert!(nvprofile_script(exe, root, None).contains("-ArgumentList 'nvprofile' "));
    let local = |name: &str| (name == "LOCALAPPDATA").then(|| r"C:\Local".into());
    assert_eq!(nvprofile_local(local), Some(PathBuf::from(r"C:\Local")));
    assert_eq!(nvprofile_local(|name| local(name).or((name == "LARP_CACHE_DIR").then(|| r"D:\cache".into()))), None);
    for (code, needs) in [(Some(0), false), (Some(1), false), (Some(2), true), (Some(3), false), (Some(4), true), (None, false)] {
        assert_eq!(nvprofile_needs_administrator(code), needs, "{code:?}");
    }
}

#[test]
fn sunset_theme_reaches_the_overlay_as_the_sunset_preset() {
    let env = overlay_theme_env(&config::Theme::default());
    assert!(env.starts_with("sunset;"), "{env}");
    assert!(env.contains("bg=#07142b") && env.contains("accent=#ff74be"), "{env}");
}

#[test]
fn a_lost_device_is_remembered_until_a_run_ends_well() {
    let temp = tempfile::tempdir().unwrap();
    let mark = device_lost_mark(temp.path());
    // Lost, ended well, and whether the next start writes details.
    for (lost, ended_well, next) in [
        (false, true, false),
        (false, false, false),
        (true, false, true),
        // Another crash tells nothing about the card.
        (false, false, true),
        (true, false, true),
        (false, true, false),
    ] {
        note_device(&mark, lost, ended_well);
        assert_eq!(device_lost_mark(temp.path()).exists(), next, "{lost} {ended_well}");
    }
}

#[test]
fn crash_details_follow_a_lost_device_only() {
    assert!(lost_device(Some(0x887A_0006), Some(1)));
    assert!(lost_device(None, Some(0x887A_0005u32 as i32)));
    assert!(!lost_device(None, Some(0xC000_0005u32 as i32)));
    assert!(!lost_device(None, None));
    for (lost, off, chosen) in [(false, false, false), (true, true, false), (true, false, true)] {
        let mut child = Command::new("vikings-larp.exe");
        assert!(!crash_details(&mut child, lost, off, chosen));
        assert_eq!(child.get_envs().count(), 0);
    }
    let mut child = Command::new("vikings-larp.exe");
    assert!(crash_details(&mut child, true, false, false));
    assert!(child.get_envs().any(|(k, v)| k == "LARP_D3D12_DRED" && v == Some("hw".as_ref())));
}

#[test]
fn removal_reasons_survive_wrapper_exits_and_stale_crash_text() {
    for (code, label) in [(0x887a0005u32, "REMOVED"), (0x887a0006, "HUNG"), (0x887a0007, "RESET")] {
        let direct = diagnose_exit_code(Kind::Play, Some(code as i32), &crash::evidence(&["os error 1455"]));
        assert!(direct.contains(label) && direct.contains(&format!("0x{code:08X}")));
        let line = format!("error: device removed; dxgi_removal_reason=0x{code:08x}; debug layer");
        assert_eq!(host_removal_reason(&line), Some(code));
        let wrapped = removal_message(code, Some(101));
        assert!(wrapped.contains(label) && wrapped.contains("process exit 0x00000065"));
    }
    for line in ["0x887a0006", "; dxgi_removal_reason=0x887a0",
                 "; dxgi_removal_reason=0x887a00055", "; dxgi_removal_reason=0x00000000"] {
        assert_eq!(host_removal_reason(line), None);
    }
    // A reset can come from another program: the message says what to close. The others do not.
    assert!(removal_message(0x887a0007, None).contains("another program"));
    assert!(!removal_message(0x887a0006, None).contains("another program"));
    crate::assert_translated("{0}. Windows reset the graphics card. This code does not tell whether the game, another program or the driver caused it. Close other programs that use the card (browser, video player, recorder, overlays), remove any overclock and update the driver. If it happens again, keep the log (Open Logs Folder) and note which programs were open.");
    let fail_fast = diagnose_exit_code(Kind::Play, Some(0xc0000409u32 as i32), &Evidence::default());
    assert!(!fail_fast.contains("VRAM"));
}

#[test]
fn a_large_log_is_moved_away_when_a_game_starts() {
    let temp = tempfile::tempdir().unwrap();
    let logs = temp.path().join("logs");
    let (log, old) = (logs.join("launcher.log"), logs.join("launcher.log.1"));
    let add = |kind| open_log(&logs, kind).unwrap().write_all(b"!").unwrap();
    let grow = |size| OpenOptions::new().write(true).open(&log).unwrap().set_len(size).unwrap();
    add(Kind::Play);
    grow(LOG_LIMIT);
    add(Kind::Play);
    assert!(!old.exists());
    add(Kind::Shaders);
    assert!(!old.exists() && fs::metadata(&log).unwrap().len() == LOG_LIMIT + 2);
    add(Kind::Play);
    assert_eq!((fs::read(&log).unwrap(), fs::metadata(&old).unwrap().len()), (b"!".to_vec(), LOG_LIMIT + 2));
    // The next one replaces it. Where the move fails, the same file goes on.
    grow(LOG_LIMIT + 1);
    add(Kind::Play);
    assert_eq!(fs::metadata(&old).unwrap().len(), LOG_LIMIT + 1);
    fs::remove_file(&old).unwrap();
    fs::create_dir(&old).unwrap();
    grow(LOG_LIMIT + 1);
    add(Kind::Play);
    assert_eq!(fs::metadata(&log).unwrap().len(), LOG_LIMIT + 2);
}

/// A run that printed `lines` and ended with `code`.
fn ended(code: u32, lines: &[&str]) -> RunReport {
    use std::os::windows::process::ExitStatusExt;
    let mut clues = Clues::default();
    for line in lines {
        clues.read(&Line { source: "stderr", text: (*line).to_owned() }, &line.to_ascii_lowercase());
    }
    RunReport {
        exit: ExitStatus::from_raw(code),
        pid: 42,
        started: unix_time(),
        unknown_prepare: false,
        compatibility_mode: false,
        crash: crash::evidence(lines),
        removal_reason: lines.iter().find_map(|line| host_removal_reason(&line.to_ascii_lowercase())),
        clues,
    }
}

/// How that run is reported.
fn reported(code: u32, lines: &[&str]) -> String {
    reported_with(code, lines, "")
}

/// The same with `file`, what the run wrote to `crashes.log`.
fn reported_with(code: u32, lines: &[&str], file: &str) -> String {
    let temp = tempfile::tempdir().unwrap();
    // Another run's report, just as fresh, must not explain this one.
    let data = temp.path().join("data");
    fs::create_dir_all(data.join("7952987A")).unwrap();
    fs::write(
        data.join("7952987A").join("crashes.log"),
        format!(
            "unix time {0}, process 41\nlarp: unhandled exception 0xc0000005 at nvwgf2umx.dll+0x1\nos error 1455\n\
             unix time {0}, process 42\n{file}\n",
            unix_time() + 1
        ),
    )
    .unwrap();
    diagnose_exit(Kind::Play, ended(code, lines), temp.path(), &data, || lines.contains(&UNSTABLE))
}

#[test]
fn a_crash_report_cut_short_on_stderr_still_names_the_mod() {
    let report = fault(crash::ACCESS_VIOLATION, &format!("{GAME}+0x1234"), &["ntdll.dll+0x1", "Trainer.dll+0x20"]);
    let (first, rest) = report.split_at(report.find("  #2").unwrap());
    // The log goes on while the report is printed.
    let lines = ["Mod Trainer loaded (C:\\Game\\mods\\Trainer.dll).", first, "INFO larp: frame 12", rest];
    assert!(reported(crash::ACCESS_VIOLATION, &lines).contains("inside game code"));
    let message = reported_with(crash::ACCESS_VIOLATION, &lines, &report);
    assert!(message.contains("The mod Trainer.dll was running"), "{message}");
}

#[test]
fn the_window_does_not_wait_for_the_reason_of_a_crash() {
    let temp = tempfile::tempdir().unwrap();
    let runner = Runner::default();
    runner.active.lock().unwrap().kind = Some(Kind::Play);
    let crash = || Ok(ended(crash::ACCESS_VIOLATION, &[]));
    let mut free = false;
    let (message, failed) = runner.ending(Kind::Play, crash(), temp.path(), temp.path(), || {
        free = runner.active.try_lock().is_ok();
        // A Stop that comes this late does not hide the crash.
        if free {
            runner.stop().unwrap();
        }
        true
    });
    assert!(free, "the lock was held");
    assert!(failed && message.contains("WHEA-Logger"), "{message}");
    assert!(runner.active.lock().unwrap().cancelled);
    let stopped = runner.ending(Kind::Play, crash(), temp.path(), temp.path(), || panic!("looked for a reason"));
    assert_eq!(stopped, ("Game stopped".to_owned(), false));
}

/// Stands for a hardware error in the log of Windows.
const UNSTABLE: &str = "hardware error";

#[test]
fn hardware_errors_explain_only_crashes_without_a_known_cause() {
    let access = |place: &str| fault(crash::ACCESS_VIOLATION, place, &[]);
    let illegal = fault(0xC000_001D, "vikings-larp.exe+0x28589f", &[]);
    for (code, lines) in [
        (crash::ACCESS_VIOLATION, vec![access("nvwgf2umx.dll+0x18")]),
        (crash::ACCESS_VIOLATION, vec![]),
        (crash::FAIL_FAST, vec![illegal]),
    ] {
        let mut lines: Vec<&str> = lines.iter().map(String::as_str).collect();
        assert!(!reported(code, &lines).contains("WHEA"));
        lines.push(UNSTABLE);
        let message = reported(code, &lines);
        assert!(message.contains("WHEA-Logger"), "{message}");
        crate::assert_translated(&message);
    }
    for (code, line) in [
        (crash::ACCESS_VIOLATION, access(&format!("{GAME}+0x23cf683"))),
        (crash::ACCESS_VIOLATION, access("nvwgf2umx.dll+0xb1722c")),
        (0xC000_0374, String::new()),
        (0x887A_0005, String::new()),
        (3, String::new()),
    ] {
        assert!(!reported(code, &[&line, UNSTABLE]).contains("WHEA"), "{code:x} {line}");
    }
}

/// The report of an exception at `place`, with `callers` below it on the stack.
fn fault(code: u32, place: &str, callers: &[&str]) -> String {
    let mut report = format!("larp: unhandled exception {code:#010x} at {place} (read 0x8: nothing mapped there)\n  rax 0x0");
    for (i, frame) in std::iter::once(&place).chain(callers).enumerate() {
        report.push_str(&format!("\n  #{i:<2} {frame}"));
    }
    report
}

const GAME: &str = "larp-image-b99f876b74d4a77f.dll";

#[test]
fn a_crash_is_named_by_its_place_and_not_by_its_callers() {
    let access = |place: &str, callers: &[&str]| reported(crash::ACCESS_VIOLATION, &[&fault(crash::ACCESS_VIOLATION, place, callers)]);
    let game = format!("{GAME}+0x1234");
    for (place, callers, expected) in [
        // These callers used to choose the advice.
        (game.as_str(), &["nvwgf2umx.dll+0x1", "sl.interposer.dll+0x2"][..], "inside game code"),
        ("other.dll+0x18", &["nvwgf2umx.dll+0x1", &game], "access violation"),
        ("nvwgf2umx.dll+0x18", &[&game], "NVIDIA / Frame Gen driver"),
        ("nvwgf2umx.dll+0xb1722c", &[], "shader compiler of the NVIDIA driver"),
        ("D3D12Core.dll+0x1d36be", &["nvwgf2umx.dll+0x1"], "D3D12Core.dll"),
        ("sl.dlss_g.dll+0x3", &["NvPresent64.dll+0x1", "RTSSHooks64.dll+0x2", "sl.dlss_g.dll+0x3"], "RivaTuner"),
        (&format!("{GAME}+0x23cf683"), &[], "Hang Watchdog"),
    ] {
        let message = access(place, callers);
        assert!(message.contains(expected) && message.contains("0xC0000005"), "{place}: {message}");
        if ["compiler of the NVIDIA", "D3D12Core", "RivaTuner"].iter().any(|new| message.contains(new)) {
            crate::assert_translated(&message);
        }
    }
    assert!(reported(crash::ACCESS_VIOLATION, &[]).contains("access violation"));
    let message = reported(crash::ACCESS_VIOLATION, &[
        "Mod Trainer loaded (C:\\Game\\mods\\Trainer.dll).",
        &fault(crash::ACCESS_VIOLATION, &game, &["Trainer.dll+0x20"]),
    ]);
    assert!(message.contains("The mod Trainer.dll was running"), "{message}");
    crate::assert_translated(&message);
}

#[test]
fn every_message_about_the_end_of_a_run_is_translated() {
    let at = |code: u32, offset: &str| reported(code, &[&fault(code, &format!("{GAME}+{offset}"), &[])]);
    let thrown = |what: &str| {
        let line = format!("larp: unhandled exception 0xe06d7363 at KERNELBASE.dll+0xc569a (C++ {what} thrown)");
        reported(0xE06D_7363, &[&line])
    };
    let mut messages = vec![
        reported(crash::FAIL_FAST, &[]),
        reported(crash::FAIL_FAST, &["thread 'main' (1) panicked at apps\\larp\\src\\run.rs:7:1:"]),
        reported(0x887A_0006, &[]),
        reported(1, &["larp: host GPU failure: x; device removed: hung (0x887A0006); dxgi_removal_reason=0x887a0006"]),
        reported(1, &["Error: C:\\Game cannot be read"]),
        reported(3, &[]),
        reported(78, &[]),
        reported(0xE06D_7363, &[]),
        thrown(".J = 0x887a0005"),
        thrown(".J = 0x887e0003"),
        thrown("bad_alloc"),
        thrown("sl.common"),
        thrown(".H"),
        diagnose_exit_code(Kind::Play, None, &Evidence::default()),
        diagnose_exit_code(Kind::Shaders, Some(crash::ACCESS_VIOLATION as i32), &Evidence::default()),
    ];
    for offset in ["0x1234", "0x23cf683"] {
        messages.push(at(crash::ACCESS_VIOLATION, offset));
    }
    for offset in ["0x1234", "0x23cf683", "0x3e42541", "0x2237178", "0x2219650", "0x1ce6e13"] {
        messages.push(at(crash::BREAKPOINT, offset));
    }
    for place in ["other.dll+0x18", "nvwgf2umx.dll+0x18"] {
        messages.push(reported(crash::ACCESS_VIOLATION, &[&fault(crash::ACCESS_VIOLATION, place, &[])]));
    }
    messages.iter().for_each(|message| crate::assert_translated(message));
}

#[test]
fn the_exception_before_the_end_is_reported_and_not_the_exit_code() {
    let driver = fault(crash::ACCESS_VIOLATION, "nvwgf2umx.dll+0x18", &[]);
    let expected = reported(crash::ACCESS_VIOLATION, &[&driver]);
    let reporter = fault(crash::BREAKPOINT, &format!("{GAME}+0x22106e0"), &[&format!("{GAME}+0x2237178")]);
    assert_eq!(reported(crash::BREAKPOINT, &[&driver, &reporter]), expected);
    assert_eq!(reported(crash::FAIL_FAST, &[&driver]), expected);
    // A panic a thread recovered from says nothing about the crash that came later.
    let panic = "thread 'mips' (7) panicked at crates\\larp-gpu\\src\\mips.rs:42:5:";
    assert_eq!(reported(crash::ACCESS_VIOLATION, &[panic, &driver]), expected);
    assert!(reported(crash::ACCESS_VIOLATION, &[panic]).contains("access violation"));
    assert!(reported(crash::FAIL_FAST, &[panic]).contains("mips.rs:42"));
    // `+0x2237178` is only a caller of the crash reporter: it does not blame appdata0.rpf.
    assert!(!reported(crash::BREAKPOINT, &[&reporter]).contains("appdata0"));
    let own = fault(crash::BREAKPOINT, &format!("{GAME}+0x2237178"), &[]);
    assert!(reported(crash::BREAKPOINT, &[&driver, &own]).contains("appdata0"));
}

#[test]
fn a_game_file_that_cannot_be_read_is_named() {
    let stop = fault(crash::BREAKPOINT, &format!("{GAME}+0x4da6315"), &[]);
    for (why, hr, expected) in [
        ("zlib (incorrect header check)", "0x8007000d", "The game file levels.rpf has damaged data"),
        ("zlib (archive record was all zeros on both reads)", "0x8007000d", "only zeros from levels.rpf"),
        ("reading the source", "0x800701b1", "lost the drive"),
    ] {
        let read = format!("WARN larp_hle::modules::dstorage: dstorage: request failed: {why} options=0x1 archive=\"levels.rpf\" offset=7 source_size=9 read=9 hr={hr}");
        let message = reported(crash::BREAKPOINT, &[&read, &read, &stop]);
        assert!(message.contains(expected), "{message}");
        crate::assert_translated(&message);
    }
}

#[test]
fn exit_codes_without_a_name_got_their_own_message() {
    for (code, expected) in [(0xC000_0374, "heap corruption"), (0xC000_00FD, "stack space"), (0xC000_001D, "processor")] {
        let message = reported(code, &[]);
        assert!(message.contains(expected) && message.contains(&format!("0x{code:08X}")), "{message}");
        assert_eq!(reported(crash::FAIL_FAST, &[&fault(code, "ntdll.dll+0x1", &[])]), message);
        crate::assert_translated(&message);
    }
}

#[test]
fn a_long_wait_for_the_card_is_not_reported_as_a_lost_device() {
    let wait = "larp: host GPU failure: card wait for the relay exceeded LARP_CARD_WAIT_BOUND_S after 30 s, submissions started 12, finished 2; no debug layer messages";
    let message = reported(0x887A_0005, &[wait]);
    assert!(message.contains("within 30 seconds") && !message.contains("REMOVED"), "{message}");
    crate::assert_translated(&message);
    // The card itself was lost: that is the reason.
    let lost = format!("{wait}; device removed: hung (0x887A0006); dxgi_removal_reason=0x887a0006");
    assert!(reported(0x887A_0005, &[&lost]).contains("DXGI_ERROR_DEVICE_HUNG"));
}

#[test]
fn memory_windows_refused_explains_the_crash_that_follows() {
    let refusal = "larp: Windows commit limit reached while committing 65536 bytes of physical pages: full (os error 1455).";
    let crash = fault(crash::ACCESS_VIOLATION, &format!("{GAME}+0x1234"), &[]);
    assert_eq!(reported(crash::ACCESS_VIOLATION, &[refusal, &crash]), OUT_OF_COMMIT);
    assert_eq!(reported(crash::FAIL_FAST, &["LLVM ERROR: out of memory"]), OUT_OF_COMMIT);
}

#[test]
fn graphics_memory_failures_are_not_reported_as_a_lost_device() {
    // The program ends with 0x887A0005 on every failure of the card, whatever the cause.
    for line in [
        "larp: host GPU failure: no memory to fetch what shaders wrote to the card's memory (16777216 bytes)",
        "larp: host GPU failure: no memory to fetch what shaders wrote to the card's memory (64 bytes); device removed: gone (0x887A0005); dxgi_removal_reason=0x887a0005",
        "larp: host GPU failure: the compare could not be recorded (Not enough memory resources are available to complete this operation. (0x8007000E))",
    ] {
        let message = reported(0x887A_0005, &["frame 1", line, "title said: bye"]);
        assert!(message.contains("graphics memory") && message.contains("Texture Detail"), "{message}");
        assert!(!message.contains("887A") && !message.contains("REMOVED"), "{message}");
        crate::assert_translated(&message);
    }
    // A refusal the program recovered from says nothing about a later loss.
    let message = reported(0x887A_0005, &[
        "WARN card memory: D3D12 allocation refused (0x8007000E), recovered on single retry",
        "larp: host GPU failure: a list could not be sent; device removed: hung (0x887A0006); dxgi_removal_reason=0x887a0006",
    ]);
    assert!(message.contains("DXGI_ERROR_DEVICE_HUNG"), "{message}");
}

#[test]
fn a_failed_allocation_gets_the_memory_message() {
    let message = reported(0xC000_0409, &["memory allocation of 268435456 bytes failed"]);
    assert!(message.contains("os error 1455") && message.contains("pagefile"), "{message}");
    let message = reported(0xC000_0409, &["memory allocation is fine"]);
    assert!(!message.contains("pagefile"), "{message}");
}

#[test]
fn failed_starts_show_the_last_error_line() {
    let message = reported(1, &[
        "Error: not this one",
        "INFO the title said Error: nor this one",
        "Error: C:\\Game\\appdata0.rpf cannot be read",
        "",
        "Caused by:",
        "    Access is denied. (os error 5)",
    ]);
    assert_eq!(message, "vikings-larp stopped with an error: C:\\Game\\appdata0.rpf cannot be read");
    crate::assert_translated("vikings-larp stopped with an error: {0}");
    let message = reported(1, &["Error: preparing", "", "Caused by:", "    The paging file is too small. (os error 1455)"]);
    assert!(message.contains("commit limit"), "{message}");
    assert!(reported(1, &["no reason"]).contains("exit code 1"));
}

/// A stand-in for the game: a program with a window (outside the screen). Asked to close, it
/// saves for a second and ends; with a file `hangs` it does nothing.
#[test]
#[ignore = "started by the tests that stop a game"]
fn game_with_a_window() {
    use windows::{Win32::UI::WindowsAndMessaging::*, core::w};
    let Some(dir) = std::env::var_os("LARP_TEST_GAME").map(PathBuf::from) else { return };
    // SAFETY: a system window class; the messages are of this thread's window.
    unsafe {
        CreateWindowExW(
            WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE,
            w!("STATIC"),
            w!("game"),
            WS_POPUP | WS_VISIBLE,
            -32000, -32000, 1, 1,
            None, None, None, None,
        )
        .unwrap();
        fs::write(dir.join("open"), b"").unwrap();
        let mut message = MSG::default();
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            if message.message == WM_CLOSE && !dir.join("hangs").exists() {
                thread::sleep(Duration::from_secs(1));
                fs::write(dir.join("saved"), b"").unwrap();
                std::process::exit(0);
            }
        }
    }
}

/// A runner whose game is [`game_with_a_window`]; the game ends with it.
struct Game(Runner);

impl Game {
    fn start(dir: &Path) -> Self {
        let child = command(std::env::current_exe().unwrap())
            .args(["--exact", "game::process::tests::game_with_a_window", "--ignored"])
            .env("LARP_TEST_GAME", dir)
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let game = Self(Runner::default());
        *game.0.active.lock().unwrap() =
            Active { kind: Some(Kind::Play), child: Some(Running::Started(child)), ..Default::default() };
        let from = Instant::now();
        while !dir.join("open").exists() {
            assert!(from.elapsed() < Duration::from_secs(30), "the test's game did not start");
            thread::sleep(Duration::from_millis(20));
        }
        game
    }

    /// Its exit status, once it ends within `limit`.
    fn end(&self, limit: Duration) -> Option<ExitStatus> {
        let from = Instant::now();
        loop {
            let status = self.0.active.lock().unwrap().child.as_mut().unwrap().try_wait().unwrap();
            if status.is_some() || from.elapsed() > limit {
                return status;
            }
            thread::sleep(Duration::from_millis(20));
        }
    }
}

impl Drop for Game {
    fn drop(&mut self) {
        let _ = self.0.active.lock().unwrap().child.as_mut().unwrap().kill();
        self.end(Duration::from_secs(10));
    }
}

#[test]
fn stop_lets_the_game_save_and_does_not_wait_for_it() {
    let temp = tempfile::tempdir().unwrap();
    let game = Game::start(temp.path());
    let from = Instant::now();
    game.0.stop().unwrap();
    assert!(from.elapsed() < Duration::from_millis(500), "the window stood still for {:?}", from.elapsed());
    assert!(game.0.busy() && game.0.active.lock().unwrap().cancelled);
    let status = game.end(Duration::from_secs(7)).expect("the game did not end");
    assert!(status.success() && temp.path().join("saved").exists(), "{status}");
}

#[test]
fn stop_ends_a_game_that_does_not_close() {
    let temp = tempfile::tempdir().unwrap();
    fs::write(temp.path().join("hangs"), b"").unwrap();
    let game = Game::start(temp.path());
    game.0.stop_within(Duration::from_secs(2)).unwrap();
    assert!(game.end(Duration::from_millis(1500)).is_none(), "ended before its time was up");
    assert!(!game.end(Duration::from_secs(10)).expect("the game was not ended").success());
}

#[test]
fn a_closed_window_leaves_only_a_running_game_alone() {
    let idle = Runner::default();
    assert!(!idle.leave_running());
    // (the checks before the game's own process, which can still be canceled)
    idle.active.lock().unwrap().kind = Some(Kind::Play);
    assert!(!idle.leave_running());

    let temp = tempfile::tempdir().unwrap();
    let game = Game::start(temp.path());
    assert!(game.0.leave_running());
    assert!(game.end(Duration::from_secs(1)).is_none(), "the game ended with the window");
    game.0.active.lock().unwrap().kind = Some(Kind::Shaders);
    assert!(!game.0.leave_running());
}

/// A stand-in for a game that restarts itself: its first run starts the second and ends. The
/// second prints when the launcher has long seen the first one end, then ends with code 5, or
/// runs on with a file `stays`.
#[test]
#[ignore = "started by the tests that follow a restart"]
fn game_that_restarts_itself() {
    let Some(dir) = std::env::var_os("LARP_TEST_GAME").map(PathBuf::from) else { return };
    if !dir.join("second").exists() {
        fs::write(dir.join("second"), b"").unwrap();
        let mut second = Command::new(std::env::current_exe().unwrap());
        let second = second.args(std::env::args_os().skip(1)).spawn().unwrap();
        eprintln!("INFO lifecycle: relaunch: started pid={} args=[]", second.id());
        std::process::exit(0);
    }
    thread::sleep(Duration::from_secs(2));
    eprintln!("the second run prints");
    if dir.join("stays").exists() {
        thread::sleep(Duration::from_secs(60));
    }
    std::process::exit(5);
}

/// Runs [`game_that_restarts_itself`] as the launcher does: how it ended, and what was logged.
fn play_and_restart(runner: &Runner, dir: &Path) -> (RunReport, String) {
    let log = dir.join("launcher.log");
    let mut output = Output {
        app: None,
        log: File::create(&log).unwrap(),
        status: Status {
            kind: Kind::Play,
            active: true,
            message: String::new(),
            done: None,
            total: None,
            failed: false,
        },
    };
    let mut game = command(std::env::current_exe().unwrap());
    game.args(["--exact", "game::process::tests::game_that_restarts_itself", "--ignored", "--nocapture"])
        .env("LARP_TEST_GAME", dir)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let report = runner.execute(game, &mut output).unwrap();
    (report, fs::read_to_string(log).unwrap())
}

#[test]
fn the_restart_line_names_the_new_process() {
    let line = "2026-01-02T03:04:05Z  INFO larp_hle::modules::lifecycle: relaunch: started pid=4711 args=[\"run\", \"pid=1\"]";
    assert_eq!(restarted_as(line), Some(4711));
    assert_eq!(restarted_as("relaunch: failed, the title just ends e=5"), None);
    assert_eq!(restarted_as("relaunch: started pid="), None);
    // Only the game itself is followed, or ended by Stop.
    let own = std::env::current_exe().unwrap();
    let open = crate::platform::restarted::Restarted::open;
    assert!(open(std::process::id(), &own).is_some());
    assert!(open(std::process::id(), &own.with_file_name("other.exe")).is_none());
}

#[test]
fn a_run_goes_on_when_the_game_restarts_itself() {
    let temp = tempfile::tempdir().unwrap();
    let (report, log) = play_and_restart(&Runner::default(), temp.path());
    assert!(log.contains("the second run prints"), "{log}");
    assert_eq!(report.exit.code(), Some(5));
}

#[test]
fn stop_reaches_a_game_that_restarted_itself() {
    let temp = tempfile::tempdir().unwrap();
    fs::write(temp.path().join("stays"), b"").unwrap();
    let runner = Runner::default();
    runner.active.lock().unwrap().kind = Some(Kind::Play);
    thread::scope(|scope| {
        let run = scope.spawn(|| play_and_restart(&runner, temp.path()));
        thread::sleep(Duration::from_secs(5));
        assert!(!run.is_finished(), "the run ended with the first process");
        runner.stop_within(Duration::from_secs(1)).unwrap();
        let from = Instant::now();
        assert!(!run.join().unwrap().0.exit.success());
        assert!(from.elapsed() < Duration::from_secs(10), "{:?}", from.elapsed());
    });
}

#[test]
fn cpp_exceptions_show_what_was_thrown() {
    let tail = "larp: unhandled exception 0xe06d7363 at KERNELBASE.dll+0xc569a (C++ .J = 0x887e0003 thrown)\ntitle said: D3D12 XDXR Error:";
    let message = diagnose_exit_code(Kind::Play, Some(0xE06D_7363_u32 as i32), &crash::evidence(&[tail]));
    assert!(message.contains("0xE06D7363"), "{message}");
    assert!(message.contains("D3D12 XDXR Error:"), "{message}");
    let message = diagnose_exit_code(Kind::Play, Some(0xE06D_7363_u32 as i32), &Evidence::default());
    assert!(message.contains("Update your GPU driver"), "{message}");
    assert!(!message.contains("exit code"), "{message}");
}

#[test]
fn shader_prepare_crashes_get_their_own_advice() {
    let message = diagnose_exit_code(Kind::Shaders, Some(0xC000_0005_u32 as i32), &Evidence::default());
    assert!(message.contains("Prepare Shaders again"), "{message}");
    assert!(!message.contains("MFG"), "{message}");
}

#[test]
fn panics_are_not_reported_as_vram_problems() {
    let text = diagnose_panic(
        Kind::Shaders,
        Some(101),
        "panicked at crates\\larp-shader\\src\\emit\\bitcode\\opt.rs:4211:27:",
    );
    assert!(text.contains("internal vikings-larp error (0x00000065)"));
    assert!(text.contains("opt.rs:4211"));
    assert!(!text.contains("VRAM"));
}

#[test]
fn shader_progress_accepts_both_cli_formats() {
    assert_eq!(progress("PROGRESS 4/12 compiling"), Some((4, 12)));
    assert_eq!(
        progress("programs     59 translated of 60 (600 IR instructions)"),
        Some((59, 60))
    );
    assert_eq!(progress("PROGRESS 0/0"), None);
    assert_eq!(progress("containers   10 (1 duplicates skipped)"), None);
}

#[test]
fn shader_modes_read_profile_without_creating_bindings() {
    use std::ffi::OsStr;
    let tmp = tempfile::tempdir().unwrap();
    let root = tmp.path();
    fs::write(root.join(GAME_EXE), b"exe").unwrap();
    let mut cfg = Config::default();
    cfg.paths.game_dir = root.into();
    cfg.paths.larp_exe = root.join("vikings-larp.exe");
    cfg.paths.cache_dir = root.join("cache");
    cfg.paths.data_dir = root.join("custom profile");
    cfg.paths.bindings = root.join("stale.ini");
    for (mode, args) in [
        ("fast", &[][..]),
        ("balanced", &["--prepare-mode", "balanced"]),
        ("full", &["--pipelines"]),
    ] {
        cfg.launch.prepare_mode = mode.into();
        assert_eq!(prepare_args(mode), args);
        let child = prepare_command(&cfg, root, Kind::Shaders).unwrap();
        let vars: std::collections::HashMap<_, _> = child.get_envs().collect();
        assert_eq!(
            vars[OsStr::new("LARP_DATA_DIR")],
            Some(cfg.paths.data_dir.as_os_str())
        );
        assert!(!root.join("bindings.ini").exists());
        assert!(!cfg.paths.data_dir.exists());
        assert!(child.get_args().next().is_none());
    }
    cfg.paths.bindings.clear();
    for (mode, enabled) in [("stable", true), ("off", false), ("auto-soft", true)] {
        cfg.launch.mip_bias_mode = mode.into();
        cfg.launch.quad_prewarm = enabled;
        let child = prepare_command(&cfg, root, Kind::Play).unwrap();
        let vars: std::collections::HashMap<_, _> = child.get_envs().collect();
        assert_eq!(vars[OsStr::new("LARP_MIP_BIAS")], Some(OsStr::new(mode)));
        assert_eq!(
            vars[OsStr::new("LARP_QUAD_PREWARM")],
            Some(OsStr::new(if enabled { "1" } else { "0" }))
        );
    }
    // The game folder is only read: the default bindings go beside the saves.
    assert!(!root.join("bindings.ini").exists());
    assert!(cfg.paths.data_dir.join("bindings.ini").is_file());
}

#[test]
fn worker_preferences_reach_the_engine() {
    use std::ffi::OsStr;
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::write(root.join(GAME_EXE), b"exe").unwrap();
    let mut config = Config {
        paths: config::Paths {
            game_dir: root.to_owned(),
            larp_exe: root.join("vikings-larp.exe"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
            ..Default::default()
        },
        ..Default::default()
    };
    for (count, expected) in [(0, "auto"), (5, "5"), (8, "8")] {
        for enabled in [true, false] {
            config.launch.subrender_workers = count;
            config.launch.async_compute = enabled;
            let child = prepare_command(&config, root, Kind::Play).unwrap();
            let vars: std::collections::HashMap<_, _> = child.get_envs().collect();
            assert_eq!(vars[OsStr::new("LARP_SUBRENDER_WORKERS")], Some(OsStr::new(expected)));
            assert_eq!(vars.get(OsStr::new("LARP_ASYNC_COMPUTE")).copied().flatten(),
                (!enabled).then(|| OsStr::new("0")));
        }
    }
}

#[test]
fn cpu_profiles_override_manual_workers_at_launch() {
    use std::ffi::OsStr;
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    fs::write(root.join(GAME_EXE), b"exe").unwrap();
    let mut config = Config {
        paths: config::Paths {
            game_dir: root.to_owned(),
            larp_exe: root.join("vikings-larp.exe"),
            data_dir: root.join("data"),
            cache_dir: root.join("cache"),
            ..Default::default()
        },
        ..Default::default()
    };
    // Manual values that differ from every profile.
    config.launch.subrender_workers = 6;
    config.launch.async_compute = false;
    // This one follows the threads of the machine that runs the test.
    let hybrid = crate::cpu_profile::resolve("hybrid", &crate::cpu_profile::detect()).unwrap();
    let hybrid = (hybrid.workers.to_string(), !hybrid.async_compute);
    for (profile, workers, async_off) in
        [("custom", "6", true), ("safe", "5", false), ("hybrid", hybrid.0.as_str(), hybrid.1), ("x3d", "8", true)]
    {
        config.launch.cpu_profile = profile.into();
        let child = prepare_command(&config, root, Kind::Play).unwrap();
        let vars: std::collections::HashMap<_, _> = child.get_envs().collect();
        assert_eq!(vars[OsStr::new("LARP_SUBRENDER_WORKERS")], Some(OsStr::new(workers)), "{profile}");
        assert_eq!(
            vars.get(OsStr::new("LARP_ASYNC_COMPUTE")).copied().flatten(),
            async_off.then(|| OsStr::new("0")),
            "{profile}"
        );
    }
}

#[test]
fn play_sets_dlss_int8_environment_only_when_enabled() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("launcher");
    let game = temp.path().join("game");
    let runtime = game.join("bin").join("dlss-int8");
    fs::create_dir_all(&runtime).unwrap();
    fs::write(runtime.join("dlssg_sm86.dll"), b"marker").unwrap();
    fs::write(game.join(GAME_EXE), b"exe").unwrap();
    let mut config = Config {
        paths: config::Paths {
            game_dir: game,
            larp_exe: root.join("vodka.exe"),
            data_dir: temp.path().join("data"),
            cache_dir: temp.path().join("cache"),
            ..Default::default()
        },
        ..Default::default()
    };

    let child = prepare_command(&config, &root, Kind::Play).unwrap();
    assert!(child.get_envs().all(|(key, value)| {
        !key.to_string_lossy().starts_with("LARP_DLSS_INT8") || value.is_none()
    }));

    config.launch.dlss_int8 = "m-int8".into();
    let child = prepare_command(&config, &root, Kind::Play).unwrap();
    let env: std::collections::HashMap<_, _> = child.get_envs().collect();
    assert_eq!(
        env[std::ffi::OsStr::new("LARP_DLSS_INT8")],
        Some(std::ffi::OsStr::new("m-int8"))
    );
    assert_eq!(
        env[std::ffi::OsStr::new("LARP_DLSS_INT8_DIR")],
        Some(runtime.as_os_str())
    );
}

#[test]
fn play_sets_weather_fix_environment_both_ways() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("launcher");
    let game = temp.path().join("game");
    fs::create_dir_all(&game).unwrap();
    fs::write(game.join(GAME_EXE), b"exe").unwrap();
    let mut config = Config {
        paths: config::Paths {
            game_dir: game,
            larp_exe: root.join("vodka.exe"),
            data_dir: temp.path().join("data"),
            cache_dir: temp.path().join("cache"),
            ..Default::default()
        },
        ..Default::default()
    };
    let weather = |config: &Config| {
        let child = prepare_command(config, &root, Kind::Play).unwrap();
        child
            .get_envs()
            .find(|(key, _)| *key == std::ffi::OsStr::new("LARP_WEATHER_FIX"))
            .and_then(|(_, value)| value.map(|v| v.to_string_lossy().into_owned()))
    };

    assert!(config.launch.weather_fix, "on by default");
    assert_eq!(weather(&config).as_deref(), Some("1"));
    config.launch.weather_fix = false;
    assert_eq!(weather(&config).as_deref(), Some("0"));
}

#[test]
fn mfg_first_launch_menu_is_marked_seen() {
    assert_eq!(mfg_menu_marked_seen("").unwrap(), "[Overlay]\r\nFirstLaunchMenuShown=1\r\n");
    assert_eq!(
        mfg_menu_marked_seen("[Overlay]\nLayoutScale=1.5\n[Diagnostics]\nLogging=0\n").unwrap(),
        "[Overlay]\r\nLayoutScale=1.5\r\nFirstLaunchMenuShown=1\r\n[Diagnostics]\r\nLogging=0\r\n"
    );
    assert_eq!(
        mfg_menu_marked_seen("[Overlay]\r\nFirstLaunchMenuShown=0\r\n").unwrap(),
        "[Overlay]\r\nFirstLaunchMenuShown=1\r\n"
    );
    assert_eq!(mfg_menu_marked_seen("[overlay]\nFirstLaunchMenuShown = 1\n"), None);
    assert_eq!(
        mfg_menu_marked_seen("[Diagnostics]\nLogging=0").unwrap(),
        "[Diagnostics]\r\nLogging=0\r\n\r\n[Overlay]\r\nFirstLaunchMenuShown=1\r\n"
    );
}

#[test]
fn mfg_unlocker_auto_resolves_and_requires_streamline() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("bin");
    let game = temp.path().join("game");
    let mfg = root.join("mfg").join("MFGUnlocker.dll");
    fs::create_dir_all(mfg.parent().unwrap()).unwrap();
    fs::write(&mfg, b"dll").unwrap();

    let mut launch = config::LaunchOptions::default();
    assert!(launch.use_mfg_unlocker);
    assert_eq!(
        resolve_mfg_unlocker(&root, &game, &launch, false).unwrap(),
        None
    );
    assert_eq!(
        resolve_mfg_unlocker(&root, &game, &launch, true).unwrap(),
        Some(mfg.clone())
    );

    launch.use_mfg_unlocker = false;
    assert_eq!(
        resolve_mfg_unlocker(&root, &game, &launch, true).unwrap(),
        None
    );
}

/// Every `"LARP_*"` key literal in `prepare_command`'s source, so a key added there later
/// without adding it to [`MANAGED_LARP_ENV_KEYS`] fails this test.
fn prepare_command_literal_keys() -> Vec<String> {
    let source = include_str!("../process.rs");
    let start = source.find("fn prepare_command(").expect("prepare_command in process.rs");
    // (up to its closing brace, the first line that is only `}`, whatever the line endings)
    let mut keys = Vec::new();
    let mut closed = false;
    for line in source[start..].lines() {
        if line.trim_end() == "}" {
            closed = true;
            break;
        }
        let mut rest = line;
        while let Some(at) = rest.find("\"LARP_") {
            let tail = &rest[at + 1..];
            let end = tail.find('"').expect("closing quote");
            keys.push(tail[..end].to_owned());
            rest = &tail[end + 1..];
        }
    }
    assert!(closed, "end of prepare_command");
    keys
}

#[test]
fn every_key_prepare_command_sets_is_managed() {
    let literals = prepare_command_literal_keys();
    // (a sanity check that the scan found the body: these are set on every launch)
    for key in ["LARP_LOG", "LARP_GAME_DIR", "LARP_RT", "LARP_NO_TEARING", "LARP_DLSS_PATH"] {
        assert!(literals.iter().any(|k| k == key), "{key} not found in prepare_command");
    }
    for key in &literals {
        assert!(is_managed_larp_env(key), "{key} is set by prepare_command but not managed");
    }
    for def in SETTINGS {
        if let Some(key) = def.env {
            assert!(is_managed_larp_env(&key.to_ascii_uppercase()), "SETTINGS env key {key} not managed");
        }
    }

    // And what a launch with every optional key turned on really sets.
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("launcher");
    let game = temp.path().join("game");
    let runtime = game.join("bin").join("dlss-int8");
    fs::create_dir_all(&runtime).unwrap();
    fs::write(runtime.join("dlssg_sm86.dll"), b"marker").unwrap();
    fs::write(game.join(GAME_EXE), b"exe").unwrap();
    let mut config = Config {
        paths: config::Paths {
            game_dir: game,
            larp_exe: root.join("vodka.exe"),
            data_dir: temp.path().join("data"),
            cache_dir: temp.path().join("cache"),
            ..Default::default()
        },
        ..Default::default()
    };
    let launch = &mut config.launch;
    launch.resolution = "1920x1080".into();
    launch.dlss_preset = "k".into();
    launch.dlss_int8 = "m-int8".into();
    launch.ultimate_edition = true;
    launch.allow_tearing = false;
    launch.ds_triggers = false;
    launch.ds_haptics = false;
    launch.ds_trigger_strength = "weak".into();
    launch.ds_lightbar = "off".into();
    launch.xbox_led = "dynamic".into();
    launch.ds_speaker = false;
    launch.ds_police_radio = false;
    launch.ds_ps5_feel = "on".into();
    launch.ds_haptics_gain_db = Some(-6);
    launch.ds_speaker_gain_db = Some(3);
    launch.ds_haptics_log = true;
    launch.mip_bias = Some(-0.5);
    launch.texture_policy = Some("full".into());
    launch.quad_prewarm = true;
    launch.dstorage_cache_gb = Some(4);
    let child = prepare_command(&config, &root, Kind::Play).unwrap();
    let set: Vec<String> = child
        .get_envs()
        .filter(|(_, value)| value.is_some())
        .map(|(key, _)| key.to_string_lossy().to_ascii_uppercase())
        .filter(|key| key.starts_with("LARP_"))
        .collect();
    for key in ["LARP_RESOLUTION", "LARP_NO_TEARING", "LARP_MIP_BIAS", "LARP_DSTORAGE_CACHE_GB", "LARP_TEXTURE_POLICY", "LARP_QUAD_PREWARM", "LARP_DS_SPEAKER", "LARP_DS_POLICE_RADIO", "LARP_DS_PS5_FEEL", "LARP_HAPTICS_GAIN_DB", "LARP_DS_SPEAKER_GAIN_DB", "LARP_HAPTICS_LOG"] {
        assert!(set.iter().any(|k| k == key), "{key} not set by the test launch");
    }
    for key in &set {
        assert!(is_managed_larp_env(key), "{key} is set by prepare_command but not managed");
    }
}

#[test]
fn engine_defaults_use_stable_bias_and_manage_overrides() {
    let defaults = Config::default().launch;
    assert_eq!(defaults.texture_policy, None);
    assert_eq!(defaults.mip_bias_value(), "stable");
    for key in ["LARP_TEXTURE_POLICY", "LARP_QUAD_PREWARM"] {
        assert!(is_managed_larp_env(key));
    }
}

#[test]
fn unmanaged_larp_overrides_pass_through() {
    for key in [
        "LARP_PIPELINE_WORKERS",
        "LARP_SL_BUFFERS",
        "LARP_RT_FAST_TRACE",
        "LARP_SHADER_OPT",
        "LARP_NO_MODS",
    ] {
        assert!(!is_managed_larp_env(key), "{key} is a user override and must not be cleared");
    }
    // (a managed key matches whatever case the variable was set in)
    assert!(is_managed_larp_env("LARP_RESOLUTION"));
    assert!(is_managed_larp_env("LARP_CACHE_DIR"));
}
