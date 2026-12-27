//! What a run of the program reported about its own end, on stderr or in `crashes.log`.
//!
//! Adapted from Vodka Continued v1.2.x (GPL-3.0-or-later): bc10254c and 0585b408 (records of this
//! process only), 0f3cfc61 and 26495f30 (the exception behind the exit code), 973a4ef5 (mods),
//! 711d725b (what stderr lost of a report),
//! e0a1e096 (RTSS), 57b55ebf and dc9edc06 (NVIDIA 621.47), 90727ad7 and 4ad13ec2 (game files that
//! cannot be read). See ATTRIBUTION.md.

use std::{
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

pub const ACCESS_VIOLATION: u32 = 0xC000_0005;
pub const FAIL_FAST: u32 = 0xC000_0409;
pub const BREAKPOINT: u32 = 0x8000_0003;

/// Faults of the background shader compiler in the NVIDIA driver 621.47. Other versions can have
/// them elsewhere.
const NVIDIA_COMPILER_FAULTS: [u64; 5] = [0x460b97, 0xfd8ab9, 0xb1722c, 0xb17200, 0x528d58];

/// Where the title stops after 30 seconds without a frame.
pub const HANGS: [u64; 2] = [0x2215c35, 0x23cf683];

/// Why the game could not read one of its archives.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BadRead {
    /// Windows no longer had the drive.
    DriveLost,
    /// The drive answered with zeros, twice.
    Zeros,
    /// All of the data came, and it is not what was packed.
    Damaged,
}

/// A read that failed for good, after the runtime's own second try.
#[derive(Debug)]
struct FailedRead {
    why: BadRead,
    archive: String,
    offset: String,
    at: u64,
}

/// The value of ` name=` in a line of the log.
fn field<'a>(line: &'a str, name: &str) -> Option<&'a str> {
    let (_, rest) = line.split_once(&format!(" {name}="))?;
    match rest.strip_prefix('"') {
        Some(text) => text.split('"').next(),
        None => rest.split(' ').next(),
    }
}

impl FailedRead {
    /// Reads `dstorage: request failed: zlib (incorrect header check) options=0x1 archive="..." ...`.
    fn parse(line: &str, at: u64) -> Option<Self> {
        let (_, reason) = line.split_once("dstorage: request failed: ")?;
        let result = field(line, "hr")?;
        let why = if reason.starts_with("reading the source ") {
            // No such device, device not connected. Other errors can come from a drive that is there.
            matches!(result, "0x800701b1" | "0x8007048f").then_some(BadRead::DriveLost)?
        } else {
            let (cause, _) = reason.strip_prefix("zlib (")?.split_once(") ")?;
            // Only the decoder's own words about all of the bytes say something about the file.
            let whole = field(line, "read")? == field(line, "source_size")?;
            match cause {
                _ if !whole || result != "0x8007000d" => return None,
                "archive record was all zeros on both reads" => BadRead::Zeros,
                "unknown compression method" => BadRead::Damaged,
                _ if cause.starts_with("invalid ") || cause.starts_with("incorrect ") => BadRead::Damaged,
                _ => return None,
            }
        };
        let [archive, offset] = ["archive", "offset"].map(|name| field(line, name).map(str::to_owned));
        Some(Self { why, archive: archive?, offset: offset?, at })
    }
}

/// An exception nothing handled.
#[derive(Debug, Default)]
pub struct Fault {
    pub code: u32,
    /// Where it came from, in lower case. Empty when the report names no module.
    pub module: String,
    pub offset: u64,
    /// The first line of the report, then what the title said before it.
    pub lines: Vec<String>,
    /// The modules on its stack, the place of the exception first.
    pub stack: Vec<String>,
    /// Why the game gave up on an archive right before it, and the archive's name.
    pub read: Option<(BadRead, String)>,
    /// The title's own crash reporter stopped after it.
    reported: bool,
    at: u64,
}

impl Fault {
    /// Reads `unhandled exception 0xc0000005 at module.dll+0x10 (read 0x0: ...)`.
    fn parse(line: &str, at: u64) -> Option<Self> {
        let (code, place) = line.strip_prefix("unhandled exception 0x")?.split_once(" at ")?;
        let place = place.split(" (").next()?.trim();
        let (module, offset) = place
            .rsplit_once("+0x")
            .and_then(|(module, offset)| Some((module, u64::from_str_radix(offset, 16).ok()?)))
            .unwrap_or_default();
        Some(Self {
            code: u32::from_str_radix(code, 16).ok()?,
            module: module.to_ascii_lowercase(),
            offset,
            lines: vec![line.to_owned()],
            at,
            ..Default::default()
        })
    }

    pub fn in_game(&self) -> bool {
        self.module.starts_with("larp-image-") && self.module.ends_with(".dll")
    }

    /// Where the title's crash reporter stops, after another exception.
    fn is_crash_reporter(&self) -> bool {
        self.code == BREAKPOINT && self.in_game() && self.offset == 0x22106e0
    }

    pub fn in_nvidia_compiler(&self) -> bool {
        self.module == "nvwgf2umx.dll" && NVIDIA_COMPILER_FAULTS.contains(&self.offset)
    }

    /// Where the title stops when it cannot unpack what it read.
    fn is_failed_unpack(&self) -> bool {
        self.code == BREAKPOINT && self.in_game() && self.offset == 0x4da6315
    }

    /// RivaTuner Statistics Server between the driver's present and DLSS Frame Generation.
    pub fn through_rtss(&self) -> bool {
        self.stack.windows(3).any(|frames| {
            frames
                .iter()
                .zip(["NvPresent64.dll", "RTSSHooks64.dll", "sl.dlss_g.dll"])
                .all(|(frame, name)| frame.eq_ignore_ascii_case(name))
        })
    }
}

#[derive(Debug, Default)]
pub struct Evidence {
    /// The last exception nothing handled.
    fault: Option<Fault>,
    /// The last Rust panic (`panicked at <file>:<line>`). Threads recover from some.
    panic: Option<String>,
    /// File names of the mods the program loaded.
    mods: Vec<String>,
    /// When Windows last refused memory at its commit limit.
    refused: Option<u64>,
    /// The last two reads that failed for good.
    reads: [Option<FailedRead>; 2],
    /// The lines that follow are the stack of `fault`.
    collecting: bool,
}

impl Evidence {
    /// Reads a line printed at `now` (unix time in seconds).
    pub fn observe(&mut self, line: &str, now: u64) {
        let text = line.trim();
        if text.contains("os error 1455") || text.contains("code: 1455") {
            self.refused = Some(now);
        }
        if text.starts_with("title said:") {
            self.collecting = false;
            if let Some(fault) = self.fault.as_mut().filter(|fault| fault.lines.len() < 4) {
                fault.lines.push(text.to_owned());
            }
            return;
        }
        if let Some(report) = text.strip_prefix("larp: ") {
            self.collecting = false;
            if let Some(mut fault) = Fault::parse(report, now) {
                // Two in a row: one can be a passing fault of the drive or the memory.
                if let [Some(a), Some(b)] = std::mem::take(&mut self.reads)
                    && fault.is_failed_unpack()
                    && now.saturating_sub(a.at) <= 3
                    && a.why == b.why
                    && (a.archive == b.archive || a.why == BadRead::DriveLost)
                {
                    fault.read = Some((b.why, b.archive));
                }
                match &mut self.fault {
                    Some(first) if fault.is_crash_reporter() && !first.is_crash_reporter() => first.reported = true,
                    last => {
                        *last = Some(fault);
                        self.collecting = true;
                    }
                }
            }
        }
        if text.contains("dstorage: request failed: ") {
            let read = FailedRead::parse(text, now);
            self.reads = if read.is_some() { [self.reads[1].take(), read] } else { [None, None] };
        } else if text.contains("dstorage: retried archive read") && field(text, "recovered") == Some("true") {
            // A later read of the same place was good.
            let good = [field(text, "archive"), field(text, "offset")];
            if self.reads.iter().flatten().any(|read| good == [Some(&*read.archive), Some(&*read.offset)]) {
                self.reads = [None, None];
            }
        }
        if let Some(at) = text.find("panicked at ") {
            let panic = &text[at..];
            // Rust panics again, in its own library, when a panic cannot leave a function.
            let again = panic.replace('\\', "/").contains("library/core/src/panicking.rs:");
            if self.panic.is_none() || !again {
                self.panic = Some(panic.to_owned());
            }
        }
        if let Some((_, path)) = text
            .strip_prefix("Mod ")
            .and_then(|rest| rest.strip_suffix(").")?.split_once(" loaded ("))
        {
            self.mods.extend(path.rsplit(['\\', '/']).next().map(str::to_owned));
        }
        if self.collecting
            && let Some(fault) = &mut self.fault
        {
            // `  #0  module.dll+0x10`
            let frame = text
                .strip_prefix('#')
                .and_then(|frame| frame.split_once(' '))
                .filter(|(index, _)| index.parse() == Ok(fault.stack.len()));
            if let Some((_, place)) = frame {
                let module = place.rsplit_once("+0x").map_or(place, |(module, _)| module);
                fault.stack.push(module.trim().to_owned());
            } else if !fault.stack.is_empty() {
                self.collecting = false;
            }
        }
    }

    /// What `process`, started at `started`, wrote to `crashes.log`. The file keeps the reports of
    /// every run.
    pub fn from_file(path: &Path, process: u32, started: u64) -> Self {
        let mut evidence = Self::default();
        let mut bytes = Vec::new();
        let read = File::open(path).and_then(|mut file| {
            let start = file.metadata()?.len().saturating_sub(256 * 1024);
            file.seek(SeekFrom::Start(start))?;
            file.read_to_end(&mut bytes)
        });
        if read.is_err() {
            return evidence;
        }
        let mut now = None;
        for line in String::from_utf8_lossy(&bytes).lines() {
            if let Some((time, id)) = line
                .strip_prefix("unix time ")
                .and_then(|header| header.split_once(", process "))
            {
                now = time
                    .parse()
                    .ok()
                    .filter(|&time: &u64| time >= started && id.trim().parse() == Ok(process));
            } else if let Some(now) = now {
                evidence.observe(line, now);
            }
        }
        evidence
    }

    /// Adds what stderr lacks from this process's reports in the file, which are written first. Other
    /// threads print to stderr during a report, and a line of theirs ends the stack that was read.
    pub fn complete(&mut self, file: Self) {
        match (&mut self.fault, file.fault) {
            (Some(cut), Some(whole)) if cut.lines[0] == whole.lines[0] && whole.stack.starts_with(&cut.stack) => {
                cut.stack = whole.stack;
                cut.reported |= whole.reported;
            }
            (own, Some(other)) if own.as_ref().is_none_or(Fault::is_crash_reporter) => *own = Some(other),
            _ => {}
        }
        self.panic = self.panic.take().or(file.panic);
        self.refused = self.refused.max(file.refused);
    }

    /// The exception that ended the run with `exit`. A fail-fast and the breakpoint of the title's
    /// crash reporter only follow the exception reported before them.
    pub fn cause(&self, exit: u32) -> Option<&Fault> {
        self.fault.as_ref().filter(|fault| {
            fault.code == exit
                || exit == FAIL_FAST
                || (exit == BREAKPOINT && fault.reported)
                || !(exit == BREAKPOINT || exit >= 0xC000_0000)
        })
    }

    /// Whether an unstable processor or memory could explain the end of the run: a bad access or
    /// instruction at a place that says nothing else.
    pub fn could_be_hardware(&self, exit: u32) -> bool {
        let fault = self.cause(exit);
        let named = |fault: &Fault| {
            let hang = fault.in_game() && HANGS.contains(&fault.offset);
            hang || fault.in_nvidia_compiler() || fault.through_rtss() || self.mod_near(fault).is_some()
        };
        matches!(fault.map_or(exit, |fault| fault.code), ACCESS_VIOLATION | 0xC000_001D) && !fault.is_some_and(named)
    }

    /// The panic that ended the run with `exit`: the exit code of a panic (101) or of one that could
    /// not leave its function, or an exit 1 that says nothing else.
    pub fn fatal_panic(&self, exit: u32) -> Option<&str> {
        let ends = matches!(exit, 1 | 101 | FAIL_FAST) && self.fault.is_none();
        self.panic.as_deref().filter(|_| ends)
    }

    /// Whether Windows refused memory in the half minute before the run ended at `end`. The title
    /// goes on for a while without it.
    pub fn out_of_commit(&self, end: u64) -> bool {
        let end = self.fault.as_ref().map_or(end, |fault| fault.at);
        self.refused.is_some_and(|at| end.saturating_sub(at) <= 30)
    }

    /// The loaded mod nearest to the place of the fault. A mod that hooks a function is on the
    /// stack of all its callers, so it can be innocent.
    pub fn mod_near(&self, fault: &Fault) -> Option<&str> {
        fault
            .stack
            .iter()
            .take(8)
            .find_map(|frame| self.mods.iter().find(|name| name.eq_ignore_ascii_case(frame)))
            .map(String::as_str)
    }
}

/// The evidence in `lines`, all printed at once.
#[cfg(test)]
pub fn evidence(lines: &[&str]) -> Evidence {
    let mut evidence = Evidence::default();
    lines.iter().flat_map(|text| text.lines()).for_each(|line| evidence.observe(line, 100));
    evidence
}

#[cfg(test)]
mod tests {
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
}
