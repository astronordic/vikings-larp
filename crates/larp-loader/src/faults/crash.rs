//! Names the faulting code when title code crashes.
//!
//! A vectored handler sees every exception first, so it only prints the
//! kinds that end a process (access violations and the like, and
//! breakpoints: titles assert with `int3`, fatal without a debugger) as
//! first-chance, since a handler may still take them (ntdll's loader does
//! with its own probes). What nobody handles, of any kind (an uncaught C++
//! exception too), is reported from the unhandled-exception filter
//! (`report_unhandled`, which the runtime calls ahead of the title's own)
//! and appended to the crash log, with the title's last debug output, which
//! often states the reason. Panics of ours go to the crash log too.

use std::fmt::{self, Write as _};
use std::io::Write;
use std::ptr::null_mut;
use windows_sys::Win32::Foundation::{
    EXCEPTION_ACCESS_VIOLATION, EXCEPTION_BREAKPOINT, EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO, EXCEPTION_PRIV_INSTRUCTION, EXCEPTION_STACK_OVERFLOW, HMODULE,
};

use windows_sys::Win32::System::Diagnostics::Debug::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_POINTERS, M128A, RtlLookupFunctionEntry,
    RtlVirtualUnwind, SetUnhandledExceptionFilter, UNW_FLAG_NHANDLER,
};
use windows_sys::Win32::System::LibraryLoader::{
    GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS, GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
    GetModuleFileNameW, GetModuleHandleExW,
};
use windows_sys::Win32::System::Threading::GetCurrentThreadStackLimits;

const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
/// Frames listed per report.
pub(crate) const MAX_FRAMES: usize = 40;

/// The file crash reports are appended to, besides being printed.
static LOG: std::sync::OnceLock<std::path::PathBuf> = std::sync::OnceLock::new();
// Opening a path can allocate. Keep an append handle ready for SEH.
static SEH_LOG: std::sync::OnceLock<std::fs::File> = std::sync::OnceLock::new();

/// Also appends every unhandled-exception report and panic to `file`, so a
/// crash can be read after the console is gone.
pub fn log_crashes_to(file: std::path::PathBuf) {
    if LOG.set(file).is_ok() {
        if let Some(handle) = LOG.get().and_then(|path| open_crash_log(path).ok()) {
            let _ = SEH_LOG.set(handle);
        }
        let print = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            larp_core::logging::flush();
            append_to_log(&format!(
                "larp: panic on thread {:?}: {info}\n{}",
                std::thread::current().name().unwrap_or("?"),
                title_output()
            ));
            print(info);
        }));
    }
}

/// Prints a trapped import or other non-exception failure and appends it to
/// the crash log even if the launcher closed its stderr pipe.
pub fn log_crash(text: &str) {
    larp_core::logging::flush();
    let text = format!("{text}\n{}", title_output());
    append_to_log(&text);
    let _ = std::io::stderr().write_all(text.as_bytes());
}

fn open_crash_log(path: &std::path::Path) -> std::io::Result<std::fs::File> {
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
}

fn append_to_log(text: &str) {
    let Some(file) = LOG.get() else { return };
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    append_record(file, now, std::process::id(), text);
}

// Several threads can fail at once (a removed device fails every list
// reset). Writing the header and text separately let records of different
// threads interleave ("unix time unix time 17\u202617\u2026") and the launcher could
// no longer find this run's record. Build the record first and append it in
// one write: an append-only handle places each write whole at the end.
fn append_record(file: &std::path::Path, now: u64, process: u32, text: &str) {
    let record = format!("unix time {now}, process {process}\n{text}\n");
    if let Ok(mut f) = open_crash_log(file) {
        let _ = f.write_all(record.as_bytes());
    }
}

/// The record header for the exception path, which must not allocate:
/// formatted into a fixed buffer and written in one call.
fn write_header(file: &mut impl Write) {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs());
    let mut header = Text::<96>::new();
    let _ = writeln!(header, "unix time {now}, process {}", std::process::id());
    let _ = file.write_all(header.as_str().as_bytes());
}

/// The title's last debug messages, kept for crash reports.
static SAID: std::sync::Mutex<std::collections::VecDeque<String>> =
    std::sync::Mutex::new(std::collections::VecDeque::new());
const SAID_MESSAGES: usize = 8;

/// Keeps a debug message (possibly multiline) for the next crash report.
pub fn note_title_output(message: &str) {
    if message.is_empty() {
        return;
    }
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.len() == SAID_MESSAGES {
        said.pop_front();
    }
    said.push_back(message.to_owned());
}

/// The kept lines, one per report line; nothing if another thread holds
/// them (it may be the one that faulted).
fn title_output() -> String {
    let Ok(said) = SAID.try_lock() else {
        return String::new();
    };
    format_title_output(said.iter().map(String::as_str))
}

// The launcher reads stderr and the crash log one line at a time. A continuation
// of an OutputDebugString message must never look like a new fault header.
fn title_lines<'a>(messages: impl Iterator<Item = &'a str>) -> impl Iterator<Item = &'a str> {
    messages
        .flat_map(str::lines)
        .flat_map(|line| line.split('\r'))
}

fn format_title_output<'a>(messages: impl Iterator<Item = &'a str>) -> String {
    let mut output = String::new();
    for line in title_lines(messages) {
        output.push_str("  title said: ");
        output.push_str(line);
        output.push('\n');
    }
    output
}

/// Install only the final crash reporter for tools that run the GPU driver
/// without loading the title. Do not intercept handled exceptions or emulate
/// any title instructions during offline shader compilation.
pub fn report_unhandled_crashes() {
    unsafe extern "system" fn filter(info: *const EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        unsafe { report_unhandled(info) };
        EXCEPTION_CONTINUE_SEARCH
    }
    // SAFETY: the callback is valid until process exit and continues the
    // system's normal exception handling after reporting.
    unsafe { SetUnhandledExceptionFilter(Some(filter)) };
}

/// Installs the handlers; call once before running title code.
pub fn report_crashes() {
    // SAFETY: the handler stays valid for the process lifetime.
    unsafe { AddVectoredExceptionHandler(0, Some(handler)) };
    // The title later installs its own filter and calls report_unhandled first.
    report_unhandled_crashes();
    #[cfg(feature = "diagnostics")]
    crate::tls_watch::install();
}

/// What the vectored handler reports as it happens.
const FATAL: [i32; 6] = [
    EXCEPTION_ACCESS_VIOLATION,
    EXCEPTION_ILLEGAL_INSTRUCTION,
    EXCEPTION_PRIV_INSTRUCTION,
    EXCEPTION_INT_DIVIDE_BY_ZERO,
    EXCEPTION_STACK_OVERFLOW,
    EXCEPTION_BREAKPOINT,
];

/// Fallback for instructions left by `console_insn::emulate`. Leave `clzero`
/// to that handler alone: it may have refused an unwritable cache line.
/// `monitorx`/`mwaitx` are wait hints, so a spin loop works with mwaitx as a yield.
unsafe fn emulate_amd_only(info: *mut EXCEPTION_POINTERS) -> bool {
    // SAFETY: the system passes valid exception pointers. The faulting
    // instruction's first byte was readable when the CPU fetched it, and
    // with it the rest of its page; that it still is rests on the title
    // not unmapping or protecting code another of its threads is running
    // (as `console_insn::emulate`, which reads it first, rests on it).
    unsafe {
        let record = &*(*info).ExceptionRecord;
        let context = &mut *(*info).ContextRecord;
        if record.ExceptionCode != EXCEPTION_ILLEGAL_INSTRUCTION {
            return false;
        }
        let code = context.Rip as *const u8;
        // Only bytes inside the faulting instruction's page are read, by
        // every form below: the next page may not be mapped, and an
        // instruction the CPU refused may be one byte long.
        let room = 0x1000 - (context.Rip as usize & 0xfff);
        let mut bytes = [0u8; 32];
        let n = room.min(bytes.len());
        std::ptr::copy_nonoverlapping(code, bytes.as_mut_ptr(), n);
        match bytes[..n] {
            [0x0f, 0x01, 0xfa, ..] => {}
            [0x0f, 0x01, 0xfb, ..] => std::thread::yield_now(),
            _ => {
                if let Some(pass) = clwb_loop(&bytes[..n])
                    && let Some(end) =
                        clwb_loop_end(*gpr(context, pass.base), *gpr(context, pass.limit))
                {
                    // A whole write-back loop in one exception (see `clwb_loop`).
                    let limit = *gpr(context, pass.limit);
                    *gpr(context, pass.base) = end;
                    let flags = cmp_flags(end, limit);
                    context.EFlags = context.EFlags & !CMP_FLAGS | flags;
                    context.Rip += pass.len as u64;
                    return true;
                }
                if let Some(len) = clwb_len(&bytes[..n]) {
                    // A write-back hint: the PC's memory is coherent, so it has nothing to do.
                    context.Rip += len as u64;
                    return true;
                }
                let Some(len) = sse4a(&bytes[..n], &mut context.Anonymous.FltSave.XmmRegisters) else {
                    return false;
                };
                context.Rip += len as u64;
                return true;
            }
        }
        context.Rip += 3;
    }
    true
}

/// `clwb m8` (`66 [rex] 0f ae /6`, a memory operand), which Intel CPUs before
/// Ice Lake lack: its length, or `None` for any other instruction or one
/// that does not end inside `code` (the bytes read of the faulting page).
fn clwb_len(code: &[u8]) -> Option<usize> {
    let at = if *code.get(1)? & 0xf0 == 0x40 { 2 } else { 1 };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let (mode, rm) = (modrm >> 6, modrm & 7);
    if mode == 3 || (modrm >> 3) & 7 != 6 {
        return None;
    }
    let mut len = at + 3;
    let mut base = rm;
    if rm == 4 {
        base = *code.get(len)? & 7;
        len += 1;
    }
    len += match mode {
        0 if rm == 5 || (rm == 4 && base == 5) => 4,
        1 => 1,
        2 => 4,
        _ => 0,
    };
    (len <= code.len()).then_some(len)
}

/// A `clwb` write-back loop as the title's compilers build it, one cache line a
/// pass (`base` and `limit` any registers):
///
/// ```text
/// top: clwb [base]
///      add  base, 0x40
///      cmp  base, limit
///      jbe  top
/// ```
///
/// An exception costs about a microsecond and the title writes back whole
/// buffers this way while it loads, so the loop is done in one: `clwb` has
/// nothing to do on the PC, `base` ends past `limit` as the last pass leaves it.
struct ClwbLoop {
    base: u8,
    limit: u8,
    /// Bytes from `clwb` to the instruction after `jbe`.
    len: usize,
}

/// The `base` a [`clwb_loop`] leaves when it ends without `add base, 0x40`
/// carrying past `u64::MAX`, or `None` if it would (the loop is then left to
/// the processor, its `clwb` done alone).
fn clwb_loop_end(base: u64, limit: u64) -> Option<u64> {
    let step = if base <= limit {
        ((limit - base) / 64 + 1).checked_mul(64)?
    } else {
        64
    };
    let end = base.checked_add(step)?;
    (end > limit).then_some(end)
}

fn clwb_loop(code: &[u8]) -> Option<ClwbLoop> {
    // clwb [base]: 66 [40|41] 0f ae, ModRM mod 00, reg 6, no SIB or displacement.
    let (rex, at) = match code.get(1)? {
        0x40 | 0x41 => (code[1], 2),
        _ => (0, 1),
    };
    if *code.first()? != 0x66 || code.get(at..at + 2)? != [0x0f, 0xae] {
        return None;
    }
    let modrm = *code.get(at + 2)?;
    let rm = modrm & 7;
    if modrm >> 6 != 0 || (modrm >> 3) & 7 != 6 || rm == 4 || rm == 5 {
        return None;
    }
    let base = rm | (rex & 1) << 3;
    // add base, 0x40: REX.W(+B) 83 /0 ib.
    let add = at + 3;
    if *code.get(add..add + 4)? != [0x48 | base >> 3, 0x83, 0xc0 | (base & 7), 0x40] {
        return None;
    }
    // cmp base, limit: REX.W 39 /r with base in r/m.
    let cmp = add + 4;
    let &[cmp_rex @ 0x48..=0x4f, 0x39, cmp_modrm] = code.get(cmp..cmp + 3)? else {
        return None;
    };
    if cmp_modrm >> 6 != 3 || (cmp_modrm & 7 | (cmp_rex & 1) << 3) != base {
        return None;
    }
    let limit = (cmp_modrm >> 3) & 7 | (cmp_rex & 4) << 1;
    // jbe top.
    let jump = cmp + 3;
    let len = jump + 2;
    if *code.get(jump)? != 0x76 || i64::from(*code.get(jump + 1)? as i8) != -(len as i64) {
        return None;
    }
    (limit != base).then_some(ClwbLoop { base, limit, len })
}

/// The general register numbered `n` as instructions encode it.
fn gpr(context: &mut CONTEXT, n: u8) -> &mut u64 {
    match n & 15 {
        0 => &mut context.Rax,
        1 => &mut context.Rcx,
        2 => &mut context.Rdx,
        3 => &mut context.Rbx,
        4 => &mut context.Rsp,
        5 => &mut context.Rbp,
        6 => &mut context.Rsi,
        7 => &mut context.Rdi,
        8 => &mut context.R8,
        9 => &mut context.R9,
        10 => &mut context.R10,
        11 => &mut context.R11,
        12 => &mut context.R12,
        13 => &mut context.R13,
        14 => &mut context.R14,
        _ => &mut context.R15,
    }
}

/// The status flags `cmp a, b` leaves (CF, PF, AF, ZF, SF, OF) as `EFLAGS` bits.
fn cmp_flags(a: u64, b: u64) -> u32 {
    let r = a.wrapping_sub(b);
    u32::from(a < b)
        | u32::from((r as u8).count_ones().is_multiple_of(2)) << 2
        | (((a ^ b ^ r) >> 4) as u32 & 1) << 4
        | u32::from(r == 0) << 6
        | ((r >> 63) as u32) << 7
        | ((((a ^ b) & (a ^ r)) >> 63) as u32) << 11
}
const CMP_FLAGS: u32 = 0x8d5;

/// SSE4a's `extrq`/`insertq` (register forms, the only ones there are) on
/// the saved XMM registers; returns the instruction's length, or `None`
/// for any other instruction or one that does not end inside `code` (the
/// bytes read of the faulting page).
fn sse4a(code: &[u8], xmm: &mut [M128A; 16]) -> Option<usize> {
    let b = |i: usize| code.get(i).copied();
    let prefix = b(0)?;
    if !matches!(prefix, 0x66 | 0xf2) {
        return None;
    }
    let (rex, at) = if b(1)? & 0xf0 == 0x40 {
        (b(1)?, 2)
    } else {
        (0, 1)
    };
    if b(at)? != 0x0f || !matches!(b(at + 1)?, 0x78 | 0x79) {
        return None;
    }
    let modrm = b(at + 2)?;
    if modrm >> 6 != 3 {
        return None;
    }
    let dst = usize::from((modrm >> 3) & 7 | (rex & 4) << 1);
    let src = usize::from(modrm & 7 | (rex & 1) << 3);
    let immediate = b(at + 1)? == 0x78;
    let (fields, len) = if immediate {
        ((b(at + 3)?, b(at + 4)?), at + 5)
    } else {
        // extrq reads its fields from src's low half, insertq from its high.
        let f = if prefix == 0x66 { xmm[src].Low } else { xmm[src].High as u64 };
        ((f as u8, (f >> 8) as u8), at + 3)
    };
    let (n, at_bit) = (u32::from(fields.0 & 63), u32::from(fields.1 & 63));
    let bits = if n == 0 { 64 } else { n };
    let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
    if prefix == 0x66 {
        // extrq: register form takes its fields from src, works on dst.
        if immediate && (modrm >> 3) & 7 != 0 {
            return None;
        }
        let target = if immediate { src } else { dst };
        xmm[target].Low = (xmm[target].Low >> at_bit) & mask;
    } else {
        let value = (xmm[src].Low & mask) << at_bit;
        xmm[dst].Low = xmm[dst].Low & !(mask << at_bit) | value;
    }
    Some(len)
}

pub(crate) unsafe extern "system" fn handler(info: *mut EXCEPTION_POINTERS) -> i32 {
    // SAFETY: the system passes valid exception pointers.
    let fault = unsafe { &*(*info).ExceptionRecord };
    if fault.ExceptionCode == EXCEPTION_ACCESS_VIOLATION
        // SAFETY: the faulting thread's context for this exception.
        && (crate::parachute_guard::recover(fault, unsafe { &mut *(*info).ContextRecord })
            // SAFETY: as above.
            || crate::kind_lookup_guard::recover(fault, unsafe { &mut *(*info).ContextRecord }))
    {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // SAFETY: the faulting thread's context for this exception.
    if crate::script_guard::recover(fault, unsafe { &mut *(*info).ContextRecord }) {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    if fault.ExceptionCode == EXCEPTION_BREAKPOINT
        // SAFETY: the faulting thread's context for this exception.
        && crate::frame_batch_take::recover(fault, unsafe { &mut *(*info).ContextRecord })
    {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    // an instruction of the console's CPU this one lacks: emulated, the title goes on
    if fault.ExceptionCode == EXCEPTION_ILLEGAL_INSTRUCTION {
        // SAFETY: the faulting thread's context, for the exception being dispatched.
        let r = unsafe { crate::console_insn::emulate(&mut *(*info).ContextRecord) };
        if r != 0 {
            return r;
        }
    }
    // SAFETY: the system passes valid exception pointers.
    if unsafe { emulate_amd_only(info) } {
        return -1; // EXCEPTION_CONTINUE_EXECUTION
    }
    if FATAL.contains(&fault.ExceptionCode) {
        match first_chance_verdict(&FIRST_CHANCE_SITES, fault.ExceptionCode, fault.ExceptionAddress as usize) {
            // SAFETY: as above.
            FirstChance::Report => unsafe { report("first-chance exception", info, false) },
            FirstChance::Quiet => {}
            FirstChance::Repeated(n) => report_repeated(fault.ExceptionCode as u32, fault.ExceptionAddress as usize, n),
        }
    }
    EXCEPTION_CONTINUE_SEARCH
}

/// The faulting instructions whose first-chance exceptions are counted.
/// A loaded mod that catches its own access violations can raise thousands
/// a second (#4772); a full report with a stack walk for each one costs the
/// frame more than the fault. Past the table's size every site is reported.
const FIRST_CHANCE_SITE_COUNT: usize = 64;
/// Full reports for one faulting instruction; later ones only count, with a
/// one-line summary at each power of two.
const FIRST_CHANCE_REPORTS_PER_SITE: u32 = 8;

struct FirstChanceSite {
    at: std::sync::atomic::AtomicUsize,
    seen: std::sync::atomic::AtomicU32,
}

impl FirstChanceSite {
    const fn new() -> Self {
        Self { at: std::sync::atomic::AtomicUsize::new(0), seen: std::sync::atomic::AtomicU32::new(0) }
    }
}

static FIRST_CHANCE_SITES: [FirstChanceSite; FIRST_CHANCE_SITE_COUNT] =
    [const { FirstChanceSite::new() }; FIRST_CHANCE_SITE_COUNT];

#[derive(Debug, PartialEq, Eq)]
enum FirstChance {
    /// The full report.
    Report,
    /// Counted only.
    Quiet,
    /// A one-line summary: the site has been seen this many times.
    Repeated(u32),
}

/// What a first-chance exception `code` at `at` gets: lock-free, so it is
/// safe in the vectored handler on any thread. Only access violations are
/// limited. Other fatal exceptions keep their full reports, including
/// the stack overflow path that skips module lookup.
fn first_chance_verdict(sites: &[FirstChanceSite], code: i32, at: usize) -> FirstChance {
    use std::sync::atomic::Ordering;
    if code != EXCEPTION_ACCESS_VIOLATION || at == 0 {
        return FirstChance::Report;
    }
    for site in sites {
        let owner = match site.at.compare_exchange(0, at, Ordering::AcqRel, Ordering::Acquire) {
            Ok(_) => at,
            Err(current) => current,
        };
        if owner != at {
            continue;
        }
        let n = site.seen.fetch_add(1, Ordering::Relaxed).saturating_add(1);
        return if n <= FIRST_CHANCE_REPORTS_PER_SITE {
            FirstChance::Report
        } else if n.is_power_of_two() {
            FirstChance::Repeated(n)
        } else {
            FirstChance::Quiet
        };
    }
    FirstChance::Report
}

/// For an unhandled-exception filter: reports the exception that is about
/// to end the process, and appends it to the crash log.
///
/// # Safety
/// `info` comes from the system, for an exception being dispatched.
pub unsafe fn report_unhandled(info: *const EXCEPTION_POINTERS) {
    larp_core::logging::wait_drained_lockfree(150);
    // SAFETY: forwarded from the caller.
    unsafe { report("unhandled exception", info, true) };
}

/// Diagnostic pointers may be stale. Let Windows check the source range and
/// discard partial reads instead of faulting again inside the crash reporter.
fn diagnostic_read(address: usize, bytes: &mut [u8]) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    if address == 0 || address.checked_add(bytes.len()).is_none() {
        return false;
    }
    let mut copied = 0;
    // SAFETY: the destination is a writable slice. Windows checks the source.
    let ok = unsafe {
        ReadProcessMemory(
            GetCurrentProcess(),
            address as *const _,
            bytes.as_mut_ptr().cast(),
            bytes.len(),
            &mut copied,
        )
    };
    ok != 0 && copied == bytes.len()
}

pub(crate) fn diagnostic_bytes<const N: usize>(address: usize) -> Option<[u8; N]> {
    let mut bytes = [0; N];
    diagnostic_read(address, &mut bytes).then_some(bytes)
}

// The faulting thread may hold the allocator lock. Format into fixed
// storage, keeping a complete UTF-8 prefix if a diagnostic is too long.
struct Text<const N: usize> {
    bytes: [u8; N],
    len: usize,
}

impl<const N: usize> Text<N> {
    fn new() -> Self {
        Self {
            bytes: [0; N],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).unwrap_or_default()
    }
}

impl<const N: usize> fmt::Write for Text<N> {
    fn write_str(&mut self, s: &str) -> fmt::Result {
        let mut n = s.len().min(N - self.len);
        while !s.is_char_boundary(n) {
            n -= 1;
        }
        self.bytes[self.len..self.len + n].copy_from_slice(&s.as_bytes()[..n]);
        self.len += n;
        if n == s.len() {
            Ok(())
        } else {
            Err(fmt::Error)
        }
    }
}

impl<const N: usize> fmt::Display for Text<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl<const N: usize> From<&str> for Text<N> {
    fn from(value: &str) -> Self {
        let mut text = Self::new();
        let _ = text.write_str(value);
        text
    }
}

macro_rules! fixed {
    ($size:expr, $($args:tt)*) => {{
        let mut text = Text::<$size>::new();
        let _ = write!(text, $($args)*);
        text
    }};
}

/// Up to one x86 instruction, without probing beyond the faulting page.
fn instruction_bytes(at: usize) -> Text<45> {
    let mut buffer = [0; 15];
    let n = (0x1000 - (at & 0xfff)).min(buffer.len());
    let bytes = &mut buffer[..n];
    if !diagnostic_read(at, bytes) {
        return "unreadable".into();
    }
    let mut text = Text::new();
    for (i, byte) in bytes.iter().enumerate() {
        let _ = write!(text, "{}{byte:02x}", if i == 0 { "" } else { " " });
    }
    text
}

/// Look for the NUL terminator in bounded chunks, never probing the next
/// page until we know we need it.
fn diagnostic_string(mut at: usize) -> Option<Text<1024>> {
    let mut bytes = [0; 1024];
    let mut len = 0;
    while len < bytes.len() {
        let n = 64.min(bytes.len() - len).min(0x1000 - (at & 0xfff));
        let chunk = &mut bytes[len..len + n];
        if !diagnostic_read(at, chunk) {
            return None;
        }
        if let Some(end) = chunk.iter().position(|&b| b == 0) {
            let mut text = Text::new();
            for part in bytes[..len + end].utf8_chunks() {
                if text.write_str(part.valid()).is_err() {
                    break;
                }
                if !part.invalid().is_empty()
                    && text.write_char(char::REPLACEMENT_CHARACTER).is_err()
                {
                    break;
                }
            }
            return Some(text);
        }
        len += n;
        at = at.checked_add(n)?;
    }
    None
}

/// MSVC's code for a C++ throw, and its magic first parameter.
const CPP_EXCEPTION: i32 = 0xE06D_7363_u32 as i32;
const CPP_MAGIC: usize = 0x1993_0520;

/// MSVC rethrows have no ThrowInfo. Otherwise use the first catchable
/// type for the name, even when the object or an optional base is unreadable.
fn thrown(p: &[usize]) -> Text<2050> {
    let [CPP_MAGIC, object, info, image, ..] = *p else {
        return "unknown type".into();
    };
    if info == 0 {
        return "rethrow".into();
    }
    if image == 0 {
        return "unknown type".into();
    }
    throw_detail(object, info, image).unwrap_or_else(|| "unknown type".into())
}

fn throw_detail(object: usize, info: usize, image: usize) -> Option<Text<2050>> {
    let word = |at| diagnostic_bytes(at).map(u32::from_le_bytes);
    let rva = |at| {
        let offset = word(at)?;
        if offset == 0 {
            return None;
        }
        image.checked_add(offset as usize)
    };
    // ThrowInfo +12 names the catchable type array (count, then RVAs).
    let types = rva(info.checked_add(12)?)?;
    let count = word(types)? as usize;
    if count == 0 {
        return None;
    }
    let catchable = |i: usize| {
        let kind = rva(types.checked_add(4 + 4 * i)?)?;
        let descriptor = rva(kind.checked_add(4)?)?;
        let name = diagnostic_string(descriptor.checked_add(16)?)?;
        Some((kind, name))
    };
    let (kind, first) = catchable(0)?;
    let mut detail = Text::from(first.as_str());
    if object == 0 {
        return Some(detail);
    }
    if matches!(first.as_str(), ".H" | ".I" | ".J" | ".K") {
        if let Some(value) = word(object) {
            let _ = write!(detail, " = {value:#010x}");
        }
        return Some(detail);
    }

    // Bound the search even if the array count was damaged. A derived type
    // may have another base before std::exception. Its PMD gives the byte
    // displacement (+8). Skip virtual bases (+12 != -1) and their tables.
    const STD_EXCEPTION: &str = ".?AVexception@std@@";
    let message = || {
        let base = if first.as_str() == STD_EXCEPTION {
            kind
        } else {
            (1..count.min(64)).find_map(|i| {
                let (base, name) = catchable(i)?;
                (name.as_str() == STD_EXCEPTION).then_some(base)
            })?
        };
        if word(base.checked_add(12)?)? != u32::MAX {
            return None;
        }
        let displacement = word(base.checked_add(8)?)? as i32;
        let message_ptr = object
            .checked_add_signed(displacement as isize)?
            .checked_add(size_of::<usize>())?;
        diagnostic_string(usize::from_le_bytes(diagnostic_bytes(message_ptr)?))
    };
    if let Some(text) = message() {
        let _ = write!(detail, ": {text}");
    }
    Some(detail)
}

// Bypass the stdio lock: the interrupted thread or the logger may hold it.
// Only synchronous kernel32 calls are needed, with no console conversion.
struct SehStderr;

impl Write for SehStderr {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        use std::ffi::c_void;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetStdHandle(kind: u32) -> *mut c_void;
            fn WriteFile(
                handle: *mut c_void,
                buf: *const u8,
                size: u32,
                written: *mut u32,
                overlapped: *mut c_void,
            ) -> i32;
        }
        let mut written = 0;
        // SAFETY: the buffer and count live through the synchronous write.
        // Windows rejects absent or closed standard handles.
        let ok = unsafe {
            WriteFile(
                GetStdHandle(-12i32 as u32),
                bytes.as_ptr(),
                bytes.len().min(u32::MAX as usize) as u32,
                &mut written,
                null_mut(),
            )
        };
        if ok == 0 {
            return Err(std::io::Error::last_os_error());
        }
        Ok(written as usize)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

// Walk twice rather than buffering a whole report on a potentially exhausted
// stack. A blocked pipe must never interrupt the file pass.
fn report_to_sinks(
    file: Option<&mut dyn Write>,
    stderr: &mut dyn Write,
    mut emit: impl FnMut(&mut dyn Write),
) {
    if let Some(file) = file {
        emit(file);
    }
    emit(stderr);
}

fn report_line(out: &mut dyn Write, line: &str) {
    let _ = out.write_all(line.as_bytes());
    let _ = out.write_all(b"\n");
}

/// One line for a first-chance exception site past its full reports
/// ([`first_chance_verdict`]), to stderr only.
fn report_repeated(code: u32, at: usize, n: u32) {
    report_to_sinks(None, &mut SehStderr, |out| {
        report_line(
            out,
            fixed!(
                1000,
                "larp: repeated first-chance exception {code:#010x} at {} seen {n} times; reports after the first {} left out",
                location(at).as_str(),
                FIRST_CHANCE_REPORTS_PER_SITE
            )
            .as_str(),
        )
    });
}

/// One line for a script's access to a field of no object ([`crate::script_guard`]), to stderr only.
pub(crate) fn report_script_guard(write: bool, field: usize, program: u32, at: usize, n: u32) {
    report_to_sinks(None, &mut SehStderr, |out| {
        report_line(
            out,
            fixed!(
                1000,
                "script guard: a script ({program:#010x}) {} field {field:#x} of no object at {}: {}, and the title goes on ({n} so far)",
                if write { "wrote" } else { "read" },
                location(at).as_str(),
                if write { "left out" } else { "read as zero" }
            )
            .as_str(),
        )
    });
}

/// One line for a kind lookup that found nothing ([`crate::kind_lookup_guard`]), to stderr only.
pub(crate) fn report_kind_lookup(n: u32) {
    report_to_sinks(None, &mut SehStderr, |out| {
        report_line(
            out,
            fixed!(200, "kind lookup guard: the title asked a field of no kind, and goes on ({n} so far)").as_str(),
        )
    });
}

/// At a title assertion the texture-request lists can show how wide a
/// corrupting write was. Both the slot and the block may already be stale.
fn report_tls(array: usize, index: u32, mut line: impl FnMut(&str)) -> Option<bool> {
    if array == 0 {
        return None;
    }
    let block = array
        .checked_add(index as usize * size_of::<usize>())
        .and_then(diagnostic_bytes)
        .map(usize::from_le_bytes)
        .filter(|&block| block != 0)?;
    // Derive the watch evidence from these same checked reads. An
    // unreadable word neither triggers the watch nor requires a retry.
    #[cfg(feature = "diagnostics")]
    let mut small_watched_word = false;
    #[cfg(not(feature = "diagnostics"))]
    let small_watched_word = false;
    let mut words = Text::<256>::new();
    for at in (0x180..0x1d0).step_by(8) {
        let Some(word) = block
            .checked_add(at)
            .and_then(diagnostic_bytes)
            .map(u64::from_le_bytes)
        else {
            let _ = words.write_str(" unreadable");
            continue;
        };
        #[cfg(feature = "diagnostics")]
        {
            small_watched_word |= crate::tls_watch::watched_small_value(at, word);
        }
        let _ = write!(words, " {word:#x}");
    }
    line(
        fixed!(
            384,
            "  the title's thread-local block at {block:#x}, +0x180 to +0x1c8:{words}"
        )
        .as_str(),
    );
    Some(small_watched_word)
}

/// # Safety
/// See [`report_unhandled`].
unsafe fn report(what: &str, info: *const EXCEPTION_POINTERS, to_file: bool) {
    // SAFETY: the system passes valid exception pointers.
    let (record, context) = unsafe { (&*(*info).ExceptionRecord, &*(*info).ContextRecord) };
    // Report each line before attempting to unwind the next frame.
    let mut file = SEH_LOG.get().filter(|_| to_file);
    if let Some(handle) = &mut file {
        write_header(handle);
    }
    let file = file.as_mut().map(|f| f as &mut dyn Write);
    report_to_sinks(file, &mut SehStderr, |out| {
        let mut line = |l: &str| report_line(out, l);
        // A stack overflow may leave too little space for the detailed report.
        if record.ExceptionCode == EXCEPTION_STACK_OVERFLOW {
            line(
                fixed!(
                    160,
                    "larp: {what} {:#010x} at {:#x} (rsp {:#x})",
                    record.ExceptionCode as u32,
                    record.ExceptionAddress as usize,
                    context.Rsp
                )
                .as_str(),
            );
            return;
        }
        report_details(what, record, context, to_file, &mut line);
    });
}

#[inline(never)]
fn report_details(
    what: &str,
    record: &windows_sys::Win32::System::Diagnostics::Debug::EXCEPTION_RECORD,
    context: &CONTEXT,
    to_file: bool,
    line: &mut impl FnMut(&str),
) {
    let code = record.ExceptionCode;
    let at = record.ExceptionAddress as usize;
    let p = record.ExceptionInformation;
    let detail: Text<2100> = if code == EXCEPTION_ACCESS_VIOLATION {
        let kind = match p[0] {
            0 => "read",
            1 => "write",
            _ => "execute",
        };
        fixed!(2100, " ({kind} {:#x}: {})", p[1], memory_at(p[1]))
    } else if code == CPP_EXCEPTION && record.NumberParameters >= 4 && p[0] == CPP_MAGIC {
        fixed!(2100, " (C++ {} thrown)", thrown(&p))
    } else if code == EXCEPTION_ILLEGAL_INSTRUCTION || code == EXCEPTION_PRIV_INSTRUCTION {
        fixed!(2100, " (code {})", instruction_bytes(at))
    } else {
        Text::new()
    };
    line(
        fixed!(
            3200,
            "larp: {what} {:#010x} at {}{detail}",
            code as u32,
            location(at)
        )
        .as_str(),
    );
    line(
        fixed!(
            256,
            "  rax {:#x} rbx {:#x} rcx {:#x} rdx {:#x} rsi {:#x} rdi {:#x} rsp {:#x} rbp {:#x}",
            context.Rax,
            context.Rbx,
            context.Rcx,
            context.Rdx,
            context.Rsi,
            context.Rdi,
            context.Rsp,
            context.Rbp
        )
        .as_str(),
    );
    line(
        fixed!(
            256,
            "  r8 {:#x} r9 {:#x} r10 {:#x} r11 {:#x} r12 {:#x} r13 {:#x} r14 {:#x} r15 {:#x}",
            context.R8,
            context.R9,
            context.R10,
            context.R11,
            context.R12,
            context.R13,
            context.R14,
            context.R15
        )
        .as_str(),
    );
    let (mut low, mut high) = (0, 0);
    // SAFETY: writes the current thread's stack bounds.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    walk_frames(*context, low, high, |i, pc| {
        line(fixed!(850, "  #{i:<2} {}", location(pc as usize)).as_str());
    });
    if code == EXCEPTION_BREAKPOINT
        && let Some(index) = crate::tls::title_tls_index()
    {
        let array: usize;
        // SAFETY: the thread's TLS array pointer, a plain load.
        unsafe {
            std::arch::asm!("mov {}, gs:[0x58]", out(reg) array, options(nostack, readonly, preserves_flags))
        };
        let _watch = report_tls(array, index, &mut *line);
        // The optional watch formatter allocates. It is only used in the
        // first-chance diagnostics path, never by report_unhandled.
        #[cfg(feature = "diagnostics")]
        if let Some(small) = _watch {
            if to_file {
                let c = crate::tls_watch::tls_watch_counts();
                line(fixed!(256,
                    "  TLS write watch: small value now: {small}, {} threads armed, {} not set, {} not firing, {} hits, {} small",
                    c.threads_armed, c.threads_not_set, c.threads_not_firing, c.hits, c.small_hits
                ).as_str());
            } else {
                line(&crate::tls_watch::at_assertion(small));
            }
        }
    }
    if to_file && let Ok(said) = SAID.try_lock() {
        for part in title_lines(said.iter().map(String::as_str)) {
            line(fixed!(4096, "  title said: {part}").as_str());
        }
    }
}

/// Return addresses of the faulting thread's frames, from the faulting
/// instruction up, by the unwind data of each image (the Windows loader
/// registered it for title images too). Code without unwind data (our
/// thunks, leaf functions) is taken to have its return address at `rsp`.
#[cfg(feature = "diagnostics")]
pub(crate) fn unwind(context: CONTEXT) -> Vec<u64> {
    let (mut low, mut high) = (0, 0);
    // SAFETY: writes the current thread's stack bounds.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let mut frames = Vec::with_capacity(MAX_FRAMES);
    unwind_into(context, low, high, &mut frames);
    frames
}

/// A `CONTEXT` at the 16-byte alignment the unwind and capture functions need.
#[repr(C, align(16))]
pub(crate) struct Aligned16(pub(crate) CONTEXT);

/// Unwind any thread of the process, its stack being `low..high`;
/// pushes no more than `MAX_FRAMES`, so it does not allocate when `frames`
/// has that capacity (another thread may be suspended holding the heap).
pub(crate) fn unwind_into(context: CONTEXT, low: usize, high: usize, frames: &mut Vec<u64>) {
    let remaining = MAX_FRAMES.saturating_sub(frames.len());
    walk_frames(context, low, high, |i, pc| {
        if i < remaining {
            frames.push(pc);
        }
    });
}

fn walk_frames(context: CONTEXT, low: usize, high: usize, mut frame_at: impl FnMut(usize, u64)) {
    // `RtlVirtualUnwind` writes the context with 16-byte aligned stores, and
    // windows-sys declares `CONTEXT` without that alignment: a by-value copy on
    // the stack can land 8 bytes off and fault (seen in a debug build).
    let mut aligned = Aligned16(context);
    let context = &mut aligned.0;
    frame_at(0, context.Rip);
    for i in 1..MAX_FRAMES {
        // Stop where reading the stack would fault inside this handler.
        let rsp = context.Rsp as usize;
        let Some(rsp_end) = rsp.checked_add(8) else {
            break;
        };
        if rsp < low || rsp_end > high {
            break;
        }
        let mut image = 0;
        // SAFETY: looks up the function table entry covering `Rip`, if any.
        let entry = unsafe { RtlLookupFunctionEntry(context.Rip, &mut image, null_mut()) };
        if entry.is_null() {
            // A damaged stack pointer can be unaligned or point into an
            // uncommitted page even within the recorded stack bounds.
            let Some(bytes) = diagnostic_bytes(rsp) else {
                break;
            };
            context.Rip = u64::from_le_bytes(bytes);
            context.Rsp = rsp_end as u64;
        } else {
            let (mut data, mut frame) = (null_mut(), 0);
            // SAFETY: `entry` belongs to `image`; the context is our copy.
            unsafe {
                RtlVirtualUnwind(
                    UNW_FLAG_NHANDLER,
                    image,
                    context.Rip,
                    entry,
                    context,
                    &mut data,
                    &mut frame,
                    null_mut(),
                )
            };
        }
        if context.Rip == 0 {
            break;
        }
        frame_at(i, context.Rip);
    }
}

/// `module+rva`, or the bare address.
pub fn locate(address: usize) -> String {
    location(address).to_string()
}

fn location(address: usize) -> Text<820> {
    module_of(address).unwrap_or_else(|| fixed!(820, "{address:#x}"))
}

fn module_of(address: usize) -> Option<Text<820>> {
    let mut module: HMODULE = std::ptr::null_mut();
    // SAFETY: looks up the module containing `address`; no reference taken.
    let found = unsafe {
        GetModuleHandleExW(
            GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS | GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
            address as *const u16,
            &mut module,
        )
    };
    if found == 0 {
        return None;
    }
    let mut path = [0u16; 260];
    // SAFETY: `module` is a loaded module; the buffer length is passed.
    let len = unsafe { GetModuleFileNameW(module, path.as_mut_ptr(), path.len() as u32) };
    let name = path[..len as usize].rsplit(|&c| c == b'\\' as u16).next()?;
    let mut text = Text::new();
    for ch in char::decode_utf16(name.iter().copied()) {
        let _ = text.write_char(ch.unwrap_or(char::REPLACEMENT_CHARACTER));
    }
    let _ = write!(text, "+{:#x}", address.wrapping_sub(module as usize));
    Some(text)
}

/// What is at `address`, for an access violation there: nothing, memory
/// reserved but never committed, a guard page, or the protection the access
/// broke (with the module, for an image's pages). Each points at a different
/// cause: a wild pointer, an allocation whose commit failed, a stack
/// overrun, a write to code or constants.
fn memory_at(address: usize) -> Text<900> {
    use windows_sys::Win32::System::Memory::{
        MEM_FREE, MEM_IMAGE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_EXECUTE,
        PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_EXECUTE_WRITECOPY, PAGE_GUARD,
        PAGE_NOACCESS, PAGE_READONLY, PAGE_READWRITE, PAGE_WRITECOPY, VirtualQuery,
    };
    // SAFETY: a zeroed MEMORY_BASIC_INFORMATION is valid.
    let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
    // SAFETY: reads the address space's bookkeeping, not `address` itself.
    let n = unsafe { VirtualQuery(address as *const _, &mut info, size_of_val(&info)) };
    if n == 0 {
        // Above the process's address space: Windows reports a
        // non-canonical address as all ones.
        return "outside the address space".into();
    }
    let protect: Text<64> = match info.State {
        MEM_FREE => return "nothing mapped there".into(),
        MEM_RESERVE => return "reserved, never committed".into(),
        _ if info.Protect & PAGE_GUARD != 0 => return "a guard page".into(),
        _ => match info.Protect & 0xff {
            PAGE_NOACCESS => "no access".into(),
            PAGE_READONLY => "read-only".into(),
            PAGE_READWRITE => "read-write".into(),
            PAGE_WRITECOPY => "copy-on-write".into(),
            PAGE_EXECUTE => "execute-only".into(),
            PAGE_EXECUTE_READ => "read-execute".into(),
            PAGE_EXECUTE_READWRITE => "read-write-execute".into(),
            PAGE_EXECUTE_WRITECOPY => "copy-on-write, executable".into(),
            _ => fixed!(64, "protection {:#x}", info.Protect),
        },
    };
    match module_of(address) {
        Some(module) if info.Type == MEM_IMAGE => fixed!(900, "{protect}, in {module}"),
        _ => protect.as_str().into(),
    }
}

#[cfg(test)]
mod first_chance_tests {
    use super::{
        EXCEPTION_ACCESS_VIOLATION as AV, EXCEPTION_STACK_OVERFLOW, FATAL, FIRST_CHANCE_REPORTS_PER_SITE, FirstChance,
        FirstChanceSite, first_chance_verdict,
    };

    #[test]
    fn only_access_violations_are_limited_at_an_exhausted_site() {
        let sites = [const { FirstChanceSite::new() }; 4];
        for _ in 0..=FIRST_CHANCE_REPORTS_PER_SITE * 4 {
            first_chance_verdict(&sites, AV, 0x1000);
        }
        assert_ne!(first_chance_verdict(&sites, AV, 0x1000), FirstChance::Report);
        for _ in 0..100 {
            assert_eq!(first_chance_verdict(&sites, EXCEPTION_STACK_OVERFLOW, 0x1000), FirstChance::Report);
        }
        for code in FATAL.into_iter().filter(|&code| code != AV) {
            assert_eq!(first_chance_verdict(&sites, code, 0x1000), FirstChance::Report, "{code:#x}");
        }
    }

    #[test]
    fn a_repeating_site_is_reported_a_few_times_then_summarized() {
        let sites = [const { FirstChanceSite::new() }; 4];
        for _ in 0..FIRST_CHANCE_REPORTS_PER_SITE {
            assert_eq!(first_chance_verdict(&sites, AV, 0x1000), FirstChance::Report);
        }
        let mut summaries = Vec::new();
        for _ in FIRST_CHANCE_REPORTS_PER_SITE..1024 {
            match first_chance_verdict(&sites, AV, 0x1000) {
                FirstChance::Quiet => {}
                FirstChance::Repeated(n) => summaries.push(n),
                FirstChance::Report => panic!("reported again past the limit"),
            }
        }
        assert_eq!(summaries, [16, 32, 64, 128, 256, 512, 1024]);
        // Another site still gets its own full reports.
        assert_eq!(first_chance_verdict(&sites, AV, 0x2000), FirstChance::Report);
    }

    #[test]
    fn a_full_table_and_a_null_address_still_report() {
        let sites = [const { FirstChanceSite::new() }; 2];
        for at in [0x10, 0x20] {
            for _ in 0..=FIRST_CHANCE_REPORTS_PER_SITE {
                first_chance_verdict(&sites, AV, at);
            }
        }
        for _ in 0..100 {
            assert_eq!(first_chance_verdict(&sites, AV, 0x30), FirstChance::Report);
            assert_eq!(first_chance_verdict(&sites, AV, 0), FirstChance::Report);
        }
    }
}

#[cfg(test)]
mod clwb_loop_tests;

#[cfg(test)]
mod report_tests;
