//! Printing that outlives its reader.
//!
//! The launcher reads the runtime's output through pipes, and it can end
//! first, or stop reading once the title has restarted itself. `println!`
//! and `eprintln!` of the standard library panic when a write fails, so the
//! next line would end the game. The macros here replace them, in the
//! crates that say `#[macro_use] extern crate larp_core;`, and never panic.
//!
//! Once a write here or by the log has met a closed pipe, that stream goes
//! to `NUL` for the whole process. Only from then on are the crates that
//! keep the standard macros safe: a print of theirs that meets the closed
//! pipe first still panics. In play that leaves the `RT-HOST` and `HDR-JOIN`
//! notes of `larp-shader`, between the end of the launcher and the next log
//! line; the pipeline being translated then stays failed until a restart.
//! They should print from here once that crate changes for another reason:
//! any change there makes every player rebuild all shaders.

use std::fmt::Arguments;
use std::io::{self, ErrorKind, Write};

/// `std::println!` that ignores a failed write.
#[macro_export]
macro_rules! println {
    ($($text:tt)*) => {{
        // The standard macro's output is what the test harness captures.
        #[cfg(test)]
        ::std::println!($($text)*);
        #[cfg(not(test))]
        $crate::print::Stream::Out.line(::std::format_args!($($text)*));
    }};
}

/// `std::eprintln!` that ignores a failed write.
#[macro_export]
macro_rules! eprintln {
    ($($text:tt)*) => {{
        #[cfg(test)]
        ::std::eprintln!($($text)*);
        #[cfg(not(test))]
        $crate::print::Stream::Err.line(::std::format_args!($($text)*));
    }};
}

/// A standard stream of the process.
#[derive(Clone, Copy)]
pub enum Stream {
    Out,
    Err,
}

impl Stream {
    /// Writes `text` and a line break, if anybody reads them.
    pub fn line(self, text: Arguments<'_>) {
        self.wrote(match self {
            Self::Out => writeln!(io::stdout().lock(), "{text}"),
            Self::Err => writeln!(io::stderr().lock(), "{text}"),
        });
    }

    /// Takes the result of a write to the stream. One to a closed pipe
    /// sends the stream to `NUL`.
    pub(crate) fn wrote(self, result: io::Result<()>) {
        if result.is_err_and(|e| e.kind() == ErrorKind::BrokenPipe) {
            #[cfg(windows)]
            if let Ok(nul) = std::fs::OpenOptions::new().write(true).open("NUL") {
                self.redirect(nul);
            }
        }
    }

    /// The standard library asks for the handle at each write, so this
    /// reaches every print of the process. The old handle stays open:
    /// another thread may be writing to it.
    #[cfg(windows)]
    fn redirect(self, to: impl std::os::windows::io::IntoRawHandle) {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn SetStdHandle(stream: u32, handle: std::os::windows::io::RawHandle) -> i32;
        }
        // STD_OUTPUT_HANDLE, STD_ERROR_HANDLE.
        let stream = match self {
            Self::Out => -11i32,
            Self::Err => -12,
        };
        // SAFETY: a live handle that nothing closes.
        unsafe { SetStdHandle(stream as u32, to.into_raw_handle()) };
    }
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    /// Runs `print` in a process of its own whose standard streams are
    /// pipes nobody reads. `test` is the calling test.
    fn with_closed_pipes(test: &str, print: impl FnOnce()) {
        const CHILD: &str = "LARP_TEST_CLOSED_PIPES";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", test, "--nocapture"])
                .env(CHILD, "1")
                .status()
                .unwrap();
            assert_eq!(status.code(), Some(77));
            return;
        }
        for stream in [Stream::Out, Stream::Err] {
            stream.redirect(io::pipe().unwrap().1);
        }
        print();
        std::process::exit(77);
    }

    #[test]
    fn a_line_to_a_closed_pipe_silences_the_standard_macros() {
        with_closed_pipes("print::tests::a_line_to_a_closed_pipe_silences_the_standard_macros", || {
            Stream::Out.line(format_args!("to nobody"));
            Stream::Err.line(format_args!("to nobody"));
            std::println!("to NUL");
            std::eprintln!("to NUL");
        });
    }

    #[test]
    fn an_event_to_a_closed_pipe_silences_the_standard_macros() {
        with_closed_pipes("print::tests::an_event_to_a_closed_pipe_silences_the_standard_macros", || {
            crate::logging::init();
            tracing::error!("to nobody");
            crate::logging::flush();
            std::eprintln!("to NUL");
        });
    }
}
