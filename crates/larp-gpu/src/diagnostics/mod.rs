//! Counters, traces, captures and checks. Most exist only in diagnostics builds or behind a switch.

pub mod abtest;
#[cfg(feature = "aftermath")]
pub(crate) mod aftermath;
pub(crate) mod again;
pub(crate) mod askwhy;
pub mod capture;
pub mod cardzones;
#[cfg(feature = "diagnostics")]
pub(crate) mod constcheck;
#[cfg(feature = "diagnostics")]
pub(crate) mod copystat;
pub(crate) mod culltrace;
pub mod cutlog;
pub(crate) mod kernelcalls;
#[cfg(feature = "diagnostics")]
pub(crate) mod loopreport;
pub(crate) mod made;
#[cfg(feature = "diagnostics")]
pub(crate) mod nullviews;
/// What ends the host's render passes, counted.
#[cfg(feature = "diagnostics")]
pub(crate) mod passes;
#[cfg(feature = "diagnostics")]
pub mod passrec;
#[cfg(feature = "diagnostics")]
pub(crate) mod pickwatch;
pub(crate) mod pix;
pub(crate) mod rtmiss;
/// Diagnostics: when each picture goes to the screen, the generated ones included.
pub(crate) mod shown;
/// Diagnostics: what each host descriptor shows, and those that show a destroyed object.
pub(crate) mod shows;
#[cfg(feature = "diagnostics")]
pub(crate) mod skinstat;
pub(crate) mod stall;
pub(crate) mod submitzones;
/// Diagnostics: the slots a material's texture-index table names, by what each names.
#[cfg(feature = "diagnostics")]
pub mod tableslots;
#[cfg(test)]
pub(crate) mod testwarp;
#[cfg(feature = "diagnostics")]
pub(crate) mod texlevels;
pub(crate) mod uber_dump;
pub(crate) mod vmcalls;
#[cfg(feature = "diagnostics")]
pub(crate) mod writers;
