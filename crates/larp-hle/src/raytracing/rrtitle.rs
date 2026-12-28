//! Raw reflection title mode (`beer_rr = on` or `LARP_RR_RAW_TITLE=beer`) for DLSS Ray Reconstruction.
//!
//! Adapted from larp-more-better v0.8.1 (Beer, GPL-3.0-or-later), `crates/larp-hle/src/rrtitle.rs`,
//! Beer mode only: the hooks and full title modes and the reflection probe are not ported.
//!
//! The Beer title arm puts the title's reflection pass on a full-resolution, screen-space-free
//! path so DLSS RR can denoise raw ray-traced reflections. When Beer is asked for, the boot is
//! checked (DLSS RR backend, alias pool, settings hook), the title's upscaler route is verified
//! byte for byte and the seven Beer sites are written before title threads start. Every refusal
//! is logged and reported to `larp_gpu::rrraw`, which then prepares no raw program or pass, and
//! the title stays on its stock path.

#[cfg(test)]
use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::AtomicBool;
use std::sync::atomic::Ordering::Relaxed;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TitleMode {
    Off,
    Beer,
}

impl TitleMode {
    fn name(self) -> &'static str {
        match self {
            TitleMode::Off => "off",
            TitleMode::Beer => "beer",
        }
    }
}

pub(crate) fn parse_title_mode(value: Option<&str>) -> TitleMode {
    match value.map(|v| v.trim().to_ascii_lowercase()).as_deref() {
        None | Some("" | "0" | "off") => TitleMode::Off,
        Some("beer") => TitleMode::Beer,
        Some(other @ ("hooks" | "full")) => {
            tracing::warn!("LARP_RR_RAW_TITLE={other}: unsupported in vikings-larp (beer only); leaving off");
            TitleMode::Off
        }
        Some(other) => {
            tracing::warn!("LARP_RR_RAW_TITLE={other}: expected beer; leaving off");
            TitleMode::Off
        }
    }
}

/// The raw reflection title mode asked for at boot by `LARP_RR_RAW_TITLE` or `beer_rr`.
pub fn title_mode() -> TitleMode {
    static MODE: OnceLock<TitleMode> = OnceLock::new();
    *MODE.get_or_init(|| parse_title_mode(larp_gpu::rrraw::title_asked().as_deref()))
}

pub(crate) fn boot_mode(
    title: TitleMode,
    requested: bool,
    backend: Result<(), &'static str>,
) -> Result<TitleMode, &'static str> {
    match (requested, backend) {
        (false, _) => Err("rr_raw_unset"),
        (true, Err(reason)) => Err(reason),
        (true, Ok(())) => Ok(asked_mode(title)),
    }
}

/// Whether DLSS Ray Reconstruction carries this boot and the raw chain can own its own memory.
pub(crate) fn startup_backend(rr_at_start: bool) -> Result<(), &'static str> {
    backend_for(rr_at_start, larp_gpu::dlss::answers)?;
    // A small card pauses Ray Reconstruction under pressure, and the Beer sites
    // take the title's own denoisers away.
    if larp_gpu::rr::card_too_small_for_beer() {
        return Err("card_too_small");
    }
    if larp_gpu::cardmem::share_pool_active() { Err("alias_pool_shared") } else { Ok(()) }
}

pub(crate) fn backend_for(rr_at_start: bool, rr_there: impl FnOnce() -> bool) -> Result<(), &'static str> {
    if !rr_at_start {
        Err("boot_upscaler_not_rr")
    } else if !rr_there() {
        Err("rr_not_there")
    } else {
        Ok(())
    }
}

fn asked_mode(_title: TitleMode) -> TitleMode {
    TitleMode::Beer
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Place {
    Check,
    Write(&'static [u8]),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Site {
    pub(crate) name: &'static str,
    pub(crate) beer_site: u8,
    pub(crate) rva: usize,
    pub(crate) expect: &'static [u8],
    pub(crate) place: Place,
}

const HALF_GRID: &[u8] = &[1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0];
const FULL_GRID: &[u8] = &[0; 12];

pub(crate) const BEER_SITES: [Site; 7] = [
    Site {
        name: "upscale_store",
        beer_site: 1,
        rva: 0x015E_B674,
        expect: &[0x0f, 0x97, 0x05, 0xdd, 0x28, 0x56, 0x05],
        place: Place::Write(&[0xc6, 0x05, 0xdd, 0x28, 0x56, 0x05, 0x00]),
    },
    Site {
        name: "spatial_store",
        beer_site: 2,
        rva: 0x01EE_D726,
        expect: &[0x8b, 0x8d, 0x38, 0x01, 0x00, 0x00],
        place: Place::Write(&[0x31, 0xc9, 0x0f, 0x1f, 0x40, 0x00]),
    },
    Site {
        name: "cut_each_frame",
        beer_site: 3,
        rva: 0x0022_AF09,
        expect: &[0x0f, 0x84, 0x03, 0x01, 0x00, 0x00],
        place: Place::Write(&[0x66, 0x0f, 0x1f, 0x44, 0x00, 0x00]),
    },
    Site { name: "grid_low", beer_site: 4, rva: 0x06B4_D780, expect: HALF_GRID, place: Place::Write(FULL_GRID) },
    Site { name: "grid_medium", beer_site: 5, rva: 0x06B4_D880, expect: HALF_GRID, place: Place::Write(FULL_GRID) },
    Site { name: "grid_high", beer_site: 6, rva: 0x06B4_D980, expect: HALF_GRID, place: Place::Write(FULL_GRID) },
    Site {
        name: "no_screen_space",
        beer_site: 7,
        rva: 0x0359_2879,
        expect: &[0x0f, 0x93, 0xc0],
        place: Place::Write(&[0xb0, 0x00, 0x90]),
    },
];

pub(crate) const ROUTE_SITES: [Site; 7] = [
    Site {
        name: "route_pick",
        beer_site: 0,
        rva: 0x007E_93FB,
        expect: &[0x75, 0x09, 0x83, 0x3d, 0x68, 0xf0, 0x3a, 0x07, 0x00, 0x74, 0x28, 0xe8, 0x35, 0xbd, 0x88, 0xff, 0x8a, 0x0d, 0x5b, 0xf0, 0x3a, 0x07, 0x80, 0xe1, 0x40, 0x80, 0xf9, 0x01, 0xb9, 0x07, 0x00, 0x00, 0x00, 0x83, 0xd9, 0x00, 0x84, 0xc0, 0xb8, 0x06, 0x00, 0x00, 0x00, 0x0f, 0x45, 0xc1, 0x48, 0x83, 0xc4, 0x28, 0xc3, 0xe8, 0xcd, 0x3a, 0xef, 0x04, 0x89, 0x05, 0x33, 0xf0, 0x3a, 0x07, 0xeb, 0xcb],
        place: Place::Check,
    },
    Site {
        name: "route_caps_fill",
        beer_site: 0,
        rva: 0x056D_CF00,
        expect: &[0x56, 0x48, 0x83, 0xec, 0x30, 0x48, 0x8d, 0x74, 0x24, 0x24, 0x48, 0x8d, 0x4c, 0x24, 0x28, 0xc7, 0x06, 0x00, 0x00, 0x00, 0x00, 0x48, 0x89, 0x31, 0xe8, 0xf3, 0x91, 0x19, 0xfb, 0x8b, 0x06, 0x48, 0x83, 0xc4, 0x30, 0x5e, 0xc3],
        place: Place::Check,
    },
    Site {
        name: "route_caps_query",
        beer_site: 0,
        rva: 0x0087_6110,
        expect: &[0x56, 0x48, 0x83, 0xec, 0x20, 0x48, 0x89, 0xce, 0x31, 0xc9, 0xe8, 0x91, 0x32, 0xf7, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x48, 0x8b, 0x16, 0x4c, 0x8b, 0x00, 0x48, 0x89, 0xc1, 0x41, 0xff, 0x50, 0x08, 0xb9, 0x01, 0x00, 0x00, 0x00, 0xe8, 0x75, 0x32, 0xf7, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x48, 0x8b, 0x16, 0x4c, 0x8b, 0x00, 0x48, 0x89, 0xc1, 0x41, 0xff, 0x50, 0x08, 0xb9, 0x02, 0x00, 0x00, 0x00, 0xe8, 0x59, 0x32, 0xf7, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x48, 0x8b, 0x16, 0x4c, 0x8b, 0x00, 0x48, 0x89, 0xc1, 0x41, 0xff, 0x50, 0x08, 0xb9, 0x03, 0x00, 0x00, 0x00, 0xe8, 0x3d, 0x32, 0xf7, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x48, 0x8b, 0x16, 0x4c, 0x8b, 0x00, 0x48, 0x89, 0xc1, 0x41, 0xff, 0x50, 0x08, 0xb9, 0x04, 0x00, 0x00, 0x00, 0xe8, 0x21, 0x32, 0xf7, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x48, 0x8b, 0x16, 0x4c, 0x8b, 0x00, 0x48, 0x89, 0xc1, 0x41, 0xff, 0x50, 0x08, 0xb9, 0x05, 0x00, 0x00, 0x00, 0xe8, 0x05, 0x32, 0xf7, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x48, 0x8b, 0x16, 0x4c, 0x8b, 0x00, 0x48, 0x89, 0xc1, 0x41, 0xff, 0x50, 0x08, 0xb9, 0x06, 0x00, 0x00, 0x00, 0xe8, 0xe9, 0x31, 0xf7, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x0d, 0x48, 0x8b, 0x16, 0x4c, 0x8b, 0x00, 0x48, 0x89, 0xc1, 0x41, 0xff, 0x50, 0x08, 0xb9, 0x07, 0x00, 0x00, 0x00, 0xe8, 0xcd, 0x31, 0xf7, 0xff, 0x48, 0x85, 0xc0, 0x74, 0x15, 0x48, 0x8b, 0x08, 0x48, 0x8b, 0x16, 0x4c, 0x8b, 0x41, 0x08, 0x48, 0x89, 0xc1, 0x48, 0x83, 0xc4, 0x20, 0x5e, 0x49, 0xff, 0xe0, 0x90, 0x48, 0x83, 0xc4, 0x20, 0x5e, 0xc3],
        place: Place::Check,
    },
    Site {
        name: "route_providers",
        beer_site: 0,
        rva: 0x007E_93B0,
        expect: &[0x48, 0x83, 0xec, 0x28, 0x83, 0xf9, 0x06, 0x75, 0x11, 0xe8, 0xd2, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x05, 0x7b, 0xfc, 0x3a, 0x07, 0x48, 0x83, 0xc4, 0x28, 0xc3, 0x83, 0xf9, 0x07, 0x74, 0x04, 0x31, 0xc0, 0xeb, 0xf2, 0xe8, 0xe8, 0x07, 0xef, 0x04, 0x48, 0x8d, 0x05, 0x29, 0xfa, 0x3a, 0x07, 0xeb, 0xe4],
        place: Place::Check,
    },
    Site {
        name: "route_fidelityfx_once",
        beer_site: 0,
        rva: 0x056D_9BC0,
        expect: &[0x48, 0x83, 0xec, 0x28, 0x8b, 0x0d, 0x62, 0xef, 0x72, 0x01, 0x65, 0x48, 0x8b, 0x14, 0x25, 0x58, 0x00, 0x00, 0x00, 0x8b, 0x05, 0x5f, 0xf4, 0x4b, 0x02, 0x48, 0x8b, 0x0c, 0xca, 0x3b, 0x81, 0x04, 0x00, 0x00, 0x00, 0x7e, 0x2a, 0x48, 0x8d, 0x0d, 0x4c, 0xf4, 0x4b, 0x02, 0xe8, 0xdb, 0x1c, 0xf0, 0xff, 0x83, 0x3d, 0x40, 0xf4, 0x4b, 0x02, 0xff, 0x75, 0x15, 0xe8, 0x21, 0x00, 0x00, 0x00, 0x48, 0x8d, 0x0d, 0x32, 0xf4, 0x4b, 0x02, 0x48, 0x83, 0xc4, 0x28, 0xe9, 0x25, 0x1d, 0xf0, 0xff, 0x90, 0x48, 0x83, 0xc4, 0x28, 0xc3],
        place: Place::Check,
    },
    Site {
        name: "route_fidelityfx_made",
        beer_site: 0,
        rva: 0x056D_9C20,
        expect: &[0xc5, 0xf8, 0x28, 0x0d, 0x08, 0x9b, 0xa8, 0x00, 0xc5, 0xf8, 0x28, 0x1d, 0x10, 0x9b, 0xa8, 0x00, 0xc5, 0xf8, 0x28, 0x15, 0x18, 0x9b, 0xa8, 0x00, 0x31, 0xc0, 0xc5, 0xf8, 0x57, 0xc0, 0x48, 0x8d, 0x0d, 0x0b, 0x6f, 0xc2, 0x00, 0xc7, 0x05, 0xc1, 0xf1, 0x4b, 0x02, 0x07, 0x00, 0x00, 0x00, 0x48, 0x89, 0x05, 0xce, 0xf1, 0x4b, 0x02, 0xc5, 0xfc, 0x11, 0x05, 0xde, 0xf1, 0x4b, 0x02, 0xc5, 0xfc, 0x11, 0x05, 0xfa, 0xf1, 0x4b, 0x02, 0xc5, 0xfc, 0x11, 0x05, 0x0a, 0xf2, 0x4b, 0x02, 0x48, 0x89, 0x0d, 0x93, 0xf1, 0x4b, 0x02],
        place: Place::Check,
    },
    Site {
        name: "route_fidelityfx_caps",
        beer_site: 0,
        rva: 0x05EB_E2D0,
        expect: &[0x80, 0x0a, 0x40, 0xc3],
        place: Place::Check,
    },
];


pub(crate) fn plan(mode: TitleMode) -> Vec<Site> {
    match mode {
        TitleMode::Off => Vec::new(),
        TitleMode::Beer => [ROUTE_SITES.as_slice(), BEER_SITES.as_slice()].concat(),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ArmOutcome {
    pub(crate) matched: Vec<bool>,
    pub(crate) placed: Vec<bool>,
    pub(crate) ok: bool,
    pub(crate) partly_patched: bool,
    pub(crate) reason: String,
    pub(crate) code: &'static str,
}

impl ArmOutcome {
    fn refused(reason: &'static str) -> Self {
        ArmOutcome {
            matched: Vec::new(),
            placed: Vec::new(),
            ok: false,
            partly_patched: false,
            reason: reason.to_owned(),
            code: reason,
        }
    }

    pub(crate) fn report(&self, _mode: TitleMode, sites: &[Site]) -> larp_gpu::rrraw::ArmReport {
        let in_place = |(s, (&m, &p)): (&Site, (&bool, &bool))| m && s.beer_site > 0 && (self.code != "not_placed" || p);
        let sites_in = sites
            .iter()
            .zip(self.matched.iter().zip(&self.placed))
            .filter(|&pair| in_place(pair))
            .fold(0, |mask, (s, _)| mask | 1 << (s.beer_site - 1));
        let guards_held = sites.iter().zip(&self.matched).all(|(s, &m)| m || s.beer_site > 0);
        larp_gpu::rrraw::ArmReport {
            sites: if guards_held { sites_in } else { 0 },
            hooks: 0,
            title: larp_gpu::rrraw::TitleMode::Beer,
            reason: self.code,
        }
    }

    pub(crate) fn startup_error(&self) -> Result<(), String> {
        if self.partly_patched {
            return Err(format!("LARP_RR_RAW_TITLE left the title partly patched: {}", self.reason));
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn sites_mask(&self, sites: &[Site]) -> u8 {
        sites
            .iter()
            .zip(&self.matched)
            .filter(|(s, m)| **m && s.beer_site > 0)
            .fold(0, |mask, (s, _)| mask | 1 << (s.beer_site - 1))
    }
}

fn bits(mask: u8, n: u8) -> String {
    (0..n).map(|i| if mask & 1 << i != 0 { '1' } else { '0' }).collect()
}

/// `route_pick` as Tequila's ultrawide patch leaves it at any output other than 1920x1080:
/// the `cmovne eax, ecx` at +0x7e9426 (FSR4 on Series S) is nopped so the pick is always 6,
/// the FidelityFX route Beer needs anyway.
const UW_ROUTE_PICK_AT: usize = 0x007E_9426 - 0x007E_93FB;

fn uw_route_pick(s: &Site, live: &[u8]) -> bool {
    let at = UW_ROUTE_PICK_AT;
    s.name == "route_pick"
        && live.len() == s.expect.len()
        && s.expect.get(at..at + 3) == Some(&[0x0f, 0x45, 0xc1][..])
        && live[at..at + 3] == [0x90, 0x90, 0x90]
        && live[..at] == s.expect[..at]
        && live[at + 3..] == s.expect[at + 3..]
}

/// Checks every site's bytes, then places them in order; a failed placement puts back every site
/// already placed. Nothing is written unless every site matched. A checked-only site also matches
/// as `before_tls` gives its bytes back from before the loader's TLS rewrite.
///
/// # Safety
/// `addr(rva)` must point at `expect.len()` readable bytes for every site.
pub(crate) unsafe fn arm_sites(
    sites: &[Site],
    addr: impl Fn(usize) -> usize,
    before_tls: impl Fn(usize, &[u8]) -> Vec<u8>,
    mut place: impl FnMut(&Site, usize) -> Result<(), String>,
    mut undo: impl FnMut(&Site, usize, &[u8]) -> Result<(), String>,
) -> ArmOutcome {
    let matched: Vec<bool> = sites
        .iter()
        .map(|s| {
            let at = addr(s.rva);
            let live = unsafe { std::slice::from_raw_parts(at as *const u8, s.expect.len()) };
            live == s.expect
                || (s.place == Place::Check && before_tls(at, live) == s.expect)
                || uw_route_pick(s, live)
        })
        .collect();
    let mut placed = vec![false; sites.len()];
    if let Some(i) = matched.iter().position(|m| !m) {
        let reason = format!("{}_bytes_differ", sites[i].name);
        return ArmOutcome { matched, placed, ok: false, partly_patched: false, reason, code: "bytes_differ" };
    }
    let mut saved: Vec<Vec<u8>> = Vec::with_capacity(sites.len());
    for (i, s) in sites.iter().enumerate() {
        let at = addr(s.rva);
        if let Err(e) = place(s, at) {
            let mut put_back = 0;
            for j in (0..i).rev() {
                if undo(&sites[j], addr(sites[j].rva), &saved[j]).is_ok() {
                    placed[j] = false;
                    put_back += 1;
                }
            }
            let reason = format!("{}_not_placed({e})_put_back_{put_back}_of_{i}", s.name);
            let partly_patched = put_back < i;
            return ArmOutcome { matched, placed, ok: false, partly_patched, reason, code: "not_placed" };
        }
        saved.push(unsafe { std::slice::from_raw_parts(at as *const u8, s.expect.len()) }.to_vec());
        placed[i] = true;
    }
    ArmOutcome { matched, placed, ok: true, partly_patched: false, reason: "armed".to_owned(), code: "ok" }
}

const HELD: &str = "grid,upscale_off,reflection_quality_ultra";

pub(crate) fn arm_line(mode: TitleMode, sites: &[Site], outcome: &ArmOutcome) -> String {
    format!(
        "LARP_RR_RAW_TITLE mode={} ok={} sites={} held={} reason={}",
        mode.name(),
        u8::from(outcome.ok),
        bits(outcome.report(mode, sites).sites, 7),
        if outcome.ok { HELD } else { "none" },
        outcome.reason
    )
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct Asked {
    pub(crate) title: TitleMode,
    pub(crate) requested: bool,
}

/// What the boot offers the arm besides the image: the DLSS RR backend and the settings hook.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Boot {
    pub(crate) backend: Result<(), &'static str>,
    pub(crate) settings_hooked: bool,
}

static ARMED: AtomicBool = AtomicBool::new(false);
static ROUTE_SAID: AtomicBool = AtomicBool::new(false);

/// The pick the title's upscaler route must answer for Beer: FidelityFX.
const FIDELITYFX_PICK: u32 = 7;

/// Whether the title's reflection state was put into the Beer mode at boot.
pub fn armed() -> bool {
    ARMED.load(Relaxed)
}

fn asked_at_boot() -> Asked {
    Asked { title: title_mode(), requested: larp_gpu::rrraw::requested() }
}

fn hand_to_host(report: larp_gpu::rrraw::ArmReport) {
    larp_gpu::rrraw::arm(report);
}

/// Settles the raw reflection title mode for this boot, before title threads start. An error
/// means a failed placement could not be undone and the title must not be started.
pub fn arm_at_boot(base: usize, rr_at_start: bool) -> Result<(), String> {
    let boot = || Boot { backend: startup_backend(rr_at_start), settings_hooked: crate::settings::is_hooked() };
    arm_asked(base, asked_at_boot(), boot, |sites| unsafe { arm_live(base, sites) }, hand_to_host)
}

/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
unsafe fn arm_live(base: usize, sites: &[Site]) -> ArmOutcome {
    let outcome = unsafe {
        arm_sites(
            sites,
            |rva| base + rva,
            larp_loader::title_code_before_tls,
            |s, at| match s.place {
                Place::Check => Ok(()),
                // SAFETY: the site's bytes matched and no title thread runs yet.
                Place::Write(new) => larp_loader::patch(at, s.expect, new).map_err(|e| e.to_string()),
            },
            |s, at, placed| match s.place {
                Place::Check => Ok(()),
                // SAFETY: as above; `placed` is what this arm wrote there.
                Place::Write(_) => larp_loader::patch(at, placed, s.expect).map_err(|e| e.to_string()),
            },
        )
    };
    if outcome.ok {
        ARMED.store(true, Relaxed);
        // The grid sites put the title's reflections at full render resolution.
        larp_gpu::set_full_res_reflections(true);
    }
    outcome
}

pub(crate) fn arm_asked(
    base: usize,
    asked: Asked,
    boot: impl FnOnce() -> Boot,
    arm: impl FnOnce(&[Site]) -> ArmOutcome,
    report: impl FnOnce(larp_gpu::rrraw::ArmReport),
) -> Result<(), String> {
    let Asked { title, requested } = asked;
    if !requested {
        refuse(title, requested, "rr_raw_unset", report);
        return Ok(());
    }
    if base == 0 {
        refuse(title, requested, "no_image_base", report);
        return Ok(());
    }
    let Boot { backend, settings_hooked } = boot();
    let mode = match boot_mode(title, requested, backend) {
        Ok(mode) => mode,
        Err(reason) => {
            refuse(title, requested, reason, report);
            return Ok(());
        }
    };
    if !settings_hooked {
        refuse(title, requested, "settings_hook_missing", report);
        return Ok(());
    }
    let sites = plan(mode);
    let outcome = arm(&sites);
    tracing::info!("{}", arm_line(mode, &sites, &outcome));
    report(outcome.report(mode, &sites));
    outcome.startup_error()
}

/// Notes the title's upscaler pick as it was answered. On an armed boot the first pick other
/// than FidelityFX is logged and disarms the host's raw chain for the rest of the boot (the
/// title keeps its Beer sites; the host stops binding raw programs).
pub fn route_picked(answered: u32) {
    route_picked_with(armed(), answered, hand_to_host);
}

pub(crate) fn route_picked_with(armed: bool, answered: u32, report: impl FnOnce(larp_gpu::rrraw::ArmReport)) {
    if !armed || answered == FIDELITYFX_PICK || ROUTE_SAID.swap(true, Relaxed) {
        return;
    }
    tracing::warn!("LARP_RR_RAW_ROUTE mode=beer pick={answered} reason=not_fidelityfx");
    report(ArmOutcome::refused("route_not_fidelityfx").report(TitleMode::Beer, &[]));
}

pub(crate) fn raw_asked(title: TitleMode, requested: bool) -> bool {
    requested || title != TitleMode::Off
}

fn refuse(title: TitleMode, requested: bool, reason: &'static str, report: impl FnOnce(larp_gpu::rrraw::ArmReport)) {
    if !raw_asked(title, requested) {
        return;
    }
    let mode = asked_mode(title);
    let outcome = ArmOutcome::refused(reason);
    tracing::info!("{}", arm_line(mode, &[], &outcome));
    if requested {
        report(outcome.report(mode, &[]));
    }
}

/// Logs why the title mode asked for by `LARP_RR_RAW_TITLE` was not tried on this boot.
pub fn refuse_at_boot(reason: &'static str) {
    refuse_asked(asked_at_boot(), reason, hand_to_host);
}

fn refuse_asked(asked: Asked, reason: &'static str, report: impl FnOnce(larp_gpu::rrraw::ArmReport)) {
    let Asked { title, requested } = asked;
    refuse(title, requested, if requested { reason } else { "rr_raw_unset" }, report);
}

#[cfg(test)]
mod tests;
