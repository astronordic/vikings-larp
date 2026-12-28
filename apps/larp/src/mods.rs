//! Native mods: every `.dll` and `.asi` in the `mods` folder beside
//! `vodka.exe` (and in `LARP_MODS_DIR`, when set) is loaded before the title
//! starts. Ported from LarpCity's `apps/larp/src/mods.rs` (the `mods\`
//! loader; its MFG Unlocker, `winmm.dll` and host-name parts are not part of
//! this port). `LARP_NO_MODS=1` turns it off.
//!
//! The folder is managed with `larp-modman` (`vikings-larp-mods`, the launcher):
//! `load-order.txt` in a mods folder sets the order, the mods in `disabled\`
//! are reported and never loaded, and `all-off.txt` turns mods off.
//!
//! `LARP_ULTRAWIDE=1` (the launcher's Ultrawide toggle) starts the built-in
//! VI-Ultrawide by outcome (github.com/outcome/VI-Ultrawide, crate
//! `larp-ultrawide`), its options in `ultrawide\uw-options.ini`. Choosing 3440x1440
//! or a 16:10 preset through `LARP_RESOLUTION` starts only the resolution,
//! aspect and UI patches at the requested size.
//!
//! The `.asi` files beside a plugin host ([`ASI_HOSTS`], ViceHook) are left
//! to that host, which loads them itself once it has loaded; if it fails to
//! load, they are loaded here as without it.

use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// Plugin hosts that load the `.asi` files beside them themselves.
const ASI_HOSTS: &[&str] = &["vicehook.dll"];

/// What happened to one mod file in [`load_folders`].
#[derive(Debug, PartialEq, Eq)]
enum ModEvent {
    /// Loaded.
    Loaded(PathBuf),
    /// `LoadLibraryW` failed with this Windows error.
    Failed(PathBuf, u32),
    /// An `.asi` beside a plugin host that loaded: the host loads it. Loaded
    /// here as well, it would run twice, or fail with error 126 when it sorts
    /// before the host DLL it imports.
    LeftToHost { asi: PathBuf, host: PathBuf },
    /// In `disabled\`: not loaded.
    Disabled(PathBuf),
    /// Mods are off: this marker file exists.
    Off(PathBuf),
    /// The counts, after all of the above; none when there were no mods.
    Summary { loaded: usize, failed: usize, disabled: usize },
}

fn load_library(path: &Path) -> Result<(), u32> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LoadLibraryW(name: *const u16) -> *mut std::ffi::c_void;
        fn GetLastError() -> u32;
        fn GetThreadErrorMode() -> u32;
        fn SetThreadErrorMode(mode: u32, old: *mut u32) -> i32;
    }
    const SEM_FAILCRITICALERRORS: u32 = 0x0001;
    const SEM_NOOPENFILEERRORBOX: u32 = 0x8000;
    let wide: Vec<u16> = path.as_os_str().encode_wide().chain(std::iter::once(0)).collect();
    let mut before = 0;
    // A damaged file is an error to report, not a Windows box that holds the
    // start until it is closed.
    // SAFETY: this thread's error mode; room for the old one.
    let quiet = unsafe {
        SetThreadErrorMode(GetThreadErrorMode() | SEM_FAILCRITICALERRORS | SEM_NOOPENFILEERRORBOX, &mut before)
    };
    // SAFETY: a NUL-terminated UTF-16 path; the module stays loaded for the process.
    let handle = unsafe { LoadLibraryW(wide.as_ptr()) };
    // SAFETY: plain query of this thread's last error, before the next call sets it.
    let result = if handle.is_null() { Err(unsafe { GetLastError() }) } else { Ok(()) };
    if quiet != 0 {
        // SAFETY: the mode this thread had.
        unsafe { SetThreadErrorMode(before, std::ptr::null_mut()) };
    }
    result
}

fn has_ext(path: &Path, ext: &str) -> bool {
    path.extension().is_some_and(|e| e.eq_ignore_ascii_case(ext))
}

fn file_stem(path: &Path) -> String {
    path.file_stem().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()
}

/// Loads the mods of `folders` (each one's load order and its `.dll` and
/// `.asi` files, the folders in search order) with `load`, within a folder in
/// load order and then by file name, a file name already seen in an earlier folder skipped, and tells `event` what
/// happened to each. In a folder with a plugin host, the `.asi` files wait
/// for the host's result: left to the host once it has loaded, else loaded
/// after it, as without a host.
fn load_folders(folders: Vec<(Vec<String>, Vec<PathBuf>)>, mut load: impl FnMut(&Path) -> Result<(), u32>, mut event: impl FnMut(ModEvent)) {
    let lower = |p: &Path| p.file_name().map(|n| n.to_string_lossy().to_ascii_lowercase());
    let mut seen: HashSet<String> = HashSet::new();
    let mut load_one = |path: PathBuf, event: &mut dyn FnMut(ModEvent)| -> bool {
        match load(&path) {
            Ok(()) => {
                event(ModEvent::Loaded(path));
                true
            }
            Err(code) => {
                event(ModEvent::Failed(path, code));
                false
            }
        }
    };
    for (order, mut files) in folders {
        larp_modman::apply_order(&order, &mut files);
        let host = files
            .iter()
            .find(|p| lower(p).is_some_and(|n| ASI_HOSTS.contains(&n.as_str()) && !seen.contains(&n)))
            .cloned();
        let mut waiting: Vec<PathBuf> = Vec::new();
        let mut host_loaded = false;
        for path in files {
            let Some(name) = lower(&path) else { continue };
            if !seen.insert(name) {
                continue;
            }
            if host.is_some() && has_ext(&path, "asi") {
                waiting.push(path);
            } else if host.as_ref() == Some(&path) {
                host_loaded = load_one(path, &mut event);
            } else {
                load_one(path, &mut event);
            }
        }
        for asi in waiting {
            match &host {
                Some(host) if host_loaded => event(ModEvent::LeftToHost { asi, host: host.clone() }),
                _ => {
                    load_one(asi, &mut event);
                }
            }
        }
    }
}

/// Loads the mods of the mods folders `dirs` ([`load_folders`]), then reports
/// the disabled ones and the counts. An `all-off.txt` in any of the folders
/// turns all of them off. Folders that are missing or empty report nothing.
fn load_from(dirs: &[PathBuf], load: impl FnMut(&Path) -> Result<(), u32>, mut event: impl FnMut(ModEvent)) {
    if let Some(dir) = dirs.iter().find(|dir| larp_modman::is_all_off(dir)) {
        event(ModEvent::Off(dir.join(larp_modman::OFF_MARKER)));
        return;
    }
    let files_in = |dir: &Path| larp_modman::mod_files(dir).unwrap_or_default();
    let folders = dirs.iter().map(|dir| (larp_modman::read_order(dir), files_in(dir))).collect();
    let (mut loaded, mut failed, mut left, mut disabled) = (0, 0, 0, 0);
    load_folders(folders, load, |e| {
        match e {
            ModEvent::Loaded(_) => loaded += 1,
            ModEvent::Failed(..) => failed += 1,
            ModEvent::LeftToHost { .. } => left += 1,
            _ => {}
        }
        event(e);
    });
    for dir in dirs {
        let mut files = files_in(&dir.join(larp_modman::DISABLED_DIR));
        files.sort();
        for path in files {
            disabled += 1;
            event(ModEvent::Disabled(path));
        }
    }
    if loaded + failed + left + disabled > 0 {
        event(ModEvent::Summary { loaded, failed, disabled });
    }
}

/// What the usual `LoadLibraryW` errors mean for a mod.
fn error_meaning(code: u32) -> Option<&'static str> {
    match code {
        126 => Some("a DLL it depends on was not found"),
        127 => Some("a function it needs is missing from a DLL it depends on"),
        193 => Some("not a valid 64-bit Windows DLL"),
        _ => None,
    }
}

/// The folders mods are read from, in order: `LARP_MODS_DIR` when set, then
/// `mods` beside the executable.
fn mod_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = std::env::var_os("LARP_MODS_DIR").filter(|v| !v.is_empty()) {
        dirs.push(PathBuf::from(dir));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|exe| exe.parent().map(|d| d.join("mods"))) {
        if !dirs.contains(&dir) {
            dirs.push(dir);
        }
    }
    dirs
}

/// Pending resolution patches. The title can still report a listed size
/// when the mod renders to a different output and UI target.
#[derive(Clone, Copy)]
pub struct UltrawideTarget {
    pub output: (u32, u32),
    pub ui: (u32, u32),
    pub hosted: bool,
}

static ULTRAWIDE_TARGET: std::sync::OnceLock<UltrawideTarget> = std::sync::OnceLock::new();

pub fn ultrawide_target() -> Option<UltrawideTarget> {
    ULTRAWIDE_TARGET.get().copied()
}

/// Starts the built-in VI-Ultrawide ([`larp_ultrawide`]) when
/// `LARP_ULTRAWIDE=1`, its options in `ultrawide\uw-options.ini` beside the
/// executable; or, for a Resolution the title does not list
/// ([`unlisted_resolution`], 3440x1440 or 16:10), only its resolution, aspect and UI
/// patches at that size, whatever the toggle says: the ini is not used
/// then, and the back-buffer block, heaps and page pool stay this layer's
/// (`hooks` capacities and `backbuffer_budget`, sized from that output).
/// `game_dir` is the title's folder (its version check).
pub fn start_ultrawide(game_dir: Option<&Path>) {
    let toggled = std::env::var("LARP_ULTRAWIDE").is_ok_and(|v| v.trim() == "1");
    let custom = unlisted_resolution();
    if !toggled && custom.is_none() {
        return;
    }
    let Some(dir) = std::env::current_exe().ok().and_then(|exe| exe.parent().map(|d| d.join("ultrawide"))) else {
        return;
    };
    let started = larp_ultrawide::start_at(dir, game_dir.map(Path::to_path_buf), custom);
    if started.patching
        && let Some(output) = started.res
    {
        let _ = ULTRAWIDE_TARGET.set(UltrawideTarget {
            output,
            ui: started.ui.unwrap_or(output),
            hosted: started.hosted,
        });
        larp_hle::settings::any_size_patches(larp_ultrawide::settle);
        if let Some(plane) = started.map_plane {
            larp_hle::settings::register_map_plane(output, plane);
        }
    }
    let res = started.res.map_or("the title's own".to_string(), |(w, h)| format!("{w}x{h}"));
    tracing::info!(res = %res, patching = started.patching, toggled, hosted = started.hosted, "ultrawide on");
    match custom {
        Some(_) => eprintln!(
            "Resolution {res} requests the built-in VI-Ultrawide patches by outcome. This preset ignores uw-options.ini."
        ),
        None => eprintln!(
            "Ultrawide on (VI-Ultrawide by outcome): {res} resolution; options in {}.",
            started.ini.display()
        ),
    }
}

/// The Resolution option's size (`LARP_RESOLUTION`) when the title's own
/// mode list lacks it (3440x1440 or a 16:10 preset). These sizes need
/// [`larp_ultrawide`]'s any-resolution patches, which this then starts
/// with that size whatever the Ultrawide toggle says.
fn unlisted_resolution() -> Option<(u32, u32)> {
    let text = std::env::var("LARP_RESOLUTION").ok()?;
    let (w, h) = larp_game::settings::output_choice(&text)?;
    (!larp_game::settings::title_lists(w, h)).then_some((w, h))
}

/// Loads the `.dll` and `.asi` mods ([`mod_dirs`], [`load_from`]), unless
/// `LARP_NO_MODS=1`.
pub fn load_mods() {
    if larp_modman::env_off() {
        tracing::info!("mods: off (LARP_NO_MODS=1)");
        return;
    }
    let mut loaded = 0usize;
    load_from(&mod_dirs(), load_library, |event| {
        if let ModEvent::Loaded(ref path) = event
            && let Some(name) = std::path::Path::new(path).file_name().and_then(|n| n.to_str())
            && larp_hle::modules::gameinput::DUALSENSE_MOD
                .iter()
                .any(|known| name.eq_ignore_ascii_case(known))
        {
            larp_hle::modules::gameinput::defer_dualsense_haptics_to_mod();
        }
        if matches!(event, ModEvent::Loaded(_) | ModEvent::LeftToHost { .. }) {
            loaded += 1;
        }
        report(event);
    });
    if loaded > 0 {
        let off = quiet_job_hooks(
            |key| std::env::var_os(key).map(|v| v.to_string_lossy().into_owned()),
            std::env::var("LARP_MODS_KEEP_JOB_HOOKS").ok().as_deref(),
            std::env::var("LARP_MODS_DISABLE_JOB_HOOKS").ok().as_deref(),
        );
        for key in off {
            // SAFETY: Windows guards its environment block; the switches are
            // read later, when the title's hooks are placed.
            unsafe { std::env::set_var(key, "0") };
        }
    }
}

/// The job-system hooks (from larp-more-better) that clash with most ASI
/// mods: with them off, a tester's mods worked again (Tequila 0.4.3).
const JOB_HOOKS: &[&str] = &[
    "LARP_JOB_FUTEX",
    "LARP_TTAS_SPINFIX",
    "LARP_JOIN_WAKE",
    "LARP_JOINWAKE_5DF640",
    "LARP_PHASE_AWARE_SPIN",
    "LARP_SYSDEP_LINKED_RECHECK",
];

/// Which [`JOB_HOOKS`] `LARP_MODS_DISABLE_JOB_HOOKS` names: a comma list of
/// switches, with or without their `LARP_` prefix, any case (`TTAS_SPINFIX`
/// isolates the spin fix alone). `None` when unset, empty or `all`: every
/// hook. Unknown names are reported and skipped.
fn named_job_hooks(list: Option<&str>) -> Option<Vec<&'static str>> {
    let list = list.map(str::trim).filter(|l| !l.is_empty() && !l.eq_ignore_ascii_case("all"))?;
    let mut named = Vec::new();
    for item in list.split(',').map(str::trim).filter(|i| !i.is_empty()) {
        let bare = item.get(..5).filter(|p| p.eq_ignore_ascii_case("LARP_")).map_or(item, |_| &item[5..]);
        match JOB_HOOKS.iter().copied().find(|key| key[5..].eq_ignore_ascii_case(bare)) {
            Some(key) if !named.contains(&key) => named.push(key),
            Some(_) => {}
            None => tracing::warn!(name = item, known = ?JOB_HOOKS, "mods: LARP_MODS_DISABLE_JOB_HOOKS names no job-system hook"),
        }
    }
    Some(named)
}

/// Job hooks that act only through another: `larp_hle::joinwake::install`
/// places the `LARP_JOINWAKE_5DF640` descriptor wait, and returns before it
/// when `LARP_JOIN_WAKE` is off. Asking for the child alone keeps its parent.
const JOB_HOOK_PARENTS: &[(&str, &str)] = &[("LARP_JOINWAKE_5DF640", "LARP_JOIN_WAKE")];

/// A job-hook switch's value that turns it off (what the hooks' own parsers
/// read as off).
fn asks_off(value: &str) -> bool {
    matches!(value.trim().to_ascii_lowercase().as_str(), "0" | "off" | "false" | "no")
}

/// With mods loaded, the [`JOB_HOOKS`] the user did not set are turned off,
/// unless `LARP_MODS_KEEP_JOB_HOOKS=1`. A hook the user set (to a non-empty
/// value) is left as set, so `LARP_JOB_FUTEX=1` alone keeps that one hook on
/// and the other five off: a one-of-six A/B with the mods' safety kept for
/// the rest. A hook asked for that needs another ([`JOB_HOOK_PARENTS`]) keeps
/// that one too, unless the user set it. `LARP_MODS_DISABLE_JOB_HOOKS` narrows
/// the hooks turned off to those it names ([`named_job_hooks`]), so a tester
/// can find the one that clashes with their mods and keep the others.
/// `value` reads a switch. Returns the switches to set to `0`.
fn quiet_job_hooks(
    value: impl Fn(&str) -> Option<String>,
    keep: Option<&str>,
    only: Option<&str>,
) -> Vec<&'static str> {
    if keep.is_some_and(|v| v.trim() == "1") {
        tracing::info!("mods: job-system hooks kept (LARP_MODS_KEEP_JOB_HOOKS=1)");
        return Vec::new();
    }
    let given = |key: &str| value(key).filter(|v| !v.trim().is_empty());
    let mut needed: Vec<&'static str> = Vec::new();
    for &(child, parent) in JOB_HOOK_PARENTS {
        if !given(child).is_some_and(|v| !asks_off(&v)) {
            continue;
        }
        match given(parent) {
            None => needed.push(parent),
            Some(v) if asks_off(&v) => tracing::warn!(
                hook = child,
                parent,
                "mods: a job-system hook was asked for while the hook it acts through is off; it does nothing"
            ),
            Some(_) => {}
        }
    }
    let named = named_job_hooks(only);
    let off: Vec<&'static str> = JOB_HOOKS
        .iter()
        .copied()
        .filter(|key| given(key).is_none() && !needed.contains(key) && named.as_ref().is_none_or(|n| n.contains(key)))
        .collect();
    let kept: Vec<&'static str> = JOB_HOOKS.iter().copied().filter(|key| !off.contains(key)).collect();
    if named.is_some() {
        tracing::info!(off = ?off, kept = ?kept, "mods: job-system hooks off as named (LARP_MODS_DISABLE_JOB_HOOKS)");
        eprintln!("mods: job-system CPU hooks off while mods are loaded: {off:?} (LARP_MODS_DISABLE_JOB_HOOKS).");
    } else if !off.is_empty() {
        tracing::info!(
            off = ?off,
            kept = ?kept,
            "mods: job-system hooks off, they clash with ASI mods (LARP_MODS_KEEP_JOB_HOOKS=1 keeps them)"
        );
        eprintln!("mods: job-system CPU hooks are off while mods are loaded (LARP_MODS_KEEP_JOB_HOOKS=1 keeps them).");
        if !kept.is_empty() {
            eprintln!("mods: job-system CPU hooks kept as set: {kept:?}.");
        }
        eprintln!("mods: to test one hook with your mods, set it alone, e.g. LARP_JOB_FUTEX=1.");
        eprintln!(
            "mods: to find the one that clashes, turn off only some, e.g. LARP_MODS_DISABLE_JOB_HOOKS=LARP_TTAS_SPINFIX."
        );
    }
    off
}

/// Logs one mod event and prints its line.
fn report(event: ModEvent) {
    match event {
        ModEvent::Loaded(dll) => {
            let name = file_stem(&dll);
            tracing::info!(mod_name = %name, path = %dll.display(), "mod loaded");
            eprintln!("Mod {name} loaded ({}).", dll.display());
        }
        ModEvent::Failed(dll, code) => {
            let name = file_stem(&dll);
            let meaning = error_meaning(code).map(|m| format!(": {m}")).unwrap_or_default();
            tracing::warn!(mod_name = %name, path = %dll.display(), error = code, "mod failed to load");
            eprintln!("Mod {name} did not load (Windows error {code}{meaning}): running without it.");
        }
        ModEvent::LeftToHost { asi, host } => {
            let name = file_stem(&asi);
            let host_file = host.file_name().unwrap_or_default().to_string_lossy();
            tracing::info!(mod_name = %name, path = %asi.display(), host = %host.display(), "mod left to its plugin host");
            eprintln!("Mod {name}: left to {host_file}, which loads the .asi files beside it.");
        }
        ModEvent::Disabled(dll) => {
            let name = file_stem(&dll);
            tracing::info!(mod_name = %name, path = %dll.display(), "mod skipped (disabled)");
            eprintln!("Mod {name}: skipped (disabled).");
        }
        ModEvent::Off(marker) => {
            tracing::info!(marker = %marker.display(), "mods: off");
            eprintln!("mods: off ({} exists)", marker.display());
        }
        ModEvent::Summary { loaded, failed, disabled } => {
            tracing::info!(loaded, failed, disabled, "mods summary");
            eprintln!("mods: {loaded} loaded, {failed} failed, {disabled} disabled");
        }
    }
}

#[cfg(test)]
mod tests;
