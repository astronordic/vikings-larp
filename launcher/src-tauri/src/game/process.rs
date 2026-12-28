use std::{
    fs::{self, File, OpenOptions},
    io::{BufRead, BufReader, Read, Write},
    path::{Path, PathBuf},
    process::{Child, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex, mpsc},
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use anyhow::{Context, Result, ensure};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager};

use crate::{
    config::{self, Config, GAME_EXE},
    crash::{self, BadRead, Evidence},
    settings::{self, DEFAULT, SETTINGS, Values},
};

#[derive(Clone, Copy, Debug, Deserialize, PartialEq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum Kind {
    Play,
    Shaders,
    Profile,
}

impl Kind {
    fn label(self) -> &'static str {
        match self {
            Self::Play => "Play",
            Self::Shaders => "Prepare Shaders",
            Self::Profile => "NVIDIA Shader Profile",
        }
    }
}

#[derive(Clone, Serialize)]
#[serde(rename_all = "camelCase")]
struct Status {
    kind: Kind,
    active: bool,
    message: String,
    done: Option<u64>,
    total: Option<u64>,
    failed: bool,
}

#[derive(Serialize, Clone)]
pub struct Line {
    pub source: &'static str,
    pub text: String,
}

/// The process of the current operation.
enum Running {
    Started(Child),
    /// By the game itself, to replace the one before.
    Restarted(crate::platform::restarted::Restarted),
}

impl Running {
    fn id(&self) -> u32 {
        match self {
            Self::Started(child) => child.id(),
            Self::Restarted(game) => game.id(),
        }
    }

    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        match self {
            Self::Started(child) => child.try_wait(),
            Self::Restarted(game) => game.try_wait(),
        }
    }

    fn kill(&mut self) -> std::io::Result<()> {
        match self {
            Self::Started(child) => child.kill(),
            Self::Restarted(game) => game.kill(),
        }
    }
}

#[derive(Default)]
struct Active {
    kind: Option<Kind>,
    child: Option<Running>,
    cancelled: bool,
    /// The window is closed: the launcher ends with the run.
    unattended: bool,
}

/// How long the game may take to end once asked to close: its runtime gives the suspend routines
/// 5 s, the saves 3 s and the pipelines it keeps for the next start 2 s, then writes their lists.
const CLOSE_LIMIT: Duration = Duration::from_secs(15);

#[derive(Clone, Default)]
pub struct Runner {
    active: Arc<Mutex<Active>>,
    /// `LARP_*` values the launcher set for the last Play launch (support bundle).
    last_env: Arc<Mutex<Vec<(String, String)>>>,
}

pub fn command(path: impl AsRef<std::ffi::OsStr>) -> Command {
    use std::os::windows::process::CommandExt;
    let mut command = Command::new(path);
    command.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    command
}

/// PowerShell ends a single-quoted text at a curly quote too, and takes each
/// kind doubled for the character itself.
fn ps_single_quote(text: &str) -> String {
    let mut quoted = String::from("'");
    for c in text.chars() {
        if matches!(c, '\'' | '\u{2018}'..='\u{201b}') {
            quoted.push(c);
        }
        quoted.push(c);
    }
    quoted + "'"
}

/// `local` is the player's `%LOCALAPPDATA%`. The password of the prompt can be
/// another account's, and the program then has that account's. A refused prompt
/// must stop the script: the exit code of no process is 0.
fn nvprofile_script(exe: &Path, root: &Path, local: Option<&Path>) -> String {
    let arguments = local.map_or_else(
        || "nvprofile".to_owned(),
        |local| format!("nvprofile --dxcache \"{}\"", local.join(r"vikings-larp\dxcache").display()),
    );
    format!(
        "$ErrorActionPreference = 'Stop'; $p = Start-Process -FilePath {} -ArgumentList {} -WorkingDirectory {} -Verb RunAs -Wait -PassThru; exit $p.ExitCode",
        ps_single_quote(&exe.to_string_lossy()),
        ps_single_quote(&arguments),
        ps_single_quote(&root.to_string_lossy()),
    )
}

/// Whether `vikings-larp nvprofile` ended with `code` for want of administrator
/// rights: for all settings (2), or for the driver's cache settings alone (4).
fn nvprofile_needs_administrator(code: Option<i32>) -> bool {
    matches!(code, Some(2 | 4))
}

/// The player's `%LOCALAPPDATA%` for [`nvprofile_script`]; none with a
/// `LARP_CACHE_DIR` of their own, where the program leaves the driver's cache
/// alone and an explicit folder would overrule that.
fn nvprofile_local(var: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    if var("LARP_CACHE_DIR").is_some() {
        return None;
    }
    var("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from)
}

pub(crate) fn run_nvprofile_elevated(exe: &Path, root: &Path) -> bool {
    let local = nvprofile_local(|name| std::env::var_os(name));
    let script = nvprofile_script(exe, root, local.as_deref());
    command("powershell.exe")
        .args(["-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden", "-Command", &script])
        .status()
        .is_ok_and(|s| s.success() || s.code() == Some(3))
}

/// Warns in the launcher console before Play / Prepare Shaders when foreign
/// files (such as Victory/ReVictory or LarpCity shader packs) are mixed into
/// VODKA's `shader-replace/` folder.
fn warn_foreign_shaders(config: &Config, root: &Path, output: &mut Output) {
    let Some(dir) = crate::pcsetup::resolve_shader_replace_dir(config, root) else {
        return;
    };
    if config.paths.shader_replace.as_os_str().is_empty() && dir == root.join("shader-replace") {
        match crate::pcsetup::repair_bundled_sidecars(config, &dir) {
            Ok(0) => {}
            Ok(count) => output.note(format!("Restored {count} missing shader declarations.")),
            Err(reason) => output.note(format!("Shader replacements: {reason}")),
        }
    }
    let audit = crate::pcsetup::audit_shader_replace(&dir);
    if audit.foreign_files.is_empty() {
        return;
    }
    let marker = if audit.has_victory_marker {
        " (Victory / ReVictory shader pack detected)"
    } else {
        ""
    };
    output.note(&format!(
        "Warning: found {} foreign file(s) in shader-replace{marker} — foreign shader packs can cause missing pipelines or a black 3D world. Open PC Setup -> Remove foreign shaders to clean it.",
        audit.foreign_files.len(),
    ));
}

/// Silently ensures the NVIDIA driver shader-heap profile is registered for
/// `vodka.exe` before launching Play; prompts UAC once only when the exit code
/// indicates the profile needs administrator privileges to be created/updated.
fn ensure_nvprofile(exe: &Path, root: &Path, output: &mut Output) {
    if !exe.is_file() || !crate::hardware::cards().iter().any(|(_, card)| card.VendorId == crate::hardware::NVIDIA) {
        return;
    }
    let status = match crate::pcsetup::within(command(exe).current_dir(root).arg("nvprofile"), crate::pcsetup::HELPER_LIMIT) {
        Ok(status) => status,
        Err(error) => {
            output.note(format!("NVIDIA driver shader heap profile not checked: {error}"));
            return;
        }
    };
    if nvprofile_needs_administrator(status.code()) {
        output.message("Applying NVIDIA driver shader profile (UAC prompt)…");
        output.note("NVIDIA driver shader heap profile needs one-time administrator approval.");
        if run_nvprofile_elevated(exe, root) {
            output.note("NVIDIA driver shader heap profile applied.");
        } else {
            output.note("Skipped NVIDIA driver shader heap profile (elevation canceled or failed); continuing launch.");
        }
    }
}

pub fn runtime_dir(exe: &Path) -> Result<PathBuf> {
    config::validate_path("larpExe", exe)?;
    Ok(exe
        .parent()
        .context("The vikings-larp executable needs a parent directory")?
        .to_owned())
}

fn resolve_runtime_dir(root: &Path, game_dir: &Path, subdir: &str, marker: &str) -> Option<PathBuf> {
    [root.join(subdir), game_dir.join("bin").join(subdir)]
        .into_iter()
        .find(|dir| dir.join(marker).is_file())
}

fn resolve_mfg_unlocker(
    root: &Path,
    game_dir: &Path,
    launch: &config::LaunchOptions,
    streamline_present: bool,
) -> Result<Option<PathBuf>> {
    if !launch.use_mfg_unlocker || !streamline_present {
        return Ok(None);
    }
    if !launch.mfg_unlocker.as_os_str().is_empty() {
        config::validate_path("mfgUnlocker", &launch.mfg_unlocker)?;
        return Ok(Some(launch.mfg_unlocker.clone()));
    }
    Ok([
        root.join("mfg").join("MFGUnlocker.dll"),
        game_dir.join("bin").join("mfg").join("MFGUnlocker.dll"),
    ]
    .into_iter()
    .find(|file| file.is_file()))
}

/// The MFG Unlocker's overlay settings, beside the working directory.
const MFG_UI_INI: &str = "RTX40MFG-UI.ini";

/// `text` (an `RTX40MFG-UI.ini`) with `[Overlay] FirstLaunchMenuShown=1`, so
/// the unlocker does not open its menu over the game on the first start, or
/// `None` when it already says so. Users still open it with its hotkey.
fn mfg_menu_marked_seen(text: &str) -> Option<String> {
    let mut lines: Vec<String> = text.lines().map(str::to_owned).collect();
    let mut section = String::new();
    let mut overlay_end = None;
    for (i, line) in lines.iter_mut().enumerate() {
        let trimmed = line.trim();
        if trimmed.starts_with('[') {
            section = trimmed.to_ascii_lowercase();
            continue;
        }
        if section == "[overlay]" {
            overlay_end = Some(i + 1);
            if let Some((key, value)) = trimmed.split_once('=') {
                if key.trim().eq_ignore_ascii_case("FirstLaunchMenuShown") {
                    if value.trim() == "1" {
                        return None;
                    }
                    *line = "FirstLaunchMenuShown=1".to_owned();
                    return Some(lines.join("\r\n") + "\r\n");
                }
            }
        }
    }
    match overlay_end.or_else(|| lines.iter().position(|l| l.trim().eq_ignore_ascii_case("[overlay]")).map(|i| i + 1)) {
        Some(at) => lines.insert(at, "FirstLaunchMenuShown=1".to_owned()),
        None => {
            if lines.last().is_some_and(|l| !l.trim().is_empty()) {
                lines.push(String::new());
            }
            lines.push("[Overlay]".to_owned());
            lines.push("FirstLaunchMenuShown=1".to_owned());
        }
    }
    Some(lines.join("\r\n") + "\r\n")
}

fn overlay_theme_env(theme: &config::Theme) -> String {
    let mut parts = Vec::with_capacity(16 + theme.colors.len());
    if theme.preset == "sunset" {
        // Name the preset itself: the overlay only paints its Sunset/Vice
        // surfaces when the palette is SUNSET. The explicit colours below keep
        // runtimes that predate the preset on the same palette.
        parts.push("sunset".to_owned());
        for (key, value) in [
            ("bg", "#07142b"),
            ("bg-elevated", "#0b1d3d"),
            ("surface", "#112954"),
            ("surface-hover", "#17376e"),
            ("border", "#1e3e78"),
            ("border-strong", "#3968b8"),
            ("fg", "#f3f7ff"),
            ("fg-muted", "#a9c2e8"),
            ("fg-subtle", "#6d8cc0"),
            ("accent", "#ff74be"),
            ("accent-fg", "#07142b"),
            ("ok", "#5eead4"),
            ("warn", "#fbbf24"),
            ("danger", "#fb7185"),
        ] {
            if !theme.colors.contains_key(key) {
                parts.push(format!("{key}={value}"));
            }
        }
    } else {
        parts.push(theme.preset.clone());
    }
    for (key, value) in &theme.colors {
        parts.push(format!("{key}={value}"));
    }
    parts.join(";")
}

/// The `LARP_*` variables `prepare_command` sets (or leaves unset on purpose) from the
/// launcher's settings. The settings page's own launch keys (`SETTINGS` entries with an `env`,
/// such as `LARP_RESOLUTION`) are managed too, through [`is_managed_larp_env`].
const MANAGED_LARP_ENV_KEYS: &[&str] = &[
    "LARP_LOG",
    "LARP_GAME_DIR",
    "LARP_CACHE_DIR",
    "LARP_SHADER_REPLACE",
    "LARP_DATA_DIR",
    "LARP_DLSS_PATH",
    "LARP_STREAMLINE_DIR",
    "LARP_MNK_BINDINGS",
    "LARP_OVERLAY_THEME",
    "LARP_MFG_UNLOCKER",
    "LARP_DLSS_PRESET",
    "LARP_DLSS_INT8",
    "LARP_DLSS_INT8_DIR",
    "LARP_OWNED",
    "LARP_RT",
    "LARP_SUBRENDER_WORKERS",
    "LARP_LAZY_PIPELINES",
    "LARP_PERF_OVERLAY",
    "LARP_ULTRAWIDE",
    "LARP_NO_TEARING",
    "LARP_VSYNC",
    "LARP_ASYNC_COMPUTE",
    "LARP_WEATHER_FIX",
    "LARP_DS_TRIGGERS",
    "LARP_DS_HAPTICS",
    "LARP_HAPTICS_GAIN_DB",
    "LARP_HAPTICS_LOG",
    "LARP_DS_SPEAKER",
    "LARP_DS_SPEAKER_GAIN_DB",
    "LARP_DS_POLICE_RADIO",
    "LARP_DS_PS5_FEEL",
    "LARP_DS_TRIGGER_STRENGTH",
    "LARP_DS_LIGHTBAR",
    "LARP_XBOX_LED",
    "LARP_MIP_BIAS",
    "LARP_KEPT_MIPS_MB",
    "LARP_TEXTURE_POLICY",
    "LARP_QUAD_PREWARM",
    "LARP_DSTORAGE_CACHE_GB",
];

/// A `LARP_*` variable (its name in upper case) the launcher owns: cleared before each launch
/// so a value from an earlier run or the launcher's own environment cannot leak into this one.
/// Any other `LARP_*` variable is a user's diagnostic or tuning override and passes through.
fn is_managed_larp_env(upper_name: &str) -> bool {
    MANAGED_LARP_ENV_KEYS.contains(&upper_name)
        || SETTINGS
            .iter()
            .filter_map(|def| def.env)
            .any(|key| key.eq_ignore_ascii_case(upper_name))
}

// Older runtimes accept these Full and Fast spellings too. Balanced needs
// a newer runtime and must never silently run a different preparation mode.
fn prepare_args(mode: &str) -> &'static [&'static str] {
    match mode {
        "fast" => &[],
        "balanced" => &["--prepare-mode", "balanced"],
        _ => &["--pipelines"],
    }
}

// This diagnostic override is inherited, never written by the launcher.
fn software_preparation() -> bool {
    std::env::var_os("LARP_WARP").is_some_and(|v| v == "1")
}

fn prepare_command(config: &Config, root: &Path, kind: Kind) -> Result<Command> {
    let paths = &config.paths;
    ensure!(
        !config::is_launcher_exe(&paths.larp_exe),
        "vikings-larp Executable is set to vikings-larp-launcher.exe (the launcher itself). Select vikings-larp.exe in Settings -> Game & Paths."
    );
    let mut child = command(&paths.larp_exe);
    child.current_dir(root);
    child
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Clear only the launcher's own `LARP_*` keys: user overrides such as
    // `LARP_PIPELINE_WORKERS` or `LARP_RT_FAST_TRACE` reach the game (#57, #66).
    for (key, _) in std::env::vars_os() {
        let name = key.to_string_lossy().to_ascii_uppercase();
        if is_managed_larp_env(&name) {
            child.env_remove(key);
        }
    }
    child.env("LARP_LOG", "info").env("NO_COLOR", "1");
    if kind == Kind::Profile {
        return Ok(child);
    }

    config::validate_path("gameDir", &paths.game_dir)?;
    config::validate_path("cacheDir", &paths.cache_dir)?;
    config::validate_path("shaderReplace", &paths.shader_replace)?;

    fs::create_dir_all(&paths.cache_dir).context("Creating the shader cache directory")?;
    child
        .env("LARP_GAME_DIR", &paths.game_dir)
        .env("LARP_CACHE_DIR", &paths.cache_dir);
    let shader_replace = crate::pcsetup::resolve_shader_replace_dir(config, root);
    let Some(dir) = shader_replace else {
        anyhow::bail!(
            "Missing 'shader-replace' folder next to vikings-larp.exe ({}). Extract the full vikings-larp-win64.zip archive (including the shader-replace folder) into one folder, not just the .exe files.",
            root.join("shader-replace").display()
        );
    };
    child.env("LARP_SHADER_REPLACE", dir);
    let launch = &config.launch;
    if paths.data_dir.is_absolute() {
        // Preparation reads the same settings.ini (including postfx_strips) as Play.
        child.env("LARP_DATA_DIR", &paths.data_dir);
    }
    if kind == Kind::Shaders {
        if launch.prepare_mode != "balanced" || software_preparation() {
            return Ok(child);
        }
    } else {
        config::data_dir(&paths.data_dir)?;
        config::validate_path("bindings", &paths.bindings)?;
        let bindings_file = if !paths.bindings.as_os_str().is_empty() {
            Some(paths.bindings.clone())
        } else {
            let file = crate::bindings::resolve_path(&paths.bindings, &paths.data_dir);
            (file.is_file()
                || crate::bindings::save(&file, crate::bindings::Bindings::default()).is_ok())
            .then_some(file)
        };
        if let Some(bindings) = bindings_file {
            child.env("LARP_MNK_BINDINGS", bindings);
        }
        child.env("LARP_OVERLAY_THEME", overlay_theme_env(&config.theme));
    }

    // Balanced looks up the warm manifest using the same runtime paths and
    // rendering options as Play. It must not write bindings or plugin files.
    let dlss_dir = resolve_runtime_dir(root, &paths.game_dir, "dlss", "nvngx_dlss.dll")
        .unwrap_or_else(|| root.join("dlss"));
    let streamline_dir =
        resolve_runtime_dir(root, &paths.game_dir, "streamline", "sl.interposer.dll");
    child.env("LARP_DLSS_PATH", dlss_dir);
    if let Some(ref dir) = streamline_dir {
        child.env("LARP_STREAMLINE_DIR", dir);
    }
    match resolve_mfg_unlocker(root, &paths.game_dir, launch, streamline_dir.is_some()) {
        Ok(Some(mfg)) => {
            child.env("LARP_MFG_UNLOCKER", mfg);
            if kind == Kind::Play {
                // TEQUILA already configures the unlocker: keep its first-launch menu closed.
                let ini = root.join(MFG_UI_INI);
                let text = fs::read_to_string(&ini).unwrap_or_default();
                if let Some(seen) = mfg_menu_marked_seen(&text) {
                    if let Err(error) = fs::write(&ini, seen) {
                        eprintln!("could not write {}: {error}", ini.display());
                    }
                }
            }
        }
        Err(error) if kind == Kind::Play => return Err(error),
        _ => {}
    }
    if launch.resolution != DEFAULT {
        let resolution = SETTINGS.iter().find(|def| def.key == "resolution").unwrap();
        child.env(resolution.env.unwrap(), &launch.resolution);
    }
    if launch.dlss_preset != DEFAULT {
        child.env("LARP_DLSS_PRESET", &launch.dlss_preset);
    }
    if launch.dlss_int8 != "off" {
        let dir = resolve_runtime_dir(root, &paths.game_dir, "dlss-int8", "dlssg_sm86.dll")
            .unwrap_or_else(|| root.join("dlss-int8"));
        child
            .env("LARP_DLSS_INT8", &launch.dlss_int8)
            .env("LARP_DLSS_INT8_DIR", dir);
    }
    child
        .env("LARP_RT", "hardware")
        .env("LARP_ULTRAWIDE", if launch.ultrawide { "1" } else { "0" })
        .env("LARP_MIP_BIAS", launch.mip_bias_value());
    if kind == Kind::Shaders {
        return Ok(child);
    }
    let owned = [
        (launch.ultimate_edition, "9PN4LLBR8RCH"),
        (launch.vice_city_pack, "9PLVSSH8849X"),
    ]
    .into_iter()
    .filter_map(|(owned, id)| owned.then_some(id))
    .collect::<Vec<_>>();
    if !owned.is_empty() {
        child.env("LARP_OWNED", owned.join(","));
    }

    // A CPU profile other than custom replaces the manual pair at launch only;
    // the saved manual values come back when the profile is set to custom.
    let (workers, async_compute) =
        match crate::cpu_profile::resolve(&launch.cpu_profile, &crate::cpu_profile::detect()) {
            Some(values) => {
                eprintln!(
                    "launcher: CPU profile {}: {}",
                    launch.cpu_profile,
                    crate::cpu_profile::describe(values)
                );
                (values.workers, values.async_compute)
            }
            None => (launch.subrender_workers, launch.async_compute),
        };
    child
        .env(
            "LARP_SUBRENDER_WORKERS",
            match workers {
                0 => "auto".to_owned(),
                n => n.to_string(),
            },
        )
        .env(
            "LARP_LAZY_PIPELINES",
            if launch.lazy_pipelines { "1" } else { "0" },
        )
        .env(
            "LARP_PERF_OVERLAY",
            if launch.perf_overlay { "1" } else { "0" },
        );
    if !launch.allow_tearing {
        child.env("LARP_NO_TEARING", "1");
    }
    if launch.vsync {
        child.env("LARP_VSYNC", "1");
    }
    if !async_compute {
        child.env("LARP_ASYNC_COMPUTE", "0");
    }
    if async_compute && workers > 5 {
        // Never silent: the engine log says it too (`subrender.rs`).
        eprintln!(
            "launcher: {} subrender workers turn the game's async compute OFF (1 + {}x2 > 12 context slots) \
             unless async_compute_enabled is already off in settings.ini; choose Auto or 5 to keep it",
            workers, workers
        );
    }
    // Set both ways: the engine's weather fix is on when the variable is unset,
    // so turning it off in the launcher must reach the engine as `0`.
    child.env("LARP_WEATHER_FIX", if launch.weather_fix { "1" } else { "0" });
    // DualSense: left unset when on, so they turn on only while a PlayStation
    // pad is connected (`1` would force the PS5 rumble curve on Xbox pads too).
    if !launch.ds_triggers {
        child.env("LARP_DS_TRIGGERS", "0");
    }
    if !launch.ds_haptics {
        child.env("LARP_DS_HAPTICS", "0");
    }
    if !launch.ds_speaker {
        child.env("LARP_DS_SPEAKER", "0");
    }
    if !launch.ds_police_radio {
        child.env("LARP_DS_POLICE_RADIO", "0");
    }
    if matches!(launch.ds_ps5_feel.as_str(), "on" | "off") {
        child.env("LARP_DS_PS5_FEEL", &launch.ds_ps5_feel);
    }
    if let Some(gain) = launch.ds_haptics_gain_db {
        child.env("LARP_HAPTICS_GAIN_DB", gain.clamp(-24, 24).to_string());
    }
    if let Some(gain) = launch.ds_speaker_gain_db {
        child.env("LARP_DS_SPEAKER_GAIN_DB", gain.clamp(-24, 24).to_string());
    }
    if launch.ds_haptics_log {
        child.env("LARP_HAPTICS_LOG", "1");
    }
    if matches!(launch.ds_trigger_strength.as_str(), "strong" | "medium" | "weak" | "off") {
        child.env("LARP_DS_TRIGGER_STRENGTH", &launch.ds_trigger_strength);
    }
    if launch.ds_lightbar != "dynamic" && !launch.ds_lightbar.is_empty() {
        child.env("LARP_DS_LIGHTBAR", &launch.ds_lightbar);
    }
    if launch.xbox_led != "auto" && !launch.xbox_led.is_empty() {
        child.env("LARP_XBOX_LED", &launch.xbox_led);
    }
    if let Some(kept) = launch.kept_mips_mb {
        child.env("LARP_KEPT_MIPS_MB", kept.to_string());
    }
    if let Some(policy) = &launch.texture_policy {
        child.env("LARP_TEXTURE_POLICY", policy);
    }
    child.env(
        "LARP_QUAD_PREWARM",
        if launch.quad_prewarm { "1" } else { "0" },
    );
    if let Some(cap) = launch.dstorage_cache_gb {
        child.env("LARP_DSTORAGE_CACHE_GB", cap.to_string());
    }

    child
        .arg("run")
        .arg(paths.game_dir.join(GAME_EXE))
        .arg("--execute")
        .args(["--console", &launch.console]);
    for (flag, value) in [
        ("--stream-budget", launch.stream_budget),
        ("--card-budget", launch.card_budget),
    ] {
        if let Some(value) = value {
            child.arg(flag).arg(value.to_string());
        }
    }
    child.arg("--");
    if launch.skip_intro {
        child.arg("-skipToIIS");
    }
    Ok(child)
}

fn progress(text: &str) -> Option<(u64, u64)> {
    let text = text.trim();
    if let Some(rest) = text.strip_prefix("PROGRESS ") {
        let (done, total) = rest.split_whitespace().next()?.split_once('/')?;
        let (done, total): (u64, u64) = (done.parse().ok()?, total.parse().ok()?);
        return (total > 0).then_some((done.min(total), total));
    }
    if let Some(rest) = text.strip_prefix("programs ") {
        let (done, total) = rest.trim().split_once(" translated of ")?;
        let (done, total): (u64, u64) = (
            done.parse().ok()?,
            total.split_whitespace().next()?.parse().ok()?,
        );
        return (total > 0).then_some((done.min(total), total));
    }
    None
}

/// The process that replaces the game, from the line of the one that started it
/// (`larp_hle::modules::lifecycle::relaunch`).
fn restarted_as(text: &str) -> Option<u32> {
    let (_, pid) = text.split_once("relaunch: started pid=")?;
    pid.split(|c: char| !c.is_ascii_digit()).next()?.parse().ok()
}

fn read_lines(stream: impl Read, source: &'static str, output: mpsc::Sender<Line>) {
    let mut reader = BufReader::new(stream);
    let mut bytes = Vec::new();
    loop {
        bytes.clear();
        match reader.read_until(b'\n', &mut bytes) {
            Ok(0) => break,
            Ok(_) => {
                let text = String::from_utf8_lossy(&bytes)
                    .trim_end_matches(['\n', '\r'])
                    .to_owned();
                if output.send(Line { source, text }).is_err() {
                    break;
                }
            }
            Err(error) => {
                let _ = output.send(Line {
                    source,
                    text: format!("Reading process output: {error}"),
                });
                break;
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Memory {
    Graphics,
    Commit,
}

/// What the program printed about why it ends.
#[derive(Default)]
struct Clues {
    memory: Option<Memory>,
    /// The last `Error: ...` line, printed when a start fails (exit code 1).
    error: Option<String>,
    /// The seconds after which the program gave up on work of the card.
    card_wait: Option<u64>,
}

impl Clues {
    /// Reads a line; `lower` is its text in lower case.
    fn read(&mut self, line: &Line, lower: &str) {
        if let Some(error) = line.text.strip_prefix("Error: ").filter(|_| line.source == "stderr") {
            self.error = Some(error.trim().to_owned());
        }
        // Adapted from Vodka Continued 336847d2 (GPL-3.0-or-later).
        if let Some((_, wait)) = lower
            .split_once("host gpu failure: card wait for ")
            .and_then(|(_, wait)| wait.split_once(" exceeded larp_card_wait_bound_s after "))
        {
            self.card_wait = wait.split(' ').next().and_then(|seconds| seconds.parse().ok());
        }
        if self.memory.is_some() {
            return;
        }
        // Only the line that ends the run counts: the program recovers from most refusals.
        // (E_OUTOFMEMORY, not enough memory, the commit limit)
        let refused = ["0x8007000e", "0x80070008", "0x800705af"];
        self.memory = if lower.contains("no memory to fetch")
            || (lower.contains("host gpu failure:") && refused.iter().any(|code| lower.contains(code)))
        {
            Some(Memory::Graphics)
        } else if (lower.contains("memory allocation of ") && lower.contains(" bytes failed"))
            || lower.trim_start().starts_with("llvm error: out of memory")
            || (self.error.is_some() && lower.contains("os error 1455"))
        {
            Some(Memory::Commit)
        } else {
            None
        };
    }
}

/// Unix time in seconds, as in `crashes.log`.
fn unix_time() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |time| time.as_secs())
}

struct RunReport {
    exit: ExitStatus,
    pid: u32,
    /// Unix time in seconds.
    started: u64,
    unknown_prepare: bool,
    compatibility_mode: bool,
    crash: Evidence,
    /// Only the terminal host D3D12 failure from this process.
    removal_reason: Option<u32>,
    clues: Clues,
}

/// Past this size the start of a game begins a new `launcher.log`. One session can add far more.
const LOG_LIMIT: u64 = 8 << 20;

/// Opens `launcher.log` to add to it. The start of a game moves one past the limit to
/// `launcher.log.1`, over the one before: only then, so that the last game session stays whole in the
/// file the support bundle reads.
///
/// Adapted from Vodka Continued 15449c1f (GPL-3.0-or-later).
fn open_log(logs: &Path, kind: Kind) -> std::io::Result<File> {
    fs::create_dir_all(logs)?;
    let path = logs.join("launcher.log");
    if kind == Kind::Play && path.metadata().is_ok_and(|file| file.len() > LOG_LIMIT) {
        // A program that reads it can refuse the move. The log then goes on in the same file.
        let _ = fs::rename(&path, logs.join("launcher.log.1"));
    }
    OpenOptions::new().create(true).append(true).open(path)
}

struct Output {
    /// The window; none in tests.
    app: Option<AppHandle>,
    log: File,
    status: Status,
}

impl Output {
    fn emit(&self, event: &str, payload: impl Serialize + Clone) {
        if let Some(app) = &self.app {
            let _ = app.emit(event, payload);
        }
    }

    fn message(&mut self, message: impl Into<String>) {
        self.status.message = message.into();
        self.emit("process-status", &self.status);
    }

    /// The operation goes on in process `pid`.
    fn runs_as(&self, pid: u32) {
        if let Some(app) = &self.app {
            app.state::<crate::Launcher>()
                .discord
                .set_process_state(Some(self.status.kind), Some(pid));
        }
    }

    fn lines(&mut self, lines: &[Line]) {
        for line in lines {
            let _ = writeln!(self.log, "[{}] {}", line.source, line.text);
        }
        self.emit("process-log", lines);
    }

    fn note(&mut self, text: impl Into<String>) {
        self.lines(&[Line {
            source: "launcher",
            text: text.into(),
        }]);
    }

    /// A note the window shows as well.
    fn warn(&mut self, text: &str) {
        self.note(text);
        self.emit("process-warning", text);
    }
}

impl Runner {
    pub fn busy(&self) -> bool {
        self.active.lock().unwrap().kind.is_some()
    }

    /// Ends the current operation. The game is asked to close first, so that it can save: this
    /// returns at once and the run ends later.
    pub fn stop(&self) -> Result<()> {
        self.stop_within(CLOSE_LIMIT)
    }

    fn stop_within(&self, limit: Duration) -> Result<()> {
        let mut active = self.active.lock().unwrap();
        if active.kind.is_some() {
            active.cancelled = true;
            let game = active.kind == Some(Kind::Play);
            if let Some(child) = active.child.as_mut()
                && child.try_wait()?.is_none()
            {
                if game {
                    let (runner, pid) = (self.clone(), child.id());
                    thread::spawn(move || runner.close_game(pid, limit));
                } else {
                    child.kill().context("Stopping vikings-larp.exe")?;
                }
            }
        }
        Ok(())
    }

    /// Asks the game to close until it has ended, and ends it after `limit`.
    fn close_game(&self, pid: u32, limit: Duration) {
        let from = Instant::now();
        loop {
            // (again each time: it may not have had its window yet)
            crate::platform::close::ask(pid);
            thread::sleep(Duration::from_millis(500).min(limit.saturating_sub(from.elapsed())));
            let mut active = self.active.lock().unwrap();
            let Some(child) = active.child.as_mut().filter(|child| child.id() == pid) else { return };
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            if from.elapsed() >= limit {
                if let Err(error) = child.kill() {
                    eprintln!("could not stop vikings-larp.exe: {error}");
                }
                return;
            }
        }
    }

    /// Whether a game is running that the closing window must leave alone. This process then stays
    /// until it ends, for the log, the play state, Stop once the window is back and the reason of
    /// a crash. A runtime older than `larp_core::print` also ends, without a save, at its first
    /// line after this process is gone.
    pub fn leave_running(&self) -> bool {
        let mut active = self.active.lock().unwrap();
        active.unattended = active.kind == Some(Kind::Play) && active.child.is_some();
        active.unattended
    }

    /// The window is back.
    pub fn attend(&self) {
        self.active.lock().unwrap().unattended = false;
    }

    pub fn last_launch_env(&self) -> Vec<(String, String)> {
        self.last_env.lock().unwrap().clone()
    }

    pub fn start(
        &self,
        app: AppHandle,
        base: &Path,
        config: Config,
        kind: Kind,
        changes: Values,
    ) -> Result<()> {
        let mut active = self.active.lock().unwrap();
        ensure!(active.kind.is_none(), "An operation is already running");
        config.validate()?;
        let root = runtime_dir(&config.paths.larp_exe)?;
        if kind != Kind::Profile {
            crate::hardware::ensure_supported()?;
        }
        if kind == Kind::Play {
            crate::runtimes::ensure_required(&root)?;
        }
        let mut first = prepare_command(&config, &root, kind)?;
        let mut details = false;
        if kind == Kind::Play {
            settings::save(&config.paths.data_dir, &changes)?;
            let off = std::env::var("LARP_GPU_CRASH_DETAILS").is_ok_and(|v| v.trim() == "0");
            let chosen = std::env::var_os("LARP_D3D12_DRED").is_some()
                || first.get_envs().any(|(key, _)| key == "LARP_D3D12_DRED");
            details = crash_details(&mut first, device_lost_mark(base).exists(), off, chosen);
            *self.last_env.lock().unwrap() = first
                .get_envs()
                .filter_map(|(key, value)| {
                    let key = key.to_string_lossy().into_owned();
                    let value = value?.to_string_lossy().into_owned();
                    key.to_ascii_uppercase()
                        .starts_with("LARP_")
                        .then_some((key, value))
                })
                .collect();
        }
        let log = open_log(&base.join("logs"), kind)?;
        let mut output = Output {
            app: Some(app.clone()),
            log,
            status: Status {
                kind,
                active: true,
                message: String::new(),
                done: None,
                total: None,
                failed: false,
            },
        };
        *active = Active {
            kind: Some(kind),
            child: None,
            cancelled: false,
            unattended: false,
        };
        drop(active);
        let runner = self.clone();
        let mark = device_lost_mark(base);
        output.message(format!("Starting {}", kind.label()));
        thread::spawn(move || {
            output.note(format!(
                "{} • {}",
                kind.label(),
                config.paths.larp_exe.display()
            ));
            if details {
                output.note("A run lost the graphics device and none has ended well since: this start logs what the card was doing (LARP_GPU_CRASH_DETAILS=0 turns this off).");
            }
            let result = runner.run(first, &config, &root, &mut output);
            if kind == Kind::Play
                && let Ok(report) = &result
            {
                let lost = report.clues.memory.is_none() && lost_device(report.removal_reason, report.exit.code());
                note_device(&mark, lost, report.exit.success());
            }
            let (message, failed) = runner.ending(kind, result, &root, &config.paths.data_dir, || {
                crate::pcsetup::hardware_errors(24).is_some_and(|count| count > 0)
            });
            let mut active = runner.active.lock().unwrap();
            output.status.active = false;
            output.status.failed = failed;
            output.note(&message);
            output.message(message);
            app.state::<crate::Launcher>()
                .discord
                .set_process_state(None, None);
            let ended = std::mem::take(&mut *active);
            drop(active);
            if ended.unattended {
                app.state::<crate::Launcher>().discord.shutdown();
                app.exit(0);
            }
        });
        Ok(())
    }

    /// What the window says about the end of a run, and whether it failed. To find a reason can take
    /// seconds, so the lock is free meanwhile: the window needs it to stop a run and to close.
    fn ending(
        &self,
        kind: Kind,
        result: Result<RunReport>,
        root: &Path,
        data_dir: &Path,
        unstable_hardware: impl FnOnce() -> bool,
    ) -> (String, bool) {
        let stopped = self.active.lock().unwrap().cancelled;
        if stopped {
            let message = if kind == Kind::Play { "Game stopped" } else { "Operation canceled" };
            return (message.into(), false);
        }
        match result {
            Ok(report) if report.exit.success() && report.compatibility_mode => {
                ("Shader translation finished in compatibility mode".into(), false)
            }
            Ok(report) if report.exit.success() => (format!("{} finished", kind.label()), false),
            Ok(report) if kind == Kind::Profile && report.exit.code() == Some(3) => {
                ("NVIDIA shader profile needs no changes".into(), false)
            }
            Ok(report) if kind == Kind::Profile && nvprofile_needs_administrator(report.exit.code()) => {
                ("NVIDIA shader profile requires administrator rights".into(), true)
            }
            Ok(report) => (diagnose_exit(kind, report, root, data_dir, unstable_hardware), true),
            Err(error) => (format!("{error:#}"), true),
        }
    }

    fn run(
        &self,
        mut first: Command,
        config: &Config,
        root: &Path,
        output: &mut Output,
    ) -> Result<RunReport> {
        let kind = output.status.kind;
        match kind {
            Kind::Play => {
                warn_foreign_shaders(config, root, output);
                if let Some(warning) = crate::pcsetup::commit_warning() {
                    output.warn(&warning);
                }
                ensure_nvprofile(&config.paths.larp_exe, root, output);
            }
            Kind::Shaders => {
                warn_foreign_shaders(config, root, output);
                first
                    .arg("prepare-shaders")
                    .arg(&config.paths.game_dir)
                    .args(prepare_args(&config.launch.prepare_mode));
            }
            Kind::Profile => {
                first.arg("nvprofile");
            }
        };
        let report = self.execute(first, output)?;
        if kind == Kind::Profile
            && nvprofile_needs_administrator(report.exit.code())
            && !self.active.lock().unwrap().cancelled
        {
            output.message("Applying NVIDIA shader profile (UAC prompt)…");
            if run_nvprofile_elevated(&config.paths.larp_exe, root) {
                let mut recheck = prepare_command(config, root, kind)?;
                recheck.arg("nvprofile");
                return self.execute(recheck, output);
            }
        }
        if kind == Kind::Shaders
            && !report.exit.success()
            && report.unknown_prepare
            && !self.active.lock().unwrap().cancelled
        {
            ensure!(
                config.launch.prepare_mode != "balanced",
                "Balanced requires a newer vikings-larp core. Update or choose Fast or Full."
            );
            output.status.done = None;
            output.status.total = None;
            output.message("Translating shaders in compatibility mode");
            output.note("This core uses translate. Compatibility mode may leave the gameplay cache unchanged.");
            let mut fallback = prepare_command(config, root, kind)?;
            fallback
                .arg("translate")
                .arg(&config.paths.game_dir)
                .args(prepare_args(&config.launch.prepare_mode));
            let mut report = self.execute(fallback, output)?;
            report.compatibility_mode = true;
            return Ok(report);
        }
        Ok(report)
    }

    fn execute(&self, mut command: Command, output: &mut Output) -> Result<RunReport> {
        let mut active = self.active.lock().unwrap();
        ensure!(!active.cancelled, "Operation canceled");
        let program = PathBuf::from(command.get_program());
        let mut started = unix_time();
        let mut child = command.spawn().context("Starting vikings-larp.exe")?;
        let mut child_pid = child.id();
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        active.child = Some(Running::Started(child));
        drop(active);

        output.runs_as(child_pid);

        if output.status.kind == Kind::Play {
            output.message("Game running");
        } else if output.status.kind == Kind::Profile {
            output.message("Applying NVIDIA shader profile");
        } else if !output.status.message.starts_with("Translating") {
            output.message("Preparing shaders");
        }
        let (send, receive) = mpsc::channel();
        let error_send = send.clone();
        thread::spawn(move || read_lines(stdout, "stdout", send));
        thread::spawn(move || read_lines(stderr, "stderr", error_send));
        let mut unknown_prepare = false;
        let mut crash = Evidence::default();
        let mut removal_reason = None;
        let mut clues = Clues::default();
        let mut exit = None;
        let mut disconnected = false;
        let mut exited_at = None;
        let mut next = None;
        while exit.is_none() || !disconnected {
            let mut lines = Vec::new();
            match receive.recv_timeout(Duration::from_millis(60)) {
                Ok(line) => lines.push(line),
                Err(mpsc::RecvTimeoutError::Disconnected) => disconnected = true,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
            for _ in 0..255 {
                match receive.try_recv() {
                    Ok(line) => lines.push(line),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        disconnected = true;
                        break;
                    }
                    Err(mpsc::TryRecvError::Empty) => break,
                }
            }
            let mut update = None;
            for line in &lines {
                if output.status.kind == Kind::Play
                    && let Some(pid) = restarted_as(&line.text)
                {
                    next = crate::platform::restarted::Restarted::open(pid, &program);
                    // What follows is about the new process.
                    (crash, removal_reason, clues) = Default::default();
                    (child_pid, started) = (pid, unix_time());
                }
                let lower = line.text.to_ascii_lowercase();
                clues.read(line, &lower);
                if removal_reason.is_none() && lower.contains("dxgi_removal_reason=") {
                    removal_reason = host_removal_reason(&lower);
                }
                if line.source == "stderr" {
                    crash.observe(&line.text, unix_time());
                }
                unknown_prepare |= (lower.contains("prepare-shaders")
                    || lower.contains("--prepare-mode"))
                    && (lower.contains("unrecognized subcommand")
                        || lower.contains("unknown command")
                        || lower.contains("unexpected argument")
                        || lower.contains("unknown subcommand"));
                if output.status.kind == Kind::Shaders {
                    if let Some((done, total)) = progress(&line.text) {
                        output.status.done = Some(done);
                        output.status.total = Some(total);
                        update = Some(line.text.clone());
                    } else if lower.starts_with("containers ") || lower.starts_with("programs ") {
                        update = Some(line.text.clone());
                    }
                }
            }
            if !lines.is_empty() {
                output.lines(&lines);
            }
            if let Some(message) = update {
                output.message(message);
            }
            if exit.is_none() {
                exit = self
                    .active
                    .lock()
                    .unwrap()
                    .child
                    .as_mut()
                    .unwrap()
                    .try_wait()?;
                if exit.is_some() {
                    exited_at = Some(Instant::now());
                }
            }
            // The game restarted itself: the run goes on in the new process, which prints into the
            // same pipes.
            if exit.is_some()
                && let Some(game) = next.take()
            {
                output.note("The game restarted itself.");
                output.runs_as(game.id());
                let mut active = self.active.lock().unwrap();
                if active.cancelled {
                    // (nothing to save yet: until now it waited for the other to end)
                    let _ = game.kill();
                }
                active.child = Some(Running::Restarted(game));
                (exit, exited_at) = (None, None);
            }
            if exited_at.is_some_and(|time| time.elapsed() > Duration::from_secs(1)) {
                break;
            }
            if disconnected && exit.is_none() {
                thread::sleep(Duration::from_millis(60));
            }
        }
        self.active.lock().unwrap().child = None;
        Ok(RunReport {
            exit: exit.unwrap(),
            pid: child_pid,
            started,
            unknown_prepare,
            compatibility_mode: false,
            crash,
            removal_reason,
            clues,
        })
    }
}

/// Adds what stderr lacks from the reports this run wrote to `crashes.log`.
fn complete_from_file(report: &mut RunReport, root: &Path, data_dir: &Path) {
    let folders = [Some(data_dir.to_owned()), config::data_dir(root).ok()];
    for folder in folders.into_iter().flatten().filter(|dir| !dir.as_os_str().is_empty()) {
        let file = folder.join("7952987A").join("crashes.log");
        report.crash.complete(Evidence::from_file(&file, report.pid, report.started));
    }
}

const OUT_OF_COMMIT: &str = "Windows ran out of virtual memory / pagefile (os error 1455): Your Windows commit limit was exhausted. Set Windows pagefile to System Managed in PC Setup (with 20+ GB free on your Windows drive), close heavy background apps, and restart Windows.";
const OUT_OF_GRAPHICS_MEMORY: &str = "Out of graphics memory. Lower Texture Detail or the upscaler mode, turn Frame Generation off, close browsers and overlays, and check the pagefile in PC Setup.";

fn diagnose_exit(
    kind: Kind,
    mut report: RunReport,
    root: &Path,
    data_dir: &Path,
    unstable_hardware: impl FnOnce() -> bool,
) -> String {
    // First: the runtime ends with DXGI_ERROR_DEVICE_REMOVED when the card's memory runs out too.
    match report.clues.memory {
        Some(Memory::Graphics) => return OUT_OF_GRAPHICS_MEMORY.into(),
        Some(Memory::Commit) => return OUT_OF_COMMIT.into(),
        None => {}
    }
    if let Some(reason) = report.removal_reason {
        return removal_message(reason, report.exit.code());
    }
    if let Some(seconds) = report.clues.card_wait {
        return format!(
            "vikings-larp stopped because the graphics card did not finish its work within {seconds} seconds. The driver did not report a lost device. Remove any graphics card overclock, update the driver and lower the graphics settings. The log names the work it waited for (Open Logs Folder)."
        );
    }
    complete_from_file(&mut report, root, data_dir);
    if report.crash.out_of_commit(unix_time()) {
        return OUT_OF_COMMIT.into();
    }
    if let Some(error) = &report.clues.error
        && report.exit.code() == Some(1)
    {
        let error: String = error.chars().take(300).collect();
        return format!("vikings-larp stopped with an error: {error}");
    }
    // Such a crash can come at any place, in a driver too.
    if report.exit.code().is_some_and(|code| report.crash.could_be_hardware(code as u32)) && unstable_hardware() {
        return "vikings-larp crashed, and Windows logged CPU or RAM hardware errors (WHEA-Logger) in the last 24 hours. An unstable CPU or RAM (overclock, XMP/EXPO, PBO) can cause such crashes. Reset the BIOS to defaults or lower the CPU clock, then try again.".into();
    }
    diagnose_exit_code(kind, report.exit.code(), &report.crash)
}

/// VODKA stopped on an internal error of its own (a Rust panic). Those also
/// end with 0xC0000409 (a panic on a thread that cannot unwind) or exit code
/// 101, which must not be reported as a VRAM, pagefile or GPU problem.
fn diagnose_panic(kind: Kind, code: Option<i32>, panic: &str) -> String {
    let code = code.map(|raw| format!(" ({:#010x})", raw as u32)).unwrap_or_default();
    let mut at: String = panic.chars().take(160).collect();
    if at.len() < panic.len() {
        at.push('…');
    }
    format!(
        "{} stopped on an internal vikings-larp error{code}: {at}. See the logs (Console → Open Logs Folder).",
        kind.label()
    )
}

/// This file is there while a game run that lost the graphics device was not followed by one that
/// ended well: until then every start writes what the card was doing. After such a loss players
/// restart the launcher, or Windows, before they play again.
///
/// Adapted from Vodka Continued cdbffb37 (GPL-3.0-or-later).
fn device_lost_mark(base: &Path) -> PathBuf {
    base.join("device-lost")
}

fn note_device(mark: &Path, lost: bool, ended_well: bool) {
    if lost {
        let _ = fs::write(mark, "");
    } else if ended_well {
        let _ = fs::remove_file(mark);
    }
}

/// Whether a run ended with a lost graphics device.
fn lost_device(removal: Option<u32>, exit: Option<i32>) -> bool {
    removal.is_some() || matches!(exit.map(|v| v as u32), Some(0x887A_0005..=0x887A_0007))
}

/// Turns the light crash details on for this start when the last one lost the
/// device. A choice of the player stands; `LARP_GPU_CRASH_DETAILS=0` keeps them off.
fn crash_details(child: &mut Command, lost: bool, off: bool, chosen: bool) -> bool {
    let on = lost && !off && !chosen;
    if on {
        child.env("LARP_D3D12_DRED", "hw");
    }
    on
}

fn host_removal_reason(line: &str) -> Option<u32> {
    let (_, tail) = line.split_once("; dxgi_removal_reason=0x")?;
    let digits = tail.split(|c: char| !c.is_ascii_hexdigit()).next()?;
    if digits.len() != 8 { return None; }
    u32::from_str_radix(digits, 16).ok().filter(|v| *v >= 0x8000_0000)
}

fn removal_message(reason: u32, exit: Option<i32>) -> String {
    let name = match reason {
        0x887A_0005 => "DXGI_ERROR_DEVICE_REMOVED",
        0x887A_0006 => "DXGI_ERROR_DEVICE_HUNG",
        0x887A_0007 => "DXGI_ERROR_DEVICE_RESET",
        _ => "D3D12 device removed",
    };
    let wrapper = exit.map(|v| v as u32).filter(|v| *v != reason)
        .map(|v| format!(" (process exit 0x{v:08X})")).unwrap_or_default();
    // Adapted from LarpCity a5e7e6b47 (gamingwithhomie, GPL-3.0-or-later).
    if reason == 0x887A_0007 {
        return format!("{name} 0x{reason:08X}{wrapper}. Windows reset the graphics card. This code does not tell whether the game, another program or the driver caused it. Close other programs that use the card (browser, video player, recorder, overlays), remove any overclock and update the driver. If it happens again, keep the log (Open Logs Folder) and note which programs were open.");
    }
    format!("{name} 0x{reason:08X}{wrapper}. Please keep the latest log from Console → Open Logs Folder. Include the error, GPU, driver version, Frame Generation setting and scene in your report. Redact personal paths.")
}

fn diagnose_exit_code(kind: Kind, code: Option<i32>, crash: &Evidence) -> String {
    let Some(raw) = code else {
        return format!("{} ended unexpectedly", kind.label());
    };
    let hex = raw as u32;
    if matches!(hex, 0x887A_0005..=0x887A_0007) {
        return removal_message(hex, code);
    }
    if let Some(panic) = crash.fatal_panic(hex) {
        return diagnose_panic(kind, code, panic);
    }
    let fault = crash.cause(hex);
    match fault.and_then(|fault| fault.read.as_ref()) {
        Some((BadRead::DriveLost, _)) => {
            return "Windows lost the drive with the game files while the game was running. Restart the PC, then check the drive's connection, temperature and firmware.".into();
        }
        Some((BadRead::Zeros, archive)) => {
            return format!("The game read only zeros from {archive}, twice (0x80000003). Verify your game files and check the storage drive.");
        }
        Some((BadRead::Damaged, archive)) => {
            return format!("The game file {archive} has damaged data (0x80000003). Replace it with an intact copy and check the storage drive.");
        }
        None => {}
    }
    // Only the place of the fault counts. The stack below it also names its callers.
    let module = fault.map_or("", |fault| fault.module.as_str());
    let in_game = fault.filter(|fault| fault.in_game()).map(|fault| fault.offset);
    match fault.map_or(hex, |fault| fault.code) {
        0xC000_0005 if kind == Kind::Shaders => {
            "Shader preparation crashed (0xC0000005). Click Prepare Shaders again: finished shaders are kept, so it continues where it stopped. If it keeps crashing, update your GPU driver, set your Windows pagefile to System Managed, and close other heavy apps.".into()
        }
        0xC000_0005 => {
            if matches!(in_game, Some(0x2215c35 | 0x23cf683)) {
                "30-Second Hang Watchdog (0xC0000005): A game frame or shader/pipeline compile stalled for over 30s. Click Play again — compiled shaders are already saved. If it happens mid-game, close heavy background apps and check crashes.log.".into()
            } else if fault.is_some_and(crash::Fault::through_rtss) {
                "Crash (0xC0000005): RivaTuner Statistics Server (RTSS) was hooked into DLSS Frame Generation. Close RTSS, or set its Application detection level to None for vikings-larp.exe, then click Play again.".into()
            } else if fault.is_some_and(crash::Fault::in_nvidia_compiler) {
                "Crash (0xC0000005 in the shader compiler of the NVIDIA driver): This place is known from driver 621.47. Click Play again: finished shaders are kept. If it repeats, try another driver version.".into()
            } else if let Some(name) = fault.and_then(|fault| crash.mod_near(fault)) {
                format!("Crash (0xC0000005): The mod {name} was running in the part of the game that crashed. Turn off your mods and play the same part again. If the crash is gone, turn them on again one at a time.")
            } else if module == "nvwgf2umx.dll" || module.starts_with("sl.interposer") || module.contains("mfgunlocker") {
                "Crash (0xC0000005 in NVIDIA / Frame Gen driver): Try turning off Built-in MFG-Unlocker or Frame Generation, and update your NVIDIA driver.".into()
            } else if module == "d3d12core.dll" {
                "Crash (0xC0000005 in the Direct3D 12 runtime, D3D12Core.dll): Update your graphics driver. If it repeats, keep the logs (Open Logs Folder).".into()
            } else if in_game.is_some() {
                "Crash (0xC0000005 inside game code): Check that your Windows pagefile is System Managed (at least 2x RAM) and verify your game .rpf files are not corrupted.".into()
            } else {
                "Crash (0xC0000005 access violation): Try disabling Built-in MFG-Unlocker in Settings -> Upscaling, ensure Windows pagefile is System Managed, and check crashes.log in Open Logs Folder.".into()
            }
        }
        // Adapted from Vodka Continued 6c50955a and 08fe9be9 (GPL-3.0-or-later).
        0xC000_0374 => {
            "vikings-larp stopped because its memory was damaged earlier in the run (heap corruption, 0xC0000374). The log shows where this was noticed, not what caused it. Try again without mods and overlays.".into()
        }
        0xC000_00FD => {
            "vikings-larp stopped because a thread ran out of stack space (0xC00000FD). Try again without mods. If it repeats, keep the logs (Open Logs Folder).".into()
        }
        0xC000_001D => {
            "vikings-larp stopped on an instruction the processor could not run (0xC000001D). An unstable CPU or RAM can cause this: try without overclock, XMP/EXPO or PBO, and verify your game files.".into()
        }
        0xC000_0409 => {
            "vikings-larp stopped unexpectedly (0xC0000409). Check Console → Open Logs Folder for the final error before restarting.".into()
        }
        0x8000_0003 => {
            if in_game == Some(0x3e42541) {
                "Game Assertion (0x80000003): Missing data\\ttdb\\graphics\\ttdb_graphics.ttpf in your game folder. Re-verify your game dump.".into()
            } else if matches!(in_game, Some(0x2237178 | 0x2237320)) {
                "Game Assertion (0x80000003): Missing or corrupted appdata0.rpf. Ensure game_scarlett_master.exe is in the same folder as your .rpf files.".into()
            } else if in_game == Some(0x2219650) {
                "Game Assertion (0x80000003): Series S does not support Native/DLAA upscaler mode. Set Upscaler Mode to Quality or Performance.".into()
            } else if matches!(in_game, Some(0x1ce6e13 | 0x29defb1)) {
                "Game Assertion (0x80000003): Corrupted or truncated .rpf archive in your game folder. Re-copy your game files.".into()
            } else if matches!(in_game, Some(0x2215c35 | 0x23cf683)) {
                "30-Second Hang Watchdog (0x80000003): First-time shader/pipeline compile took over 30s. Simply click Play again — compiled shaders are already saved!".into()
            } else {
                "Game Assertion / Breakpoint (0x80000003): Check data\\7952987A\\crashes.log for the +0x offset, or verify your game files.".into()
            }
        }
        0xE06D_7363 => {
            let report = fault.map(|fault| [&fault.lines[..], &fault.stack].concat().join("\n"));
            diagnose_cpp_exception(kind, &report.unwrap_or_default())
        }
        78 => {
            "Unsupported GPU (exit 78): Your GPU does not support DirectX 12 Hardware Ray Tracing (DXR), which this title requires (RTX 20-series or newer).".into()
        }
        _ => format!("{} ended with exit code {raw} ({hex:#010x})", kind.label()),
    }
}

/// An unhandled C++ exception (0xE06D7363): thrown by the game or by a graphics
/// component (driver, Streamline, frame generation). VODKA's crash line names
/// what was thrown; it is shown, with a hint for the causes it points to.
fn diagnose_cpp_exception(kind: Kind, crash_tail: &str) -> String {
    let lower = crash_tail.to_ascii_lowercase();
    let thrown = crash_tail
        .lines()
        .find(|l| l.contains("0xe06d7363") || l.contains("0xE06D7363"))
        .and_then(|l| l.split_once("(C++ "))
        .map(|(_, rest)| rest.trim_end_matches(')').trim_end_matches(" thrown").to_owned());
    let said = crash_tail
        .lines()
        .filter_map(|l| l.trim().strip_prefix("title said:"))
        .map(str::trim)
        .find(|l| !l.is_empty());
    let mut message = format!(
        "{} stopped on an error the game or a graphics component did not handle (0xE06D7363)",
        kind.label()
    );
    if let Some(said) = said {
        let said: String = said.chars().take(140).collect();
        message.push_str(&format!(": the game said \"{said}\""));
    } else if let Some(thrown) = thrown {
        message.push_str(&format!(" ({thrown})"));
    }
    message.push_str(". ");
    let hint = if lower.contains("887a0005") || lower.contains("887a0006") || lower.contains("887a0007") {
        "A graphics device error appears in the crash log. Keep the full error and driver version from Console → Open Logs Folder."
    } else if lower.contains("d3d12 xdxr error") || lower.contains("887e0003") {
        "D3D12 / Agility SDK initialization failed: open Runtimes -> verify Direct3D 12 Agility SDK, set vikings-larp.exe to High Performance NVIDIA GPU in Windows Graphics Settings, and close overlays (RivaTuner/MSI Afterburner)."
    } else if lower.contains("8007000e") || lower.contains("bad_alloc") || lower.contains("out of memory") {
        "Windows ran out of memory: set your pagefile to System Managed and close other heavy apps."
    } else if lower.contains("sl.") || lower.contains("mfgunlocker") || lower.contains("nvngx") {
        "It came from DLSS / Frame Generation: turn off Built-in MFG-Unlocker or Frame Generation and update your NVIDIA driver."
    } else {
        "Update your GPU driver, try with Frame Generation and Built-in MFG-Unlocker off, and click Play again. If it keeps happening, check the logs (Console -> Open Logs Folder)."
    };
    message.push_str(hint);
    message
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod tests_launch;
