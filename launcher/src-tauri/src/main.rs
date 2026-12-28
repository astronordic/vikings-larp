#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[cfg(not(all(windows, target_arch = "x86_64")))]
compile_error!("vikings-larp runs only on 64-bit Windows with an x86-64 processor");

mod bindings;
mod budget;
mod config;
mod crash;
mod cpu_profile;
mod discord_rpc;
mod game_state;
mod hardware;
mod migrate;
mod mods;
mod pcsetup;
mod platform {
    pub(crate) mod windows;
    pub(crate) use windows::{close, dll_search, reopen, restarted};
}

#[cfg(not(test))]
mod process;
#[cfg(test)]
mod process {
    // Keep launch regressions next to the private command builder in test builds.
    include!("process.rs");
    mod tests_launch;
}
mod runtimes;
mod settings;
mod share;
mod startup;
mod support;
mod updater;

use std::{
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex},
};

use anyhow::{Context, Result, ensure};
use config::{Config, LaunchOptions, validate_path};
use serde::Serialize;
use settings::Values;
use tauri::{AppHandle, Manager, State, WindowEvent, async_runtime};

#[derive(Clone)]
struct Launcher {
    base: PathBuf,
    operations: Arc<Mutex<()>>,
    settings_io: Arc<Mutex<()>>,
    runner: process::Runner,
    discord: discord_rpc::DiscordRpcService,
}

type Reply<T> = std::result::Result<T, String>;

fn reply<T>(result: Result<T>) -> Reply<T> {
    result.map_err(|error| format!("{error:#}"))
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct Bootstrap {
    app_version: String,
    /// Whether this build was given a repository to update from.
    updates_enabled: bool,
    /// Whether this build names its own Discord application.
    discord_enabled: bool,
    config: Config,
    config_path: PathBuf,
    default_launch: LaunchOptions,
    definitions: Vec<settings::Definition>,
    notice: Option<String>,
}

#[tauri::command]
fn bootstrap(state: State<'_, Launcher>) -> Bootstrap {
    let (config, notice) = match Config::load(&state.base) {
        Ok(config) => (config, None),
        Err(error) => (Config::initial(&state.base), Some(format!("{error:#}"))),
    };
    Bootstrap {
        app_version: updater::CURRENT_VERSION.to_owned(),
        updates_enabled: updater::REPO.is_some(),
        discord_enabled: discord_rpc::available(),
        config,
        config_path: state.base.join("launcher-config.json"),
        default_launch: LaunchOptions::default(),
        definitions: settings::definitions(),
        notice,
    }
}

// `(async)` = off the window's own thread, here and below. These read and write files (each save waits for the disk) or
// ask Windows about the card: on a busy PC that takes seconds, and the window did not move or close meanwhile. The page
// already waits for one save before it asks for the next.
#[tauri::command(async)]
fn hardware_info(state: State<'_, Launcher>) -> hardware::Hardware {
    let mut hw = hardware::detect();
    let _lock = state.settings_io.lock().unwrap();
    // Read a snapshot without running config migrations during hardware detection.
    let config = match fs::read(state.base.join("launcher-config.json")) {
        Ok(bytes) => serde_json::from_slice::<Config>(&bytes).ok(),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Some(Config::initial(&state.base)),
        Err(_) => None,
    };
    if let Some(config) = config {
        let values = settings::load(&config.paths.data_dir).unwrap_or_default();
        hw.estimated_vram_mib = Some(budget::estimate(&hw, &config, &values));
    }
    hw
}

#[tauri::command]
fn check_path(key: String, path: PathBuf) -> Reply<()> {
    reply(validate_path(&key, &path))
}

#[tauri::command(async)]
fn save_config(state: State<'_, Launcher>, config: Config) -> Reply<()> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config.save(&state.base))?;
    state.discord.update_config(config.discord);
    Ok(())
}

#[tauri::command]
fn discord_rpc_status(state: State<'_, Launcher>) -> discord_rpc::RpcStatus {
    state.discord.status()
}

#[tauri::command]
fn open_discord_regions(state: State<'_, Launcher>) -> Reply<()> {
    reply((|| {
        let path = state.base.join("discord-regions.json");
        if !path.is_file() {
            let template = "[\n  {\n    \"name\": \"Example District\",\n    \"parent\": \"Vice City\",\n    \"rect\": [-500.0, -500.0, 500.0, 500.0]\n  }\n]\n";
            fs::write(&path, template).context("Creating discord-regions.json")?;
        }
        let explorer = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .context("The Windows folder could not be located")?
            .join("explorer.exe");
        process::command(explorer)
            .arg(format!("/select,{}", path.display()))
            .spawn()
            .context("Opening discord-regions.json")?;
        Ok(())
    })())
}

#[tauri::command(async)]
fn ps5_pro_preset_values() -> Reply<Values> {
    reply(settings::ps5_pro_preset_values())
}

#[tauri::command(async)]
fn export_settings(state: State<'_, Launcher>, path: PathBuf, data_dir: PathBuf, launch: LaunchOptions) -> Reply<()> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config::data_dir(&data_dir).and_then(|dir| share::export(&path, &dir, &launch)))
}

#[tauri::command(async)]
fn import_settings(
    state: State<'_, Launcher>,
    path: PathBuf,
    data_dir: PathBuf,
    config: Config,
) -> Reply<share::Imported> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config::data_dir(&data_dir).and_then(|dir| share::import(&state.base, &path, &dir, config)))
}

#[tauri::command(async)]
fn load_settings(state: State<'_, Launcher>, data_dir: PathBuf) -> Reply<Values> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config::data_dir(&data_dir).and_then(|dir| settings::load(&dir)))
}

#[tauri::command(async)]
fn save_settings(state: State<'_, Launcher>, data_dir: PathBuf, changes: Values) -> Reply<Values> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config::data_dir(&data_dir).and_then(|dir| settings::save(&dir, &changes)))
}

#[tauri::command(async)]
fn has_settings_backup(state: State<'_, Launcher>, data_dir: PathBuf) -> Reply<bool> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config::data_dir(&data_dir).and_then(|dir| settings::has_settings_backup(&dir)))
}

#[tauri::command(async)]
fn apply_ps5_pro_preset(state: State<'_, Launcher>, data_dir: PathBuf) -> Reply<Values> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config::data_dir(&data_dir).and_then(|dir| settings::apply_ps5_pro_preset(&dir)))
}

#[tauri::command(async)]
fn apply_console_preset(state: State<'_, Launcher>, data_dir: PathBuf, console: String) -> Reply<Values> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config::data_dir(&data_dir).and_then(|dir| settings::apply_console_preset(&dir, &console)))
}

#[tauri::command(async)]
fn restore_settings_backup(state: State<'_, Launcher>, data_dir: PathBuf) -> Reply<Values> {
    let _lock = state.settings_io.lock().unwrap();
    reply(config::data_dir(&data_dir).and_then(|dir| settings::restore_settings_backup(&dir)))
}

#[tauri::command(async)]
fn load_bindings(
    state: State<'_, Launcher>,
    bindings_path: PathBuf,
    data_dir: PathBuf,
) -> Reply<bindings::BindingsPayload> {
    let _lock = state.settings_io.lock().unwrap();
    let target = bindings::resolve_path(&bindings_path, &data_dir);
    reply(bindings::load(&target))
}

#[tauri::command(async)]
fn save_bindings(
    state: State<'_, Launcher>,
    bindings_path: PathBuf,
    data_dir: PathBuf,
    base: bindings::Bindings,
    bindings: bindings::Bindings,
) -> Reply<bindings::BindingsPayload> {
    let _lock = state.settings_io.lock().unwrap();
    let target = bindings::resolve_path(&bindings_path, &data_dir);
    reply(bindings::save_changes(&target, &base, bindings))
}

#[tauri::command(async)]
fn reset_bindings(
    state: State<'_, Launcher>,
    bindings_path: PathBuf,
    data_dir: PathBuf,
) -> Reply<bindings::BindingsPayload> {
    let _lock = state.settings_io.lock().unwrap();
    let target = bindings::resolve_path(&bindings_path, &data_dir);
    reply(bindings::save(&target, bindings::Bindings::default()))
}

#[tauri::command]
fn start_process(
    app: AppHandle,
    state: State<'_, Launcher>,
    config: Config,
    kind: process::Kind,
    changes: Values,
) -> Reply<()> {
    let _operation = state
        .operations
        .try_lock()
        .map_err(|_| "Another launcher operation is in progress".to_owned())?;
    let _settings = state.settings_io.lock().unwrap();
    reply(state.runner.start(app, &state.base, config, kind, changes))
}

#[tauri::command]
fn stop_process(state: State<'_, Launcher>) -> Reply<()> {
    reply(state.runner.stop())
}

#[tauri::command]
async fn runtime_status(larp_exe: PathBuf) -> Reply<Vec<runtimes::Status>> {
    async_runtime::spawn_blocking(move || {
        let root = process::runtime_dir(&larp_exe).ok();
        runtimes::list(root.as_deref())
    })
    .await
    .map_err(|error| error.to_string())
}

fn runtime_operation(
    state: &Launcher,
    exe: &Path,
    action: impl FnOnce(&Path) -> Result<()>,
) -> Result<Vec<runtimes::Status>> {
    let _operation = state
        .operations
        .try_lock()
        .map_err(|_| anyhow::anyhow!("Another launcher operation is in progress"))?;
    ensure!(
        !state.runner.busy(),
        "Stop the current vikings-larp operation before installing runtimes"
    );
    let root = process::runtime_dir(exe)?;
    action(&root)?;
    Ok(runtimes::list(Some(&root)))
}

#[tauri::command]
async fn install_runtimes(
    app: AppHandle,
    state: State<'_, Launcher>,
    larp_exe: PathBuf,
    id: Option<String>,
) -> Reply<Vec<runtimes::Status>> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        reply(runtime_operation(&state, &larp_exe, |root| {
            runtimes::install(&app, root, id.as_deref())
        }))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn import_runtime(
    app: AppHandle,
    state: State<'_, Launcher>,
    larp_exe: PathBuf,
    id: String,
    files: Vec<PathBuf>,
) -> Reply<Vec<runtimes::Status>> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        reply(runtime_operation(&state, &larp_exe, |root| {
            runtimes::import(&app, root, &id, &files)
        }))
    })
    .await
    .map_err(|error| error.to_string())?
}

#[tauri::command]
fn open_runtime_folder(larp_exe: PathBuf, id: String) -> Reply<()> {
    reply((|| {
        let dir = runtimes::folder(&process::runtime_dir(&larp_exe)?, &id)?;
        let explorer = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .context("The Windows folder could not be located")?
            .join("explorer.exe");
        process::command(explorer)
            .arg(dir)
            .spawn()
            .context("Opening the runtimes folder")?;
        Ok(())
    })())
}

#[tauri::command]
async fn check_update() -> Reply<updater::UpdateInfo> {
    async_runtime::spawn_blocking(|| reply(updater::check()))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn install_update(
    app: AppHandle,
    state: State<'_, Launcher>,
    larp_exe: PathBuf,
) -> Reply<updater::UpdateInfo> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || {
        reply((|| {
            let _operation = state
                .operations
                .try_lock()
                .map_err(|_| anyhow::anyhow!("Another launcher operation is in progress"))?;
            ensure!(
                !state.runner.busy(),
                "Stop vikings-larp before installing an update"
            );
            updater::install_and_restart(&app, &state.base, &larp_exe)
        })())
    })
    .await
    .map_err(|error| error.to_string())?
}

/// Web pages the launcher may open. Only these fixed URLs are accepted.
const LINKS: &[(&str, &str)] = &[
    ("nvidia-driver", "https://www.nvidia.com/en-us/geforce/drivers/"),
    ("discord-dev", "https://discord.com/developers/applications"),
];

/// The folder `vikings-larp.exe` runs from (its runtimes, the MFG ini), or the
/// launcher's own folder when it is not chosen yet.
fn runtime_root(state: &Launcher, config: &Config) -> PathBuf {
    process::runtime_dir(&config.paths.larp_exe).unwrap_or_else(|_| state.base.clone())
}

#[tauri::command]
async fn pc_checks(state: State<'_, Launcher>, config: Config, console: String, texture: String) -> Reply<Vec<pcsetup::Check>> {
    let root = runtime_root(&state, &config);
    async_runtime::spawn_blocking(move || pcsetup::run_checks(&config, &root, &console, &texture))
        .await
        .map_err(|error| error.to_string())
}

#[tauri::command]
async fn pc_fix(state: State<'_, Launcher>, config: Config, id: String) -> Reply<String> {
    let root = runtime_root(&state, &config);
    let result = async_runtime::spawn_blocking(move || pcsetup::apply(&id, &config, &root))
        .await
        .map_err(|error| error.to_string())?;
    reply(result)
}

#[tauri::command]
fn find_saves(data_dir: PathBuf, extra: Option<PathBuf>) -> Vec<pcsetup::SaveSource> {
    pcsetup::find_saves(&data_dir, extra.as_deref())
}

#[derive(Clone, Copy)]
enum SaveAccess {
    Inspect,
    Replace,
}

// Take the same lock as start_process *before* checking the runner. Keep it
// through promotion and rollback. Readers must not see a half-finished swap.
fn with_saves<T>(state: &Launcher, access: SaveAccess, action: impl FnOnce() -> Result<T>) -> Result<T> {
    let _operation = state
        .operations
        .try_lock()
        .map_err(|_| anyhow::anyhow!("Another launcher operation is in progress"))?;
    if matches!(access, SaveAccess::Replace) {
        ensure!(!state.runner.busy(), "Stop vikings-larp before replacing saves");
    }
    action()
}

#[test]
fn save_replacement_excludes_launch_and_scan_until_rollback_finishes() {
    let state = Launcher {
        base: PathBuf::new(),
        operations: Arc::default(),
        settings_io: Arc::default(),
        runner: process::Runner::default(),
        discord: discord_rpc::DiscordRpcService::inert(),
    };
    let result: Result<()> = with_saves(&state, SaveAccess::Replace, || {
        assert!(state.operations.try_lock().is_err());
        for access in [SaveAccess::Inspect, SaveAccess::Replace] {
            assert!(with_saves(&state, access, || Ok(())).is_err());
        }
        anyhow::bail!("simulated rollback")
    });
    assert!(result.is_err());
    with_saves(&state, SaveAccess::Inspect, || Ok(())).unwrap();
}

async fn save_operation<T: Send + 'static>(
    state: State<'_, Launcher>,
    access: SaveAccess,
    action: impl FnOnce(&Launcher) -> Result<T> + Send + 'static,
) -> Reply<T> {
    let state = state.inner().clone();
    async_runtime::spawn_blocking(move || reply(with_saves(&state, access, || action(&state))))
        .await
        .map_err(|error| error.to_string())?
}

#[tauri::command]
async fn import_saves(state: State<'_, Launcher>, source: PathBuf, data_dir: PathBuf) -> Reply<String> {
    save_operation(state, SaveAccess::Replace, move |state| {
        let _settings = state.settings_io.lock().unwrap();
        pcsetup::import_saves(&source, &data_dir)
    })
    .await
}

#[tauri::command]
fn inspect_vodka_profile(
    state: State<'_, Launcher>,
    data_dir: PathBuf,
    custom_dir: Option<PathBuf>,
) -> migrate::VodkaProfilePreview {
    migrate::inspect_vodka_profile(&state.base, &data_dir, custom_dir.as_deref())
}

#[tauri::command]
async fn import_from_vodka(
    state: State<'_, Launcher>,
    config: Config,
    source_dir: PathBuf,
    options: migrate::VodkaImportOptions,
) -> Reply<migrate::VodkaImportReport> {
    let access = if options.saves { SaveAccess::Replace } else { SaveAccess::Inspect };
    save_operation(state, access, move |state| {
        let _settings = state.settings_io.lock().unwrap();
        migrate::import_from_vodka(&state.base, config, &source_dir, &options)
    })
    .await
}

#[tauri::command]
fn open_link(name: String) -> Reply<()> {
    reply((|| {
        let url = LINKS
            .iter()
            .find(|(key, _)| *key == name)
            .map(|(_, url)| *url)
            .context("Unknown link")?;
        let explorer = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .context("The Windows folder could not be located")?
            .join("explorer.exe");
        process::command(explorer)
            .arg(url)
            .spawn()
            .context("Opening the link in your browser")?;
        Ok(())
    })())
}

/// `ATTRIBUTION.md` as shipped beside the launcher; a build run from the
/// source tree finds the repository's.
fn attribution_file(launcher: &Path) -> Option<PathBuf> {
    let source = || Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    [launcher.parent().map(Path::to_owned), cfg!(debug_assertions).then(source)]
        .into_iter()
        .flatten()
        .map(|dir| dir.join("ATTRIBUTION.md"))
        .find(|file| file.is_file())
}

#[test]
fn attribution_opens_from_beside_the_launcher() {
    let tmp = tempfile::tempdir().unwrap();
    let file = tmp.path().join("ATTRIBUTION.md");
    fs::write(&file, b"credits").unwrap();
    assert_eq!(attribution_file(&tmp.path().join("vikings-larp-launcher.exe")), Some(file));
}

#[tauri::command]
fn open_attribution() -> Reply<()> {
    reply((|| {
        let launcher = std::env::current_exe().context("Locating the launcher")?;
        let file = attribution_file(&launcher)
            .context("ATTRIBUTION.md is missing beside the launcher. Extract the full package again.")?;
        // Notepad: Windows has no default program for .md files.
        let notepad = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .context("The Windows folder could not be located")?
            .join("notepad.exe");
        process::command(notepad)
            .arg(file)
            .spawn()
            .context("Opening ATTRIBUTION.md")?;
        Ok(())
    })())
}

#[tauri::command]
fn open_logs(state: State<'_, Launcher>) -> Reply<()> {
    reply((|| {
        let logs = state.base.join("logs");
        fs::create_dir_all(&logs).context("Creating the logs folder")?;
        let explorer = std::env::var_os("WINDIR")
            .map(PathBuf::from)
            .context("The Windows folder could not be located")?
            .join("explorer.exe");
        process::command(explorer)
            .arg(logs)
            .spawn()
            .context("Opening the logs folder")?;
        Ok(())
    })())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct SupportBundle {
    text: String,
    saved_to: String,
}

#[tauri::command]
fn support_bundle(state: State<'_, Launcher>) -> Reply<SupportBundle> {
    reply((|| {
        let hardware = hardware::detect();
        let env = state.runner.last_launch_env();
        let (text, saved_to) =
            support::collect(&state.base, &hardware, &env, env!("TEQUILA_BUILD_ID"))?;
        Ok(SupportBundle { text, saved_to })
    })())
}

/// The build's identity (`build.rs`), kept in the executable as
/// `TEQUILA-BUILD-ID:<id>;`.
#[used]
static BUILD_ID: &str = concat!("TEQUILA-BUILD-ID:", env!("TEQUILA_BUILD_ID"), ";");

// Adapted from VODKA v0.8.1 (da4549a), GPL-3.0-or-later.
fn portable_directory(dir: &Path) -> bool {
    // Native Windows file lookup accepts mixed-case marker names.
    ["vikings-larp-portable.txt", "launcher-config.json"]
        .iter()
        .any(|name| dir.join(name).is_file())
}

#[test]
fn portable_markers_and_existing_config_each_enable_portable_mode() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    for name in ["vikings-larp-portable.txt", "launcher-config.json"] {
        let path = dir.join(name);
        fs::write(&path, b"").unwrap();
        assert!(portable_directory(dir), "{name}");
        fs::remove_file(path).unwrap();
        assert!(!portable_directory(dir));
    }
}

#[test]
fn portable_mode_requires_a_marker_file_or_config() {
    let tmp = tempfile::tempdir().unwrap();
    assert!(!portable_directory(tmp.path()));
    fs::create_dir(tmp.path().join("vikings-larp-portable.txt")).unwrap();
    fs::write(tmp.path().join("launcher-config.json.bak"), b"").unwrap();
    assert!(!portable_directory(tmp.path()));
}

#[test]
fn portable_marker_accepts_mixed_case_on_windows() {
    let tmp = tempfile::tempdir().unwrap();
    fs::write(tmp.path().join("Vikings-Larp-Portable.TXT"), b"").unwrap();
    assert!(portable_directory(tmp.path()));
}

#[test]
fn portable_defaults_use_the_launcher_directory() {
    let tmp = tempfile::tempdir().unwrap();
    let dir = tmp.path();
    fs::write(dir.join("vikings-larp-portable.txt"), b"").unwrap();
    let base = Some(dir).filter(|dir| portable_directory(dir)).unwrap();
    let paths = Config::initial(base).paths;
    let overridden = |key| std::env::var_os(key).is_some_and(|value| !value.is_empty());
    if !overridden("LARP_DATA_DIR") {
        assert_eq!(paths.data_dir, dir.join("data"));
    }
    if !overridden("LARP_CACHE_DIR") {
        assert_eq!(paths.cache_dir, dir.join("cache"));
    }
}

/// Hides the window while the game runs on. Starting the launcher again brings it back.
fn hide(window: &tauri::Window, state: &Launcher) {
    let _ = window.hide();
    if let Some(reopen) = platform::reopen::Reopen::listen(&state.base) {
        let (window, runner) = (window.clone(), state.runner.clone());
        std::thread::spawn(move || {
            reopen.wait();
            runner.attend();
            let _ = window.show();
            let _ = window.set_focus();
        });
    }
}

/// Whether `language` has `key`: a message of this program with `{0}`, `{1}` for its values.
#[cfg(test)]
fn translated(language: &str, key: &str) -> bool {
    let entry = format!("  {}: ", serde_json::to_string(key).unwrap());
    let locales = Path::new(env!("CARGO_MANIFEST_DIR")).join("../src/locales");
    [locales.join("tequila"), locales].iter().any(|folder| {
        let text = fs::read_to_string(folder.join(format!("{language}.ts"))).unwrap();
        text.lines().any(|line| line.starts_with(&entry) || with_values(line, key))
    })
}

/// Whether a line of a catalog has a text with places for values that `key`, with its values, fits.
#[cfg(test)]
fn with_values(line: &str, key: &str) -> bool {
    let Some((source, _)) = line.trim().split_once("\": \"").filter(|(source, _)| source.contains("{0}")) else {
        return false;
    };
    let source: String = serde_json::from_str(&format!("{source}\"")).unwrap();
    // Not `{0}: {1}`, which matches nearly any text.
    if source.chars().filter(|c| c.is_alphabetic()).count() < 8 {
        return false;
    }
    let mut parts = source.split(['{', '}']).step_by(2);
    let Some(mut rest) = key.strip_prefix(parts.next().unwrap()) else {
        return false;
    };
    parts.all(|part| {
        let end = if part.is_empty() { Some(rest.len()) } else { rest.find(part).map(|at| at + part.len()) };
        end.is_some_and(|end| {
            rest = &rest[end..];
            true
        })
    }) && rest.is_empty()
}

/// Checks that every language has `key`.
#[cfg(test)]
fn assert_translated(key: &str) {
    let languages = "ar de es fr it ja ko pl pt-BR pt-PT ru tr zh-CN zh-TW";
    let missing: Vec<_> = languages.split(' ').filter(|language| !translated(language, key)).collect();
    assert!(missing.is_empty(), "{missing:?} lack {key}");
}

/// Prepares the folders and opens the window.
fn open(app: &mut tauri::App) -> std::result::Result<(), Box<dyn std::error::Error>> {
    updater::recover_installation()?;
    updater::cleanup_old_launcher();
    let portable = std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(Path::to_owned))
        .filter(|dir| portable_directory(dir));
    let base = if let Some(dir) = portable {
        dir
    } else {
        app.path().app_config_dir()?
    };
    if platform::reopen::ask(&base) {
        std::process::exit(0);
    }
    // The folder can be on a drive that is not there: the launcher opens all the same.
    if let Err(error) = std::env::current_exe().map_err(Into::into).and_then(|exe| updater::recover_runtime(&base, &exe)) {
        startup::log(&base, &format!("The last update could not be recovered: {error:#}"));
    }
    fs::create_dir_all(base.join("webview"))?;
    let initial_discord = Config::load(&base)
        .map(|c| c.discord)
        .unwrap_or_default();
    let discord = discord_rpc::DiscordRpcService::start(
        app.handle().clone(),
        base.clone(),
        initial_discord,
    );
    app.manage(Launcher {
        base: base.clone(),
        operations: Arc::default(),
        settings_io: Arc::default(),
        runner: process::Runner::default(),
        discord,
    });
    let window = &app.config().app.windows[0];
    let win = startup::with_profile(
        &base,
        |profile| tauri::WebviewWindowBuilder::from_config(app, window)?.data_directory(profile).center().build(),
        || app.get_webview_window("main").is_none() && tauri::webview_version().is_ok(),
    )
    .inspect_err(|error| startup::log(&base, &format!("The window could not be opened: {error}")))?;
    let _ = win.center();
    Ok(())
}

fn main() {
    platform::dll_search::restrict();
    std::hint::black_box(BUILD_ID);
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .setup(|app| {
            if let Err(error) = open(app) {
                startup::show_error(&error.to_string());
                std::process::exit(1);
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                let state = window.state::<Launcher>();
                if state.runner.leave_running() {
                    api.prevent_close();
                    hide(window, &state);
                    return;
                }
                state.discord.shutdown();
                let _ = state.runner.stop();
            }
        })
        .invoke_handler(tauri::generate_handler![
            bootstrap,
            hardware_info,
            check_path,
            save_config,
            load_settings,
            save_settings,
            export_settings,
            ps5_pro_preset_values,
            import_settings,
            has_settings_backup,
            apply_ps5_pro_preset,
            apply_console_preset,
            restore_settings_backup,
            load_bindings,
            save_bindings,
            reset_bindings,
            start_process,
            stop_process,
            runtime_status,
            install_runtimes,
            import_runtime,
            open_runtime_folder,
            check_update,
            install_update,
            open_logs,
            support_bundle,
            open_link,
            open_attribution,
            discord_rpc_status,
            open_discord_regions,
            pc_checks,
            pc_fix,
            find_saves,
            import_saves,
            inspect_vodka_profile,
            import_from_vodka,
            mods::list_mods,
            mods::set_mod_enabled,
            mods::add_mod,
            mods::remove_mod,
            mods::move_mod,
            mods::set_mods_off,
            mods::open_mods_folder,
        ])
        .run(tauri::generate_context!())
        .unwrap_or_else(|error| {
            startup::show_error(&error.to_string());
            std::process::exit(1);
        });
}
