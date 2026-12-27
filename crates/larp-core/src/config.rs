//! Where the user's files live: each from its environment variable, else
//! the default.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

use crate::policy::ensure_outside_repo;

/// The folder of this program below the user's local data folder. Its own name
/// keeps saves and caches apart from those of Tequila, VODKA and larp.
pub const APP_DIR: &str = "vikings-larp";

#[derive(Debug, Default, Clone)]
pub struct Config {
    /// The user's dump of the title (`LARP_GAME_DIR`).
    pub game_dir: Option<PathBuf>,
    /// Root for all derived data (`LARP_CACHE_DIR`). Always outside the
    /// repository.
    pub cache_dir: PathBuf,
    /// What titles write and must keep, persistent local storage
    /// (`LARP_DATA_DIR`). Never inside the cache, which may be deleted at
    /// any time.
    pub data_dir: PathBuf,
}

impl Config {
    /// Loads configuration from the environment.
    pub fn load() -> Result<Self> {
        let env_path = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
        let cache_dir = env_path("LARP_CACHE_DIR").map_or_else(|| default_dir("cache"), Ok)?;
        let data_dir = env_path("LARP_DATA_DIR").map_or_else(|| default_dir("data"), Ok)?;
        Ok(Config { game_dir: env_path("LARP_GAME_DIR"), cache_dir, data_dir })
    }

    /// Returns `<cache>/<sub>`, creating it, after checking that it is outside the source tree.
    pub fn cache_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.cache_dir, sub)
    }

    /// Returns `<data>/<sub>`, creating it, after checking that it is outside the source tree.
    pub fn data_subdir(&self, sub: &str) -> Result<PathBuf> {
        subdir(&self.data_dir, sub)
    }
}

fn subdir(root: &Path, sub: &str) -> Result<PathBuf> {
    let dir = root.join(sub);
    ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
    Ok(dir)
}

/// `<name>` beside the running executable when that folder already exists
/// (a portable install keeps `data` and `cache` there), else
/// `%LOCALAPPDATA%/vikings-larp/<name>`.
fn default_dir(name: &str) -> Result<PathBuf> {
    let exe = std::env::current_exe().ok();
    if let Some(dir) = exe
        .as_deref()
        .and_then(Path::parent)
        .and_then(|dir| portable_dir(dir, name))
    {
        return Ok(dir);
    }
    default_dir_from(name, |key| std::env::var_os(key))
}

fn default_dir_from(name: &str, var: impl Fn(&str) -> Option<OsString>) -> Result<PathBuf> {
    // An empty base would put user data in the current working directory.
    let base = var("LOCALAPPDATA")
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
        .context("cannot determine a user directory; set LARP_CACHE_DIR and LARP_DATA_DIR")?;
    Ok(base.join(APP_DIR).join(name))
}

/// `<dir>/<name>` when it is an existing folder outside the source tree.
/// A build run from the repository never picks up a folder inside it.
fn portable_dir(dir: &Path, name: &str) -> Option<PathBuf> {
    let candidate = dir.join(name);
    (candidate.is_dir() && ensure_outside_repo(&candidate).is_ok()).then_some(candidate)
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::Scratch;

    fn dir(vars: &[(&str, &str)]) -> Option<PathBuf> {
        let var = |k: &str| {
            vars.iter()
                .find(|(name, _)| *name == k)
                .map(|(_, v)| OsString::from(v))
        };
        default_dir_from("cache", var).ok()
    }

    #[test]
    fn the_default_directory_is_in_the_local_application_data() {
        assert_eq!(
            dir(&[("LOCALAPPDATA", "/local")]).unwrap(),
            Path::new("/local").join("vikings-larp").join("cache")
        );
        assert_eq!(dir(&[]), None);
        // An empty value would otherwise make the directory relative to
        // wherever the program was started.
        assert_eq!(dir(&[("LOCALAPPDATA", "")]), None);
    }

    #[test]
    fn portable_dir_uses_an_existing_folder_beside_the_executable() {
        let install = Scratch::new("existing");
        std::fs::create_dir(install.0.join("data")).unwrap();

        assert_eq!(
            portable_dir(&install.0, "data"),
            Some(install.0.join("data"))
        );
        assert_eq!(
            portable_dir(&install.0, "cache"),
            None,
            "a missing folder falls back to the default"
        );
    }

    #[test]
    fn portable_dir_ignores_a_file_with_the_folder_name() {
        let install = Scratch::new("file");
        std::fs::write(install.0.join("cache"), b"").unwrap();

        assert_eq!(portable_dir(&install.0, "cache"), None);
    }

    #[test]
    fn portable_dir_never_picks_a_folder_inside_the_source_tree() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("..").join("..");
        // `crates` always exists in the workspace; it stands in for a `data`
        // folder next to a binary built into the checkout.
        assert_eq!(portable_dir(&root, "crates"), None);
    }
}
