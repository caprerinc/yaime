use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Standard filesystem locations used by YAIME on Windows (both TSF DLL and tray Settings app).
#[derive(Debug, Clone)]
pub struct WinPaths {
    pub install_dir: Option<PathBuf>,
    pub data_dir: PathBuf,
    pub dicts_dir: PathBuf,
    pub models_dir: PathBuf,
}

impl WinPaths {
    /// Detects default Windows paths (`%LOCALAPPDATA%\YAIME` and install dir from env or `ProgramFiles`).
    pub fn detect(install_dir_hint: Option<PathBuf>) -> Self {
        let data_dir = yaime_dict::default_platform_data_dir()
            .unwrap_or_else(|| env::temp_dir().join("YAIME"));
        let install_dir = install_dir_hint
            .or_else(|| env::var_os("YAIME_INSTALL_DIR").map(PathBuf::from))
            .or_else(|| env::current_exe().ok().and_then(|p| p.parent().map(Path::to_path_buf)))
            .or_else(|| env::var_os("ProgramFiles").map(|p| PathBuf::from(p).join("YAIME")));
        Self::from_dirs(data_dir, install_dir)
    }

    /// Constructs paths explicitly for tests or portable invocations.
    pub fn from_dirs(data_dir: PathBuf, install_dir: Option<PathBuf>) -> Self {
        let dicts_dir = data_dir.join("dicts");
        let models_dir = data_dir.join("models");
        Self {
            install_dir,
            data_dir,
            dicts_dir,
            models_dir,
        }
    }

    /// Ensures user data subdirectories exist on disk (best-effort for sandboxed TSF hosts).
    pub fn ensure_dirs(&self) {
        let _ = fs::create_dir_all(&self.data_dir);
        let _ = fs::create_dir_all(&self.dicts_dir);
        let _ = fs::create_dir_all(&self.models_dir);
    }

    pub fn config_path(&self) -> PathBuf {
        self.data_dir.join("config.json")
    }

    pub fn user_dict_path(&self) -> PathBuf {
        self.data_dir.join("user_dict.tsv")
    }

    pub fn dict_state_path(&self) -> PathBuf {
        self.data_dir.join("active_dict_state.json")
    }

    pub fn reload_stamp_path(&self) -> PathBuf {
        self.data_dir.join("reload.stamp")
    }

    pub fn active_reranker_path(&self) -> PathBuf {
        self.models_dir.join("active_reranker.gguf")
    }

    /// Candidate locations for the bundled `yaime.dict` shipped next to the installer or repo.
    pub fn bundled_dict_candidates(&self) -> Vec<PathBuf> {
        let mut out = Vec::new();
        if let Some(ref dir) = self.install_dir {
            out.push(dir.join("yaime.dict"));
        }
        if let Some(pf) = env::var_os("ProgramFiles") {
            let candidate = PathBuf::from(pf).join("YAIME").join("yaime.dict");
            if !out.contains(&candidate) {
                out.push(candidate);
            }
        }
        if let Some(pf86) = env::var_os("ProgramFiles(x86)") {
            let candidate = PathBuf::from(pf86).join("YAIME").join("yaime.dict");
            if !out.contains(&candidate) {
                out.push(candidate);
            }
        }
        out
    }

    /// Updates `reload.stamp` so in-process TSF hosts notice config/dict/model updates cleanly.
    pub fn bump_reload_stamp(&self) {
        self.ensure_dirs();
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let prev = self.read_reload_stamp().unwrap_or(0);
        let next = nanos.max(prev.saturating_add(1));
        let _ = yaime_dict::atomic_write(&self.reload_stamp_path(), format!("{next}\n").as_bytes());
    }

    /// Reads the monotonic reload stamp written by `yaime-settings` or tests.
    pub fn read_reload_stamp(&self) -> Option<u128> {
        fs::read_to_string(self.reload_stamp_path())
            .ok()?
            .trim()
            .parse::<u128>()
            .ok()
    }
}

/// Sanitizes an untrusted manifest filename/version segment into a safe basename.
pub fn safe_basename(raw: &str) -> String {
    let trimmed = raw
        .trim()
        .replace(|c: char| !c.is_ascii_alphanumeric() && !matches!(c, '.' | '_' | '-'), "_");
    let no_dots = trimmed.trim_start_matches('.');
    if no_dots.is_empty() || no_dots.contains("..") {
        "file".to_string()
    } else {
        no_dots.to_string()
    }
}
