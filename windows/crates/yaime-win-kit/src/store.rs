use crate::paths::{safe_basename, WinPaths};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use yaime_core::YaimeEngine;
use yaime_dict::{build_mini_test_dict, Dictionary};

/// Persisted OTA asset pointers stored at `%LOCALAPPDATA%\YAIME\active_dict_state.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct ActiveDictCacheState {
    #[serde(default)]
    pub last_manifest_seq: Option<u64>,
    #[serde(default)]
    pub base_version: Option<String>,
    #[serde(default)]
    pub base_file: Option<String>,
    #[serde(default)]
    pub base_sha256: Option<String>,
    #[serde(default)]
    pub overlay_version: Option<String>,
    #[serde(default)]
    pub overlay_file: Option<String>,
    #[serde(default)]
    pub overlay_sha256: Option<String>,
    #[serde(default)]
    pub packs_version: Option<String>,
    #[serde(default)]
    pub packs_file: Option<String>,
    #[serde(default)]
    pub packs_sha256: Option<String>,
    #[serde(default)]
    pub revoked_packs: Vec<String>,
    #[serde(default)]
    pub reranker_version: Option<String>,
    #[serde(default)]
    pub reranker_file: Option<String>,
    #[serde(default)]
    pub reranker_sha256: Option<String>,
    #[serde(default)]
    pub manifest_etag: Option<String>,
    #[serde(default)]
    pub last_checked_at: Option<String>,
}

impl ActiveDictCacheState {
    pub fn load(paths: &WinPaths) -> Self {
        let Ok(raw) = fs::read_to_string(paths.dict_state_path()) else {
            return Self::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    pub fn save(&self, paths: &WinPaths) -> Result<(), String> {
        paths.ensure_dirs();
        let bytes = serde_json::to_vec_pretty(self).map_err(|e| format!("serialize state: {e}"))?;
        yaime_dict::atomic_write(&paths.dict_state_path(), &bytes)
            .map_err(|e| format!("write active_dict_state.json: {e}"))
    }
}

/// Manages a shared `YaimeEngine` instance and cheap cross-process reload tracking via `reload.stamp`.
pub struct WinEngineHost {
    pub paths: WinPaths,
    pub engine: Arc<YaimeEngine>,
    sync_state: Mutex<SyncTracker>,
}

#[derive(Debug, Clone, Default)]
struct SyncTracker {
    stamp: Option<u128>,
    base_file: Option<String>,
    overlay_file: Option<String>,
    packs_file: Option<String>,
    revoked_packs: Vec<String>,
    reranker_file: Option<String>,
}

impl WinEngineHost {
    /// Boots the YAIME engine using the newest signed OTA assets (if present) or bundled `yaime.dict`.
    pub fn boot(paths: WinPaths) -> Self {
        paths.ensure_dirs();
        let state = ActiveDictCacheState::load(&paths);
        let initial_dict = load_initial_base_dict(&paths, &state);
        let engine = YaimeEngine::new(initial_dict, Some(paths.data_dir.clone()));

        if let Some(overlay_path) = resolve_overlay_path(&paths, &state) {
            let _ = engine.reload_overlay_dict(&overlay_path);
        }
        if let Some(packs_path) = resolve_packs_path(&paths, &state) {
            let _ = engine.reload_packs_bundle(&packs_path, &state.revoked_packs);
        }
        let _ = engine.reload_project_packs();

        let cfg = engine.get_config();
        let loaded_rr = if cfg.neural_reranker_enabled {
            resolve_reranker_path(&paths, &state)
                .filter(|p| engine.load_reranker(p))
                .and(state.reranker_file.clone())
        } else {
            engine.unload_reranker();
            None
        };

        let tracker = SyncTracker {
            stamp: paths.read_reload_stamp(),
            base_file: state.base_file.clone(),
            overlay_file: state.overlay_file.clone(),
            packs_file: state.packs_file.clone(),
            revoked_packs: state.revoked_packs.clone(),
            reranker_file: loaded_rr,
        };

        Self {
            paths,
            engine,
            sync_state: Mutex::new(tracker),
        }
    }

    /// Checks `reload.stamp` and hot-reloads config, profile, user dict, overlay, packs, base dict, or reranker when updated.
    pub fn sync_if_needed(&self) -> bool {
        let current_stamp = self.paths.read_reload_stamp();
        let Ok(mut guard) = self.sync_state.lock() else {
            return false;
        };
        if current_stamp == guard.stamp {
            return false;
        }
        guard.stamp = current_stamp;

        let _ = self.engine.reload_config_from_disk();
        let _ = self.engine.reload_profile_from_disk();
        self.engine.reload_user_dict();
        let _ = self.engine.reload_project_packs();

        let state = ActiveDictCacheState::load(&self.paths);
        if state.base_file != guard.base_file {
            if let Some(base_path) = resolve_base_path(&self.paths, &state) {
                if self
                    .engine
                    .reload_base_dict(&base_path, state.base_version.as_deref())
                    .is_ok()
                {
                    guard.base_file = state.base_file.clone();
                }
            }
        }
        if state.overlay_file != guard.overlay_file {
            if let Some(overlay_path) = resolve_overlay_path(&self.paths, &state) {
                if self.engine.reload_overlay_dict(&overlay_path).is_ok() {
                    guard.overlay_file = state.overlay_file.clone();
                }
            } else {
                self.engine.clear_overlay_dict();
                guard.overlay_file = None;
            }
        }
        if state.packs_file != guard.packs_file || state.revoked_packs != guard.revoked_packs {
            if let Some(packs_path) = resolve_packs_path(&self.paths, &state) {
                if self
                    .engine
                    .reload_packs_bundle(&packs_path, &state.revoked_packs)
                    .is_ok()
                {
                    guard.packs_file = state.packs_file.clone();
                    guard.revoked_packs = state.revoked_packs.clone();
                }
            } else {
                self.engine.clear_packs_bundle();
                guard.packs_file = None;
                guard.revoked_packs = state.revoked_packs.clone();
            }
        }

        let cfg = self.engine.get_config();
        if !cfg.neural_reranker_enabled {
            self.engine.unload_reranker();
            guard.reranker_file = None;
        } else if state.reranker_file != guard.reranker_file || self.engine.get_reranker_info().is_none() {
            if let Some(rr_path) = resolve_reranker_path(&self.paths, &state) {
                if self.engine.load_reranker(&rr_path) {
                    guard.reranker_file = state.reranker_file.clone();
                }
            }
        }

        true
    }
}

fn load_initial_base_dict(paths: &WinPaths, state: &ActiveDictCacheState) -> Dictionary {
    if let Some(ota_path) = resolve_base_path(paths, state) {
        if let Ok(dict) = Dictionary::open(&ota_path) {
            return dict;
        }
    }
    for candidate in paths.bundled_dict_candidates() {
        if candidate.is_file() {
            if let Ok(dict) = Dictionary::open(&candidate) {
                return dict;
            }
        }
    }
    Dictionary::from_bytes(build_mini_test_dict()).expect("builtin mini dict")
}

fn verify_cached_file_sha(path: &PathBuf, expected_sha: Option<&str>) -> bool {
    if !path.is_file() {
        return false;
    }
    let Some(expected) = expected_sha.map(str::trim).filter(|s| !s.is_empty()) else {
        return true;
    };
    let Ok(bytes) = fs::read(path) else {
        return false;
    };
    let actual = crate::ota::sha256_hex(&bytes);
    if actual.eq_ignore_ascii_case(expected) {
        true
    } else {
        let _ = fs::remove_file(path);
        false
    }
}

fn resolve_base_path(paths: &WinPaths, state: &ActiveDictCacheState) -> Option<PathBuf> {
    let name = state.base_file.as_deref().filter(|s| !s.is_empty())?;
    let p = paths.dicts_dir.join(safe_basename(name));
    verify_cached_file_sha(&p, state.base_sha256.as_deref()).then_some(p)
}

fn resolve_overlay_path(paths: &WinPaths, state: &ActiveDictCacheState) -> Option<PathBuf> {
    let name = state.overlay_file.as_deref().filter(|s| !s.is_empty())?;
    let p = paths.dicts_dir.join(safe_basename(name));
    verify_cached_file_sha(&p, state.overlay_sha256.as_deref()).then_some(p)
}

fn resolve_packs_path(paths: &WinPaths, state: &ActiveDictCacheState) -> Option<PathBuf> {
    let name = state.packs_file.as_deref().filter(|s| !s.is_empty())?;
    let p = paths.dicts_dir.join(safe_basename(name));
    verify_cached_file_sha(&p, state.packs_sha256.as_deref()).then_some(p)
}

fn resolve_reranker_path(paths: &WinPaths, state: &ActiveDictCacheState) -> Option<PathBuf> {
    if let Some(name) = state.reranker_file.as_deref().filter(|s| !s.is_empty()) {
        let p = paths.models_dir.join(safe_basename(name));
        if verify_cached_file_sha(&p, state.reranker_sha256.as_deref()) {
            return Some(p);
        }
    }
    let active = paths.active_reranker_path();
    active.is_file().then_some(active)
}
