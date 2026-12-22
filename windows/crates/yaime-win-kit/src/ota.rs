use crate::paths::{safe_basename, WinPaths};
use crate::store::ActiveDictCacheState;
use base64::engine::general_purpose::STANDARD as BASE64;
use base64::Engine as _;
use ed25519_dalek::{Signature, Verifier, VerifyingKey};
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashSet;
use std::fs;
use std::io::Read;
use std::path::PathBuf;
use yaime_core::YaimeEngine;
use yaime_dict::atomic_write;

pub const EMBEDDED_DICT_PUBLIC_KEY_B64: &str = "WDs3poG0L4giFvtnpIQ2VeyOicgcscWQrLAXgnv7ANg=";
/// Dedicated Ed25519 public key for app updates (intentionally separate from `EMBEDDED_DICT_PUBLIC_KEY_B64`).
pub const EMBEDDED_APP_UPDATE_PUBLIC_KEY_B64: &str = "T3a0yVVoXzy01RNUBjv24Jia2UE+SqWz6oJEpoVFTKQ=";
pub const DEFAULT_DICT_MANIFEST_URL: &str = "https://yaime.caprer.co.jp/v1/dict/manifest.json";
pub const DEFAULT_WIN_UPDATE_URL: &str = "https://yaime.caprer.co.jp/updates/windows/latest.json";
pub const DEFAULT_ALLOWED_HOST: &str = "yaime.caprer.co.jp";
pub const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
pub const APP_BUILD: u64 = 1;

const MAX_MANIFEST_BYTES: usize = 256 * 1024;
const MAX_OVERLAY_BYTES: usize = 4 * 1024 * 1024;
const MAX_PACKS_BUNDLE_BYTES: usize = 8 * 1024 * 1024;
const MAX_BASE_COMPRESSED_BYTES: usize = 64 * 1024 * 1024;
const MAX_BASE_UNCOMPRESSED_BYTES: usize = 160 * 1024 * 1024;
const MAX_RERANKER_BYTES: usize = 128 * 1024 * 1024;
const MAX_INSTALLER_BYTES: usize = 256 * 1024 * 1024;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum OtaError {
    InvalidUrl(String),
    HttpStatus(u16),
    Network(String),
    TooLarge,
    MissingPublicKey,
    BadSignature(String),
    ManifestExpired(String),
    RollbackRejected { remote_seq: u64, current_seq: u64 },
    DowngradeRejected { remote: String, current: String },
    ChecksumMismatch { expected: String, actual: String },
    InvalidArchive(String),
    EngineRejected(String),
}

impl std::fmt::Display for OtaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidUrl(u) => write!(f, "invalid URL: {u}"),
            Self::HttpStatus(code) => write!(f, "HTTP status {code}"),
            Self::Network(msg) => write!(f, "network error: {msg}"),
            Self::TooLarge => write!(f, "response exceeds size cap"),
            Self::MissingPublicKey => write!(f, "missing or invalid public key"),
            Self::BadSignature(msg) => write!(f, "manifest signature invalid: {msg}"),
            Self::ManifestExpired(ts) => write!(f, "manifest expired at {ts}"),
            Self::RollbackRejected {
                remote_seq,
                current_seq,
            } => write!(f, "rejected manifest seq rollback {remote_seq} < {current_seq}"),
            Self::DowngradeRejected { remote, current } => {
                write!(f, "rejected downgrade from {current} to {remote}")
            }
            Self::ChecksumMismatch { expected, actual } => {
                write!(f, "sha256 mismatch: expected {expected}, got {actual}")
            }
            Self::InvalidArchive(msg) => write!(f, "invalid archive: {msg}"),
            Self::EngineRejected(msg) => write!(f, "engine rejected update: {msg}"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub body: Vec<u8>,
    pub signature: Option<String>,
    pub etag: Option<String>,
}

/// Abstract HTTP GET client so OTA sync and Ed25519 verification can run offline unit tests.
pub trait HttpFetcher {
    fn get_with_headers(
        &self,
        url: &str,
        max_bytes: usize,
        if_none_match: Option<&str>,
    ) -> Result<HttpResponse, OtaError>;
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DictManifest {
    pub schema_version: u32,
    #[serde(default)]
    pub seq: Option<u64>,
    #[serde(default)]
    pub generated_at: Option<String>,
    #[serde(default)]
    pub expires_at: Option<String>,
    #[serde(default)]
    pub overlay: Option<OverlayEntry>,
    #[serde(default)]
    pub base: Option<BaseEntry>,
    #[serde(default)]
    pub reranker: Option<RerankerEntry>,
    #[serde(default)]
    pub converter: Option<RerankerEntry>,
    #[serde(default)]
    pub converter_v2: Option<RerankerEntry>,
    #[serde(default)]
    pub packs: Option<PacksSection>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PacksBundleEntry {
    pub version: String,
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub pack_count: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PacksSection {
    #[serde(default)]
    pub bundle: Option<PacksBundleEntry>,
    #[serde(default)]
    pub revoked: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OverlayEntry {
    pub version: String,
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub counts: Option<OverlayCounts>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct OverlayCounts {
    #[serde(default)]
    pub ja: Option<u64>,
    #[serde(default)]
    pub en: Option<u64>,
    #[serde(default)]
    pub corrections: Option<u64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BaseEntry {
    pub version: String,
    #[serde(default = "default_format_ver")]
    pub format_version: u32,
    #[serde(default)]
    pub compression: Option<String>,
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub compressed_sha256: Option<String>,
    #[serde(default)]
    pub uncompressed_bytes: Option<u64>,
    #[serde(default)]
    pub compressed_bytes: Option<u64>,
}

fn default_format_ver() -> u32 {
    1
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RerankerEntry {
    pub version: String,
    pub url: String,
    pub sha256: String,
    #[serde(default)]
    pub bytes: Option<u64>,
    #[serde(default)]
    pub license: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DictSyncOutcome {
    pub updated_base: bool,
    pub updated_overlay: bool,
    pub updated_packs: bool,
    pub updated_reranker: bool,
    pub summary: String,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct AppUpdateArtifact {
    pub url: String,
    pub sha256: String,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
pub struct AppUpdateArtifacts {
    #[serde(default)]
    pub exe: Option<AppUpdateArtifact>,
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq)]
pub struct WindowsAppUpdateManifest {
    pub schema_version: u32,
    pub kind: String,
    pub platform: String,
    pub seq: u64,
    #[serde(default)]
    pub generated_at: Option<String>,
    pub expires_at: String,
    pub version: String,
    #[serde(default)]
    pub build: Option<u64>,
    #[serde(default)]
    pub min_os: Option<String>,
    #[serde(default)]
    pub requires_relogin: Option<bool>,
    #[serde(default)]
    pub artifacts: Option<AppUpdateArtifacts>,
    pub download_url: String,
    #[serde(default)]
    pub installer_url: Option<String>,
    #[serde(default)]
    pub portable_url: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub portable_sha256: Option<String>,
    #[serde(default)]
    pub release_notes: Option<String>,
    #[serde(default)]
    pub published_at: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppUpdateCheckResult {
    pub current_version: String,
    pub latest_version: String,
    pub latest_build: u64,
    pub update_available: bool,
    pub download_url: String,
    pub sha256: String,
    pub bytes: u64,
    pub requires_relogin: bool,
    pub release_notes: String,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct AppUpdateState {
    #[serde(default)]
    pub last_manifest_seq: u64,
}

impl AppUpdateState {
    fn state_path(paths: &WinPaths) -> PathBuf {
        paths.data_dir.join("app_update_state.json")
    }

    pub fn load(paths: &WinPaths) -> Self {
        let p = Self::state_path(paths);
        fs::read(&p)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, paths: &WinPaths) {
        paths.ensure_dirs();
        if let Ok(bytes) = serde_json::to_vec_pretty(self) {
            let _ = atomic_write(&Self::state_path(paths), &bytes);
        }
    }
}

/// Holds a read-only, no-write, no-delete handle on a SHA-256 verified installer until launch/exit.
pub struct VerifiedInstaller {
    pub path: PathBuf,
    dir: PathBuf,
    lock_file: Option<fs::File>,
}

impl Drop for VerifiedInstaller {
    fn drop(&mut self) {
        // Release the handle first so Windows permits removing the file and staging dir.
        let _ = self.lock_file.take();
        let _ = fs::remove_dir_all(&self.dir);
    }
}

/// Decodes a raw 32-byte or X.509 SPKI-wrapped 44-byte Base64 Ed25519 public key.
pub fn parse_ed25519_public_key(b64: &str) -> Result<VerifyingKey, OtaError> {
    let raw = BASE64
        .decode(b64.trim())
        .map_err(|_| OtaError::MissingPublicKey)?;
    let key_bytes: [u8; 32] = if raw.len() == 32 {
        raw.try_into().map_err(|_| OtaError::MissingPublicKey)?
    } else if raw.len() == 44 && raw[..12] == [0x30, 0x2a, 0x30, 0x05, 0x06, 0x03, 0x2b, 0x65, 0x70, 0x03, 0x21, 0x00] {
        raw[12..44].try_into().map_err(|_| OtaError::MissingPublicKey)?
    } else {
        return Err(OtaError::MissingPublicKey);
    };
    VerifyingKey::from_bytes(&key_bytes).map_err(|_| OtaError::MissingPublicKey)
}

/// Verifies `X-YAIME-Signature` (Base64 Ed25519) over raw manifest JSON bytes.
/// Supports comma/whitespace-separated multiple public keys for key rotation.
pub fn verify_manifest_signature(
    manifest_bytes: &[u8],
    sig_b64: Option<&str>,
    public_key_b64: &str,
) -> Result<(), OtaError> {
    let sig_str = sig_b64
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| OtaError::BadSignature("missing X-YAIME-Signature header".to_string()))?;
    let sig_raw = BASE64
        .decode(sig_str)
        .map_err(|e| OtaError::BadSignature(format!("invalid base64: {e}")))?;
    let signature = Signature::from_slice(&sig_raw)
        .map_err(|e| OtaError::BadSignature(format!("invalid signature length: {e}")))?;

    let mut keys: Vec<VerifyingKey> = Vec::new();
    for tok in public_key_b64
        .split(|c: char| c == ',' || c.is_whitespace())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        if let Ok(vk) = parse_ed25519_public_key(tok) {
            keys.push(vk);
        }
    }
    if keys.is_empty() {
        return Err(OtaError::MissingPublicKey);
    }
    for vk in &keys {
        if vk.verify(manifest_bytes, &signature).is_ok() {
            return Ok(());
        }
    }
    Err(OtaError::BadSignature(
        "Ed25519 verification failed for all configured public keys".to_string(),
    ))
}

fn parse_rfc3339_utc_secs(raw: &str) -> Option<u64> {
    let s = raw.trim().strip_suffix('Z')?;
    let (date_part, time_part) = s.split_once('T')?;
    let mut dp = date_part.split('-');
    let year: i64 = dp.next()?.parse().ok()?;
    let month: u32 = dp.next()?.parse().ok()?;
    let day: u32 = dp.next()?.parse().ok()?;
    if dp.next().is_some() || year < 1970 || !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    let time_no_frac = time_part.split('.').next()?;
    let mut tp = time_no_frac.split(':');
    let hour: u64 = tp.next()?.parse().ok()?;
    let min: u64 = tp.next()?.parse().ok()?;
    let sec: u64 = tp.next()?.parse().ok()?;
    if tp.next().is_some() || hour > 23 || min > 59 || sec > 59 {
        return None;
    }
    // Howard Hinnant civil-from-days inverse for UTC epoch seconds
    let y = year - i64::from(month <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let m = i64::from(month);
    let doy = (153 * (m + if m > 2 { -3 } else { 9 }) + 2) / 5 + i64::from(day) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    let days = era * 146097 + doe - 719468;
    if days < 0 {
        return None;
    }
    Some((days as u64) * 86400 + hour * 3600 + min * 60 + sec)
}

/// Compares version strings numerically segment-by-segment (matching macOS `DictionaryUpdater`).
pub fn compare_version(remote: &str, current: Option<&str>) -> std::cmp::Ordering {
    let Some(cur) = current.map(str::trim).filter(|s| !s.is_empty()) else {
        return std::cmp::Ordering::Greater;
    };
    let clean_r = remote.trim().trim_start_matches(['v', 'V']);
    let clean_c = cur.trim_start_matches(['v', 'V']);
    if clean_r == clean_c {
        return std::cmp::Ordering::Equal;
    }
    let split = |s: &str| -> Vec<String> {
        s.split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|p| !p.is_empty())
            .map(str::to_string)
            .collect()
    };
    let r_parts = split(clean_r);
    let c_parts = split(clean_c);
    let count = r_parts.len().max(c_parts.len());
    for i in 0..count {
        let rp = r_parts.get(i).map(String::as_str).unwrap_or("0");
        let cp = c_parts.get(i).map(String::as_str).unwrap_or("0");
        match (rp.parse::<u64>(), cp.parse::<u64>()) {
            (Ok(rn), Ok(cn)) => {
                if rn != cn {
                    return rn.cmp(&cn);
                }
            }
            _ => {
                let ord = rp.cmp(cp);
                if ord != std::cmp::Ordering::Equal {
                    return ord;
                }
            }
        }
    }
    std::cmp::Ordering::Equal
}

pub fn sha256_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    let mut out = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Strict numeric X.Y.Z semver parser (rejects pre-release/non-numeric segments).
pub fn parse_strict_semver(raw: &str) -> Option<(u64, u64, u64)> {
    let clean = raw.trim().trim_start_matches(['v', 'V']);
    let mut parts = clean.split('.');
    let major: u64 = parts.next()?.parse().ok()?;
    let minor: u64 = parts.next()?.parse().ok()?;
    let patch: u64 = parts.next()?.parse().ok()?;
    if parts.next().is_some() {
        return None;
    }
    Some((major, minor, patch))
}

/// Strictly compares `(remote_version, remote_build)` against `(current_version, current_build)`.
pub fn is_remote_app_newer(
    remote_version: &str,
    remote_build: u64,
    current_version: &str,
    current_build: u64,
) -> Option<bool> {
    let r = parse_strict_semver(remote_version)?;
    let c = parse_strict_semver(current_version)?;
    if r != c {
        return Some(r > c);
    }
    Some(remote_build > current_build)
}

fn extract_https_host(url: &str) -> Option<&str> {
    let rest = url.strip_prefix("https://")?;
    let host_port = rest.split('/').next()?;
    let host = host_port.split(':').next()?;
    (!host.is_empty()).then_some(host)
}

fn is_valid_sha256_hex(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Validates that a URL is HTTPS, pinned to `expected_host`, and starts with `required_path_prefix`.
pub fn is_pinned_https_url(url: &str, expected_host: &str, required_path_prefix: &str) -> bool {
    let Some(rest) = url.strip_prefix("https://") else {
        return false;
    };
    let Some((host_port, path)) = rest.split_once('/') else {
        return false;
    };
    let host = host_port.split(':').next().unwrap_or("");
    if !host.eq_ignore_ascii_case(expected_host) {
        return false;
    }
    let full_path = format!("/{path}");
    full_path.starts_with(required_path_prefix) && !full_path.contains("..")
}

pub fn resolve_manifest_asset_url(manifest_url: &str, raw_asset: &str) -> Result<String, OtaError> {
    let expected_host = extract_https_host(manifest_url)
        .ok_or_else(|| OtaError::InvalidUrl(manifest_url.to_string()))?;
    let trimmed = raw_asset.trim();
    if trimmed.starts_with("https://") {
        let host = extract_https_host(trimmed)
            .ok_or_else(|| OtaError::InvalidUrl(trimmed.to_string()))?;
        if !host.eq_ignore_ascii_case(expected_host) {
            return Err(OtaError::InvalidUrl(format!("host mismatch: {trimmed}")));
        }
        return Ok(trimmed.to_string());
    }
    if !trimmed.starts_with('/') {
        return Err(OtaError::InvalidUrl(trimmed.to_string()));
    }
    let resolved = format!("https://{expected_host}{trimmed}");
    if extract_https_host(&resolved).is_none() || resolved.contains("..") {
        return Err(OtaError::InvalidUrl(trimmed.to_string()));
    }
    Ok(resolved)
}

/// Synchronizes base dict, overlay dict, and Nazuna AI reranker model from signed manifest.json.
pub fn sync_dictionary_and_model(
    fetcher: &dyn HttpFetcher,
    paths: &WinPaths,
    engine: Option<&YaimeEngine>,
    manifest_url: &str,
    public_key_b64: &str,
    force: bool,
) -> Result<DictSyncOutcome, OtaError> {
    paths.ensure_dirs();
    let mut state = ActiveDictCacheState::load(paths);
    let etag_hdr = if force {
        None
    } else {
        state.manifest_etag.as_deref()
    };

    let resp = fetcher.get_with_headers(manifest_url, MAX_MANIFEST_BYTES, etag_hdr)?;
    if resp.status == 304 && !force {
        return Ok(DictSyncOutcome {
            updated_base: false,
            updated_overlay: false,
            updated_packs: false,
            updated_reranker: false,
            summary: "最新の辞書・AIモデルを使用中です (304)".to_string(),
        });
    }
    if resp.status != 200 {
        return Err(OtaError::HttpStatus(resp.status));
    }

    verify_manifest_signature(&resp.body, resp.signature.as_deref(), public_key_b64)?;
    let manifest: DictManifest = serde_json::from_slice(&resp.body)
        .map_err(|e| OtaError::InvalidArchive(format!("manifest json: {e}")))?;
    if manifest.schema_version != 1 {
        return Err(OtaError::InvalidArchive(format!(
            "unsupported schema_version {}",
            manifest.schema_version
        )));
    }
    let exp = manifest
        .expires_at
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| OtaError::ManifestExpired("missing expires_at".to_string()))?;
    let Some(exp_secs) = parse_rfc3339_utc_secs(exp) else {
        return Err(OtaError::ManifestExpired(exp.to_string()));
    };
    if exp_secs < yaime_dict::user_store::now_unix_secs() {
        return Err(OtaError::ManifestExpired(exp.to_string()));
    }
    let seq = manifest.seq.filter(|&s| s >= 1).ok_or(OtaError::RollbackRejected {
        remote_seq: manifest.seq.unwrap_or(0),
        current_seq: state.last_manifest_seq.unwrap_or(1),
    })?;
    if let Some(prev_seq) = state.last_manifest_seq {
        if seq < prev_seq {
            return Err(OtaError::RollbackRejected {
                remote_seq: seq,
                current_seq: prev_seq,
            });
        }
    }
    state.last_manifest_seq = Some(state.last_manifest_seq.unwrap_or(0).max(seq));

    let mut updated_base = false;
    let mut updated_overlay = false;
    let mut updated_packs = false;
    let mut updated_reranker = false;

    if let Some(base) = manifest.base.as_ref().filter(|b| !b.version.is_empty()) {
        if base.format_version == 1
            && compare_version(&base.version, state.base_version.as_deref()) == std::cmp::Ordering::Greater
        {
            let asset_url = resolve_manifest_asset_url(manifest_url, &base.url)?;
            let dl = fetcher.get_with_headers(&asset_url, MAX_BASE_COMPRESSED_BYTES, None)?;
            if dl.status != 200 {
                return Err(OtaError::HttpStatus(dl.status));
            }
            if let Some(comp_sha) = base.compressed_sha256.as_deref().filter(|s| !s.is_empty()) {
                let actual_comp = sha256_hex(&dl.body);
                if !actual_comp.eq_ignore_ascii_case(comp_sha) {
                    return Err(OtaError::ChecksumMismatch {
                        expected: comp_sha.to_lowercase(),
                        actual: actual_comp,
                    });
                }
            }
            let uncompressed = if base.compression.as_deref() == Some("gzip")
                || base.url.ends_with(".gz")
            {
                decompress_gzip_limited(&dl.body, MAX_BASE_UNCOMPRESSED_BYTES)?
            } else {
                dl.body
            };
            if !uncompressed.starts_with(b"YAIMEDIC") {
                return Err(OtaError::InvalidArchive("missing YAIMEDIC magic".to_string()));
            }
            let actual_sha = sha256_hex(&uncompressed);
            if !actual_sha.eq_ignore_ascii_case(&base.sha256) {
                return Err(OtaError::ChecksumMismatch {
                    expected: base.sha256.to_lowercase(),
                    actual: actual_sha,
                });
            }
            let filename = format!(
                "base-{}-{}.dict",
                safe_basename(&base.version),
                &actual_sha[..8]
            );
            let target_path = paths.dicts_dir.join(&filename);
            atomic_write(&target_path, &uncompressed)
                .map_err(|e| OtaError::EngineRejected(format!("write base dict: {e}")))?;
            if let Some(eng) = engine {
                eng.reload_base_dict(&target_path, Some(&base.version))
                    .map_err(OtaError::EngineRejected)?;
            }
            state.base_version = Some(base.version.clone());
            state.base_file = Some(filename);
            state.base_sha256 = Some(actual_sha);
            updated_base = true;
        }
    }

    if let Some(overlay) = manifest.overlay.as_ref().filter(|o| !o.version.is_empty()) {
        if compare_version(&overlay.version, state.overlay_version.as_deref()) == std::cmp::Ordering::Greater {
            let asset_url = resolve_manifest_asset_url(manifest_url, &overlay.url)?;
            let dl = fetcher.get_with_headers(&asset_url, MAX_OVERLAY_BYTES, None)?;
            if dl.status != 200 {
                return Err(OtaError::HttpStatus(dl.status));
            }
            let actual_sha = sha256_hex(&dl.body);
            if !actual_sha.eq_ignore_ascii_case(&overlay.sha256) {
                return Err(OtaError::ChecksumMismatch {
                    expected: overlay.sha256.to_lowercase(),
                    actual: actual_sha,
                });
            }
            let filename = format!(
                "overlay-{}-{}.json",
                safe_basename(&overlay.version),
                &actual_sha[..8]
            );
            let target_path = paths.dicts_dir.join(&filename);
            atomic_write(&target_path, &dl.body)
                .map_err(|e| OtaError::EngineRejected(format!("write overlay: {e}")))?;
            if let Some(eng) = engine {
                eng.reload_overlay_dict(&target_path)
                    .map_err(OtaError::EngineRejected)?;
            }
            state.overlay_version = Some(overlay.version.clone());
            state.overlay_file = Some(filename);
            state.overlay_sha256 = Some(actual_sha);
            updated_overlay = true;
        }
    } else if state.overlay_file.is_some() || state.overlay_version.is_some() {
        if let Some(eng) = engine {
            eng.clear_overlay_dict();
        }
        if let Some(prev) = state.overlay_file.take() {
            let _ = std::fs::remove_file(paths.dicts_dir.join(safe_basename(&prev)));
        }
        state.overlay_version = None;
        state.overlay_sha256 = None;
        updated_overlay = true;
    }

    let manifest_revoked: Vec<String> = manifest
        .packs
        .as_ref()
        .map(|p| {
            p.revoked
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect()
        })
        .unwrap_or_default();
    let revoked_changed = manifest_revoked != state.revoked_packs;

    if let Some(bundle_entry) = manifest
        .packs
        .as_ref()
        .and_then(|p| p.bundle.as_ref())
        .filter(|b| !b.version.is_empty())
    {
        let ord = compare_version(&bundle_entry.version, state.packs_version.as_deref());
        if matches!(ord, std::cmp::Ordering::Greater | std::cmp::Ordering::Equal) {
            let needs_install = ord == std::cmp::Ordering::Greater
                || state
                    .packs_file
                    .as_deref()
                    .map(|f| !paths.dicts_dir.join(safe_basename(f)).is_file())
                    .unwrap_or(true);
            if needs_install {
                let asset_url = resolve_manifest_asset_url(manifest_url, &bundle_entry.url)?;
                let dl = fetcher.get_with_headers(&asset_url, MAX_PACKS_BUNDLE_BYTES, None)?;
                if dl.status != 200 {
                    return Err(OtaError::HttpStatus(dl.status));
                }
                let actual_sha = sha256_hex(&dl.body);
                if !actual_sha.eq_ignore_ascii_case(&bundle_entry.sha256) {
                    return Err(OtaError::ChecksumMismatch {
                        expected: bundle_entry.sha256.to_lowercase(),
                        actual: actual_sha,
                    });
                }
                yaime_dict::packs::PackBundle::from_json_bytes(&dl.body)
                    .map_err(OtaError::EngineRejected)?;
                let filename = format!(
                    "packs-{}-{}.json",
                    safe_basename(&bundle_entry.version),
                    &actual_sha[..8]
                );
                let target_path = paths.dicts_dir.join(&filename);
                atomic_write(&target_path, &dl.body)
                    .map_err(|e| OtaError::EngineRejected(format!("write packs: {e}")))?;
                if let Some(eng) = engine {
                    eng.reload_packs_bundle(&target_path, &manifest_revoked)
                        .map_err(OtaError::EngineRejected)?;
                }
                state.packs_version = Some(bundle_entry.version.clone());
                state.packs_file = Some(filename);
                state.packs_sha256 = Some(actual_sha);
                updated_packs = true;
            } else if revoked_changed {
                if let Some(eng) = engine {
                    if let Some(fname) = state.packs_file.as_deref() {
                        let target_path = paths.dicts_dir.join(safe_basename(fname));
                        if target_path.is_file() {
                            eng.reload_packs_bundle(&target_path, &manifest_revoked)
                                .map_err(OtaError::EngineRejected)?;
                        }
                    }
                }
                updated_packs = true;
            }
        }
    } else if state.packs_file.is_some() || state.packs_version.is_some() {
        if let Some(eng) = engine {
            eng.clear_packs_bundle();
        }
        if let Some(prev) = state.packs_file.take() {
            let _ = std::fs::remove_file(paths.dicts_dir.join(safe_basename(&prev)));
        }
        state.packs_version = None;
        state.packs_sha256 = None;
        updated_packs = true;
    }

    if !manifest_revoked.is_empty() {
        if let Some(eng) = engine {
            let mut cfg = eng.get_config();
            let orig_len = cfg.enabled_packs.len();
            for slug in &manifest_revoked {
                let _ = eng.purge_pack_learning(slug);
            }
            cfg.enabled_packs
                .retain(|s| !manifest_revoked.iter().any(|r| r == s));
            if cfg.enabled_packs.len() != orig_len {
                if let Ok(json) = serde_json::to_string(&cfg) {
                    let _ = eng.update_config_json(&json);
                }
            }
        }
    }
    state.revoked_packs = manifest_revoked;

    let desired_model = manifest
        .converter_v2
        .as_ref()
        .filter(|c| !c.version.is_empty())
        .or_else(|| manifest.converter.as_ref().filter(|c| !c.version.is_empty()))
        .or_else(|| manifest.reranker.as_ref().filter(|r| !r.version.is_empty()));
    if let Some(rr) = desired_model {
        let needs_install = match compare_version(&rr.version, state.reranker_version.as_deref()) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal => state
                .reranker_file
                .as_deref()
                .map(|f| !paths.models_dir.join(safe_basename(f)).is_file())
                .unwrap_or(true),
            std::cmp::Ordering::Less => false,
        };
        if needs_install {
            let asset_url = resolve_manifest_asset_url(manifest_url, &rr.url)?;
            let dl = fetcher.get_with_headers(&asset_url, MAX_RERANKER_BYTES, None)?;
            if dl.status != 200 {
                return Err(OtaError::HttpStatus(dl.status));
            }
            if dl.body.len() < 16 || &dl.body[..4] != b"GGUF" {
                return Err(OtaError::InvalidArchive("missing GGUF magic".to_string()));
            }
            let actual_sha = sha256_hex(&dl.body);
            if !actual_sha.eq_ignore_ascii_case(&rr.sha256) {
                return Err(OtaError::ChecksumMismatch {
                    expected: rr.sha256.to_lowercase(),
                    actual: actual_sha,
                });
            }
            let filename = format!(
                "reranker-{}-{}.gguf",
                safe_basename(&rr.version),
                &actual_sha[..8]
            );
            let target_path = paths.models_dir.join(&filename);
            atomic_write(&target_path, &dl.body)
                .map_err(|e| OtaError::EngineRejected(format!("write reranker: {e}")))?;
            // Best-effort mirror to active_reranker.gguf for fresh YaimeEngine::new instances.
            let _ = atomic_write(&paths.active_reranker_path(), &dl.body);
            if let Some(eng) = engine {
                if eng.get_config().neural_reranker_enabled && !eng.load_reranker(&target_path) {
                    return Err(OtaError::EngineRejected("load_reranker failed".to_string()));
                }
            }
            state.reranker_version = Some(rr.version.clone());
            state.reranker_file = Some(filename);
            state.reranker_sha256 = Some(actual_sha);
            updated_reranker = true;
        }
    }

    if let Some(etag) = resp.etag {
        state.manifest_etag = Some(etag);
    }
    state.last_checked_at = Some(yaime_dict::user_store::now_unix_secs().to_string());
    state.save(paths).map_err(OtaError::EngineRejected)?;
    cleanup_stale_files(paths, &state);
    paths.bump_reload_stamp();

    let summary = if updated_base || updated_overlay || updated_packs || updated_reranker {
        format!(
            "更新完了 (base: {}, overlay: {}, packs: {}, AI: {})",
            state.base_version.as_deref().unwrap_or("bundled"),
            state.overlay_version.as_deref().unwrap_or("none"),
            state.packs_version.as_deref().unwrap_or("none"),
            state.reranker_version.as_deref().unwrap_or("none")
        )
    } else {
        "最新の辞書・AIモデルを使用中です".to_string()
    };

    Ok(DictSyncOutcome {
        updated_base,
        updated_overlay,
        updated_packs,
        updated_reranker,
        summary,
    })
}

/// Checks `/updates/windows/latest.json` using the dedicated embedded app-update Ed25519 key (fail-closed).
pub fn check_windows_app_update(
    fetcher: &dyn HttpFetcher,
    paths: &WinPaths,
    update_url: &str,
    current_version: &str,
    current_build: u64,
) -> Result<AppUpdateCheckResult, OtaError> {
    check_windows_app_update_with_keys(
        fetcher,
        paths,
        update_url,
        current_version,
        current_build,
        EMBEDDED_APP_UPDATE_PUBLIC_KEY_B64,
    )
}

/// Checks a v2 Ed25519-signed Windows app-update manifest against `public_key_b64`.
pub fn check_windows_app_update_with_keys(
    fetcher: &dyn HttpFetcher,
    paths: &WinPaths,
    update_url: &str,
    current_version: &str,
    current_build: u64,
    public_key_b64: &str,
) -> Result<AppUpdateCheckResult, OtaError> {
    let expected_host = extract_https_host(update_url)
        .ok_or_else(|| OtaError::InvalidUrl(update_url.to_string()))?;
    let resp = fetcher.get_with_headers(update_url, MAX_MANIFEST_BYTES, None)?;
    if resp.status != 200 {
        return Err(OtaError::HttpStatus(resp.status));
    }

    // Fail-closed: verify dedicated app-update Ed25519 signature before parsing JSON.
    verify_manifest_signature(&resp.body, resp.signature.as_deref(), public_key_b64)?;

    let manifest: WindowsAppUpdateManifest = serde_json::from_slice(&resp.body)
        .map_err(|e| OtaError::InvalidArchive(format!("app update json: {e}")))?;

    if manifest.schema_version != 2 {
        return Err(OtaError::InvalidArchive(format!(
            "unsupported schema_version {}",
            manifest.schema_version
        )));
    }
    if manifest.kind != "app-update" {
        return Err(OtaError::InvalidArchive(format!(
            "unexpected manifest kind {}",
            manifest.kind
        )));
    }
    if manifest.platform != "windows" {
        return Err(OtaError::InvalidArchive(format!(
            "unexpected manifest platform {}",
            manifest.platform
        )));
    }

    let exp_secs = parse_rfc3339_utc_secs(&manifest.expires_at)
        .ok_or_else(|| OtaError::ManifestExpired(manifest.expires_at.clone()))?;
    let now_secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if now_secs > exp_secs {
        return Err(OtaError::ManifestExpired(manifest.expires_at.clone()));
    }

    if manifest.seq < 1 {
        return Err(OtaError::RollbackRejected {
            remote_seq: manifest.seq,
            current_seq: 1,
        });
    }
    let mut state = AppUpdateState::load(paths);
    if manifest.seq < state.last_manifest_seq {
        return Err(OtaError::RollbackRejected {
            remote_seq: manifest.seq,
            current_seq: state.last_manifest_seq,
        });
    }

    let remote_build = manifest.build.unwrap_or(0);
    let update_available = is_remote_app_newer(
        &manifest.version,
        remote_build,
        current_version,
        current_build,
    )
    .ok_or_else(|| OtaError::InvalidArchive(format!("invalid version: {}", manifest.version)))?;

    let (raw_url, sha256, bytes) = if let Some(exe) = manifest.artifacts.as_ref().and_then(|a| a.exe.as_ref()) {
        (exe.url.clone(), exe.sha256.trim().to_lowercase(), exe.bytes)
    } else {
        let u = manifest
            .installer_url
            .clone()
            .filter(|u| !u.is_empty())
            .unwrap_or_else(|| manifest.download_url.clone());
        let s = manifest.sha256.clone().unwrap_or_default().trim().to_lowercase();
        (u, s, 0)
    };

    if !is_valid_sha256_hex(&sha256) {
        return Err(OtaError::InvalidArchive("missing or invalid 64-hex sha256".to_string()));
    }
    if bytes == 0 || bytes as usize > MAX_INSTALLER_BYTES {
        return Err(OtaError::InvalidArchive(format!("invalid installer bytes: {bytes}")));
    }

    let dl_url = resolve_manifest_asset_url(update_url, &raw_url)?;
    if !is_pinned_https_url(&dl_url, expected_host, "/downloads/windows/") {
        return Err(OtaError::InvalidUrl(format!("unpinned installer URL: {dl_url}")));
    }

    if manifest.seq > state.last_manifest_seq {
        state.last_manifest_seq = manifest.seq;
        state.save(paths);
    }

    Ok(AppUpdateCheckResult {
        current_version: current_version.to_string(),
        latest_version: manifest.version,
        latest_build: remote_build,
        update_available,
        download_url: dl_url,
        sha256,
        bytes,
        requires_relogin: manifest.requires_relogin.unwrap_or(false),
        release_notes: manifest.release_notes.unwrap_or_default(),
    })
}

/// Downloads the Windows installer into a fresh random subdir under `dest_dir`,
/// re-opens it read-only with `FILE_SHARE_READ` (no write/delete sharing on Windows),
/// verifies exact byte count and SHA-256 through THAT handle, and returns the locked guard.
pub fn download_verified_installer(
    fetcher: &dyn HttpFetcher,
    url: &str,
    expected_host: &str,
    expected_sha256: &str,
    expected_bytes: u64,
    dest_dir: &std::path::Path,
) -> Result<VerifiedInstaller, OtaError> {
    if !is_pinned_https_url(url, expected_host, "/downloads/windows/") {
        return Err(OtaError::InvalidUrl(url.to_string()));
    }
    if !is_valid_sha256_hex(expected_sha256) {
        return Err(OtaError::InvalidArchive("mandatory 64-hex sha256 missing".to_string()));
    }
    if expected_bytes == 0 || expected_bytes as usize > MAX_INSTALLER_BYTES {
        return Err(OtaError::InvalidArchive(format!("invalid expected_bytes: {expected_bytes}")));
    }

    let max_bytes = expected_bytes as usize;
    let resp = fetcher.get_with_headers(url, max_bytes, None)?;
    if resp.status != 200 {
        return Err(OtaError::HttpStatus(resp.status));
    }
    if resp.body.len() as u64 != expected_bytes {
        return Err(OtaError::InvalidArchive(format!(
            "size mismatch: expected {expected_bytes}, got {}",
            resp.body.len()
        )));
    }

    let nonce = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let run_dir = dest_dir.join(format!("upd-{}-{nonce}", std::process::id()));
    fs::create_dir_all(&run_dir).map_err(|e| OtaError::EngineRejected(format!("mkdir: {e}")))?;

    let path = run_dir.join("YAIME-setup.exe");
    if let Err(e) = atomic_write(&path, &resp.body) {
        let _ = fs::remove_dir_all(&run_dir);
        return Err(OtaError::EngineRejected(format!("write installer: {e}")));
    }

    // Re-open with FILE_SHARE_READ only on Windows so nobody can write/delete after hashing.
    let mut opts = fs::OpenOptions::new();
    opts.read(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        const FILE_SHARE_READ: u32 = 0x0000_0001;
        opts.share_mode(FILE_SHARE_READ);
    }
    let mut lock_file = match opts.open(&path) {
        Ok(f) => f,
        Err(e) => {
            let _ = fs::remove_dir_all(&run_dir);
            return Err(OtaError::EngineRejected(format!("lock installer: {e}")));
        }
    };

    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        match lock_file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                total += n as u64;
                hasher.update(&buf[..n]);
            }
            Err(e) => {
                drop(lock_file);
                let _ = fs::remove_dir_all(&run_dir);
                return Err(OtaError::EngineRejected(format!("hash installer: {e}")));
            }
        }
    }
    let digest = hasher.finalize();
    let mut actual_hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(&mut actual_hex, "{b:02x}");
    }
    if total != expected_bytes {
        drop(lock_file);
        let _ = fs::remove_dir_all(&run_dir);
        return Err(OtaError::InvalidArchive(format!(
            "locked size mismatch: expected {expected_bytes}, got {total}"
        )));
    }
    if !actual_hex.eq_ignore_ascii_case(expected_sha256) {
        drop(lock_file);
        let _ = fs::remove_dir_all(&run_dir);
        return Err(OtaError::ChecksumMismatch {
            expected: expected_sha256.to_lowercase(),
            actual: actual_hex,
        });
    }

    Ok(VerifiedInstaller {
        path,
        dir: run_dir,
        lock_file: Some(lock_file),
    })
}

fn decompress_gzip_limited(gz: &[u8], max_out: usize) -> Result<Vec<u8>, OtaError> {
    let mut decoder = GzDecoder::new(gz);
    let mut out = Vec::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = decoder
            .read(&mut buf)
            .map_err(|e| OtaError::InvalidArchive(format!("gzip decode: {e}")))?;
        if n == 0 {
            break;
        }
        if out.len() + n > max_out {
            return Err(OtaError::TooLarge);
        }
        out.extend_from_slice(&buf[..n]);
    }
    Ok(out)
}

fn cleanup_stale_files(paths: &WinPaths, state: &ActiveDictCacheState) {
    let mut keep_dicts = HashSet::new();
    if let Some(ref f) = state.base_file {
        keep_dicts.insert(safe_basename(f));
    }
    if let Some(ref f) = state.overlay_file {
        keep_dicts.insert(safe_basename(f));
    }
    if let Some(ref f) = state.packs_file {
        keep_dicts.insert(safe_basename(f));
    }
    if let Ok(entries) = fs::read_dir(&paths.dicts_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if !keep_dicts.contains(&name)
                && (name.starts_with("base-")
                    || name.starts_with("overlay-")
                    || name.starts_with("packs-"))
            {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    let keep_rr = state.reranker_file.as_deref().map(safe_basename);
    if let Ok(entries) = fs::read_dir(&paths.models_dir) {
        for entry in entries.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if name == "active_reranker.gguf" || keep_rr.as_deref() == Some(name.as_str()) {
                continue;
            }
            if name.starts_with("reranker-") {
                let _ = fs::remove_file(entry.path());
            }
        }
    }
}

#[cfg(windows)]
pub mod winhttp {
    use super::{HttpFetcher, HttpResponse, OtaError};
    use std::ffi::c_void;
    use std::ptr;
    use windows::core::{PCWSTR, PWSTR};
    use windows::Win32::Foundation::ERROR_INSUFFICIENT_BUFFER;
    use windows::Win32::Networking::WinHttp::{
        WinHttpCloseHandle, WinHttpConnect, WinHttpCrackUrl, WinHttpOpen, WinHttpOpenRequest,
        WinHttpQueryDataAvailable, WinHttpQueryHeaders, WinHttpReadData, WinHttpReceiveResponse,
        WinHttpSendRequest, WinHttpSetOption, WinHttpSetTimeouts, URL_COMPONENTS,
        WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY, WINHTTP_FLAG_REFRESH, WINHTTP_FLAG_SECURE,
        WINHTTP_OPEN_REQUEST_FLAGS, WINHTTP_OPTION_REDIRECT_POLICY,
        WINHTTP_OPTION_REDIRECT_POLICY_NEVER, WINHTTP_QUERY_CUSTOM, WINHTTP_QUERY_ETAG,
        WINHTTP_QUERY_FLAG_NUMBER, WINHTTP_QUERY_STATUS_CODE,
    };

    /// Pure Win32 `WinHttp` HTTPS client (zero OpenSSL/C-runtime crypto deps).
    pub struct WinHttpFetcher;

    struct HandleGuard(*mut c_void);
    impl Drop for HandleGuard {
        fn drop(&mut self) {
            if !self.0.is_null() {
                unsafe {
                    let _ = WinHttpCloseHandle(self.0);
                }
            }
        }
    }

    fn to_wide_nul(s: &str) -> Vec<u16> {
        s.encode_utf16().chain(std::iter::once(0)).collect()
    }

    impl HttpFetcher for WinHttpFetcher {
        fn get_with_headers(
            &self,
            url: &str,
            max_bytes: usize,
            if_none_match: Option<&str>,
        ) -> Result<HttpResponse, OtaError> {
            if !url.starts_with("https://") {
                return Err(OtaError::InvalidUrl(format!("https required: {url}")));
            }
            let url_u16: Vec<u16> = url.encode_utf16().collect();
            let mut host_buf = vec![0u16; 256];
            let mut path_buf = vec![0u16; 2048];
            let mut comps = URL_COMPONENTS {
                dwStructSize: std::mem::size_of::<URL_COMPONENTS>() as u32,
                lpszHostName: PWSTR(host_buf.as_mut_ptr()),
                dwHostNameLength: host_buf.len() as u32,
                lpszUrlPath: PWSTR(path_buf.as_mut_ptr()),
                dwUrlPathLength: path_buf.len() as u32,
                ..Default::default()
            };
            unsafe {
                WinHttpCrackUrl(&url_u16, 0, &mut comps)
                    .map_err(|e| OtaError::InvalidUrl(format!("{url}: {e}")))?;
            }
            let host_len = comps.dwHostNameLength as usize;
            let mut host_w = host_buf[..host_len].to_vec();
            host_w.push(0);

            let path_len = comps.dwUrlPathLength as usize;
            let mut path_w = path_buf[..path_len].to_vec();
            if path_w.is_empty() {
                path_w.push(b'/' as u16);
            }
            path_w.push(0);

            let ua = to_wide_nul(concat!("YAIME-Windows/", env!("CARGO_PKG_VERSION")));
            let session_h = unsafe {
                WinHttpOpen(
                    PCWSTR(ua.as_ptr()),
                    WINHTTP_ACCESS_TYPE_AUTOMATIC_PROXY,
                    PCWSTR::null(),
                    PCWSTR::null(),
                    0,
                )
            };
            if session_h.is_null() {
                return Err(OtaError::Network("WinHttpOpen failed".to_string()));
            }
            let _session = HandleGuard(session_h);
            unsafe {
                let _ = WinHttpSetTimeouts(session_h, 10_000, 10_000, 30_000, 60_000);
            }

            let conn_h =
                unsafe { WinHttpConnect(session_h, PCWSTR(host_w.as_ptr()), comps.nPort, 0) };
            if conn_h.is_null() {
                return Err(OtaError::Network("WinHttpConnect failed".to_string()));
            }
            let _conn = HandleGuard(conn_h);

            let verb = to_wide_nul("GET");
            let flags = WINHTTP_FLAG_REFRESH
                | if url.starts_with("https://") {
                    WINHTTP_FLAG_SECURE
                } else {
                    WINHTTP_OPEN_REQUEST_FLAGS(0)
                };
            let req_h = unsafe {
                WinHttpOpenRequest(
                    conn_h,
                    PCWSTR(verb.as_ptr()),
                    PCWSTR(path_w.as_ptr()),
                    PCWSTR::null(),
                    PCWSTR::null(),
                    ptr::null(),
                    flags,
                )
            };
            if req_h.is_null() {
                return Err(OtaError::Network("WinHttpOpenRequest failed".to_string()));
            }
            let _req = HandleGuard(req_h);
            unsafe {
                let policy: u32 = WINHTTP_OPTION_REDIRECT_POLICY_NEVER;
                let _ = WinHttpSetOption(
                    Some(req_h),
                    WINHTTP_OPTION_REDIRECT_POLICY,
                    Some(&policy.to_ne_bytes()),
                );
            }

            let extra_headers: Option<Vec<u16>> = if_none_match.map(|tag| {
                format!("If-None-Match: {tag}\r\n")
                    .encode_utf16()
                    .collect()
            });
            unsafe {
                WinHttpSendRequest(req_h, extra_headers.as_deref(), None, 0, 0, 0)
                    .map_err(|e| OtaError::Network(format!("WinHttpSendRequest: {e}")))?;
                WinHttpReceiveResponse(req_h, ptr::null_mut())
                    .map_err(|e| OtaError::Network(format!("WinHttpReceiveResponse: {e}")))?;
            }

            let mut status_code: u32 = 0;
            let mut status_sz = std::mem::size_of::<u32>() as u32;
            unsafe {
                WinHttpQueryHeaders(
                    req_h,
                    WINHTTP_QUERY_STATUS_CODE | WINHTTP_QUERY_FLAG_NUMBER,
                    PCWSTR::null(),
                    Some(&mut status_code as *mut u32 as *mut c_void),
                    &mut status_sz,
                    ptr::null_mut(),
                )
                .map_err(|e| OtaError::Network(format!("WinHttpQueryHeaders status: {e}")))?;
            }

            let sig = query_string_header(req_h, Some("X-YAIME-Signature"), WINHTTP_QUERY_CUSTOM);
            let etag = query_string_header(req_h, None, WINHTTP_QUERY_ETAG);

            if status_code == 304 {
                return Ok(HttpResponse {
                    status: 304,
                    body: Vec::new(),
                    signature: sig,
                    etag,
                });
            }

            let mut body = Vec::new();
            loop {
                let mut avail: u32 = 0;
                unsafe {
                    WinHttpQueryDataAvailable(req_h, &mut avail)
                        .map_err(|e| OtaError::Network(format!("WinHttpQueryDataAvailable: {e}")))?;
                }
                if avail == 0 {
                    break;
                }
                if body.len() + (avail as usize) > max_bytes {
                    return Err(OtaError::TooLarge);
                }
                let mut chunk = vec![0u8; avail as usize];
                let mut read_len: u32 = 0;
                unsafe {
                    WinHttpReadData(
                        req_h,
                        chunk.as_mut_ptr() as *mut c_void,
                        avail,
                        &mut read_len,
                    )
                    .map_err(|e| OtaError::Network(format!("WinHttpReadData: {e}")))?;
                }
                if read_len == 0 {
                    break;
                }
                body.extend_from_slice(&chunk[..read_len as usize]);
            }

            Ok(HttpResponse {
                status: status_code as u16,
                body,
                signature: sig,
                etag,
            })
        }
    }

    fn query_string_header(
        req_h: *mut c_void,
        custom_name: Option<&str>,
        query_flag: u32,
    ) -> Option<String> {
        let name_w = custom_name.map(to_wide_nul);
        let name_ptr = name_w
            .as_ref()
            .map(|v| PCWSTR(v.as_ptr()))
            .unwrap_or(PCWSTR::null());
        let mut needed: u32 = 0;
        let first = unsafe {
            WinHttpQueryHeaders(
                req_h,
                query_flag,
                name_ptr,
                None,
                &mut needed,
                ptr::null_mut(),
            )
        };
        if first.is_ok() || needed == 0 {
            return None;
        }
        let err = unsafe { windows::Win32::Foundation::GetLastError() };
        if err != ERROR_INSUFFICIENT_BUFFER {
            return None;
        }
        let mut buf = vec![0u16; (needed as usize / 2) + 1];
        unsafe {
            WinHttpQueryHeaders(
                req_h,
                query_flag,
                name_ptr,
                Some(buf.as_mut_ptr() as *mut c_void),
                &mut needed,
                ptr::null_mut(),
            )
            .ok()?;
        }
        let chars = (needed as usize) / 2;
        let text = String::from_utf16_lossy(&buf[..chars.min(buf.len())])
            .trim_end_matches('\0')
            .trim()
            .to_string();
        (!text.is_empty()).then_some(text)
    }
}
