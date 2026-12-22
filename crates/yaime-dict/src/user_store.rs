use std::collections::{BTreeSet, HashMap, HashSet};
use std::env;
use std::fmt::Write as FmtWrite;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

static ATOMIC_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);

const MAX_LEARNING_RECORDS: usize = 5000;
const MAX_USER_DICT_IMPORT_ROWS: usize = 50_000;

#[cfg(unix)]
fn set_private_dir_perms(dir: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
}

#[cfg(not(unix))]
fn set_private_dir_perms(_dir: &Path) {}

#[cfg(unix)]
fn set_private_file_perms(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn set_private_file_perms(_path: &Path) {}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UserDictEntry {
    pub surface: String,
    pub note: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LanguageOverride {
    English,
    Japanese,
}

#[derive(Debug, Clone)]
pub struct LearningRecord {
    pub surface: String,
    pub frequency: u32,
    pub last_ts: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LearningSummaryRow {
    pub reading: String,
    pub surface: String,
    pub contexts: Vec<String>,
    pub frequency: u32,
    pub last_ts: u64,
}

#[derive(Debug, Clone, Default)]
pub struct UserStoreDirtySnapshot {
    pub learning_rows: Option<Vec<(String, String, u32, u64)>>,
    pub override_rows: Option<Vec<(String, LanguageOverride)>>,
}

pub fn default_platform_data_dir() -> Option<PathBuf> {
    if cfg!(target_os = "windows") {
        env::var_os("LOCALAPPDATA")
            .or_else(|| env::var_os("APPDATA"))
            .map(|p| PathBuf::from(p).join("YAIME"))
    } else if cfg!(target_os = "macos") {
        env::var_os("HOME").map(|h| {
            PathBuf::from(h)
                .join("Library")
                .join("Application Support")
                .join("YAIME")
        })
    } else {
        env::var_os("XDG_DATA_HOME")
            .map(|p| PathBuf::from(p).join("yaime"))
            .or_else(|| {
                env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share").join("yaime"))
            })
    }
}

pub fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn atomic_write(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
        set_private_dir_perms(parent);
    }
    let file_name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("data");
    let seq = ATOMIC_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{}.tmp.{}.{}", file_name, process::id(), seq);
    let tmp_path = path.with_file_name(tmp_name);
    {
        let mut opts = OpenOptions::new();
        opts.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut file = opts.open(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
    }
    set_private_file_perms(&tmp_path);
    fs::rename(&tmp_path, path)?;
    set_private_file_perms(path);
    Ok(())
}

pub struct UserStore {
    user_dict: HashMap<String, Vec<UserDictEntry>>,
    learning: HashMap<String, Vec<LearningRecord>>,
    pair_bi_readings: HashSet<String>,
    pair_rb_readings: HashSet<String>,
    lang_overrides: HashMap<String, LanguageOverride>,
    dirty_learning: bool,
    dirty_overrides: bool,
}

impl Default for UserStore {
    fn default() -> Self {
        Self::new()
    }
}

impl UserStore {
    pub fn new() -> Self {
        Self {
            user_dict: HashMap::new(),
            learning: HashMap::new(),
            pair_bi_readings: HashSet::new(),
            pair_rb_readings: HashSet::new(),
            lang_overrides: HashMap::new(),
            dirty_learning: false,
            dirty_overrides: false,
        }
    }

    fn index_learning_key(&mut self, key: &str) {
        if let Some(rest) = key.strip_prefix("bi:") {
            if let Some((_, rhs)) = rest.split_once('|') {
                if !rhs.is_empty() {
                    self.pair_bi_readings.insert(rhs.to_string());
                }
            }
        } else if let Some(rest) = key.strip_prefix("rb:") {
            if let Some((lhs, _)) = rest.split_once('|') {
                if !lhs.is_empty() {
                    self.pair_rb_readings.insert(lhs.to_string());
                }
            }
        }
    }

    fn rebuild_pair_index(&mut self) {
        self.pair_bi_readings.clear();
        self.pair_rb_readings.clear();
        let keys: Vec<String> = self.learning.keys().cloned().collect();
        for k in keys {
            self.index_learning_key(&k);
        }
    }

    pub fn load_from_dir(dir: &Path) -> Self {
        let mut store = Self::new();
        let _ = fs::create_dir_all(dir);
        set_private_dir_perms(dir);

        let user_dict_path = dir.join("user_dict.tsv");
        if !user_dict_path.exists() {
            let starter = "# YAIME ユーザー辞書 (読み<TAB>表記<TAB>コメント)\nやいめ\tYAIME\t自作IME\n";
            let _ = atomic_write(&user_dict_path, starter.as_bytes());
        } else {
            set_private_file_perms(&user_dict_path);
        }
        if let Ok(text) = fs::read_to_string(&user_dict_path) {
            store.parse_user_dict(&text);
        }

        let learning_path = dir.join("learning.tsv");
        if learning_path.exists() {
            set_private_file_perms(&learning_path);
        }
        if let Ok(text) = fs::read_to_string(&learning_path) {
            store.parse_learning(&text);
        }

        let overrides_path = dir.join("lang_overrides.tsv");
        if overrides_path.exists() {
            set_private_file_perms(&overrides_path);
        }
        if let Ok(text) = fs::read_to_string(&overrides_path) {
            store.parse_overrides(&text);
        }

        store
    }

    pub fn parse_user_dict(&mut self, text: &str) {
        self.user_dict.clear();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut cols = trimmed.split('\t');
            if let (Some(reading), Some(surface)) = (cols.next(), cols.next()) {
                let r = reading.trim();
                let s = surface.trim();
                if r.is_empty() || s.is_empty() {
                    continue;
                }
                let note = cols
                    .next()
                    .map(|n| n.trim().to_string())
                    .filter(|n| !n.is_empty());
                self.user_dict
                    .entry(r.to_string())
                    .or_default()
                    .push(UserDictEntry {
                        surface: s.to_string(),
                        note,
                    });
            }
        }
    }

    fn parse_learning(&mut self, text: &str) {
        self.learning.clear();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut cols = trimmed.split('\t');
            if let (Some(r), Some(s), Some(freq_s), Some(ts_s)) =
                (cols.next(), cols.next(), cols.next(), cols.next())
            {
                if let (Ok(frequency), Ok(last_ts)) = (freq_s.parse::<u32>(), ts_s.parse::<u64>()) {
                    self.learning
                        .entry(r.to_string())
                        .or_default()
                        .push(LearningRecord {
                            surface: s.to_string(),
                            frequency,
                            last_ts,
                        });
                }
            }
        }
        self.rebuild_pair_index();
    }

    fn parse_overrides(&mut self, text: &str) {
        self.lang_overrides.clear();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let mut cols = trimmed.split('\t');
            if let (Some(tok), Some(tag)) = (cols.next(), cols.next()) {
                let key = tok.trim().to_ascii_lowercase();
                if key.len() < 2 {
                    continue;
                }
                match tag.trim() {
                    "EN" => {
                        self.lang_overrides.insert(key, LanguageOverride::English);
                    }
                    "JA" => {
                        self.lang_overrides.insert(key, LanguageOverride::Japanese);
                    }
                    _ => {}
                }
            }
        }
    }

    pub fn reload_user_dict(&mut self, dir: &Path) {
        if let Ok(text) = fs::read_to_string(dir.join("user_dict.tsv")) {
            self.parse_user_dict(&text);
        }
    }

    pub fn lookup_user_dict(&self, reading: &str) -> &[UserDictEntry] {
        self.user_dict
            .get(reading)
            .map(|v| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn has_user_dict(&self) -> bool {
        !self.user_dict.is_empty()
    }

    pub fn add_user_entry(&mut self, reading: &str, surface: &str, note: Option<String>) {
        let r = reading.trim().replace(['\t', '\r', '\n'], "");
        let s = surface.trim().replace(['\t', '\r', '\n'], "");
        if r.is_empty() || s.is_empty() {
            return;
        }
        let clean_note = note
            .map(|n| n.trim().replace(['\t', '\r', '\n'], " "))
            .filter(|n| !n.is_empty());
        let list = self.user_dict.entry(r).or_default();
        if let Some(existing) = list.iter_mut().find(|e| e.surface == s) {
            existing.note = clean_note;
        } else {
            list.push(UserDictEntry {
                surface: s,
                note: clean_note,
            });
        }
    }

    pub fn add_and_save_user_entry(
        &mut self,
        reading: &str,
        surface: &str,
        note: Option<&str>,
        dir: Option<&Path>,
    ) -> Result<(), String> {
        let r = reading.trim().replace(['\t', '\r', '\n'], "");
        let s = surface.trim().replace(['\t', '\r', '\n'], "");
        if r.is_empty() || s.is_empty() {
            return Err("reading and surface must not be empty".to_string());
        }
        self.add_user_entry(&r, &s, note.map(str::to_string));
        if let Some(d) = dir {
            self.save_user_dict(d).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    pub fn remove_and_save_user_entry(
        &mut self,
        reading: &str,
        surface: &str,
        dir: Option<&Path>,
    ) -> Result<bool, String> {
        let r = reading.trim();
        let s = surface.trim();
        let mut removed = false;
        if let Some(list) = self.user_dict.get_mut(r) {
            let before = list.len();
            list.retain(|e| e.surface != s);
            removed = list.len() != before;
            if list.is_empty() {
                self.user_dict.remove(r);
            }
        }
        if removed {
            if let Some(d) = dir {
                self.save_user_dict(d).map_err(|e| e.to_string())?;
            }
        }
        Ok(removed)
    }

    pub fn update_and_save_user_entry(
        &mut self,
        old_reading: &str,
        old_surface: &str,
        new_reading: &str,
        new_surface: &str,
        new_note: Option<&str>,
        dir: Option<&Path>,
    ) -> Result<bool, String> {
        let nr = new_reading.trim().replace(['\t', '\r', '\n'], "");
        let ns = new_surface.trim().replace(['\t', '\r', '\n'], "");
        if nr.is_empty() || ns.is_empty() {
            return Err("reading and surface must not be empty".to_string());
        }
        let or_trimmed = old_reading.trim();
        let os_trimmed = old_surface.trim();
        let mut removed = false;
        if let Some(list) = self.user_dict.get_mut(or_trimmed) {
            let before = list.len();
            list.retain(|e| e.surface != os_trimmed);
            removed = list.len() != before;
            if list.is_empty() {
                self.user_dict.remove(or_trimmed);
            }
        }
        if !removed {
            return Ok(false);
        }
        self.add_user_entry(&nr, &ns, new_note.map(str::to_string));
        if let Some(d) = dir {
            self.save_user_dict(d).map_err(|e| e.to_string())?;
        }
        Ok(true)
    }

    pub fn list_user_dict_rows(&self) -> Vec<(String, String, Option<String>)> {
        let mut rows = Vec::new();
        for (reading, entries) in &self.user_dict {
            for e in entries {
                rows.push((reading.clone(), e.surface.clone(), e.note.clone()));
            }
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        rows
    }

    fn import_entry_tuple(&mut self, reading: &str, surface: &str, note: Option<&str>) -> bool {
        let r = reading.trim().replace(['\t', '\r', '\n'], "");
        let s = surface.trim().replace(['\t', '\r', '\n'], "");
        if r.is_empty() || s.is_empty() {
            return false;
        }
        let existed = self
            .user_dict
            .get(&r)
            .map(|list| list.iter().any(|e| e.surface == s))
            .unwrap_or(false);
        self.add_user_entry(&r, &s, note.map(str::to_string));
        !existed
    }

    /// Imports YAIME, Google Japanese Input, ATOK, or Apple TSV / CSV / JSON / XML-plist user dictionaries.
    pub fn import_user_dict_tsv(&mut self, text: &str, dir: Option<&Path>) -> Result<usize, String> {
        let clean = text.trim_start_matches('\u{FEFF}').trim();
        if clean.is_empty() {
            return Ok(0);
        }

        let imported = if clean.starts_with('[') || clean.starts_with('{') {
            self.import_user_dict_json(clean)?
        } else if clean.contains("<plist") && clean.contains("<dict>") {
            self.import_user_dict_plist(clean)
        } else {
            self.import_user_dict_delimited(text)
        };

        if imported > 0 {
            if let Some(d) = dir {
                self.save_user_dict(d).map_err(|e| e.to_string())?;
            }
        }
        Ok(imported)
    }

    fn import_user_dict_json(&mut self, clean: &str) -> Result<usize, String> {
        let val: serde_json::Value = serde_json::from_str(clean)
            .map_err(|e| format!("invalid JSON user dictionary: {}", e))?;
        let items = match &val {
            serde_json::Value::Array(arr) => arr.as_slice(),
            serde_json::Value::Object(map) => {
                if let Some(serde_json::Value::Array(arr)) = map.get("entries") {
                    arr.as_slice()
                } else if let Some(serde_json::Value::Array(arr)) = map.get("ja_entries") {
                    arr.as_slice()
                } else {
                    return Err("JSON must be an array or object with 'entries' / 'ja_entries'".to_string());
                }
            }
            _ => return Err("JSON root must be array or object".to_string()),
        };

        let mut imported = 0usize;
        for item in items {
            if imported >= MAX_USER_DICT_IMPORT_ROWS {
                break;
            }
            let Some(obj) = item.as_object() else {
                continue;
            };
            let reading = obj
                .get("reading")
                .or_else(|| obj.get("shortcut"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let surface = obj
                .get("surface")
                .or_else(|| obj.get("phrase"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let note = obj
                .get("note")
                .or_else(|| obj.get("comment"))
                .and_then(|v| v.as_str());
            if self.import_entry_tuple(reading, surface, note) {
                imported += 1;
            }
        }
        Ok(imported)
    }

    fn import_user_dict_plist(&mut self, clean: &str) -> usize {
        let mut imported = 0usize;
        let mut rest = clean;
        while let Some(d_start) = rest.find("<dict>") {
            let after_open = &rest[d_start + "<dict>".len()..];
            let Some(d_end) = after_open.find("</dict>") else {
                break;
            };
            let block = &after_open[..d_end];
            rest = &after_open[d_end + "</dict>".len()..];

            let mut shortcut: Option<String> = None;
            let mut phrase: Option<String> = None;
            let mut scan = block;
            while let Some(k_open) = scan.find("<key>") {
                let after_k = &scan[k_open + "<key>".len()..];
                let Some(k_close) = after_k.find("</key>") else {
                    break;
                };
                let key_name = unescape_xml_entities(after_k[..k_close].trim());
                let after_key = &after_k[k_close + "</key>".len()..];
                let trimmed_after = after_key.trim_start();
                if let Some(after_str_open) = trimmed_after.strip_prefix("<string>") {
                    if let Some(s_close) = after_str_open.find("</string>") {
                        let val = unescape_xml_entities(after_str_open[..s_close].trim());
                        if key_name == "shortcut" {
                            shortcut = Some(val);
                        } else if key_name == "phrase" {
                            phrase = Some(val);
                        }
                        scan = &after_str_open[s_close + "</string>".len()..];
                        continue;
                    }
                }
                scan = after_key;
            }
            if let (Some(r), Some(s)) = (shortcut, phrase) {
                if imported < MAX_USER_DICT_IMPORT_ROWS && self.import_entry_tuple(&r, &s, None) {
                    imported += 1;
                }
            }
        }
        imported
    }

    fn import_user_dict_delimited(&mut self, text: &str) -> usize {
        let mut imported = 0usize;
        for line in text.lines() {
            if imported >= MAX_USER_DICT_IMPORT_ROWS {
                break;
            }
            let trimmed = line.trim_matches(|c| c == '\r' || c == '\n' || c == '\u{FEFF}');
            if trimmed.trim().is_empty()
                || trimmed.trim_start().starts_with('#')
                || trimmed.trim_start().starts_with('!')
            {
                continue;
            }
            if trimmed.contains('\t') {
                let cols: Vec<&str> = trimmed.split('\t').collect();
                if cols.len() < 2 {
                    continue;
                }
                let r = cols[0].trim();
                let s = cols[1].trim();
                if r.is_empty() || s.is_empty() {
                    continue;
                }
                // Google / MS-IME TSV places POS in column 3 and comment in column 4.
                let note = if cols.len() >= 3 {
                    let c2 = cols[2].trim();
                    let looks_like_pos_tag = c2.starts_with("名詞")
                        || c2.starts_with("動詞")
                        || c2.starts_with("形容詞")
                        || c2.starts_with("副詞")
                        || c2.starts_with("感動詞")
                        || c2.starts_with("固有名詞")
                        || c2.starts_with("人名")
                        || c2.starts_with("地名")
                        || c2.starts_with("短縮")
                        || c2.starts_with("顔文字")
                        || c2.starts_with("記号");
                    if looks_like_pos_tag {
                        cols.get(3).map(|x| x.trim()).filter(|x| !x.is_empty())
                    } else if !c2.is_empty() {
                        Some(c2)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if self.import_entry_tuple(r, s, note) {
                    imported += 1;
                }
            } else if trimmed.contains(',') {
                let cols = parse_csv_line(trimmed);
                if cols.len() < 2 {
                    continue;
                }
                let c0 = cols[0].trim();
                let c1 = cols[1].trim();
                let c0_lower = c0.to_ascii_lowercase();
                let c1_lower = c1.to_ascii_lowercase();
                let is_header = (matches!(c0_lower.as_str(), "reading" | "shortcut")
                    || matches!(c0, "よみ" | "読み"))
                    && (matches!(c1_lower.as_str(), "surface" | "phrase" | "word")
                        || matches!(c1, "表記" | "単語"));
                if is_header {
                    continue;
                }
                let note = cols.get(2).map(|x| x.trim()).filter(|x| !x.is_empty());
                if self.import_entry_tuple(c0, c1, note) {
                    imported += 1;
                }
            }
        }
        imported
    }

    pub fn save_user_dict(&self, dir: &Path) -> std::io::Result<()> {
        let mut lines = vec!["# YAIME ユーザー辞書 (読み<TAB>表記<TAB>コメント)".to_string()];
        for (reading, surface, note) in self.list_user_dict_rows() {
            if let Some(n) = note {
                lines.push(format!("{}\t{}\t{}", reading, surface, n));
            } else {
                lines.push(format!("{}\t{}", reading, surface));
            }
        }
        atomic_write(&dir.join("user_dict.tsv"), (lines.join("\n") + "\n").as_bytes())
    }

    pub fn clear_learning_in_memory(&mut self) {
        self.learning.clear();
        self.pair_bi_readings.clear();
        self.pair_rb_readings.clear();
        self.lang_overrides.clear();
        self.dirty_learning = false;
        self.dirty_overrides = false;
    }

    pub fn remove_learning_files(dir: &Path) -> std::io::Result<()> {
        for name in ["learning.tsv", "lang_overrides.tsv"] {
            let p = dir.join(name);
            if p.exists() {
                fs::remove_file(p)?;
            }
        }
        Ok(())
    }

    pub fn clear_learning(&mut self, dir: Option<&Path>) -> std::io::Result<()> {
        self.clear_learning_in_memory();
        if let Some(d) = dir {
            Self::remove_learning_files(d)?;
        }
        Ok(())
    }

    pub fn list_learning_rows(&self) -> Vec<LearningSummaryRow> {
        #[derive(Default)]
        struct Acc {
            plain_freq: Option<u32>,
            max_ctx_freq: u32,
            last_ts: u64,
            contexts: BTreeSet<String>,
        }
        let mut agg: HashMap<(String, String), Acc> = HashMap::new();
        for (raw_key, records) in &self.learning {
            let (base_reading, ctx_tag): (&str, Option<String>) =
                if let Some(rest) = raw_key.strip_prefix("bi:") {
                    if let Some((prev, r)) = rest.split_once('|') {
                        (r, Some(format!("前: {}", prev)))
                    } else {
                        continue;
                    }
                } else if let Some(rest) = raw_key.strip_prefix("rb:") {
                    if let Some((r, next)) = rest.split_once('|') {
                        (r, Some(format!("後: {}", next)))
                    } else {
                        continue;
                    }
                } else if let Some(solo_r) = raw_key.strip_prefix("solo:") {
                    (solo_r, Some("単体".to_string()))
                } else {
                    (raw_key.as_str(), None)
                };
            if base_reading.is_empty() {
                continue;
            }
            for rec in records {
                let entry = agg
                    .entry((base_reading.to_string(), rec.surface.clone()))
                    .or_default();
                entry.last_ts = entry.last_ts.max(rec.last_ts);
                if let Some(ref tag) = ctx_tag {
                    entry.max_ctx_freq = entry.max_ctx_freq.max(rec.frequency);
                    entry.contexts.insert(tag.clone());
                } else {
                    entry.plain_freq = Some(
                        entry
                            .plain_freq
                            .map(|f| f.max(rec.frequency))
                            .unwrap_or(rec.frequency),
                    );
                }
            }
        }

        let mut rows: Vec<LearningSummaryRow> = agg
            .into_iter()
            .map(|((reading, surface), acc)| LearningSummaryRow {
                reading,
                surface,
                contexts: acc.contexts.into_iter().take(6).collect(),
                frequency: acc.plain_freq.unwrap_or(acc.max_ctx_freq),
                last_ts: acc.last_ts,
            })
            .collect();
        rows.sort_by(|a, b| {
            b.last_ts
                .cmp(&a.last_ts)
                .then_with(|| b.frequency.cmp(&a.frequency))
                .then_with(|| a.reading.cmp(&b.reading))
                .then_with(|| a.surface.cmp(&b.surface))
        });
        rows
    }

    fn remove_learning_pairs_inner(
        &mut self,
        pairs: &[(&str, &str)],
        dir: Option<&Path>,
    ) -> Result<usize, String> {
        if pairs.is_empty() {
            return Ok(0);
        }
        let mut removed_count = 0usize;
        for (reading, surface) in pairs {
            let r = reading.trim();
            let s = surface.trim();
            if r.is_empty() || s.is_empty() {
                continue;
            }
            for (key, records) in &mut self.learning {
                let matches_key = key == r
                    || key
                        .strip_prefix("bi:")
                        .and_then(|rest| rest.split_once('|'))
                        .map(|(_, rhs)| rhs == r)
                        .unwrap_or(false)
                    || key
                        .strip_prefix("rb:")
                        .and_then(|rest| rest.split_once('|'))
                        .map(|(lhs, _)| lhs == r)
                        .unwrap_or(false)
                    || key.strip_prefix("solo:") == Some(r);
                if matches_key {
                    let before = records.len();
                    records.retain(|rec| rec.surface != s);
                    removed_count += before - records.len();
                }
            }
        }
        if removed_count > 0 {
            self.learning.retain(|_, v| !v.is_empty());
            self.rebuild_pair_index();
            self.dirty_learning = true;
            if let Some(d) = dir {
                self.save_if_dirty(d).map_err(|e| e.to_string())?;
            }
        }
        Ok(removed_count)
    }

    pub fn remove_and_save_learning_entry(
        &mut self,
        reading: &str,
        surface: &str,
        dir: Option<&Path>,
    ) -> Result<bool, String> {
        let removed = self.remove_learning_pairs_inner(&[(reading, surface)], dir)?;
        Ok(removed > 0)
    }

    pub fn purge_learning_pairs(
        &mut self,
        pairs: &[(String, String)],
        dir: Option<&Path>,
    ) -> Result<usize, String> {
        let borrowed: Vec<(&str, &str)> = pairs
            .iter()
            .map(|(r, s)| (r.as_str(), s.as_str()))
            .collect();
        self.remove_learning_pairs_inner(&borrowed, dir)
    }

    pub fn record_commit(&mut self, reading: &str, surface: &str) {
        self.record_commit_at(reading, surface, now_unix_secs());
    }

    pub fn record_commit_at(&mut self, reading: &str, surface: &str, ts: u64) {
        let clean = surface.trim();
        let max_len = if reading.starts_with("bi:")
            || reading.starts_with("rb:")
            || reading.starts_with("solo:")
        {
            64
        } else {
            40
        };
        if reading.is_empty() || clean.is_empty() || reading.chars().count() > max_len {
            return;
        }
        let list = self.learning.entry(reading.to_string()).or_default();
        if let Some(existing) = list.iter_mut().find(|r| r.surface == clean) {
            existing.frequency = existing.frequency.saturating_add(1);
            existing.last_ts = existing.last_ts.max(ts);
        } else {
            list.push(LearningRecord {
                surface: clean.to_string(),
                frequency: 1,
                last_ts: ts,
            });
        }
        self.dirty_learning = true;
        self.index_learning_key(reading);
    }

    pub fn record_contextual_commit(
        &mut self,
        prev_surface: &str,
        reading: &str,
        surface: &str,
        next_surface: &str,
    ) {
        self.record_contextual_commit_at(
            prev_surface,
            reading,
            surface,
            next_surface,
            now_unix_secs(),
        );
    }

    pub fn record_contextual_commit_at(
        &mut self,
        prev_surface: &str,
        reading: &str,
        surface: &str,
        next_surface: &str,
        ts: u64,
    ) {
        let clean = surface.trim();
        if reading.is_empty() || clean.is_empty() {
            return;
        }
        self.record_commit_at(reading, clean, ts);

        let prev_clean = sanitize_context_part(prev_surface);
        if !prev_clean.is_empty() {
            let key = format!("bi:{}|{}", prev_clean, reading);
            self.record_commit_at(&key, clean, ts);
        }

        let next_clean = sanitize_context_part(next_surface);
        if !next_clean.is_empty() {
            let key = format!("rb:{}|{}", reading, next_clean);
            self.record_commit_at(&key, clean, ts);
        }
        if prev_clean.is_empty() && next_clean.is_empty() {
            let solo_key = format!("solo:{}", reading);
            self.record_commit_at(&solo_key, clean, ts);
        }
    }

    pub fn record_lang_override(&mut self, token: &str, mode: LanguageOverride) {
        let key = token.trim().to_ascii_lowercase();
        if key.len() >= 2 {
            self.lang_overrides.insert(key, mode);
            self.dirty_overrides = true;
        }
    }

    pub fn get_lang_override(&self, token: &str) -> Option<LanguageOverride> {
        let key = token.trim().to_ascii_lowercase();
        self.lang_overrides.get(&key).copied()
    }

    /// Time-decayed learning score (7-day half-life) preventing a single mis-commit
    /// from overriding long-established choices.
    pub fn learning_score_at(&self, reading: &str, surface: &str, now_ts: u64) -> f64 {
        let Some(records) = self.learning.get(reading) else {
            return 0.0;
        };
        let Some(rec) = records.iter().find(|r| r.surface == surface) else {
            return 0.0;
        };
        Self::score_record(rec, now_ts)
    }

    pub fn ranked_learned_surfaces(&self, reading: &str) -> Vec<(String, f64)> {
        self.ranked_learned_surfaces_at(reading, now_unix_secs())
    }

    pub fn ranked_learned_surfaces_at(&self, reading: &str, now_ts: u64) -> Vec<(String, f64)> {
        let Some(records) = self.learning.get(reading) else {
            return Vec::new();
        };
        let mut out: Vec<(String, f64)> = records
            .iter()
            .map(|r| (r.surface.clone(), Self::score_record(r, now_ts)))
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    pub fn learning_cost_bonus(&self, reading: &str, surface: &str) -> i32 {
        if self.learning.is_empty() || !self.learning.contains_key(reading) {
            return 0;
        }
        let score = self.learning_score_at(reading, surface, now_unix_secs());
        if score <= 0.0 {
            0
        } else {
            ((score.ln_1p() * 550.0).min(1400.0)) as i32
        }
    }

    /// Standalone single-clause learning bonus (only applied when a clause spans
    /// the entire composition buffer, so selecting standalone 「きのう」→「昨日」
    /// wins next time without affecting multi-clause 「き能」 etc.).
    pub fn solo_learning_cost_bonus(&self, reading: &str, surface: &str) -> i32 {
        let trimmed = surface.trim();
        if self.learning.is_empty() || reading.is_empty() || trimmed.is_empty() {
            return 0;
        }
        let solo_key = format!("solo:{}", reading);
        let score = self.learning_score_at(&solo_key, trimmed, now_unix_secs());
        if score <= 0.0 {
            0
        } else {
            ((score.ln_1p() * 1900.0).min(3600.0)) as i32
        }
    }

    pub fn pair_learning_cost_bonus(
        &self,
        prev_surface: &str,
        prev_reading: &str,
        curr_reading: &str,
        curr_surface: &str,
    ) -> i32 {
        if self.pair_bi_readings.is_empty() && self.pair_rb_readings.is_empty() {
            return 0;
        }
        self.pair_learning_cost_bonus_at(
            prev_surface,
            prev_reading,
            curr_reading,
            curr_surface,
            now_unix_secs(),
        )
    }

    pub fn pair_learning_cost_bonus_at(
        &self,
        prev_surface: &str,
        prev_reading: &str,
        curr_reading: &str,
        curr_surface: &str,
        now_ts: u64,
    ) -> i32 {
        let has_bi = !self.pair_bi_readings.is_empty() && self.pair_bi_readings.contains(curr_reading);
        let has_rb = !self.pair_rb_readings.is_empty() && self.pair_rb_readings.contains(prev_reading);
        if !has_bi && !has_rb {
            return 0;
        }

        let prev_clean = sanitize_context_part(prev_surface);
        let curr_clean = sanitize_context_part(curr_surface);
        let mut total = 0i32;

        if has_bi {
            let curr_trimmed = curr_surface.trim();
            if !prev_clean.is_empty() && !curr_reading.is_empty() && !curr_trimmed.is_empty() {
                let bi_key = format!("bi:{}|{}", prev_clean, curr_reading);
                let s = self.learning_score_at(&bi_key, curr_trimmed, now_ts);
                if s > 0.0 {
                    total += (s.ln_1p() * 1750.0).min(3400.0) as i32;
                }
            }
        }

        if has_rb {
            let prev_trimmed = prev_surface.trim();
            if !prev_reading.is_empty() && !prev_trimmed.is_empty() && !curr_clean.is_empty() {
                let rb_key = format!("rb:{}|{}", prev_reading, curr_clean);
                let s = self.learning_score_at(&rb_key, prev_trimmed, now_ts);
                if s > 0.0 {
                    total += (s.ln_1p() * 1750.0).min(3400.0) as i32;
                }
            }
        }

        total.min(3800)
    }

    fn score_record(rec: &LearningRecord, now_ts: u64) -> f64 {
        let age_hours = now_ts.saturating_sub(rec.last_ts) as f64 / 3600.0;
        let decayed = (rec.frequency as f64) * 0.5_f64.powf(age_hours / 168.0);
        // Very small recency tie-breaker (<= 0.05)
        let recency = 0.05 / (1.0 + age_hours / 24.0);
        decayed + recency
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty_learning || self.dirty_overrides
    }

    fn prune_learning_if_needed(&mut self, now_ts: u64) {
        let total: usize = self.learning.values().map(Vec::len).sum();
        if total <= MAX_LEARNING_RECORDS {
            return;
        }
        let mut flat: Vec<(String, LearningRecord, f64)> = Vec::with_capacity(total);
        for (reading, records) in self.learning.drain() {
            for rec in records {
                let s = Self::score_record(&rec, now_ts);
                flat.push((reading.clone(), rec, s));
            }
        }
        flat.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap_or(std::cmp::Ordering::Equal));
        flat.truncate(MAX_LEARNING_RECORDS);
        for (reading, rec, _) in flat {
            self.learning.entry(reading).or_default().push(rec);
        }
    }

    pub fn take_dirty_snapshot(&mut self) -> UserStoreDirtySnapshot {
        let mut snap = UserStoreDirtySnapshot::default();
        if self.dirty_learning {
            self.prune_learning_if_needed(now_unix_secs());
            let total: usize = self.learning.values().map(Vec::len).sum();
            let mut rows = Vec::with_capacity(total);
            for (reading, records) in &self.learning {
                for rec in records {
                    rows.push((
                        reading.clone(),
                        rec.surface.clone(),
                        rec.frequency,
                        rec.last_ts,
                    ));
                }
            }
            snap.learning_rows = Some(rows);
            self.dirty_learning = false;
        }
        if self.dirty_overrides {
            let rows = self
                .lang_overrides
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect();
            snap.override_rows = Some(rows);
            self.dirty_overrides = false;
        }
        snap
    }

    pub fn mark_dirty_from_snapshot(&mut self, snap: &UserStoreDirtySnapshot) {
        if snap.learning_rows.is_some() {
            self.dirty_learning = true;
        }
        if snap.override_rows.is_some() {
            self.dirty_overrides = true;
        }
    }

    pub fn write_snapshot(dir: &Path, snap: &UserStoreDirtySnapshot) -> std::io::Result<()> {
        if let Some(ref rows) = snap.learning_rows {
            let mut refs: Vec<&(String, String, u32, u64)> = rows.iter().collect();
            refs.sort_unstable();
            let mut buf = String::with_capacity(refs.len() * 32);
            for (idx, (reading, surface, freq, ts)) in refs.iter().enumerate() {
                if idx > 0 {
                    buf.push('\n');
                }
                let _ = write!(buf, "{}\t{}\t{}\t{}", reading, surface, freq, ts);
            }
            atomic_write(&dir.join("learning.tsv"), buf.as_bytes())?;
        }
        if let Some(ref rows) = snap.override_rows {
            let mut refs: Vec<(&str, &str)> = rows
                .iter()
                .map(|(k, v)| {
                    let tag = match v {
                        LanguageOverride::English => "EN",
                        LanguageOverride::Japanese => "JA",
                    };
                    (k.as_str(), tag)
                })
                .collect();
            refs.sort_unstable();
            let mut buf = String::with_capacity(refs.len() * 16);
            for (idx, (k, tag)) in refs.iter().enumerate() {
                if idx > 0 {
                    buf.push('\n');
                }
                let _ = write!(buf, "{}\t{}", k, tag);
            }
            atomic_write(&dir.join("lang_overrides.tsv"), buf.as_bytes())?;
        }
        Ok(())
    }

    pub fn save_if_dirty(&mut self, dir: &Path) -> std::io::Result<()> {
        let snap = self.take_dirty_snapshot();
        if let Err(err) = Self::write_snapshot(dir, &snap) {
            self.mark_dirty_from_snapshot(&snap);
            return Err(err);
        }
        Ok(())
    }
}

fn sanitize_context_part(s: &str) -> String {
    s.trim()
        .chars()
        .filter(|&c| !matches!(c, '\t' | '\r' | '\n' | '|'))
        .take(16)
        .collect()
}

fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut chars = line.chars().peekable();
    let mut in_quotes = false;
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    current.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                current.push(ch);
            }
        } else if ch == '"' && current.trim().is_empty() {
            current.clear();
            in_quotes = true;
        } else if ch == ',' {
            fields.push(current.trim().to_string());
            current.clear();
        } else {
            current.push(ch);
        }
    }
    fields.push(current.trim().to_string());
    fields
}

fn unescape_xml_entities(s: &str) -> String {
    s.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_time_decayed_learning_prevents_single_typo_hijack() {
        let mut store = UserStore::new();
        let now = 1_700_000_000_u64;
        // User committed "変換" 20 times 1 day ago
        for _ in 0..20 {
            store.record_commit_at("へんかん", "変換", now - 86_400);
        }
        // User accidentally committed "返還" once just now
        store.record_commit_at("へんかん", "返還", now);

        let ranked = store.ranked_learned_surfaces_at("へんかん", now);
        assert_eq!(ranked[0].0, "変換");
        assert!(ranked[0].1 > ranked[1].1);
    }

    #[test]
    fn test_atomic_save_and_reload() {
        let tmp = env::temp_dir().join(format!("yaime_user_store_test_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);
        {
            let mut store = UserStore::load_from_dir(&tmp);
            store.record_commit("にほんご", "日本語");
            store.record_lang_override("github", LanguageOverride::English);
            assert!(store.is_dirty());
            store.save_if_dirty(&tmp).expect("atomic save");
            assert!(!store.is_dirty());
        }
        let mut reloaded = UserStore::load_from_dir(&tmp);
        assert_eq!(
            reloaded.get_lang_override("GitHub"),
            Some(LanguageOverride::English)
        );
        assert_eq!(reloaded.ranked_learned_surfaces("にほんご")[0].0, "日本語");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(tmp.join("learning.tsv"))
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Test TSV import (Google IME + Apple style) and removal + clear
        let count = reloaded
            .import_user_dict_tsv(
                "# comment\nぎっとはぶ\tGitHub\t名詞\t開発\nやふ\tYAF\tツール\n",
                Some(&tmp),
            )
            .expect("import tsv");
        assert_eq!(count, 2);
        assert_eq!(reloaded.lookup_user_dict("ぎっとはぶ")[0].surface, "GitHub");
        assert_eq!(
            reloaded.lookup_user_dict("ぎっとはぶ")[0].note.as_deref(),
            Some("開発")
        );
        assert!(reloaded
            .remove_and_save_user_entry("やふ", "YAF", Some(&tmp))
            .unwrap());
        assert!(reloaded.lookup_user_dict("やふ").is_empty());

        reloaded.clear_learning(Some(&tmp)).unwrap();
        assert!(reloaded.ranked_learned_surfaces("にほんご").is_empty());
        assert!(reloaded.get_lang_override("GitHub").is_none());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_contextual_pair_learning_and_persistence() {
        let tmp = env::temp_dir().join(format!("yaime_ctx_learn_test_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let now = now_unix_secs();
        {
            let mut store = UserStore::load_from_dir(&tmp);
            // Teach "きのう" -> "昨日" specifically followed by "は", NOT before "を"
            store.record_contextual_commit_at("", "きのう", "昨日", "は", now);
            // Teach "こうえん" -> "公演" with neighbors "音楽" and "を"
            store.record_contextual_commit_at("音楽", "こうえん", "公演", "を", now);
            store.save_if_dirty(&tmp).expect("save contextual learning");
        }

        let reloaded = UserStore::load_from_dir(&tmp);
        // Single selection unigram bonus stays capped gently (well under 600)
        let uni = reloaded.learning_cost_bonus("こうえん", "公演");
        assert!(uni > 0 && uni <= 550, "unigram bonus too high: {}", uni);

        // Matching contextual neighbor gets strong transition bonus (> 1200)
        let match_left = reloaded.pair_learning_cost_bonus("音楽", "おんがく", "こうえん", "公演");
        let match_right = reloaded.pair_learning_cost_bonus("公演", "こうえん", "を", "を");
        assert!(match_left >= 1200, "expected strong left pair bonus, got {}", match_left);
        assert!(match_right >= 1200, "expected strong right pair bonus, got {}", match_right);

        // Unrelated context gets zero pair bonus
        assert_eq!(reloaded.pair_learning_cost_bonus("公園", "こうえん", "で", "で"), 0);
        assert_eq!(reloaded.pair_learning_cost_bonus("昨日", "きのう", "を", "を"), 0);
        assert!(reloaded.pair_learning_cost_bonus("昨日", "きのう", "は", "は") >= 1200);

        // Standalone commit records `solo:` bonus without polluting contextual pairs
        {
            let mut store = UserStore::load_from_dir(&tmp);
            store.record_contextual_commit_at("", "きのう", "昨日", "", now);
            store.save_if_dirty(&tmp).expect("save solo learning");
        }
        let reloaded_solo = UserStore::load_from_dir(&tmp);
        let solo_bonus = reloaded_solo.solo_learning_cost_bonus("きのう", "昨日");
        assert!(
            solo_bonus >= 1200,
            "expected strong solo learning bonus, got {}",
            solo_bonus
        );
        assert_eq!(reloaded_solo.solo_learning_cost_bonus("きのう", "機能"), 0);
        assert_eq!(
            reloaded_solo.pair_learning_cost_bonus("機能", "きのう", "を", "を"),
            0
        );

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_update_multiformat_import_and_single_learning_removal() {
        let tmp = env::temp_dir().join(format!("yaime_user_dict_edit_test_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);

        let mut store = UserStore::load_from_dir(&tmp);
        store
            .add_and_save_user_entry("てすと", "テスト", Some("old"), Some(&tmp))
            .unwrap();
        assert!(store
            .update_and_save_user_entry("てすと", "テスト", "てすと2", "TestTwo", Some("updated"), Some(&tmp))
            .unwrap());
        assert!(store.lookup_user_dict("てすと").is_empty());
        assert_eq!(store.lookup_user_dict("てすと2")[0].surface, "TestTwo");
        assert_eq!(
            store.lookup_user_dict("てすと2")[0].note.as_deref(),
            Some("updated")
        );

        // Non-existent update returns false cleanly
        assert!(!store
            .update_and_save_user_entry("なし", "無し", "あり", "有り", None, Some(&tmp))
            .unwrap());

        // CSV import (with header + quoted commas)
        let csv_count = store
            .import_user_dict_tsv(
                "reading,surface,note\nしーえすぶい,\"CSV, 単語\",メモ\n",
                Some(&tmp),
            )
            .unwrap();
        assert_eq!(csv_count, 1);
        assert_eq!(store.lookup_user_dict("しーえすぶい")[0].surface, "CSV, 単語");

        // JSON import
        let json_count = store
            .import_user_dict_tsv(
                r#"[{"reading":"じぇいそん","surface":"JSON単語","note":"api"}]"#,
                Some(&tmp),
            )
            .unwrap();
        assert_eq!(json_count, 1);
        assert_eq!(store.lookup_user_dict("じぇいそん")[0].surface, "JSON単語");

        // Apple XML .plist import
        let plist_count = store
            .import_user_dict_tsv(
                r#"<?xml version="1.0" encoding="UTF-8"?>
<plist version="1.0"><array>
<dict><key>phrase</key><string>R&amp;D</string><key>shortcut</key><string>あーるあんどでぃ</string></dict>
</array></plist>"#,
                Some(&tmp),
            )
            .unwrap();
        assert_eq!(plist_count, 1);
        assert_eq!(store.lookup_user_dict("あーるあんどでぃ")[0].surface, "R&D");

        // Contextual learning aggregation & single-entry deletion (bi: + rb: + plain)
        let now = now_unix_secs();
        store.record_contextual_commit_at("に", "なった", "夏田", "", now);
        store.record_contextual_commit_at("", "へんかん", "変換", "を", now - 10);
        store.save_if_dirty(&tmp).unwrap();

        let rows = store.list_learning_rows();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].reading, "なった");
        assert_eq!(rows[0].surface, "夏田");
        assert_eq!(rows[0].frequency, 1);
        assert_eq!(rows[0].contexts, vec!["前: に".to_string()]);

        assert!(store
            .remove_and_save_learning_entry("なった", "夏田", Some(&tmp))
            .unwrap());
        let reloaded = UserStore::load_from_dir(&tmp);
        assert!(reloaded.ranked_learned_surfaces("なった").is_empty());
        assert_eq!(
            reloaded.pair_learning_cost_bonus("に", "に", "なった", "夏田"),
            0
        );
        assert_eq!(reloaded.ranked_learned_surfaces("へんかん")[0].0, "変換");

        let _ = fs::remove_dir_all(&tmp);
    }
}
