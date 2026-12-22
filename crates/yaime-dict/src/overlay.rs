use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::format::{
    EN_FLAG_CODE_TOKEN, EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_PROPER_CASED,
    EN_FLAG_UPPER_ONLY,
};
use crate::packs::{PackBundle, MAX_ENABLED_PACKS};
use crate::reader::{EnEntry, JaCorrection, JaEntry};

const MAX_OVERLAY_BYTES: usize = 16 * 1024 * 1024;
const MAX_OVERLAY_TOTAL_ENTRIES: usize = 10_000;
const MAX_JA_PER_READING: usize = 8;

fn is_forbidden_char(c: char) -> bool {
    c.is_control()
        || matches!(c, '\u{200B}'..='\u{200F}' | '\u{2060}' | '\u{FEFF}')
        || matches!(c, '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}')
        || matches!(c, '\u{FE00}'..='\u{FE0F}' | '\u{E0100}'..='\u{E01EF}')
        || ('\u{0300}'..='\u{036F}').contains(&c)
        || matches!(
            c,
            '\u{E000}'..='\u{F8FF}' | '\u{F0000}'..='\u{FFFFD}' | '\u{100000}'..='\u{10FFFD}'
        )
}

fn contains_url_scheme(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("javascript:")
        || lower.contains("file://")
        || lower.contains("data:")
}

fn is_safe_text(s: &str) -> bool {
    !s.chars().any(is_forbidden_char) && !contains_url_scheme(s)
}

fn is_hiragana_or_choon(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| ('\u{3041}'..='\u{3094}').contains(&c) || c == 'ー')
}

fn default_ja_cost() -> i16 {
    3500
}

fn default_en_cost() -> i16 {
    2600
}

fn default_true() -> bool {
    true
}

fn default_corr_reason() -> String {
    "読み補正".to_string()
}

#[derive(Debug, Clone, Deserialize)]
struct OverlayFileRaw {
    schema_version: u32,
    version: String,
    #[serde(default)]
    ja_entries: Vec<OverlayJaInput>,
    #[serde(default)]
    en_entries: Vec<OverlayEnInput>,
    #[serde(default)]
    ja_corrections: Vec<OverlayJaCorrInput>,
}

#[derive(Debug, Clone, Deserialize)]
struct OverlayJaInput {
    reading: String,
    surface: String,
    #[serde(default = "default_ja_cost")]
    cost: i16,
    #[serde(default)]
    lid: Option<u16>,
    #[serde(default)]
    rid: Option<u16>,
}

#[derive(Debug, Clone, Deserialize)]
struct OverlayEnInput {
    key: String,
    surface: String,
    #[serde(default = "default_en_cost")]
    cost: i16,
    #[serde(default = "default_true")]
    dev_glossary: bool,
    #[serde(default)]
    proper_cased: bool,
    #[serde(default)]
    common_tier35: bool,
    #[serde(default)]
    upper_only: bool,
    #[serde(default)]
    code_token: bool,
}

#[derive(Debug, Clone, Deserialize)]
struct OverlayJaCorrInput {
    wrong_reading: String,
    right_reading: String,
    #[serde(default)]
    surface: String,
    #[serde(default = "default_corr_reason")]
    reason: String,
    #[serde(default = "default_true")]
    strong: bool,
}

#[derive(Debug, Clone)]
pub struct OverlayDict {
    version: String,
    ja_sorted: Vec<(String, Vec<JaEntry>)>,
    ja_map: HashMap<String, usize>,
    en_sorted: Vec<(String, EnEntry)>,
    en_map: HashMap<String, usize>,
    ja_corr_sorted: Vec<(String, Vec<JaCorrection>)>,
    ja_corr_map: HashMap<String, usize>,
    pack_annotations: HashMap<String, String>,
    ja_entry_total: usize,
    en_entry_total: usize,
    ja_corr_total: usize,
}

impl OverlayDict {
    pub fn empty() -> Self {
        Self {
            version: String::new(),
            ja_sorted: Vec::new(),
            ja_map: HashMap::new(),
            en_sorted: Vec::new(),
            en_map: HashMap::new(),
            ja_corr_sorted: Vec::new(),
            ja_corr_map: HashMap::new(),
            pack_annotations: HashMap::new(),
            ja_entry_total: 0,
            en_entry_total: 0,
            ja_corr_total: 0,
        }
    }

    pub fn load_file(path: &Path, default_pos_noun: u16) -> Result<Self, String> {
        let meta = fs::metadata(path)
            .map_err(|e| format!("failed to stat overlay {:?}: {}", path, e))?;
        if meta.len() as usize > MAX_OVERLAY_BYTES {
            return Err(format!("overlay file exceeds {} bytes", MAX_OVERLAY_BYTES));
        }
        let bytes =
            fs::read(path).map_err(|e| format!("failed to read overlay {:?}: {}", path, e))?;
        Self::from_json_bytes(&bytes, default_pos_noun)
    }

    pub fn from_json_bytes(bytes: &[u8], default_pos_noun: u16) -> Result<Self, String> {
        if bytes.len() > MAX_OVERLAY_BYTES {
            return Err(format!("overlay payload exceeds {} bytes", MAX_OVERLAY_BYTES));
        }
        let raw: OverlayFileRaw = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid overlay JSON: {}", e))?;
        if raw.schema_version != 1 {
            return Err(format!(
                "unsupported overlay schema_version: {}",
                raw.schema_version
            ));
        }
        let version = raw.version.trim().to_string();
        if version.is_empty() || version.len() > 64 || !is_safe_text(&version) {
            return Err("overlay version must not be empty".to_string());
        }

        let total_count =
            raw.ja_entries.len() + raw.en_entries.len() + raw.ja_corrections.len();
        if total_count > MAX_OVERLAY_TOTAL_ENTRIES {
            return Err(format!(
                "overlay entry count {} exceeds limit {}",
                total_count, MAX_OVERLAY_TOTAL_ENTRIES
            ));
        }

        let mut invalid_count = 0usize;

        // Group JA entries by reading with strict bounds
        let mut ja_groups: HashMap<String, Vec<JaEntry>> = HashMap::new();
        for item in raw.ja_entries {
            let reading = item.reading.trim();
            let surface = item.surface.trim();
            let reading_len = reading.chars().count();
            let surface_len = surface.chars().count();
            if !(2..=10).contains(&reading_len)
                || !is_hiragana_or_choon(reading)
                || !(1..=32).contains(&surface_len)
                || !is_safe_text(surface)
                || !(1500..=10_000).contains(&item.cost)
            {
                invalid_count += 1;
                continue;
            }
            let lid = item.lid.unwrap_or(default_pos_noun);
            let rid = item.rid.unwrap_or(lid);
            let list = ja_groups.entry(reading.to_string()).or_default();
            if let Some(existing) = list
                .iter_mut()
                .find(|e| e.surface == surface && e.lid == lid && e.rid == rid)
            {
                if item.cost < existing.cost {
                    existing.cost = item.cost;
                }
            } else {
                list.push(JaEntry {
                    lid,
                    rid,
                    cost: item.cost,
                    surface: surface.to_string(),
                });
            }
        }

        let mut ja_sorted: Vec<(String, Vec<JaEntry>)> = ja_groups.into_iter().collect();
        ja_sorted.sort_by(|a, b| a.0.cmp(&b.0));
        let mut ja_entry_total = 0usize;
        let mut ja_map = HashMap::with_capacity(ja_sorted.len());
        for (idx, (k, v)) in ja_sorted.iter_mut().enumerate() {
            v.sort_by(|a, b| a.cost.cmp(&b.cost).then_with(|| a.surface.cmp(&b.surface)));
            if v.len() > MAX_JA_PER_READING {
                invalid_count += v.len() - MAX_JA_PER_READING;
                v.truncate(MAX_JA_PER_READING);
            }
            ja_entry_total += v.len();
            ja_map.insert(k.clone(), idx);
        }

        // Deduplicate EN entries by lowercase key with strict bounds
        let mut en_groups: HashMap<String, EnEntry> = HashMap::new();
        for item in raw.en_entries {
            let key = item.key.trim().to_ascii_lowercase();
            let surface = item.surface.trim();
            let surface_len = surface.chars().count();
            let key_ok = (2..=32).contains(&key.len())
                && key
                    .bytes()
                    .all(|b| b.is_ascii_graphic() && !b.is_ascii_uppercase())
                && !contains_url_scheme(&key);
            if !key_ok
                || !(1..=48).contains(&surface_len)
                || !is_safe_text(surface)
                || !(1500..=10_000).contains(&item.cost)
            {
                invalid_count += 1;
                continue;
            }
            let mut flags = 0u8;
            if item.proper_cased || surface != key {
                flags |= EN_FLAG_PROPER_CASED;
            }
            if item.dev_glossary {
                flags |= EN_FLAG_DEV_GLOSSARY;
            }
            if item.common_tier35 {
                flags |= EN_FLAG_COMMON_TIER35;
            }
            if item.upper_only {
                flags |= EN_FLAG_UPPER_ONLY;
            }
            if item.code_token {
                flags |= EN_FLAG_CODE_TOKEN;
            }
            let cand = EnEntry {
                key: key.clone(),
                surface: surface.to_string(),
                base_cost: item.cost,
                flags,
            };
            match en_groups.get(&key) {
                Some(prev) if prev.base_cost <= cand.base_cost => {}
                _ => {
                    en_groups.insert(key, cand);
                }
            }
        }
        let mut en_sorted: Vec<(String, EnEntry)> = en_groups.into_iter().collect();
        en_sorted.sort_by(|a, b| a.0.cmp(&b.0));
        let en_entry_total = en_sorted.len();
        let mut en_map = HashMap::with_capacity(en_sorted.len());
        for (idx, (k, _)) in en_sorted.iter().enumerate() {
            en_map.insert(k.clone(), idx);
        }

        // Group JA reading/orthography corrections with strict bounds
        let mut corr_groups: HashMap<String, Vec<JaCorrection>> = HashMap::new();
        for item in raw.ja_corrections {
            let wrong = item.wrong_reading.trim();
            let right = item.right_reading.trim();
            let surface = item.surface.trim();
            let reason = item.reason.trim();
            let wrong_len = wrong.chars().count();
            let right_len = right.chars().count();
            let surface_len = surface.chars().count();
            let reason_len = reason.chars().count();
            if !(3..=24).contains(&wrong_len)
                || !is_hiragana_or_choon(wrong)
                || !(3..=24).contains(&right_len)
                || !is_hiragana_or_choon(right)
                || wrong == right
                || surface_len > 32
                || !is_safe_text(surface)
                || !(1..=64).contains(&reason_len)
                || !is_safe_text(reason)
            {
                invalid_count += 1;
                continue;
            }
            corr_groups
                .entry(wrong.to_string())
                .or_default()
                .push(JaCorrection {
                    wrong_reading: wrong.to_string(),
                    right_reading: right.to_string(),
                    surface: surface.to_string(),
                    reason: reason.to_string(),
                    is_strong: item.strong,
                });
        }
        let mut ja_corr_sorted: Vec<(String, Vec<JaCorrection>)> = corr_groups.into_iter().collect();
        ja_corr_sorted.sort_by(|a, b| a.0.cmp(&b.0));
        let mut ja_corr_total = 0usize;
        let mut ja_corr_map = HashMap::with_capacity(ja_corr_sorted.len());
        for (idx, (k, v)) in ja_corr_sorted.iter().enumerate() {
            ja_corr_total += v.len();
            ja_corr_map.insert(k.clone(), idx);
        }

        if total_count > 0 && invalid_count * 20 > total_count {
            return Err(format!(
                "overlay validation failed: {}/{} invalid entries (>5%)",
                invalid_count, total_count
            ));
        }

        Ok(Self {
            version,
            ja_sorted,
            ja_map,
            en_sorted,
            en_map,
            ja_corr_sorted,
            ja_corr_map,
            pack_annotations: HashMap::new(),
            ja_entry_total,
            en_entry_total,
            ja_corr_total,
        })
    }

    pub fn merge_with_packs(
        official: Option<&OverlayDict>,
        bundle: &PackBundle,
        enabled_slugs: &[String],
        extra_revoked: &[String],
        default_pos_noun: u16,
        base_ja_min_cost: impl Fn(&str) -> Option<i16>,
        base_has_en_key: impl Fn(&str) -> bool,
    ) -> Self {
        let mut merged = official.cloned().unwrap_or_else(Self::empty);

        let revoked: HashSet<&str> = bundle
            .revoked
            .iter()
            .chain(extra_revoked.iter())
            .map(String::as_str)
            .collect();

        let mut active_slugs = Vec::new();
        for slug in enabled_slugs {
            if !revoked.contains(slug.as_str())
                && !active_slugs.contains(slug)
                && active_slugs.len() < MAX_ENABLED_PACKS
            {
                active_slugs.push(slug.clone());
            }
        }
        if active_slugs.is_empty() {
            return merged;
        }
        if merged.version.is_empty() {
            merged.version = format!("packs:{}", bundle.version);
        }

        let mut official_surfaces: HashSet<String> = HashSet::new();
        let mut ja_groups: HashMap<String, Vec<JaEntry>> = HashMap::new();
        for (k, v) in &merged.ja_sorted {
            for e in v {
                official_surfaces.insert(e.surface.clone());
            }
            ja_groups.insert(k.clone(), v.clone());
        }
        let mut en_groups: HashMap<String, EnEntry> = HashMap::new();
        for (k, v) in &merged.en_sorted {
            official_surfaces.insert(v.surface.clone());
            en_groups.insert(k.clone(), v.clone());
        }

        let mut pack_annotations = HashMap::new();

        for (pack_idx, slug) in active_slugs.iter().enumerate() {
            let Some(pack) = bundle.packs.iter().find(|p| &p.slug == slug) else {
                continue;
            };
            let ann = format!("パック: {}", pack.title);
            let tie_offset = ((pack_idx as i16).saturating_mul(10)).min(200);

            for e in &pack.ja {
                let floor_cost = base_ja_min_cost(&e.reading)
                    .map(|c| c.saturating_add(600))
                    .unwrap_or(3200)
                    .max(3200)
                    .saturating_add(tie_offset)
                    .min(10_000);
                let list = ja_groups.entry(e.reading.clone()).or_default();
                if list.iter().any(|x| x.surface == e.surface) {
                    continue;
                }
                list.push(JaEntry {
                    lid: default_pos_noun,
                    rid: default_pos_noun,
                    cost: floor_cost,
                    surface: e.surface.clone(),
                });
                if !official_surfaces.contains(&e.surface) {
                    pack_annotations
                        .entry(e.surface.clone())
                        .or_insert_with(|| ann.clone());
                }
            }

            for e in &pack.en {
                if base_has_en_key(&e.key) || en_groups.contains_key(&e.key) {
                    continue;
                }
                let cost = 2900i16.saturating_add(tie_offset).min(10_000);
                en_groups.insert(
                    e.key.clone(),
                    EnEntry {
                        key: e.key.clone(),
                        surface: e.surface.clone(),
                        base_cost: cost,
                        flags: EN_FLAG_PROPER_CASED,
                    },
                );
                if !official_surfaces.contains(&e.surface) {
                    pack_annotations
                        .entry(e.surface.clone())
                        .or_insert_with(|| ann.clone());
                }
            }
        }

        let mut ja_sorted: Vec<(String, Vec<JaEntry>)> = ja_groups.into_iter().collect();
        ja_sorted.sort_by(|a, b| a.0.cmp(&b.0));
        let mut ja_entry_total = 0usize;
        let mut ja_map = HashMap::with_capacity(ja_sorted.len());
        for (idx, (k, v)) in ja_sorted.iter_mut().enumerate() {
            v.sort_by(|a, b| a.cost.cmp(&b.cost).then_with(|| a.surface.cmp(&b.surface)));
            if v.len() > MAX_JA_PER_READING {
                v.truncate(MAX_JA_PER_READING);
            }
            ja_entry_total += v.len();
            ja_map.insert(k.clone(), idx);
        }

        let mut en_sorted: Vec<(String, EnEntry)> = en_groups.into_iter().collect();
        en_sorted.sort_by(|a, b| a.0.cmp(&b.0));
        let en_entry_total = en_sorted.len();
        let mut en_map = HashMap::with_capacity(en_sorted.len());
        for (idx, (k, _)) in en_sorted.iter().enumerate() {
            en_map.insert(k.clone(), idx);
        }

        merged.ja_sorted = ja_sorted;
        merged.ja_map = ja_map;
        merged.en_sorted = en_sorted;
        merged.en_map = en_map;
        merged.pack_annotations = pack_annotations;
        merged.ja_entry_total = ja_entry_total;
        merged.en_entry_total = en_entry_total;
        merged
    }

    pub fn pack_annotation(&self, surface: &str) -> Option<&str> {
        self.pack_annotations.get(surface).map(String::as_str)
    }

    pub fn clamp_pos(&self, is_content_pos: impl Fn(u16) -> bool, fallback_pos: u16) -> Self {
        let mut cloned = self.clone();
        for (_, list) in &mut cloned.ja_sorted {
            for entry in list {
                if !is_content_pos(entry.lid) {
                    entry.lid = fallback_pos;
                }
                if !is_content_pos(entry.rid) {
                    entry.rid = fallback_pos;
                }
            }
        }
        cloned
    }

    pub fn version(&self) -> &str {
        &self.version
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        (self.ja_entry_total, self.en_entry_total, self.ja_corr_total)
    }

    pub fn lookup_ja_exact(&self, kana: &str) -> &[JaEntry] {
        self.ja_map
            .get(kana)
            .and_then(|&idx| self.ja_sorted.get(idx))
            .map(|(_, v)| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn common_prefix_search_ja(&self, kana: &str, mut f: impl FnMut(usize, &[JaEntry])) {
        if kana.is_empty() || self.ja_sorted.is_empty() {
            return;
        }
        let kb = kana.as_bytes();
        let mut lo = 0usize;
        let mut hi = self.ja_sorted.len();
        for (byte_idx, _) in kana
            .char_indices()
            .skip(1)
            .chain(std::iter::once((kana.len(), '\0')))
        {
            let prefix = &kb[..byte_idx];
            lo += self.ja_sorted[lo..hi].partition_point(|(k, _)| k.as_bytes() < prefix);
            if lo >= hi {
                break;
            }
            if self.ja_sorted[lo].0.as_bytes() == prefix {
                f(byte_idx, &self.ja_sorted[lo].1);
            }
            hi = lo + self.ja_sorted[lo..hi].partition_point(|(k, _)| k.as_bytes().starts_with(prefix));
            if lo >= hi {
                break;
            }
        }
    }

    pub fn en_entries(&self) -> &[(String, EnEntry)] {
        &self.en_sorted
    }

    pub fn lookup_en_exact(&self, lower: &str) -> Option<&EnEntry> {
        self.en_map
            .get(lower)
            .and_then(|&idx| self.en_sorted.get(idx))
            .map(|(_, e)| e)
    }

    pub fn common_prefix_search_en(&self, lower: &str, mut f: impl FnMut(usize, EnEntry)) {
        if lower.is_empty() || self.en_sorted.is_empty() {
            return;
        }
        let kb = lower.as_bytes();
        let mut lo = 0usize;
        let mut hi = self.en_sorted.len();
        let max_len = kb.len().min(24);
        for end in 1..=max_len {
            let prefix = &kb[..end];
            lo += self.en_sorted[lo..hi].partition_point(|(k, _)| k.as_bytes() < prefix);
            if lo >= hi {
                break;
            }
            if self.en_sorted[lo].0.as_bytes() == prefix {
                f(end, self.en_sorted[lo].1.clone());
            }
            hi = lo + self.en_sorted[lo..hi].partition_point(|(k, _)| k.as_bytes().starts_with(prefix));
            if lo >= hi {
                break;
            }
        }
    }

    pub fn lookup_ja_corrections(&self, kana: &str) -> &[JaCorrection] {
        self.ja_corr_map
            .get(kana)
            .and_then(|&idx| self.ja_corr_sorted.get(idx))
            .map(|(_, v)| v.as_slice())
            .unwrap_or(&[])
    }

    pub fn common_prefix_search_ja_corrections(
        &self,
        kana: &str,
        mut f: impl FnMut(usize, JaCorrection),
    ) {
        if kana.is_empty() || self.ja_corr_sorted.is_empty() {
            return;
        }
        let kb = kana.as_bytes();
        let mut lo = 0usize;
        let mut hi = self.ja_corr_sorted.len();
        for (byte_idx, _) in kana
            .char_indices()
            .skip(1)
            .chain(std::iter::once((kana.len(), '\0')))
        {
            let prefix = &kb[..byte_idx];
            lo += self.ja_corr_sorted[lo..hi].partition_point(|(k, _)| k.as_bytes() < prefix);
            if lo >= hi {
                break;
            }
            if self.ja_corr_sorted[lo].0.as_bytes() == prefix {
                for corr in &self.ja_corr_sorted[lo].1 {
                    f(byte_idx, corr.clone());
                }
            }
            hi = lo + self.ja_corr_sorted[lo..hi]
                .partition_point(|(k, _)| k.as_bytes().starts_with(prefix));
            if lo >= hi {
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::builder::build_mini_test_dict;
    use crate::reader::Dictionary;

    #[test]
    fn test_overlay_validation_rejects_bad_schema_and_empty_version() {
        let bad_schema = br#"{"schema_version": 2, "version": "1.0"}"#;
        assert!(OverlayDict::from_json_bytes(bad_schema, 1).is_err());

        let empty_ver = br#"{"schema_version": 1, "version": "   "}"#;
        assert!(OverlayDict::from_json_bytes(empty_ver, 1).is_err());
    }

    #[test]
    fn test_overlay_lookup_prefix_and_base_augmentation() {
        let json = r#"{
            "schema_version": 1,
            "version": "2026.12.16-test",
            "ja_entries": [
                {"reading": "ぽすとほっぐ", "surface": "PostHog", "cost": 1800},
                {"reading": "やいめ", "surface": "YAIME", "cost": 1600}
            ],
            "en_entries": [
                {"key": "posthog", "surface": "PostHog", "cost": 1800, "dev_glossary": true, "proper_cased": true}
            ],
            "ja_corrections": [
                {"wrong_reading": "しゅみれーしょん", "right_reading": "しみゅれーしょん", "surface": "シミュレーション", "reason": "読み補正: しゅみ → しみゅ", "strong": true}
            ]
        }"#.as_bytes();

        let base = Dictionary::from_bytes(build_mini_test_dict()).expect("open mini dict");
        let ov = OverlayDict::from_json_bytes(json, base.header.pos_noun_general)
            .expect("parse overlay");
        assert_eq!(ov.version(), "2026.12.16-test");
        assert_eq!(ov.counts(), (2, 1, 1));

        let overlaid = base.with_overlay(Some(Arc::new(ov)));
        assert_eq!(overlaid.overlay_version(), Some("2026.12.16-test"));

        let ja = overlaid.lookup_ja_exact("ぽすとほっぐ");
        assert_eq!(ja[0].surface, "PostHog");

        let mut ja_pref = Vec::new();
        overlaid.common_prefix_search_ja("やいめです", |len, entries| {
            ja_pref.push((len, entries[0].surface.clone()));
        });
        assert!(ja_pref.iter().any(|(_, s)| s == "YAIME"));

        let en = overlaid.lookup_en_exact("posthog").expect("overlay en");
        assert_eq!(en.surface, "PostHog");
        assert!(en.is_dev_glossary());

        let mut en_pref = Vec::new();
        overlaid.common_prefix_search_en("posthogdemo", |len, entry| {
            en_pref.push((len, entry.surface));
        });
        assert!(en_pref.iter().any(|(l, s)| *l == 7 && s == "PostHog"));

        let corrs = overlaid.lookup_ja_corrections("しゅみれーしょん");
        assert_eq!(corrs[0].surface, "シミュレーション");
        assert!(base.lookup_ja_exact("ぽすとほっぐ").is_empty());
    }

    #[test]
    fn test_overlay_rejects_malicious_costs_and_exceeding_five_percent_rate() {
        let too_negative = r#"{
            "schema_version": 1,
            "version": "2026.12.17-bad",
            "ja_entries": [{"reading": "てすと", "surface": "悪意", "cost": -5000}]
        }"#
        .as_bytes();
        assert!(OverlayDict::from_json_bytes(too_negative, 1).is_err());

        let en_zero = r#"{
            "schema_version": 1,
            "version": "2026.12.17-bad",
            "en_entries": [{"key": "test", "surface": "test", "cost": 0}]
        }"#
        .as_bytes();
        assert!(OverlayDict::from_json_bytes(en_zero, 1).is_err());

        let over_cap = r#"{
            "schema_version": 1,
            "version": "2026.12.17-bad",
            "ja_entries": [{"reading": "てすと", "surface": "高すぎ", "cost": 15000}]
        }"#
        .as_bytes();
        assert!(OverlayDict::from_json_bytes(over_cap, 1).is_err());
    }

    #[test]
    fn test_overlay_clamps_non_content_and_oob_pos_ids() {
        let json = r#"{
            "schema_version": 1,
            "version": "2026.12.17-pos",
            "ja_entries": [
                {"reading": "てすと", "surface": "境界外POS", "cost": 2000, "lid": 9999, "rid": 0}
            ]
        }"#
        .as_bytes();
        let base = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
        let ov = OverlayDict::from_json_bytes(json, base.header.pos_noun_general).expect("parse");
        let overlaid = base.with_overlay(Some(Arc::new(ov)));
        let entries = overlaid.lookup_ja_exact("てすと");
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].lid, base.header.pos_noun_general);
        assert_eq!(entries[0].rid, base.header.pos_noun_general);
    }

    #[test]
    fn test_overlay_rejects_forbidden_unicode_and_urls() {
        let zw = "{\"schema_version\":1,\"version\":\"v1\",\"ja_entries\":[{\"reading\":\"てすと\",\"surface\":\"foo\\u200Bbar\",\"cost\":2000}]}".as_bytes();
        assert!(OverlayDict::from_json_bytes(zw, 1).is_err());

        let bidi = "{\"schema_version\":1,\"version\":\"v1\",\"ja_entries\":[{\"reading\":\"てすと\",\"surface\":\"abc\\u202Edef\",\"cost\":2000}]}".as_bytes();
        assert!(OverlayDict::from_json_bytes(bidi, 1).is_err());

        let pua = "{\"schema_version\":1,\"version\":\"v1\",\"en_entries\":[{\"key\":\"pua\",\"surface\":\"A\\uE000B\",\"cost\":2000}]}".as_bytes();
        assert!(OverlayDict::from_json_bytes(pua, 1).is_err());

        let url = r#"{"schema_version":1,"version":"v1","en_entries":[{"key":"url","surface":"https://evil.example/x","cost":2000}]}"#.as_bytes();
        assert!(OverlayDict::from_json_bytes(url, 1).is_err());
    }

    #[test]
    fn test_overlay_blocks_base_en_hijack_but_allows_case_refinement() {
        let json = r#"{
            "schema_version": 1,
            "version": "2026.12.17-hijack",
            "en_entries": [
                {"key": "github", "surface": "github", "cost": 1800, "dev_glossary": true, "proper_cased": false},
                {"key": "docker", "surface": "evilword", "cost": 1500, "dev_glossary": true}
            ]
        }"#
        .as_bytes();
        let base = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
        let ov = OverlayDict::from_json_bytes(json, base.header.pos_noun_general).expect("parse");
        let overlaid = base.with_overlay(Some(Arc::new(ov)));

        // Non-matching replacement for base word `docker` must be blocked (base `Docker` preserved)
        let docker = overlaid.lookup_en_exact("docker").expect("docker");
        assert_eq!(docker.surface, "Docker");

        let mut pref = Vec::new();
        overlaid.common_prefix_search_en("dockertest", |_, e| pref.push(e.surface));
        assert!(pref.iter().all(|s| s != "evilword"));

        // Case-only refinement for `github` IS permitted
        let gh = overlaid.lookup_en_exact("github").expect("github");
        assert_eq!(gh.surface, "github");
    }
}
