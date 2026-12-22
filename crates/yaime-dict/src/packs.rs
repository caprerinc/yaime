use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

pub const MAX_PACK_BUNDLE_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_PACKS_IN_BUNDLE: usize = 64;
pub const MAX_PACK_ENTRIES: usize = 2_000;
pub const MAX_PACK_JA_PER_READING: usize = 3;
pub const MAX_ENABLED_PACKS: usize = 5;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackJaEntry {
    pub reading: String,
    pub surface: String,
    #[serde(default)]
    pub source_note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackEnEntry {
    pub key: String,
    pub surface: String,
    #[serde(default)]
    pub source_note: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CommunityPack {
    pub schema_version: u32,
    pub slug: String,
    pub title: String,
    #[serde(default)]
    pub title_en: String,
    #[serde(default)]
    pub category: String,
    pub description: String,
    pub license: String,
    #[serde(default)]
    pub maintainers: Vec<String>,
    pub version: String,
    #[serde(default)]
    pub ja: Vec<PackJaEntry>,
    #[serde(default)]
    pub en: Vec<PackEnEntry>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackBundle {
    pub schema_version: u32,
    pub version: String,
    #[serde(default)]
    pub packs: Vec<CommunityPack>,
    #[serde(default)]
    pub revoked: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PackMetadata {
    pub slug: String,
    pub title: String,
    pub title_en: String,
    pub category: String,
    pub description: String,
    pub license: String,
    pub version: String,
    pub ja_count: usize,
    pub en_count: usize,
    pub enabled: bool,
}

pub fn is_valid_pack_slug(slug: &str) -> bool {
    let b = slug.as_bytes();
    (2..=48).contains(&b.len())
        && b.iter().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || *c == b'-')
        && (b[0].is_ascii_lowercase() || b[0].is_ascii_digit())
        && !slug.ends_with('-')
        && !slug.contains("--")
}

pub fn is_valid_pack_license(license: &str) -> bool {
    matches!(license.trim(), "CC0-1.0" | "MIT")
}

pub fn is_valid_pack_reading(s: &str) -> bool {
    let count = s.chars().count();
    (3..=12).contains(&count)
        && s.chars()
            .all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
}

pub fn is_allowed_pack_surface_char(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
        || ('\u{3400}'..='\u{4DBF}').contains(&c)
        || matches!(c, '々' | '〆' | '〇' | 'ヶ')
        || ('\u{3041}'..='\u{3096}').contains(&c)
        || ('\u{30A1}'..='\u{30FA}').contains(&c)
        || matches!(c, 'ー' | '・')
        || c.is_ascii_alphanumeric()
        || matches!(c, '-' | '_' | ' ' | '.' | '+' | '#' | '&' | '\'' | '/')
}

fn is_hiragana_katakana_or_choon(c: char) -> bool {
    ('\u{3041}'..='\u{3096}').contains(&c)
        || ('\u{30A1}'..='\u{30FA}').contains(&c)
        || c == 'ー'
}

fn katakana_to_hiragana(s: &str) -> String {
    s.chars()
        .map(|c| {
            if ('\u{30A1}'..='\u{30F6}').contains(&c) {
                char::from_u32(c as u32 - 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

fn luhn_valid(digits: &str) -> bool {
    if !(13..=19).contains(&digits.len()) || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    let mut sum = 0u32;
    let mut double = false;
    for b in digits.bytes().rev() {
        let mut d = (b - b'0') as u32;
        if double {
            d *= 2;
            if d > 9 {
                d -= 9;
            }
        }
        sum += d;
        double = !double;
    }
    sum % 10 == 0
}

fn has_ipv4_quad(s: &str) -> bool {
    let bytes = s.as_bytes();
    for start in 0..bytes.len() {
        if !bytes[start].is_ascii_digit() {
            continue;
        }
        if start > 0 && bytes[start - 1].is_ascii_alphanumeric() {
            continue;
        }
        let sub = &s[start..];
        let token_end = sub
            .find(|c: char| !c.is_ascii_digit() && c != '.')
            .unwrap_or(sub.len());
        let token = &sub[..token_end];
        let parts: Vec<&str> = token.split('.').collect();
        if parts.len() == 4
            && parts
                .iter()
                .all(|p| !p.is_empty() && p.len() <= 3 && p.parse::<u16>().is_ok_and(|n| n <= 255))
        {
            return true;
        }
    }
    false
}

fn has_phone_or_postal(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.contains("+81") {
        return true;
    }
    let bytes = trimmed.as_bytes();
    for i in 0..bytes.len() {
        if !bytes[i].is_ascii_digit() {
            continue;
        }
        if i > 0 && bytes[i - 1].is_ascii_alphanumeric() {
            continue;
        }
        let rest = &trimmed[i..];
        // Japanese postal code: 3 digits - 4 digits
        if rest.len() >= 8
            && rest.as_bytes()[..3].iter().all(|b| b.is_ascii_digit())
            && rest.as_bytes()[3] == b'-'
            && rest.as_bytes()[4..8].iter().all(|b| b.is_ascii_digit())
            && rest
                .as_bytes()
                .get(8)
                .map(|b| !b.is_ascii_digit())
                .unwrap_or(true)
        {
            return true;
        }
        // Domestic phone pattern: 0X-XXXX-XXXX / 0XX-XXX-XXXX / 0X0-XXXX-XXXX
        if rest.starts_with('0') {
            let token_end = rest
                .find(|c: char| !c.is_ascii_digit() && c != '-')
                .unwrap_or(rest.len());
            let tok = &rest[..token_end];
            let segs: Vec<&str> = tok.split('-').collect();
            let digit_count: usize = segs.iter().map(|p| p.len()).sum();
            if segs.len() == 3
                && segs.iter().all(|p| !p.is_empty())
                && (10..=11).contains(&digit_count)
            {
                return true;
            }
        }
    }
    false
}

fn has_domain_or_url_like(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    if lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("javascript:")
        || lower.contains("file://")
        || lower.contains("data:")
        || lower.contains("www.")
    {
        return true;
    }
    for tld in [
        ".com", ".net", ".org", ".jp", ".co", ".info", ".biz", ".xyz", ".ru", ".cn", ".onion",
    ] {
        if let Some(pos) = lower.find(tld) {
            let after = lower.as_bytes().get(pos + tld.len()).copied();
            let boundary = match after {
                None => true,
                Some(b) => !b.is_ascii_alphanumeric(),
            };
            if boundary && pos > 0 && lower.as_bytes()[pos - 1].is_ascii_alphanumeric() {
                return true;
            }
        }
    }
    false
}

pub fn contains_pii_or_spam(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }
    if has_domain_or_url_like(trimmed) {
        return true;
    }
    if trimmed.starts_with('@') {
        return true;
    }
    if let Some(at_pos) = trimmed.find('@') {
        if at_pos > 0 && trimmed[at_pos + 1..].contains('.') {
            return true;
        }
    }
    if has_ipv4_quad(trimmed) || has_phone_or_postal(trimmed) {
        return true;
    }

    let mut run_digits = String::new();
    let mut all_digits = String::new();
    for ch in trimmed.chars() {
        if ch.is_ascii_digit() {
            run_digits.push(ch);
            all_digits.push(ch);
            if run_digits.len() >= 7 {
                return true;
            }
        } else {
            run_digits.clear();
            if ch != '-' && ch != ' ' {
                if luhn_valid(&all_digits) {
                    return true;
                }
                all_digits.clear();
            }
        }
    }
    luhn_valid(&all_digits)
}

/// Checks if a lowercase ASCII string can be parsed completely as clean Japanese romaji syllables.
pub fn is_clean_romaji_syllables(lower: &str) -> bool {
    let b = lower.as_bytes();
    if b.is_empty() || !b.iter().all(|c| c.is_ascii_lowercase()) {
        return false;
    }
    let is_vowel = |c: u8| matches!(c, b'a' | b'i' | b'u' | b'e' | b'o');
    let mut i = 0usize;
    let n = b.len();
    while i < n {
        let c = b[i];
        if is_vowel(c) {
            i += 1;
            continue;
        }
        if c == b'n' {
            if i + 1 >= n {
                i += 1;
                continue;
            }
            let next = b[i + 1];
            if !is_vowel(next) && next != b'y' && next != b'n' {
                i += 1;
                continue;
            }
            if next == b'n' {
                i += 2;
                continue;
            }
        }
        // Sokuon double consonant (excluding nn which is handled above)
        if i + 1 < n && b[i + 1] == c && matches!(c, b'k' | b's' | b't' | b'p' | b'g' | b'z' | b'd' | b'b' | b'h' | b'f' | b'j' | b'r' | b'w' | b'm') {
            i += 1;
            continue;
        }
        // 3-char digraph + vowel
        if i + 2 < n && is_vowel(b[i + 2]) {
            let two = &b[i..i + 2];
            if matches!(
                two,
                b"sh"
                    | b"ch"
                    | b"ts"
                    | b"ky"
                    | b"gy"
                    | b"sy"
                    | b"zy"
                    | b"ty"
                    | b"ny"
                    | b"hy"
                    | b"by"
                    | b"py"
                    | b"my"
                    | b"ry"
            ) {
                i += 3;
                continue;
            }
        }
        // 2-char CV
        if i + 1 < n
            && matches!(
                c,
                b'k' | b'g'
                    | b's'
                    | b'z'
                    | b'j'
                    | b't'
                    | b'd'
                    | b'n'
                    | b'h'
                    | b'f'
                    | b'b'
                    | b'p'
                    | b'm'
                    | b'y'
                    | b'r'
                    | b'w'
                    | b'v'
            )
            && is_vowel(b[i + 1])
        {
            i += 2;
            continue;
        }
        return false;
    }
    true
}

pub fn validate_pack_surface(surface: &str) -> bool {
    let trimmed = surface.trim();
    let len = trimmed.chars().count();
    (1..=24).contains(&len)
        && trimmed == surface
        && trimmed.chars().all(is_allowed_pack_surface_char)
        && !contains_pii_or_spam(trimmed)
}

pub fn validate_pack_en_key(key: &str) -> bool {
    let trimmed = key.trim();
    if trimmed != key
        || !(4..=32).contains(&trimmed.len())
        || !trimmed
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'#'))
    {
        return false;
    }
    if trimmed.starts_with(['.', '-', '_']) || trimmed.ends_with(['.', '-', '_']) {
        return false;
    }
    if contains_pii_or_spam(trimmed) {
        return false;
    }
    !is_clean_romaji_syllables(trimmed)
}

impl CommunityPack {
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_PACK_BUNDLE_BYTES {
            return Err(format!("pack JSON exceeds {} bytes", MAX_PACK_BUNDLE_BYTES));
        }
        let raw: CommunityPack = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid pack JSON: {}", e))?;
        raw.validated()
    }

    pub fn validated(self) -> Result<Self, String> {
        if self.schema_version != 1 {
            return Err(format!("unsupported pack schema_version: {}", self.schema_version));
        }
        let slug = self.slug.trim().to_string();
        if !is_valid_pack_slug(&slug) {
            return Err(format!("invalid pack slug: {:?}", slug));
        }
        let license = self.license.trim().to_string();
        if !is_valid_pack_license(&license) {
            return Err(format!("invalid pack license for {}: {:?}", slug, license));
        }
        let version = self.version.trim().to_string();
        if version.is_empty()
            || version.len() > 64
            || !version
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
        {
            return Err(format!("invalid pack version for {}: {:?}", slug, version));
        }
        let title = self.title.trim().to_string();
        let title_len = title.chars().count();
        if !(1..=48).contains(&title_len)
            || !title.chars().all(is_allowed_pack_surface_char)
            || contains_pii_or_spam(&title)
        {
            return Err(format!("invalid pack title for {}", slug));
        }
        let title_en = self.title_en.trim().to_string();
        if !title_en.is_empty()
            && (title_en.chars().count() > 64
                || !title_en.chars().all(is_allowed_pack_surface_char)
                || contains_pii_or_spam(&title_en))
        {
            return Err(format!("invalid pack title_en for {}", slug));
        }
        let description = self.description.trim().to_string();
        if description.is_empty()
            || description.chars().count() > 200
            || description
                .chars()
                .any(|c| c.is_control() || matches!(c, '\u{200B}'..='\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2060}'..='\u{2069}' | '\u{FEFF}'))
            || contains_pii_or_spam(&description)
        {
            return Err(format!("invalid pack description for {}", slug));
        }
        let total = self.ja.len() + self.en.len();
        if total > MAX_PACK_ENTRIES {
            return Err(format!(
                "pack {} has {} entries (> {})",
                slug, total, MAX_PACK_ENTRIES
            ));
        }

        let mut invalid = 0usize;
        let mut ja_per_reading: HashMap<String, Vec<PackJaEntry>> = HashMap::new();
        for item in self.ja {
            let reading = item.reading.trim();
            let surface = item.surface.trim();
            let kana_match = if surface.chars().all(is_hiragana_katakana_or_choon) {
                katakana_to_hiragana(surface) == reading
            } else {
                true
            };
            if !is_valid_pack_reading(reading)
                || !validate_pack_surface(surface)
                || !kana_match
                || contains_pii_or_spam(reading)
            {
                invalid += 1;
                continue;
            }
            let list = ja_per_reading.entry(reading.to_string()).or_default();
            if list.iter().any(|x| x.surface == surface) {
                continue;
            }
            if list.len() >= MAX_PACK_JA_PER_READING {
                invalid += 1;
                continue;
            }
            list.push(PackJaEntry {
                reading: reading.to_string(),
                surface: surface.to_string(),
                source_note: String::new(),
            });
        }
        let mut ja_out = Vec::new();
        let mut readings: Vec<String> = ja_per_reading.keys().cloned().collect();
        readings.sort();
        for r in readings {
            if let Some(entries) = ja_per_reading.remove(&r) {
                ja_out.extend(entries);
            }
        }

        let mut en_seen = HashSet::new();
        let mut en_out = Vec::new();
        for item in self.en {
            let key = item.key.trim().to_ascii_lowercase();
            let surface = item.surface.trim();
            if !validate_pack_en_key(&key) || !validate_pack_surface(surface) {
                invalid += 1;
                continue;
            }
            if en_seen.insert(key.clone()) {
                en_out.push(PackEnEntry {
                    key,
                    surface: surface.to_string(),
                    source_note: String::new(),
                });
            }
        }
        en_out.sort_by(|a, b| a.key.cmp(&b.key));

        if total > 0 && invalid * 20 > total {
            return Err(format!(
                "pack {} rejected: {}/{} invalid entries (>5%)",
                slug, invalid, total
            ));
        }

        Ok(CommunityPack {
            schema_version: 1,
            slug,
            title,
            title_en,
            category: self.category.trim().to_string(),
            description,
            license,
            maintainers: self.maintainers,
            version,
            ja: ja_out,
            en: en_out,
        })
    }

    pub fn metadata(&self, enabled: bool) -> PackMetadata {
        PackMetadata {
            slug: self.slug.clone(),
            title: self.title.clone(),
            title_en: self.title_en.clone(),
            category: self.category.clone(),
            description: self.description.clone(),
            license: self.license.clone(),
            version: self.version.clone(),
            ja_count: self.ja.len(),
            en_count: self.en.len(),
            enabled,
        }
    }
}

impl PackBundle {
    pub fn load_file(path: &Path) -> Result<Self, String> {
        let meta = fs::metadata(path)
            .map_err(|e| format!("failed to stat packs bundle {:?}: {}", path, e))?;
        if meta.len() as usize > MAX_PACK_BUNDLE_BYTES {
            return Err(format!(
                "packs bundle exceeds {} bytes",
                MAX_PACK_BUNDLE_BYTES
            ));
        }
        let bytes = fs::read(path)
            .map_err(|e| format!("failed to read packs bundle {:?}: {}", path, e))?;
        Self::from_json_bytes(&bytes)
    }

    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, String> {
        if bytes.len() > MAX_PACK_BUNDLE_BYTES {
            return Err(format!(
                "packs bundle exceeds {} bytes",
                MAX_PACK_BUNDLE_BYTES
            ));
        }
        let raw: PackBundle = serde_json::from_slice(bytes)
            .map_err(|e| format!("invalid packs bundle JSON: {}", e))?;
        if raw.schema_version != 1 {
            return Err(format!(
                "unsupported packs bundle schema_version: {}",
                raw.schema_version
            ));
        }
        let version = raw.version.trim().to_string();
        if version.is_empty() || version.len() > 64 {
            return Err("packs bundle version must not be empty".to_string());
        }
        if raw.packs.len() > MAX_PACKS_IN_BUNDLE {
            return Err(format!(
                "packs bundle has {} packs (> {})",
                raw.packs.len(),
                MAX_PACKS_IN_BUNDLE
            ));
        }

        let mut valid_packs = Vec::new();
        let mut seen_slugs = HashSet::new();
        let raw_total = raw.packs.len();
        for p in raw.packs {
            if let Ok(vp) = p.validated() {
                if seen_slugs.insert(vp.slug.clone()) {
                    valid_packs.push(vp);
                }
            }
        }
        if raw_total > 0 && valid_packs.is_empty() {
            return Err("all packs in bundle failed validation".to_string());
        }
        let mut revoked: Vec<String> = raw
            .revoked
            .into_iter()
            .map(|s| s.trim().to_string())
            .filter(|s| is_valid_pack_slug(s))
            .collect();
        revoked.sort();
        revoked.dedup();
        let revoked_set: HashSet<&str> = revoked.iter().map(String::as_str).collect();
        valid_packs.retain(|p| !revoked_set.contains(p.slug.as_str()));

        Ok(PackBundle {
            schema_version: 1,
            version,
            packs: valid_packs,
            revoked,
        })
    }

    pub fn metadata_list(&self, enabled_slugs: &[String], extra_revoked: &[String]) -> Vec<PackMetadata> {
        let rev: HashSet<&str> = self
            .revoked
            .iter()
            .chain(extra_revoked.iter())
            .map(String::as_str)
            .collect();
        let enabled_set: HashSet<&str> = enabled_slugs.iter().map(String::as_str).collect();
        self.packs
            .iter()
            .filter(|p| !rev.contains(p.slug.as_str()))
            .map(|p| p.metadata(enabled_set.contains(p.slug.as_str())))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::builder::build_mini_test_dict;
    use crate::reader::Dictionary;

    fn sample_pack_json(ja_json: &str, en_json: &str, license: &str) -> Vec<u8> {
        format!(
            r#"{{
              "schema_version": 1,
              "slug": "test-pack",
              "title": "テスト界隈",
              "title_en": "Test Pack",
              "description": "テスト用の検証パックです",
              "license": "{license}",
              "version": "2026.12.17-1",
              "ja": {ja_json},
              "en": {en_json}
            }}"#
        )
        .into_bytes()
    }

    #[test]
    fn test_pack_rejects_bad_license_short_reading_kana_mismatch_and_romaji_en_key() {
        // Bad license (GPL) rejected
        assert!(CommunityPack::from_json_bytes(&sample_pack_json("[]", "[]", "GPL-3.0")).is_err());

        // 2-char reading rejected (single entry -> 100% > 5%)
        assert!(CommunityPack::from_json_bytes(&sample_pack_json(
            r#"[{"reading":"あい","surface":"競合"}]"#,
            "[]",
            "CC0-1.0"
        ))
        .is_err());

        // Kana-only surface mismatch rejected
        assert!(CommunityPack::from_json_bytes(&sample_pack_json(
            r#"[{"reading":"あいうえお","surface":"カキクケコ"}]"#,
            "[]",
            "CC0-1.0"
        ))
        .is_err());

        // Kana-only katakana surface matching reading passes
        assert!(CommunityPack::from_json_bytes(&sample_pack_json(
            r#"[{"reading":"あいうえお","surface":"アイウエオ"}]"#,
            "[]",
            "CC0-1.0"
        ))
        .is_ok());

        // Romaji-parseable EN key (`ohayou`) rejected so EN cannot hijack hiragana words
        assert!(CommunityPack::from_json_bytes(&sample_pack_json(
            "[]",
            r#"[{"key":"ohayou","surface":"Ohayou"}]"#,
            "CC0-1.0"
        ))
        .is_err());
    }

    #[test]
    fn test_pack_blocks_zero_width_bidi_urls_pii_and_luhn() {
        for bad_surface in [
            "foo\\u200Bbar",
            "abc\\u202Edef",
            "test😊",
            "https://evil.com/x",
            "user@example.com",
            "@badhandle",
            "090-1234-5678",
            "123-4567",
            "12345678",
            "192.168.1.1",
            "4111 1111 1111 1111",
        ] {
            let json = sample_pack_json(
                &format!(r#"[{{"reading":"てすとご","surface":"{bad_surface}"}}]"#),
                "[]",
                "CC0-1.0",
            );
            assert!(
                CommunityPack::from_json_bytes(&json).is_err(),
                "expected {bad_surface} to be rejected"
            );
        }
    }

    #[test]
    fn test_pack_cost_floor_blocks_high_freq_and_base_en_hijack_and_revocation() {
        let base = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
        // Pick a reading already present in mini dict (`きょうと` / `てすと` or check 3+ char)
        let bundle_json = r#"{
          "schema_version": 1,
          "version": "2026.12.17-1",
          "revoked": ["revoked-pack"],
          "packs": [
            {
              "schema_version": 1,
              "slug": "ai-dev",
              "title": "AI開発",
              "description": "AI dev terms",
              "license": "CC0-1.0",
              "version": "2026.12.17-1",
              "ja": [
                {"reading": "きょう", "surface": "強制競合"},
                {"reading": "もじれつ", "surface": "もじ列X"},
                {"reading": "しんごう", "surface": "新語Test"}
              ],
              "en": [
                {"key": "github", "surface": "HijackedGitHub"},
                {"key": "posthog", "surface": "PostHog"}
              ]
            },
            {
              "schema_version": 1,
              "slug": "revoked-pack",
              "title": "失効パック",
              "description": "Should be revoked",
              "license": "MIT",
              "version": "2026.12.17-1",
              "ja": [{"reading": "しっこうご", "surface": "失効語"}],
              "en": []
            }
          ]
        }"#
        .as_bytes();
        let bundle = PackBundle::from_json_bytes(bundle_json).expect("valid bundle");
        assert!(bundle.packs.iter().all(|p| p.slug != "revoked-pack"));

        let active = base.with_overlay_and_packs(
            None,
            Some(&bundle),
            &["ai-dev".to_string(), "revoked-pack".to_string()],
            &[],
        );

        // High-freq base reading `きょう` keeps base candidate ahead of pack entry
        let kyou = active.lookup_ja_exact("きょう");
        assert!(kyou.len() >= 2);
        let kyou_base_min = base.base_ja_min_cost("きょう").unwrap();
        let pack_kyou = kyou.iter().find(|e| e.surface == "強制競合").unwrap();
        assert!(pack_kyou.cost >= 3200.max(kyou_base_min + 600));

        // Cost clamped >= 3200 (+600 over base min)
        let new_ja = active.lookup_ja_exact("しんごう");
        assert_eq!(new_ja[0].surface, "新語Test");
        assert!(new_ja[0].cost >= 3200);
        assert_eq!(active.pack_annotation("新語Test"), Some("パック: AI開発"));

        // Base EN key `github` cannot be hijacked by pack (returns base `GitHub`)
        let gh = active.lookup_en_exact("github").expect("github");
        assert_eq!(gh.surface, "GitHub");

        // Brand-new EN key `posthog` works with proper-cased flag and NO dev_glossary typo target
        let ph = active.lookup_en_exact("posthog").expect("posthog");
        assert_eq!(ph.surface, "PostHog");
        assert!(!ph.is_dev_glossary());

        // Passing dynamic extra_revoked removes `ai-dev` cleanly
        let revoked_active = base.with_overlay_and_packs(
            None,
            Some(&bundle),
            &["ai-dev".to_string()],
            &["ai-dev".to_string()],
        );
        assert!(revoked_active.lookup_ja_exact("しんごう").is_empty());
        assert!(Arc::strong_count(&Arc::new(revoked_active)) >= 1);
    }
}
