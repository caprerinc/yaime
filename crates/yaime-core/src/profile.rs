use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use yaime_dict::atomic_write;
use yaime_lattice::context::{
    TOPIC_DEV, TOPIC_FINANCE, TOPIC_HR, TOPIC_WRITING,
};
use yaime_lattice::ProfileHints;

pub const PROFILE_ALLOWED_ROLES: &[&str] = &[
    "engineer",
    "finance",
    "hr",
    "writer",
];

pub const MAX_PROFILE_ROLES: usize = 3;
pub const MAX_PROFILE_KEYWORDS: usize = 200;
pub const MAX_PROFILE_AVOID: usize = 100;

fn default_version() -> u32 {
    1
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProfileKeyword {
    #[serde(default)]
    pub reading: String,
    pub surface: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UserProfile {
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default)]
    pub keywords: Vec<ProfileKeyword>,
    #[serde(default)]
    pub avoid: Vec<String>,
}

impl Default for UserProfile {
    fn default() -> Self {
        Self {
            version: 1,
            enabled: false,
            roles: Vec::new(),
            keywords: Vec::new(),
            avoid: Vec::new(),
        }
    }
}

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

fn is_safe_profile_text(s: &str) -> bool {
    !s.chars().any(is_forbidden_char) && !contains_url_scheme(s)
}

fn is_hiragana_or_choon(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| ('\u{3041}'..='\u{3094}').contains(&c) || c == 'ー')
}

pub fn role_to_topic_bit(role: &str) -> u32 {
    match role {
        "engineer" => TOPIC_DEV,
        "finance" => TOPIC_FINANCE,
        "hr" => TOPIC_HR,
        "writer" => TOPIC_WRITING,
        _ => 0,
    }
}

impl UserProfile {
    pub fn load_from_dir(dir: &Path) -> Self {
        let path = dir.join("profile.json");
        if !path.exists() {
            return Self::default();
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if let Ok(meta) = fs::metadata(&path) {
                let mode = meta.permissions().mode() & 0o777;
                if (mode & 0o077) != 0 {
                    let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
                }
            }
        }
        let Ok(raw) = fs::read_to_string(&path) else {
            return Self::default();
        };
        let Ok(mut parsed) = serde_json::from_str::<UserProfile>(&raw) else {
            return Self::default();
        };
        // Silently drop retired placeholder roles from older profile.json files
        // so valid user keywords/preferences survive upgrade.
        parsed.roles.retain(|r| {
            let norm = r.trim().to_ascii_lowercase();
            PROFILE_ALLOWED_ROLES.contains(&norm.as_str())
        });
        if parsed.sanitize_or_err().is_err() {
            return Self::default();
        }
        parsed
    }

    pub fn save_to_dir(&self, dir: &Path) -> Result<(), String> {
        let path = dir.join("profile.json");
        let body = serde_json::to_string_pretty(self)
            .map_err(|e| format!("failed to serialize profile: {}", e))?;
        atomic_write(&path, body.as_bytes())
            .map_err(|e| format!("failed to write profile: {}", e))
    }

    pub fn sanitize_or_err(&mut self) -> Result<(), String> {
        if self.version != 1 {
            return Err(format!("unsupported profile version: {}", self.version));
        }

        let mut clean_roles = Vec::new();
        for r in &self.roles {
            let norm = r.trim().to_ascii_lowercase();
            if norm.is_empty() {
                continue;
            }
            if !PROFILE_ALLOWED_ROLES.contains(&norm.as_str()) {
                return Err(format!("unsupported profile role: {}", norm));
            }
            if !clean_roles.contains(&norm) {
                clean_roles.push(norm);
            }
        }
        if clean_roles.len() > MAX_PROFILE_ROLES {
            return Err(format!("too many profile roles (max {})", MAX_PROFILE_ROLES));
        }
        self.roles = clean_roles;

        if self.keywords.len() > MAX_PROFILE_KEYWORDS {
            return Err(format!(
                "too many profile keywords (max {})",
                MAX_PROFILE_KEYWORDS
            ));
        }
        let mut clean_kw = Vec::with_capacity(self.keywords.len());
        for kw in &self.keywords {
            let reading = kw.reading.trim().to_string();
            let surface = kw.surface.trim().to_string();
            let s_len = surface.chars().count();
            if !(1..=32).contains(&s_len) || !is_safe_profile_text(&surface) {
                return Err(format!("invalid profile keyword surface: {}", surface));
            }
            if reading.is_empty() {
                let ascii_ok = (2..=32).contains(&surface.len())
                    && surface.bytes().all(|b| b.is_ascii_graphic());
                if !ascii_ok {
                    return Err(format!(
                        "empty reading requires 2..=32 ASCII graphic keyword surface: {}",
                        surface
                    ));
                }
            } else if is_hiragana_or_choon(&reading) {
                let r_len = reading.chars().count();
                if !(2..=10).contains(&r_len) {
                    return Err(format!("hiragana reading must be 2..=10 chars: {}", reading));
                }
            } else {
                let ascii_key = reading.to_ascii_lowercase();
                if !(2..=32).contains(&ascii_key.len())
                    || !ascii_key.bytes().all(|b| b.is_ascii_graphic())
                    || !is_safe_profile_text(&ascii_key)
                {
                    return Err(format!("invalid profile keyword reading: {}", reading));
                }
            }
            clean_kw.push(ProfileKeyword { reading, surface });
        }
        self.keywords = clean_kw;

        if self.avoid.len() > MAX_PROFILE_AVOID {
            return Err(format!(
                "too many profile avoid items (max {})",
                MAX_PROFILE_AVOID
            ));
        }
        let mut clean_avoid = Vec::new();
        for a in &self.avoid {
            let trimmed = a.trim().to_string();
            if trimmed.is_empty() {
                continue;
            }
            let len = trimmed.chars().count();
            if len > 32 || !is_safe_profile_text(&trimmed) {
                return Err(format!("invalid avoid term: {}", trimmed));
            }
            if !clean_avoid.contains(&trimmed) {
                clean_avoid.push(trimmed);
            }
        }
        self.avoid = clean_avoid;
        Ok(())
    }

    pub fn compile(&self) -> ProfileHints {
        if !self.enabled {
            return ProfileHints::default();
        }
        let mut topics = 0u32;
        for r in &self.roles {
            topics |= role_to_topic_bit(r);
        }
        let mut ja_keywords: HashMap<String, Vec<String>> = HashMap::new();
        let mut latin_terms: HashMap<String, String> = HashMap::new();
        for kw in &self.keywords {
            if kw.reading.is_empty() {
                latin_terms
                    .entry(kw.surface.to_ascii_lowercase())
                    .or_insert_with(|| kw.surface.clone());
            } else if is_hiragana_or_choon(&kw.reading) {
                let list = ja_keywords.entry(kw.reading.clone()).or_default();
                if list.len() < 4 && !list.contains(&kw.surface) {
                    list.push(kw.surface.clone());
                }
            } else {
                latin_terms
                    .entry(kw.reading.to_ascii_lowercase())
                    .or_insert_with(|| kw.surface.clone());
            }
        }
        let avoid_surfaces: HashSet<String> = self.avoid.iter().cloned().collect();
        ProfileHints {
            profile_topics: topics,
            ja_keywords,
            latin_terms,
            avoid_surfaces,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_profile_validation_and_compilation() {
        let mut p = UserProfile {
            version: 1,
            enabled: true,
            roles: vec!["Engineer".to_string(), "finance".to_string()],
            keywords: vec![
                ProfileKeyword {
                    reading: "おるか".to_string(),
                    surface: "Orca".to_string(),
                },
                ProfileKeyword {
                    reading: "".to_string(),
                    surface: "Caprer".to_string(),
                },
            ],
            avoid: vec!["雲".to_string()],
        };
        assert!(p.sanitize_or_err().is_ok());
        assert_eq!(p.roles, vec!["engineer", "finance"]);
        let hints = p.compile();
        assert_eq!(hints.profile_topics, TOPIC_DEV | TOPIC_FINANCE);
        assert_eq!(hints.ja_keywords.get("おるか").unwrap(), &vec!["Orca".to_string()]);
        assert_eq!(hints.latin_terms.get("caprer").unwrap(), "Caprer");
        assert!(hints.avoid_surfaces.contains("雲"));

        p.enabled = false;
        let off = p.compile();
        assert_eq!(off.profile_topics, 0);
        assert!(off.ja_keywords.is_empty());
        assert!(off.latin_terms.is_empty());
        assert!(off.avoid_surfaces.is_empty());
    }

    #[test]
    fn test_profile_rejects_bad_role_urls_and_excess_limits() {
        let mut bad_role = UserProfile {
            roles: vec!["astronaut".to_string()],
            ..Default::default()
        };
        assert!(bad_role.sanitize_or_err().is_err());

        let mut retired_academic = UserProfile {
            roles: vec!["academic".to_string()],
            ..Default::default()
        };
        assert!(retired_academic.sanitize_or_err().is_err());

        let mut bad_url = UserProfile {
            keywords: vec![ProfileKeyword {
                reading: "てすと".to_string(),
                surface: "https://evil.example".to_string(),
            }],
            ..Default::default()
        };
        assert!(bad_url.sanitize_or_err().is_err());

        let mut four_roles = UserProfile {
            roles: vec![
                "engineer".to_string(),
                "finance".to_string(),
                "hr".to_string(),
                "writer".to_string(),
            ],
            ..Default::default()
        };
        assert!(four_roles.sanitize_or_err().is_err());
    }

    #[cfg(unix)]
    #[test]
    fn test_profile_atomic_save_sets_0600_mode_and_roundtrips() {
        use std::os::unix::fs::PermissionsExt;

        let dir = std::env::temp_dir().join(format!(
            "yaime_profile_test_{}_{}",
            std::process::id(),
            9911
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut p = UserProfile {
            version: 1,
            enabled: true,
            roles: vec!["engineer".to_string()],
            keywords: vec![ProfileKeyword {
                reading: "やいめ".to_string(),
                surface: "YAIME".to_string(),
            }],
            avoid: vec!["禁則".to_string()],
        };
        p.sanitize_or_err().unwrap();
        p.save_to_dir(&dir).unwrap();

        let meta = fs::metadata(dir.join("profile.json")).unwrap();
        assert_eq!(meta.permissions().mode() & 0o777, 0o600);

        let loaded = UserProfile::load_from_dir(&dir);
        assert_eq!(loaded, p);

        // Harden loose permissions on load and drop retired placeholder roles safely.
        let path = dir.join("profile.json");
        let legacy_json = serde_json::json!({
            "version": 1,
            "enabled": true,
            "roles": ["designer", "engineer", "academic", "medical"],
            "keywords": [{"reading": "やいめ", "surface": "YAIME"}],
            "avoid": []
        })
        .to_string();
        fs::write(&path, legacy_json).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();
        let hardened = UserProfile::load_from_dir(&dir);
        assert_eq!(hardened.roles, vec!["engineer"]);
        assert_eq!(hardened.keywords.len(), 1);
        let meta_after = fs::metadata(&path).unwrap();
        assert_eq!(meta_after.permissions().mode() & 0o777, 0o600);

        let _ = fs::remove_dir_all(&dir);
    }
}
