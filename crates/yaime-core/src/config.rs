use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use yaime_dict::atomic_write;

fn default_true() -> bool {
    true
}

fn default_false() -> bool {
    false
}

fn default_reranker_style() -> String {
    "standard".to_string()
}

fn default_code_safe_bundle_ids() -> Vec<String> {
    vec![
        "com.apple.Terminal".to_string(),
        "com.googlecode.iterm2".to_string(),
        "com.mitchellh.ghostty".to_string(),
        "dev.warp.Warp-Stable".to_string(),
        "com.github.wez.wezterm".to_string(),
        "org.alacritty".to_string(),
        "net.kovidgoyal.kitty".to_string(),
    ]
}

fn default_autosuggest_denied_bundle_ids() -> Vec<String> {
    vec![
        // Terminals
        "com.apple.Terminal",
        "com.googlecode.iterm2",
        "com.mitchellh.ghostty",
        "dev.warp.Warp-Stable",
        "com.github.wez.wezterm",
        "org.alacritty",
        "net.kovidgoyal.kitty",
        "com.cmuxterm.app",
        // IDEs / Editors / Coding agents
        "com.microsoft.VSCode",
        "com.todesktop.230313mzl4w4u92",
        "com.exafunction.windsurf",
        "com.apple.dt.Xcode",
        "dev.zed.Zed",
        "com.google.android.studio",
        "com.jetbrains.*",
        "com.stablyai.orca",
        "com.google.antigravity",
        // Launchers / Password managers
        "com.apple.Spotlight",
        "com.raycast.macos",
        "com.runningwithcrayons.Alfred",
        "com.1password.1password",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
        "com.apple.Passwords",
        "com.apple.keychainaccess",
    ]
    .into_iter()
    .map(String::from)
    .collect()
}

fn bundle_pattern_matches(pattern: &str, bundle_id: &str) -> bool {
    let pat = pattern.trim();
    if pat.is_empty() {
        return false;
    }
    if let Some(prefix) = pat.strip_suffix(".*") {
        bundle_id == prefix
            || (bundle_id.starts_with(prefix)
                && bundle_id.as_bytes().get(prefix.len()) == Some(&b'.'))
    } else {
        bundle_id == pat
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EngineConfig {
    #[serde(default = "default_true")]
    pub live_conversion: bool,
    #[serde(default = "default_true")]
    pub auto_english: bool,
    #[serde(default = "default_true")]
    pub space_continues_english: bool,
    #[serde(default = "default_true")]
    pub typo_correction: bool,
    #[serde(default = "default_true")]
    pub show_correction_badge: bool,
    #[serde(default = "default_true")]
    pub cjk_latin_spacing: bool,
    #[serde(default = "default_true")]
    pub space_around_digits: bool,
    #[serde(default = "default_true")]
    pub agent_notation: bool,
    #[serde(default = "default_false")]
    pub show_candidates_while_composing: bool,
    #[serde(default = "default_false")]
    pub cmd_tap_switch: bool,
    #[serde(default = "default_true")]
    pub ctrl_space_switch: bool,
    #[serde(default = "default_true")]
    pub auto_dict_update: bool,
    #[serde(default = "default_true")]
    pub use_full_field_context: bool,
    #[serde(default = "default_false")]
    pub use_accessibility_context: bool,
    #[serde(default)]
    pub excluded_bundle_ids: Vec<String>,
    #[serde(default = "default_code_safe_bundle_ids")]
    pub code_safe_bundle_ids: Vec<String>,
    #[serde(default = "default_true")]
    pub code_safe_ascii_first: bool,
    #[serde(default = "default_false")]
    pub learning_paused: bool,
    #[serde(default = "default_false")]
    pub show_debug_overlay: bool,
    #[serde(default = "default_true")]
    pub neural_reranker_enabled: bool,
    #[serde(default = "default_reranker_style")]
    pub reranker_style: String,
    #[serde(default = "default_false")]
    pub packs_enabled: bool,
    #[serde(default)]
    pub enabled_packs: Vec<String>,
    #[serde(default = "default_false")]
    pub autosuggest_enabled: bool,
    #[serde(default = "default_autosuggest_denied_bundle_ids")]
    pub autosuggest_denied_bundle_ids: Vec<String>,
    #[serde(default = "default_false")]
    pub kana_english_candidates: bool,
    #[serde(default = "default_false")]
    pub neural_history_enabled: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            live_conversion: true,
            auto_english: true,
            space_continues_english: true,
            typo_correction: true,
            show_correction_badge: true,
            cjk_latin_spacing: true,
            space_around_digits: true,
            agent_notation: true,
            show_candidates_while_composing: false,
            cmd_tap_switch: false,
            ctrl_space_switch: true,
            auto_dict_update: true,
            use_full_field_context: true,
            use_accessibility_context: false,
            excluded_bundle_ids: Vec::new(),
            code_safe_bundle_ids: default_code_safe_bundle_ids(),
            code_safe_ascii_first: true,
            learning_paused: false,
            show_debug_overlay: false,
            neural_reranker_enabled: true,
            reranker_style: default_reranker_style(),
            packs_enabled: false,
            enabled_packs: Vec::new(),
            autosuggest_enabled: false,
            autosuggest_denied_bundle_ids: default_autosuggest_denied_bundle_ids(),
            kana_english_candidates: false,
            neural_history_enabled: false,
        }
    }
}

fn normalize_enabled_packs(list: &mut Vec<String>) {
    let mut out = Vec::new();
    for item in list.iter() {
        let trimmed = item.trim();
        if !trimmed.is_empty() && !out.iter().any(|x| x == trimmed) {
            out.push(trimmed.to_string());
            if out.len() >= yaime_dict::MAX_ENABLED_PACKS {
                break;
            }
        }
    }
    *list = out;
}

impl EngineConfig {
    pub fn to_json(&self) -> String {
        serde_json::to_string(self).unwrap_or_else(|_| "{}".to_string())
    }

    pub fn apply_json(&mut self, raw: &str) -> bool {
        let Ok(serde_json::Value::Object(incoming)) = serde_json::from_str::<serde_json::Value>(raw)
        else {
            return false;
        };
        let Ok(serde_json::Value::Object(mut base)) = serde_json::to_value(&*self) else {
            return false;
        };
        for (k, v) in incoming {
            base.insert(k, v);
        }
        match serde_json::from_value::<EngineConfig>(serde_json::Value::Object(base)) {
            Ok(mut parsed) => {
                normalize_enabled_packs(&mut parsed.enabled_packs);
                *self = parsed;
                true
            }
            Err(_) => false,
        }
    }

    pub fn load(dir: &Path) -> Self {
        let path = dir.join("config.json");
        if let Ok(content) = fs::read_to_string(&path) {
            if let Ok(mut cfg) = serde_json::from_str::<EngineConfig>(&content) {
                normalize_enabled_packs(&mut cfg.enabled_packs);
                return cfg;
            }
        }
        Self::default()
    }

    pub fn save(&self, dir: &Path) -> bool {
        let Ok(json) = serde_json::to_string_pretty(self) else {
            return false;
        };
        atomic_write(&dir.join("config.json"), json.as_bytes()).is_ok()
    }

    /// Returns true when predictive ghost autosuggest must be suppressed for `bundle_id`.
    pub fn is_bundle_autosuggest_denied(&self, bundle_id: &str) -> bool {
        let bid = bundle_id.trim();
        if bid.is_empty() {
            return true;
        }
        self.code_safe_bundle_ids
            .iter()
            .any(|p| bundle_pattern_matches(p, bid))
            || self
                .autosuggest_denied_bundle_ids
                .iter()
                .any(|p| bundle_pattern_matches(p, bid))
    }
}

#[cfg(test)]
mod tests {
    use super::EngineConfig;

    #[test]
    fn test_config_autosuggest_roundtrip_and_defaults() {
        // Missing fields in older JSON default safely (autosuggest OFF, default deny list populated).
        let legacy_json = r#"{"live_conversion":true,"auto_english":true}"#;
        let mut cfg = EngineConfig::default();
        assert!(cfg.apply_json(legacy_json));
        assert!(!cfg.autosuggest_enabled);
        assert!(cfg.ctrl_space_switch);
        assert!(cfg.is_bundle_autosuggest_denied("com.microsoft.VSCode"));
        assert!(cfg.is_bundle_autosuggest_denied("com.jetbrains.intellij"));
        assert!(cfg.is_bundle_autosuggest_denied("com.jetbrains.CLion"));
        assert!(cfg.is_bundle_autosuggest_denied("com.apple.Passwords"));
        assert!(cfg.is_bundle_autosuggest_denied("com.apple.keychainaccess"));
        assert!(cfg.is_bundle_autosuggest_denied("com.google.antigravity"));
        assert!(cfg.is_bundle_autosuggest_denied("com.cmuxterm.app"));
        assert!(cfg.is_bundle_autosuggest_denied(""));
        assert!(cfg.is_bundle_autosuggest_denied("   "));
        assert!(!cfg.is_bundle_autosuggest_denied("com.jetbrains-other.App"));
        assert!(!cfg.is_bundle_autosuggest_denied("com.apple.TextEdit"));

        cfg.autosuggest_enabled = true;
        let encoded = cfg.to_json();
        let mut reloaded = EngineConfig::default();
        assert!(reloaded.apply_json(&encoded));
        assert!(reloaded.autosuggest_enabled);
        assert_eq!(
            reloaded.autosuggest_denied_bundle_ids,
            cfg.autosuggest_denied_bundle_ids
        );
    }

    #[test]
    fn test_config_apply_json_preserves_omitted_fields() {
        let mut cfg = EngineConfig {
            autosuggest_enabled: true,
            autosuggest_denied_bundle_ids: vec!["com.example.App".to_string()],
            ..Default::default()
        };
        assert!(cfg.live_conversion);

        assert!(cfg.apply_json(r#"{"live_conversion":false}"#));
        assert!(!cfg.live_conversion);
        assert!(cfg.autosuggest_enabled);
        assert_eq!(
            cfg.autosuggest_denied_bundle_ids,
            vec!["com.example.App".to_string()]
        );

        let snapshot = cfg.clone();
        assert!(!cfg.apply_json("not json"));
        assert_eq!(cfg, snapshot);
        assert!(!cfg.apply_json("[]"));
        assert_eq!(cfg, snapshot);
        assert!(!cfg.apply_json(r#"{"live_conversion":"bad"}"#));
        assert_eq!(cfg, snapshot);
        assert!(cfg.apply_json(r#"{"ctrl_space_switch":false}"#));
        assert!(!cfg.ctrl_space_switch);
    }
}
