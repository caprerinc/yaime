pub mod keymap;
pub mod ota;
pub mod paths;
pub mod store;

pub use ota::{
    check_windows_app_update, check_windows_app_update_with_keys, compare_version,
    download_verified_installer, is_pinned_https_url, is_remote_app_newer, parse_strict_semver,
    sync_dictionary_and_model, verify_manifest_signature, AppUpdateCheckResult, AppUpdateState,
    DictSyncOutcome, HttpFetcher, HttpResponse, OtaError, VerifiedInstaller, APP_BUILD,
    DEFAULT_ALLOWED_HOST, DEFAULT_DICT_MANIFEST_URL, DEFAULT_WIN_UPDATE_URL,
    EMBEDDED_APP_UPDATE_PUBLIC_KEY_B64, EMBEDDED_DICT_PUBLIC_KEY_B64,
};
pub use paths::WinPaths;
pub use store::{ActiveDictCacheState, WinEngineHost};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::keymap::{
        modifiers_from_flags, normalize_win32_vk, normalize_win32_vk_with_config,
        sanitize_win32_chars, VK_KANJI, VK_OEM_3, VK_SPACE,
    };
    use crate::ota::sha256_hex;
    use base64::engine::general_purpose::STANDARD as BASE64;
    use base64::Engine as _;
    use ed25519_dalek::{Signer, SigningKey};
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use std::collections::HashMap;
    use std::fs;
    use std::io::Write;
    use std::time::{SystemTime, UNIX_EPOCH};
    use yaime_core::{MOD_CONTROL, MOD_OPTION, MOD_SHIFT};

    struct MockFetcher {
        routes: HashMap<String, HttpResponse>,
    }

    impl HttpFetcher for MockFetcher {
        fn get_with_headers(
            &self,
            url: &str,
            _max_bytes: usize,
            if_none_match: Option<&str>,
        ) -> Result<HttpResponse, OtaError> {
            let Some(resp) = self.routes.get(url) else {
                return Ok(HttpResponse {
                    status: 404,
                    body: Vec::new(),
                    signature: None,
                    etag: None,
                });
            };
            if let (Some(req_tag), Some(resp_tag)) = (if_none_match, resp.etag.as_deref()) {
                if req_tag == resp_tag {
                    return Ok(HttpResponse {
                        status: 304,
                        body: Vec::new(),
                        signature: None,
                        etag: resp.etag.clone(),
                    });
                }
            }
            Ok(resp.clone())
        }
    }

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("yaime_win_kit_{label}_{nanos}"))
    }

    #[test]
    fn test_keymap_normalizes_alt_tilde_to_toggle() {
        let mods = modifiers_from_flags(false, false, true, false);
        assert_eq!(mods, MOD_OPTION);
        let (vk, out_mods) = normalize_win32_vk(VK_OEM_3, mods);
        assert_eq!(vk, VK_KANJI);
        assert_eq!(out_mods, 0);

        let shift_alt = modifiers_from_flags(true, false, true, false);
        let (vk2, out_mods2) = normalize_win32_vk(VK_OEM_3, shift_alt);
        assert_eq!(vk2, VK_KANJI);
        assert_eq!(out_mods2, MOD_SHIFT);

        assert_eq!(sanitize_win32_chars("a", 0x41, 0), "a");
        assert_eq!(sanitize_win32_chars(" ", 0x20, 0), "");

        let ctrl_only = modifiers_from_flags(false, true, false, false);
        let ctrl_shift = modifiers_from_flags(true, true, false, false);
        assert_eq!(normalize_win32_vk_with_config(VK_SPACE, ctrl_only, true), (VK_KANJI, 0));
        assert_eq!(
            normalize_win32_vk_with_config(VK_SPACE, ctrl_only, false),
            (VK_SPACE, MOD_CONTROL)
        );
        assert_eq!(
            normalize_win32_vk_with_config(VK_SPACE, ctrl_shift, true),
            (VK_SPACE, MOD_CONTROL | MOD_SHIFT)
        );
        assert_eq!(normalize_win32_vk_with_config(VK_OEM_3, mods, true), (VK_KANJI, 0));
        assert_eq!(normalize_win32_vk_with_config(VK_OEM_3, mods, false), (VK_KANJI, 0));
    }

    #[test]
    fn test_version_compare_and_public_key_decode() {
        assert_eq!(
            compare_version("0.3.1", Some("0.3.0")),
            std::cmp::Ordering::Greater
        );
        assert_eq!(
            compare_version("2026.12.16-1200", Some("2026.12.16-1100")),
            std::cmp::Ordering::Greater
        );
        assert_eq!(
            compare_version("0.2.0", Some("0.3.0")),
            std::cmp::Ordering::Less
        );
        assert!(ota::parse_ed25519_public_key(EMBEDDED_DICT_PUBLIC_KEY_B64).is_ok());
        assert!(ota::parse_ed25519_public_key(EMBEDDED_APP_UPDATE_PUBLIC_KEY_B64).is_ok());
        assert_ne!(EMBEDDED_APP_UPDATE_PUBLIC_KEY_B64, EMBEDDED_DICT_PUBLIC_KEY_B64);
    }

    #[test]
    fn test_signed_ota_sync_verifies_ed25519_overlay_reranker_and_rejects_tampering() {
        let root = temp_dir("ota");
        let paths = WinPaths::from_dirs(root.join("data"), Some(root.join("install")));
        let host = WinEngineHost::boot(paths.clone());

        let signing_key = SigningKey::from_bytes(&[7u8; 32]);
        let pub_b64 = BASE64.encode(signing_key.verifying_key().to_bytes());

        let overlay_bytes = r#"{"schema_version":1,"version":"2026.12.17-01","ja_entries":[{"reading":"わーくすてーしょん","surface":"ワークステーション","cost":3200}],"en_entries":[],"ja_corrections":[]}"#.as_bytes();
        let overlay_sha = sha256_hex(overlay_bytes);

        let mut raw_base = b"YAIMEDIC".to_vec();
        raw_base.extend_from_slice(&[0u8; 64]);
        let mut gz_buf = Vec::new();
        {
            let mut enc = GzEncoder::new(&mut gz_buf, Compression::default());
            enc.write_all(&raw_base).unwrap();
            enc.finish().unwrap();
        }

        let fake_gguf = b"GGUF\x03\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00";
        let rr_sha = sha256_hex(fake_gguf);

        let manifest_json = format!(
            r#"{{
  "schema_version": 1,
  "seq": 1,
  "generated_at": "2026-12-17T00:00:00Z",
  "expires_at": "2099-01-01T00:00:00Z",
  "overlay": {{
    "version": "2026.12.17-01",
    "url": "/v1/dict/files/overlay/2026.12.17-01/overlay.json",
    "sha256": "{overlay_sha}",
    "bytes": {}
  }},
  "reranker": {{
    "version": "nazuna-xsmall-q8_0-v1",
    "url": "/v1/dict/files/models/nazuna-xsmall-q8_0.gguf",
    "sha256": "{rr_sha}",
    "bytes": {},
    "license": "Apache-2.0"
  }}
}}"#,
            overlay_bytes.len(),
            fake_gguf.len()
        );
        let sig = signing_key.sign(manifest_json.as_bytes());
        let sig_b64 = BASE64.encode(sig.to_bytes());

        let mut routes = HashMap::new();
        routes.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: manifest_json.as_bytes().to_vec(),
                signature: Some(sig_b64),
                etag: Some("\"v1\"".to_string()),
            },
        );
        routes.insert(
            "https://example.test/v1/dict/files/overlay/2026.12.17-01/overlay.json".to_string(),
            HttpResponse {
                status: 200,
                body: overlay_bytes.to_vec(),
                signature: None,
                etag: None,
            },
        );
        routes.insert(
            "https://example.test/v1/dict/files/models/nazuna-xsmall-q8_0.gguf".to_string(),
            HttpResponse {
                status: 200,
                body: fake_gguf.to_vec(),
                signature: None,
                etag: None,
            },
        );

        let fetcher = MockFetcher { routes };
        // Invalid GGUF body is caught inside YaimeEngine::load_reranker -> EngineRejected or checksum check.
        // Without engine attached, checksum & magic validation pass and files are written cleanly.
        let outcome = sync_dictionary_and_model(
            &fetcher,
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &pub_b64,
            false,
        )
        .expect("signed manifest should sync");
        assert!(outcome.updated_overlay);
        assert!(outcome.updated_reranker);
        assert!(paths.read_reload_stamp().is_some());

        // Reload overlay into real host and confirm host sees updated stamp.
        let reloaded = host.sync_if_needed();
        assert!(reloaded);

        // Tampered signature must fail.
        let bad_sig_res = verify_manifest_signature(
            manifest_json.as_bytes(),
            Some(&BASE64.encode([0u8; 64])),
            &pub_b64,
        );
        assert!(matches!(bad_sig_res, Err(OtaError::BadSignature(_))));

        // App update check is fail-closed with unconfigured embedded key and verifies v2 Ed25519 manifest.
        let app_key = SigningKey::from_bytes(&[11u8; 32]);
        let app_pub_b64 = BASE64.encode(app_key.verifying_key().to_bytes());
        let installer_bytes = b"MZ-fake-installer-payload";
        let installer_sha = sha256_hex(installer_bytes);
        let installer_url =
            "https://example.test/downloads/windows/YAIME-0.7.0-140-x64-setup.exe";
        let v2_body = serde_json::json!({
            "schema_version": 2,
            "kind": "app-update",
            "platform": "windows",
            "seq": 100,
            "generated_at": "2026-12-19T00:00:00Z",
            "expires_at": "2099-12-31T23:59:59Z",
            "version": "0.7.0",
            "build": 140,
            "min_os": "10.0",
            "requires_relogin": false,
            "artifacts": {
                "exe": {
                    "url": "/downloads/windows/YAIME-0.7.0-140-x64-setup.exe",
                    "sha256": installer_sha,
                    "bytes": installer_bytes.len(),
                }
            },
            "download_url": installer_url,
            "installer_url": installer_url,
            "sha256": installer_sha,
            "release_notes": "New!"
        });
        let v2_bytes = serde_json::to_vec(&v2_body).unwrap();
        let v2_sig = BASE64.encode(app_key.sign(&v2_bytes).to_bytes());

        let mut up_routes = HashMap::new();
        up_routes.insert(
            "https://example.test/updates/windows/latest.json".to_string(),
            HttpResponse {
                status: 200,
                body: v2_bytes.clone(),
                signature: Some(v2_sig.clone()),
                etag: None,
            },
        );
        up_routes.insert(
            installer_url.to_string(),
            HttpResponse {
                status: 200,
                body: installer_bytes.to_vec(),
                signature: None,
                etag: None,
            },
        );
        let app_fetcher = MockFetcher { routes: up_routes };

        // Empty key must fail closed.
        assert!(matches!(
            check_windows_app_update_with_keys(
                &app_fetcher,
                &paths,
                "https://example.test/updates/windows/latest.json",
                "0.6.0",
                1,
                ""
            ),
            Err(OtaError::MissingPublicKey)
        ));

        // Embedded production app-update key rejects manifests signed by a different key.
        assert!(matches!(
            check_windows_app_update(
                &app_fetcher,
                &paths,
                "https://example.test/updates/windows/latest.json",
                "0.6.0",
                1
            ),
            Err(OtaError::BadSignature(_))
        ));

        // Dict key must NOT verify app-update manifest (key separation).
        assert!(matches!(
            check_windows_app_update_with_keys(
                &app_fetcher,
                &paths,
                "https://example.test/updates/windows/latest.json",
                "0.6.0",
                1,
                &pub_b64
            ),
            Err(OtaError::BadSignature(_))
        ));

        // Valid dedicated app-update key succeeds and records seq.
        let app_res = check_windows_app_update_with_keys(
            &app_fetcher,
            &paths,
            "https://example.test/updates/windows/latest.json",
            "0.6.0",
            1,
            &app_pub_b64,
        )
        .unwrap();
        assert!(app_res.update_available);
        assert_eq!(app_res.latest_version, "0.7.0");
        assert_eq!(app_res.latest_build, 140);
        assert_eq!(app_res.download_url, installer_url);

        // Verified installer download + lock handle + cleanup on drop.
        let verified = download_verified_installer(
            &app_fetcher,
            &app_res.download_url,
            "example.test",
            &app_res.sha256,
            app_res.bytes,
            &root.join("upd_tmp"),
        )
        .unwrap();
        assert!(verified.path.exists());
        let parent_dir = verified.path.parent().unwrap().to_path_buf();
        drop(verified);
        assert!(!parent_dir.exists());

        // Reject seq rollback, expired manifest, wrong kind/platform, tampered bytes, cross-host URL.
        let mut bad_routes = HashMap::new();
        let make_signed = |val: serde_json::Value| -> HttpResponse {
            let b = serde_json::to_vec(&val).unwrap();
            let s = BASE64.encode(app_key.sign(&b).to_bytes());
            HttpResponse {
                status: 200,
                body: b,
                signature: Some(s),
                etag: None,
            }
        };
        let mut rollback = v2_body.clone();
        rollback["seq"] = serde_json::json!(99);
        bad_routes.insert("https://example.test/updates/windows/latest.json".into(), make_signed(rollback));
        assert!(matches!(
            check_windows_app_update_with_keys(&MockFetcher { routes: bad_routes.clone() }, &paths, "https://example.test/updates/windows/latest.json", "0.6.0", 1, &app_pub_b64),
            Err(OtaError::RollbackRejected { .. })
        ));

        let mut expired = v2_body.clone();
        expired["expires_at"] = serde_json::json!("2020-01-01T00:00:00Z");
        bad_routes.insert("https://example.test/updates/windows/latest.json".into(), make_signed(expired));
        assert!(matches!(
            check_windows_app_update_with_keys(&MockFetcher { routes: bad_routes.clone() }, &paths, "https://example.test/updates/windows/latest.json", "0.6.0", 1, &app_pub_b64),
            Err(OtaError::ManifestExpired(_))
        ));

        let mut wrong_plat = v2_body.clone();
        wrong_plat["platform"] = serde_json::json!("macos");
        bad_routes.insert("https://example.test/updates/windows/latest.json".into(), make_signed(wrong_plat));
        assert!(matches!(
            check_windows_app_update_with_keys(&MockFetcher { routes: bad_routes.clone() }, &paths, "https://example.test/updates/windows/latest.json", "0.6.0", 1, &app_pub_b64),
            Err(OtaError::InvalidArchive(_))
        ));

        let mut wrong_host = v2_body.clone();
        wrong_host["artifacts"]["exe"]["url"] = serde_json::json!("https://evil.example/downloads/windows/YAIME-0.7.0-140-x64-setup.exe");
        bad_routes.insert("https://example.test/updates/windows/latest.json".into(), make_signed(wrong_host));
        assert!(matches!(
            check_windows_app_update_with_keys(&MockFetcher { routes: bad_routes.clone() }, &paths, "https://example.test/updates/windows/latest.json", "0.6.0", 1, &app_pub_b64),
            Err(OtaError::InvalidUrl(_))
        ));

        // Strict semver comparison rejects pre-release strings safely.
        assert_eq!(is_remote_app_newer("0.7.0-beta", 1, "0.6.0", 1), None);
        assert_eq!(is_remote_app_newer("0.6.0", 2, "0.6.0", 1), Some(true));
        assert_eq!(is_remote_app_newer("0.6.0", 1, "0.6.0", 1), Some(false));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_signed_ota_packs_sync_revocation_and_host_reload() {
        let root = temp_dir("ota_packs");
        let paths = WinPaths::from_dirs(root.join("data"), Some(root.join("install")));
        let host = WinEngineHost::boot(paths.clone());

        let signing_key = SigningKey::from_bytes(&[9u8; 32]);
        let pub_b64 = BASE64.encode(signing_key.verifying_key().to_bytes());

        let bundle_json = serde_json::json!({
            "schema_version": 1,
            "version": "2026.12.17-10",
            "packs": [{
                "schema_version": 1,
                "slug": "ai-agent-dev",
                "title": "AI エージェント開発",
                "title_en": "AI Agent Engineering",
                "category": "developer",
                "description": "AI agent workflow terminology",
                "license": "CC0-1.0",
                "maintainers": ["community"],
                "version": "2026.12.17-1",
                "ja": [{ "reading": "わーくつりー", "surface": "ワークツリー", "source_note": "git worktree isolation" }],
                "en": [{ "key": "agentic", "surface": "agentic", "source_note": "AI engineering adjective" }]
            }],
            "revoked": []
        });
        let bundle_bytes = serde_json::to_vec(&bundle_json).unwrap();
        let bundle_sha = sha256_hex(&bundle_bytes);

        let manifest1 = serde_json::json!({
            "schema_version": 1,
            "seq": 1,
            "generated_at": "2026-12-17T10:00:00Z",
            "expires_at": "2099-01-01T00:00:00Z",
            "packs": {
                "bundle": {
                    "version": "2026.12.17-10",
                    "url": "/v1/dict/files/packs/2026.12.17-10/packs-bundle.json",
                    "sha256": bundle_sha,
                    "bytes": bundle_bytes.len(),
                    "pack_count": 1
                },
                "revoked": []
            }
        });
        let m1_bytes = serde_json::to_vec(&manifest1).unwrap();
        let sig1 = BASE64.encode(signing_key.sign(&m1_bytes).to_bytes());

        let mut routes1 = HashMap::new();
        routes1.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m1_bytes,
                signature: Some(sig1),
                etag: Some("\"p1\"".to_string()),
            },
        );
        routes1.insert(
            "https://example.test/v1/dict/files/packs/2026.12.17-10/packs-bundle.json".to_string(),
            HttpResponse {
                status: 200,
                body: bundle_bytes.clone(),
                signature: None,
                etag: None,
            },
        );
        let outcome1 = sync_dictionary_and_model(
            &MockFetcher { routes: routes1 },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &pub_b64,
            false,
        )
        .expect("signed packs manifest should sync");
        assert!(outcome1.updated_packs);

        // Reload via stamp into WinEngineHost; write config & profile as yaime-settings does.
        let mut cfg = host.engine.get_config();
        cfg.packs_enabled = true;
        cfg.enabled_packs = vec!["ai-agent-dev".to_string()];
        let _ = host
            .engine
            .update_config_json(&serde_json::to_string(&cfg).unwrap());
        let profile_json = serde_json::json!({
            "version": 1,
            "enabled": true,
            "roles": ["engineer"],
            "keywords": [{ "reading": "やふ", "surface": "YAFテスト" }],
            "avoid": []
        });
        let _ = std::fs::write(
            paths.data_dir.join("profile.json"),
            serde_json::to_vec(&profile_json).unwrap(),
        );
        paths.bump_reload_stamp();
        assert!(host.sync_if_needed());

        let reloaded_profile: yaime_core::UserProfile =
            serde_json::from_str(&host.engine.get_profile_json()).unwrap();
        assert!(reloaded_profile.enabled);
        assert_eq!(reloaded_profile.roles, vec!["engineer".to_string()]);
        assert_eq!(reloaded_profile.keywords.len(), 1);
        assert_eq!(reloaded_profile.keywords[0].surface, "YAFテスト");

        let listed: Vec<yaime_core::PackMetadata> =
            serde_json::from_str(&host.engine.list_packs_json()).unwrap();
        assert_eq!(listed.len(), 1);
        assert!(listed[0].enabled);

        // Second manifest revokes the pack while keeping bundle version intact.
        let manifest2 = serde_json::json!({
            "schema_version": 1,
            "seq": 2,
            "generated_at": "2026-12-17T11:00:00Z",
            "expires_at": "2099-01-01T00:00:00Z",
            "packs": {
                "bundle": {
                    "version": "2026.12.17-10",
                    "url": "/v1/dict/files/packs/2026.12.17-10/packs-bundle.json",
                    "sha256": bundle_sha,
                    "bytes": bundle_bytes.len(),
                    "pack_count": 1
                },
                "revoked": ["ai-agent-dev"]
            }
        });
        let m2_bytes = serde_json::to_vec(&manifest2).unwrap();
        let sig2 = BASE64.encode(signing_key.sign(&m2_bytes).to_bytes());
        let mut routes2 = HashMap::new();
        routes2.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m2_bytes,
                signature: Some(sig2),
                etag: Some("\"p2\"".to_string()),
            },
        );
        let outcome2 = sync_dictionary_and_model(
            &MockFetcher { routes: routes2 },
            &paths,
            Some(&host.engine),
            "https://example.test/v1/dict/manifest.json",
            &pub_b64,
            true,
        )
        .expect("revocation manifest should sync");
        assert!(outcome2.updated_packs);
        let listed_after: Vec<yaime_core::PackMetadata> =
            serde_json::from_str(&host.engine.list_packs_json()).unwrap();
        assert!(listed_after.is_empty());
        assert!(host.engine.get_config().enabled_packs.is_empty());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_manifest_seq_rollback_expiry_key_rotation_layer_isolation_and_startup_sha() {
        let root = temp_dir("security");
        let paths = WinPaths::from_dirs(root.join("data"), None);
        paths.ensure_dirs();

        let key1 = SigningKey::from_bytes(&[11u8; 32]);
        let key2 = SigningKey::from_bytes(&[22u8; 32]);
        let pub1 = BASE64.encode(key1.verifying_key().to_bytes());
        let pub2 = BASE64.encode(key2.verifying_key().to_bytes());
        let rotated_keys = format!("{pub1},{pub2}");

        let ov_bytes = r#"{"schema_version":1,"version":"2026.12.18-1","ja_entries":[],"en_entries":[],"ja_corrections":[]}"#.as_bytes();
        let ov_sha = sha256_hex(ov_bytes);

        // 1. Key rotation (signed by key2, accepted via rotated_keys) + seq=5 + future expires_at
        let m1 = serde_json::json!({
            "schema_version": 1,
            "seq": 5,
            "generated_at": "2026-12-18T00:00:00Z",
            "expires_at": "2099-01-01T00:00:00Z",
            "overlay": {
                "version": "2026.12.18-1",
                "url": "/v1/dict/files/overlay/2026.12.18-1/overlay.json",
                "sha256": ov_sha,
                "bytes": ov_bytes.len()
            }
        });
        let m1_bytes = serde_json::to_vec(&m1).unwrap();
        let sig1 = BASE64.encode(key2.sign(&m1_bytes).to_bytes());
        let mut routes1 = HashMap::new();
        routes1.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m1_bytes,
                signature: Some(sig1),
                etag: None,
            },
        );
        routes1.insert(
            "https://example.test/v1/dict/files/overlay/2026.12.18-1/overlay.json".to_string(),
            HttpResponse {
                status: 200,
                body: ov_bytes.to_vec(),
                signature: None,
                etag: None,
            },
        );
        let out1 = sync_dictionary_and_model(
            &MockFetcher { routes: routes1 },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &rotated_keys,
            true,
        )
        .expect("key2 rotated manifest should succeed");
        assert!(out1.updated_overlay);

        // 2. Seq rollback (seq=4 < 5) must be rejected fatally
        let m_rollback = serde_json::json!({
            "schema_version": 1,
            "seq": 4,
            "expires_at": "2099-01-01T00:00:00Z"
        });
        let mr_bytes = serde_json::to_vec(&m_rollback).unwrap();
        let sig_rb = BASE64.encode(key1.sign(&mr_bytes).to_bytes());
        let mut routes_rb = HashMap::new();
        routes_rb.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: mr_bytes,
                signature: Some(sig_rb),
                etag: None,
            },
        );
        let err_rb = sync_dictionary_and_model(
            &MockFetcher { routes: routes_rb },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &rotated_keys,
            true,
        )
        .unwrap_err();
        assert!(matches!(
            err_rb,
            OtaError::RollbackRejected {
                remote_seq: 4,
                current_seq: 5
            }
        ));

        // 3. Expired manifest must be rejected fatally
        let m_exp = serde_json::json!({
            "schema_version": 1,
            "seq": 6,
            "expires_at": "2020-01-01T00:00:00Z"
        });
        let m_exp_bytes = serde_json::to_vec(&m_exp).unwrap();
        let sig_exp = BASE64.encode(key1.sign(&m_exp_bytes).to_bytes());
        let mut routes_exp = HashMap::new();
        routes_exp.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m_exp_bytes,
                signature: Some(sig_exp),
                etag: None,
            },
        );
        let err_exp = sync_dictionary_and_model(
            &MockFetcher { routes: routes_exp },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &rotated_keys,
            true,
        )
        .unwrap_err();
        assert!(matches!(err_exp, OtaError::ManifestExpired(_)));

        // 3b. Validly signed pre-v0.5 manifest missing `seq` must be rejected
        let m_no_seq = serde_json::json!({
            "schema_version": 1,
            "expires_at": "2099-01-01T00:00:00Z"
        });
        let m_no_seq_bytes = serde_json::to_vec(&m_no_seq).unwrap();
        let sig_no_seq = BASE64.encode(key1.sign(&m_no_seq_bytes).to_bytes());
        let mut routes_no_seq = HashMap::new();
        routes_no_seq.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m_no_seq_bytes,
                signature: Some(sig_no_seq),
                etag: None,
            },
        );
        let err_no_seq = sync_dictionary_and_model(
            &MockFetcher { routes: routes_no_seq },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &rotated_keys,
            true,
        )
        .unwrap_err();
        assert!(matches!(err_no_seq, OtaError::RollbackRejected { .. }));

        // 3c. Validly signed pre-v0.5 manifest missing `expires_at` must be rejected
        let m_no_exp = serde_json::json!({
            "schema_version": 1,
            "seq": 6
        });
        let m_no_exp_bytes = serde_json::to_vec(&m_no_exp).unwrap();
        let sig_no_exp = BASE64.encode(key1.sign(&m_no_exp_bytes).to_bytes());
        let mut routes_no_exp = HashMap::new();
        routes_no_exp.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m_no_exp_bytes,
                signature: Some(sig_no_exp),
                etag: None,
            },
        );
        let err_no_exp = sync_dictionary_and_model(
            &MockFetcher { routes: routes_no_exp },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &rotated_keys,
            true,
        )
        .unwrap_err();
        assert!(matches!(err_no_exp, OtaError::ManifestExpired(_)));

        // 4. Stale single layer (overlay 2026.12.17-1 < 2026.12.18-1) is skipped rather than blocking packs!
        let pack_bundle = serde_json::json!({
            "schema_version": 1,
            "version": "2026.12.18-1",
            "packs": [],
            "revoked": []
        });
        let pb_bytes = serde_json::to_vec(&pack_bundle).unwrap();
        let pb_sha = sha256_hex(&pb_bytes);
        let m_iso = serde_json::json!({
            "schema_version": 1,
            "seq": 6,
            "expires_at": "2099-01-01T00:00:00Z",
            "overlay": {
                "version": "2026.12.17-1",
                "url": "/v1/dict/files/overlay/2026.12.17-1/overlay.json",
                "sha256": ov_sha,
                "bytes": ov_bytes.len()
            },
            "packs": {
                "bundle": {
                    "version": "2026.12.18-1",
                    "url": "/v1/dict/files/packs/2026.12.18-1/packs-bundle.json",
                    "sha256": pb_sha,
                    "bytes": pb_bytes.len(),
                    "pack_count": 0
                },
                "revoked": []
            }
        });
        let m_iso_bytes = serde_json::to_vec(&m_iso).unwrap();
        let sig_iso = BASE64.encode(key1.sign(&m_iso_bytes).to_bytes());
        let mut routes_iso = HashMap::new();
        routes_iso.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m_iso_bytes,
                signature: Some(sig_iso),
                etag: None,
            },
        );
        routes_iso.insert(
            "https://example.test/v1/dict/files/packs/2026.12.18-1/packs-bundle.json".to_string(),
            HttpResponse {
                status: 200,
                body: pb_bytes,
                signature: None,
                etag: None,
            },
        );
        let out_iso = sync_dictionary_and_model(
            &MockFetcher { routes: routes_iso },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &rotated_keys,
            true,
        )
        .expect("stale overlay must be isolated so packs still update");
        assert!(!out_iso.updated_overlay);
        assert!(out_iso.updated_packs);

        // 5. Startup SHA-256 tamper check purges corrupted cached overlay on WinEngineHost::boot
        let state = ActiveDictCacheState::load(&paths);
        let cached_ov_path = paths.dicts_dir.join(state.overlay_file.as_ref().unwrap());
        assert!(cached_ov_path.is_file());
        fs::write(&cached_ov_path, b"{\"tampered\":true}").unwrap();
        let host = WinEngineHost::boot(paths.clone());
        assert!(!cached_ov_path.exists());
        let _ = host.engine.dict_info_json();

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_ota_prefers_converter_over_reranker_and_falls_back() {
        let root = temp_dir("ota_converter_pref");
        let paths = WinPaths::from_dirs(root.join("data"), Some(root.join("install")));

        let signing_key = SigningKey::from_bytes(&[9u8; 32]);
        let pub_b64 = BASE64.encode(signing_key.verifying_key().to_bytes());

        let old_gguf = b"GGUF\x03\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00";
        let old_sha = sha256_hex(old_gguf);
        let new_gguf = b"GGUF\x03\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00";
        let new_sha = sha256_hex(new_gguf);

        // Step 1: manifest with only `reranker` falls back cleanly.
        let m1 = format!(
            r#"{{"schema_version":1,"seq":1,"generated_at":"2026-12-17T00:00:00Z","expires_at":"2099-01-01T00:00:00Z","reranker":{{"version":"2026.12.17-nazuna","url":"/v1/dict/files/models/old.gguf","sha256":"{old_sha}","bytes":{}}}}}"#,
            old_gguf.len()
        );
        let sig1 = BASE64.encode(signing_key.sign(m1.as_bytes()).to_bytes());
        let mut routes1 = HashMap::new();
        routes1.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m1.as_bytes().to_vec(),
                signature: Some(sig1),
                etag: None,
            },
        );
        routes1.insert(
            "https://example.test/v1/dict/files/models/old.gguf".to_string(),
            HttpResponse {
                status: 200,
                body: old_gguf.to_vec(),
                signature: None,
                etag: None,
            },
        );
        let out1 = sync_dictionary_and_model(
            &MockFetcher { routes: routes1 },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &pub_b64,
            false,
        )
        .expect("reranker fallback should sync");
        assert!(out1.updated_reranker);
        assert_eq!(
            ActiveDictCacheState::load(&paths).reranker_version.as_deref(),
            Some("2026.12.17-nazuna")
        );

        // Step 2: manifest with both `reranker` and newer `converter` prefers `converter`.
        let m2 = format!(
            r#"{{"schema_version":1,"seq":2,"generated_at":"2026-12-18T00:00:00Z","expires_at":"2099-01-01T00:00:00Z","reranker":{{"version":"2026.12.17-nazuna","url":"/v1/dict/files/models/old.gguf","sha256":"{old_sha}","bytes":{}}},"converter":{{"version":"2026.12.18-yaime-k2k","url":"/v1/dict/files/models/new.gguf","sha256":"{new_sha}","bytes":{}}}}}"#,
            old_gguf.len(),
            new_gguf.len()
        );
        let sig2 = BASE64.encode(signing_key.sign(m2.as_bytes()).to_bytes());
        let mut routes2 = HashMap::new();
        routes2.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m2.as_bytes().to_vec(),
                signature: Some(sig2),
                etag: None,
            },
        );
        routes2.insert(
            "https://example.test/v1/dict/files/models/new.gguf".to_string(),
            HttpResponse {
                status: 200,
                body: new_gguf.to_vec(),
                signature: None,
                etag: None,
            },
        );
        let out2 = sync_dictionary_and_model(
            &MockFetcher { routes: routes2 },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &pub_b64,
            false,
        )
        .expect("converter should take priority over reranker");
        assert!(out2.updated_reranker);
        let st2 = ActiveDictCacheState::load(&paths);
        assert_eq!(st2.reranker_version.as_deref(), Some("2026.12.18-yaime-k2k"));
        assert_eq!(st2.reranker_sha256.as_deref(), Some(new_sha.as_str()));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_ota_prefers_converter_v2_over_converter_and_reranker() {
        let root = temp_dir("ota_converter_v2_pref");
        let paths = WinPaths::from_dirs(root.join("data"), Some(root.join("install")));

        let signing_key = SigningKey::from_bytes(&[11u8; 32]);
        let pub_b64 = BASE64.encode(signing_key.verifying_key().to_bytes());

        let old_gguf = b"GGUF\x03\x00\x00\x00\x01\x00\x00\x00\x00\x00\x00\x00";
        let old_sha = sha256_hex(old_gguf);
        let v1_gguf = b"GGUF\x03\x00\x00\x00\x02\x00\x00\x00\x00\x00\x00\x00";
        let v1_sha = sha256_hex(v1_gguf);
        let v2_gguf = b"GGUF\x03\x00\x00\x00\x03\x00\x00\x00\x00\x00\x00\x00";
        let v2_sha = sha256_hex(v2_gguf);

        let m = format!(
            r#"{{"schema_version":1,"seq":3,"generated_at":"2026-12-21T00:00:00Z","expires_at":"2099-01-01T00:00:00Z","future_field":{{"ok":true}},"reranker":{{"version":"2026.12.17-nazuna","url":"/v1/dict/files/models/old.gguf","sha256":"{old_sha}","bytes":{}}},"converter":{{"version":"2026.12.18-yaime-k2k-v1","url":"/v1/dict/files/models/v1.gguf","sha256":"{v1_sha}","bytes":{}}},"converter_v2":{{"version":"2026.12.21-yaime-k2k-v2","url":"/v1/dict/files/models/v2.gguf","sha256":"{v2_sha}","bytes":{}}}}}"#,
            old_gguf.len(),
            v1_gguf.len(),
            v2_gguf.len()
        );
        let sig = BASE64.encode(signing_key.sign(m.as_bytes()).to_bytes());
        let mut routes = HashMap::new();
        routes.insert(
            "https://example.test/v1/dict/manifest.json".to_string(),
            HttpResponse {
                status: 200,
                body: m.as_bytes().to_vec(),
                signature: Some(sig),
                etag: None,
            },
        );
        routes.insert(
            "https://example.test/v1/dict/files/models/v2.gguf".to_string(),
            HttpResponse {
                status: 200,
                body: v2_gguf.to_vec(),
                signature: None,
                etag: None,
            },
        );
        let out = sync_dictionary_and_model(
            &MockFetcher { routes },
            &paths,
            None,
            "https://example.test/v1/dict/manifest.json",
            &pub_b64,
            false,
        )
        .expect("converter_v2 should take priority over converter and reranker");
        assert!(out.updated_reranker);
        let st = ActiveDictCacheState::load(&paths);
        assert_eq!(st.reranker_version.as_deref(), Some("2026.12.21-yaime-k2k-v2"));
        assert_eq!(st.reranker_sha256.as_deref(), Some(v2_sha.as_str()));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_win_engine_host_loads_and_reloads_project_packs() {
        let root = temp_dir("project_packs");
        let paths = WinPaths::from_dirs(root.join("data"), Some(root.join("install")));
        let pp_dir = paths.data_dir.join("project_packs");
        fs::create_dir_all(&pp_dir).unwrap();

        let pack1 = serde_json::json!({
            "schema_version": 1,
            "slug": "proj-alpha",
            "title": "Project Alpha",
            "title_en": "Project Alpha",
            "category": "project",
            "description": "Local project terms",
            "license": "CC0-1.0",
            "maintainers": ["local"],
            "version": "2026.12.19-1",
            "ja": [{ "reading": "あるふぁぷろじぇくと", "surface": "AlphaProject", "source_note": "test" }],
            "en": [{ "key": "alphapkg", "surface": "AlphaPkg", "source_note": "test" }]
        });
        fs::write(
            pp_dir.join("proj-alpha.json"),
            serde_json::to_vec(&pack1).unwrap(),
        )
        .unwrap();

        let host = WinEngineHost::boot(paths.clone());
        let info1 = host.engine.dict_info_json();
        assert!(
            info1.contains("proj-alpha") || host.engine.list_packs_json().contains("proj-alpha"),
            "expected proj-alpha loaded at boot; dict_info={info1}, packs={}",
            host.engine.list_packs_json()
        );

        let pack2 = serde_json::json!({
            "schema_version": 1,
            "slug": "proj-beta",
            "title": "Project Beta",
            "title_en": "Project Beta",
            "category": "project",
            "description": "Second local project terms",
            "license": "CC0-1.0",
            "maintainers": ["local"],
            "version": "2026.12.19-1",
            "ja": [{ "reading": "べーたぷろじぇくと", "surface": "BetaProject", "source_note": "test" }],
            "en": [{ "key": "betapkg", "surface": "BetaPkg", "source_note": "test" }]
        });
        fs::write(
            pp_dir.join("proj-beta.json"),
            serde_json::to_vec(&pack2).unwrap(),
        )
        .unwrap();
        paths.bump_reload_stamp();
        assert!(host.sync_if_needed());

        let packs_json = host.engine.list_packs_json();
        assert!(
            packs_json.contains("proj-alpha") && packs_json.contains("proj-beta"),
            "expected both project packs after reload; packs={packs_json}"
        );

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn test_s2_manifest_forward_compat_unknown_keys_and_lang() {
        let signing_key = SigningKey::from_bytes(&[19u8; 32]);
        let pub_b64 = BASE64.encode(signing_key.verifying_key().to_bytes());
        let manifest_bytes = serde_json::json!({
            "schema_version": 1,
            "seq": 42,
            "generated_at": "2026-12-20T00:00:00Z",
            "expires_at": "2027-01-20T00:00:00Z",
            "lang": "ja",
            "future_ext": { "v": 2, "features": ["ko-beta"] },
            "overlay": {
                "version": "2026.12.20-1",
                "url": "https://yaime.caprer.co.jp/v1/dict/overlay.json",
                "sha256": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
                "lang": "ja"
            }
        })
        .to_string()
        .into_bytes();
        let sig_b64 = BASE64.encode(signing_key.sign(&manifest_bytes).to_bytes());
        verify_manifest_signature(&manifest_bytes, Some(&sig_b64), &pub_b64)
            .expect("signed forward-compat manifest must verify");
        let parsed: crate::ota::DictManifest = serde_json::from_slice(&manifest_bytes)
            .expect("DictManifest must ignore unknown keys and optional lang");
        assert_eq!(parsed.seq, Some(42));
        assert_eq!(
            parsed.overlay.as_ref().map(|o| o.version.as_str()),
            Some("2026.12.20-1")
        );
    }

    #[test]
    fn test_emit_mini_dict_for_ci() {
        let bytes = yaime_dict::build_mini_test_dict();
        assert!(bytes.starts_with(b"YAIMEDIC"));
        if let Some(out_path) = std::env::var_os("YAIME_WRITE_MINI_DICT") {
            let path = std::path::PathBuf::from(out_path);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).expect("create mini dict parent dir");
            }
            fs::write(&path, &bytes).expect("write mini dict for CI");
            let reread = fs::read(&path).expect("read back mini dict");
            assert!(reread.starts_with(b"YAIMEDIC"));
        }
    }
}
