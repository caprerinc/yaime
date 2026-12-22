use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use yaime_dict::packs::{is_valid_pack_slug, MAX_PACK_BUNDLE_BYTES};
use yaime_dict::{atomic_write, CommunityPack, Dictionary};

/// Returns the directory where per-project packs are persisted (`<data_dir>/project_packs`).
pub fn project_packs_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("project_packs")
}

#[cfg(unix)]
fn enforce_private_file_perms(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn enforce_private_file_perms(_path: &Path) {}

/// Validates and atomically persists a project `CommunityPack` as `<slug>.json` with mode `0600`.
pub fn save_project_pack(data_dir: &Path, pack: &CommunityPack) -> Result<PathBuf, String> {
    if !is_valid_pack_slug(&pack.slug) {
        return Err(format!("invalid project pack slug: {:?}", pack.slug));
    }
    let validated = pack.clone().validated()?;
    let dir = project_packs_dir(data_dir);
    let path = dir.join(format!("{}.json", validated.slug));
    let json = serde_json::to_vec_pretty(&validated)
        .map_err(|e| format!("failed to serialize project pack {}: {}", validated.slug, e))?;
    atomic_write(&path, &json)
        .map_err(|e| format!("failed to write project pack {}: {}", validated.slug, e))?;
    enforce_private_file_perms(&path);
    Ok(path)
}

/// Loads all valid `*.json` project packs from `project_packs_dir(data_dir)`, sorted by `slug`.
pub fn load_project_packs(data_dir: &Path, base_dict: Option<&Dictionary>) -> Vec<CommunityPack> {
    let dir = project_packs_dir(data_dir);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };

    let mut packs = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(file_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if file_name.starts_with('.') {
            continue;
        }
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(&path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        if meta.len() as usize > MAX_PACK_BUNDLE_BYTES {
            continue;
        }
        let Ok(bytes) = fs::read(&path) else {
            continue;
        };
        let Ok(mut pack) = CommunityPack::from_json_bytes(&bytes) else {
            continue;
        };
        if let Some(dict) = base_dict {
            pack.en.retain(|e| !dict.base_has_en_key(&e.key));
        }
        packs.push(pack);
    }

    packs.sort_by(|a, b| a.slug.cmp(&b.slug));
    packs.dedup_by(|a, b| a.slug == b.slug);
    packs
}

/// Validates `slug` to prevent path traversal and removes `<slug>.json` if it exists.
pub fn delete_project_pack(data_dir: &Path, slug: &str) -> Result<bool, String> {
    if !is_valid_pack_slug(slug) {
        return Err(format!("invalid project pack slug: {:?}", slug));
    }
    let path = project_packs_dir(data_dir).join(format!("{}.json", slug));
    let meta = match fs::symlink_metadata(&path) {
        Ok(m) => m,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(false),
        Err(e) => return Err(format!("failed to stat project pack {}: {}", slug, e)),
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(format!("refusing to delete non-regular pack file: {:?}", path));
    }
    match fs::remove_file(&path) {
        Ok(()) => Ok(true),
        Err(e) if e.kind() == ErrorKind::NotFound => Ok(false),
        Err(e) => Err(format!("failed to delete project pack {}: {}", slug, e)),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use yaime_dict::{build_mini_test_dict, generate_project_pack, PackEnEntry, ProjectPackOptions};

    static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "yaime_core_{}_{}_{}",
                prefix,
                std::process::id(),
                id
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).expect("create temp dir");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn make_sample_pack(slug: &str, entries: Vec<(&str, &str)>) -> CommunityPack {
        CommunityPack {
            schema_version: 1,
            slug: slug.to_string(),
            title: format!("Project {}", slug),
            title_en: format!("Project {}", slug),
            category: "project".to_string(),
            description: "Sample project pack".to_string(),
            license: "CC0-1.0".to_string(),
            maintainers: vec!["local".to_string()],
            version: "local-1".to_string(),
            ja: Vec::new(),
            en: entries
                .into_iter()
                .map(|(k, s)| PackEnEntry {
                    key: k.to_string(),
                    surface: s.to_string(),
                    source_note: String::new(),
                })
                .collect(),
        }
    }

    #[test]
    fn test_save_load_and_delete_project_packs() {
        let tmp = TempDir::new("proj_packs_crud");
        let data_dir = &tmp.path;

        let zeta = make_sample_pack("project-zeta", vec![("zetacore", "ZetaCore")]);
        let alpha = make_sample_pack("project-alpha", vec![("alphawidget", "AlphaWidget")]);

        let zeta_path = save_project_pack(data_dir, &zeta).expect("save zeta");
        let alpha_path = save_project_pack(data_dir, &alpha).expect("save alpha");
        assert_eq!(zeta_path, project_packs_dir(data_dir).join("project-zeta.json"));
        assert!(alpha_path.is_file());

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode_z = fs::metadata(&zeta_path).unwrap().permissions().mode() & 0o777;
            let mode_a = fs::metadata(&alpha_path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode_z, 0o600);
            assert_eq!(mode_a, 0o600);
        }

        let loaded = load_project_packs(data_dir, None);
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].slug, "project-alpha");
        assert_eq!(loaded[1].slug, "project-zeta");
        assert_eq!(loaded[0], alpha);
        assert_eq!(loaded[1], zeta);

        assert!(delete_project_pack(data_dir, "project-alpha").expect("delete alpha"));
        assert!(!delete_project_pack(data_dir, "project-alpha").expect("delete missing"));
        let after_del = load_project_packs(data_dir, None);
        assert_eq!(after_del.len(), 1);
        assert_eq!(after_del[0].slug, "project-zeta");
    }

    #[test]
    fn test_load_skips_corrupt_json_and_filters_base_dict_collisions() {
        let tmp = TempDir::new("proj_packs_corrupt");
        let data_dir = &tmp.path;
        let dir = project_packs_dir(data_dir);
        fs::create_dir_all(&dir).unwrap();

        fs::write(dir.join("corrupt.json"), b"{not valid json").unwrap();
        fs::write(
            dir.join("bad_license.json"),
            br#"{"schema_version":1,"slug":"bad-lic","title":"Bad","description":"x","license":"GPL-3.0","version":"1","ja":[],"en":[]}"#,
        )
        .unwrap();
        fs::write(dir.join("ignore.txt"), b"not json").unwrap();
        fs::write(dir.join(".hidden.json"), b"{}").unwrap();

        let pack_with_collision = make_sample_pack(
            "project-mixed",
            vec![("github", "GitHub"), ("beamnode", "BeamNode")],
        );
        save_project_pack(data_dir, &pack_with_collision).unwrap();

        let mini = Dictionary::from_bytes(build_mini_test_dict()).unwrap();
        let loaded = load_project_packs(data_dir, Some(&mini));
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].slug, "project-mixed");
        assert_eq!(loaded[0].en.len(), 1);
        assert_eq!(loaded[0].en[0].key, "beamnode");
    }

    #[test]
    fn test_rejects_invalid_slug_and_path_traversal() {
        let tmp = TempDir::new("proj_packs_traversal");
        let data_dir = &tmp.path;

        // Place a sentinel outside project_packs/ to confirm traversal cannot touch it.
        let sentinel = data_dir.join("sentinel.json");
        fs::write(&sentinel, b"{}").unwrap();

        for bad_slug in [
            "",
            ".",
            "..",
            "../sentinel",
            "../../etc/passwd",
            "sub/dir",
            "sub\\dir",
            "UpperCase",
            "bad--slug",
            "trailing-",
            "-leading",
            "a",
        ] {
            let mut pack = make_sample_pack("project-valid", vec![]);
            pack.slug = bad_slug.to_string();
            assert!(
                save_project_pack(data_dir, &pack).is_err(),
                "expected save error for {:?}",
                bad_slug
            );
            assert!(
                delete_project_pack(data_dir, bad_slug).is_err(),
                "expected delete error for {:?}",
                bad_slug
            );
        }

        assert!(sentinel.exists());
    }

    #[test]
    fn test_generate_save_load_roundtrip() {
        let repo = TempDir::new("proj_repo_src");
        let data = TempDir::new("proj_data_dst");
        fs::write(
            repo.path.join("Cargo.toml"),
            "[package]\nname = \"yaime-sample-crate\"\n",
        )
        .unwrap();
        fs::write(
            repo.path.join("lib.rs"),
            "pub struct CustomLatticeNode {}\n",
        )
        .unwrap();

        let mini = Dictionary::from_bytes(build_mini_test_dict()).unwrap();
        let report = generate_project_pack(
            &ProjectPackOptions {
                repo_root: repo.path.clone(),
                ..Default::default()
            },
            Some(&mini),
        )
        .unwrap();

        save_project_pack(&data.path, &report.pack).unwrap();
        let loaded = load_project_packs(&data.path, Some(&mini));
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0], report.pack);
    }
}
