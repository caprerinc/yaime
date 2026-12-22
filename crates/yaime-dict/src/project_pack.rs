use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

use crate::packs::{
    contains_pii_or_spam, is_allowed_pack_surface_char, is_valid_pack_slug, validate_pack_en_key,
    validate_pack_surface, CommunityPack, PackEnEntry, MAX_PACK_ENTRIES,
};
use crate::reader::Dictionary;

const DEFAULT_MAX_ENTRIES: usize = 200;
const DEFAULT_MAX_FILES: usize = 2000;
const DEFAULT_MAX_FILE_BYTES: usize = 256 * 1024;
const BINARY_SNIFF_BYTES: usize = 512;

const SKIPPED_DIRS: &[&str] = &[
    ".git",
    "target",
    "node_modules",
    "build",
    "dist",
    ".next",
    ".venv",
    "__pycache__",
    "vendor",
    ".cargo",
];

const BOILERPLATE_KEYS: &[&str] = &[
    "main", "new", "default", "self", "super", "test", "tests", "init", "config", "error",
    "result", "value", "data", "item", "items", "name", "path", "file", "dir", "index", "args",
    "opts", "ctx", "req", "res", "impl", "from", "into", "true", "false", "null", "none", "some",
    "return", "async", "await", "const", "static", "struct", "enum", "trait", "class", "func",
    "type",
];

const BOOST_MANIFEST: usize = 50;
const BOOST_CODE_DEF: usize = 10;
const BOOST_MARKDOWN: usize = 2;

#[derive(Debug, Clone)]
pub struct ProjectPackOptions {
    pub repo_root: PathBuf,
    pub slug: Option<String>,
    pub title: Option<String>,
    pub max_entries: usize,
    pub max_files: usize,
    pub max_file_bytes: usize,
}

impl Default for ProjectPackOptions {
    fn default() -> Self {
        Self {
            repo_root: PathBuf::from("."),
            slug: None,
            title: None,
            max_entries: DEFAULT_MAX_ENTRIES,
            max_files: DEFAULT_MAX_FILES,
            max_file_bytes: DEFAULT_MAX_FILE_BYTES,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ProjectPackReport {
    pub pack: CommunityPack,
    pub files_scanned: usize,
    pub candidates_extracted: usize,
    pub rejected_secrets: usize,
    pub rejected_collisions: usize,
    pub rejected_invalid: usize,
}

/// Sanitizes an arbitrary project name into a `"project-<slug>"` string accepted by
/// `is_valid_pack_slug`.
pub fn sanitize_project_slug(name: &str) -> String {
    const PREFIX: &str = "project-";
    const MAX_BODY_LEN: usize = 48 - PREFIX.len();

    let mut body = String::new();
    let mut prev_dash = true; // skip leading dashes
    for ch in name.trim().chars() {
        let lower = ch.to_ascii_lowercase();
        if lower.is_ascii_lowercase() || lower.is_ascii_digit() {
            body.push(lower);
            prev_dash = false;
        } else if !prev_dash {
            body.push('-');
            prev_dash = true;
        }
    }
    while body.ends_with('-') {
        body.pop();
    }

    let stripped = if let Some(rest) = body.strip_prefix(PREFIX) {
        let r = rest.trim_matches('-');
        if !r.is_empty() {
            r.to_string()
        } else {
            body
        }
    } else {
        body
    };

    let mut truncated = String::with_capacity(MAX_BODY_LEN);
    for ch in stripped.chars().take(MAX_BODY_LEN) {
        truncated.push(ch);
    }
    while truncated.ends_with('-') {
        truncated.pop();
    }

    let final_body = if truncated.is_empty() {
        "local".to_string()
    } else {
        truncated
    };
    let candidate = format!("{}{}", PREFIX, final_body);
    if is_valid_pack_slug(&candidate) {
        candidate
    } else {
        "project-local".to_string()
    }
}

#[derive(Debug, Clone)]
struct CandidateAcc {
    surface: String,
    key: String,
    priority_boost: usize,
    frequency_count: usize,
}

#[derive(Debug, Clone)]
struct ExtractedRaw {
    surface: String,
    boost: usize,
}

#[derive(Debug, Default)]
struct RawExtraction {
    tokens: Vec<ExtractedRaw>,
    project_name_hint: Option<String>,
}

/// Scans a repository and builds a validated `CommunityPack` of project-specific English/code terms.
pub fn generate_project_pack(
    opts: &ProjectPackOptions,
    base_dict: Option<&Dictionary>,
) -> Result<ProjectPackReport, String> {
    if !opts.repo_root.is_dir() {
        return Err(format!(
            "repo_root is not a directory: {}",
            opts.repo_root.display()
        ));
    }

    let rel_files = discover_files(&opts.repo_root, opts.max_files);
    let mut files_scanned = 0usize;
    let mut raw_tokens: Vec<ExtractedRaw> = Vec::new();
    let mut root_manifest_name: Option<String> = None;

    for rel_path in rel_files {
        if should_skip_rel_path(&rel_path) {
            continue;
        }
        let kind = match classify_path(&rel_path) {
            Some(k) => k,
            None => continue,
        };
        let full_path = opts.repo_root.join(&rel_path);
        let Ok(meta) = fs::symlink_metadata(&full_path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        if meta.len() as usize > opts.max_file_bytes {
            continue;
        }
        let Some(text) = read_text_file_bounded(&full_path, opts.max_file_bytes) else {
            continue;
        };

        files_scanned += 1;
        let extracted = extract_from_file(kind, &text);
        if root_manifest_name.is_none() && rel_path.components().count() == 1 {
            root_manifest_name = extracted.project_name_hint;
        }
        raw_tokens.extend(extracted.tokens);
    }

    let mut by_surface: HashMap<String, CandidateAcc> = HashMap::new();
    let mut candidates_extracted = 0usize;
    let mut rejected_secrets = 0usize;
    let mut rejected_collisions = 0usize;
    let mut rejected_invalid = 0usize;

    for tok in raw_tokens {
        let surface = tok.surface.trim();
        if surface.is_empty() {
            continue;
        }
        let key = surface.to_ascii_lowercase();
        if is_boilerplate_key(&key) {
            continue;
        }
        candidates_extracted += 1;

        if is_secret_or_pii_token(surface) {
            rejected_secrets += 1;
            continue;
        }
        if !validate_pack_en_key(&key) || !validate_pack_surface(surface) {
            rejected_invalid += 1;
            continue;
        }
        if let Some(dict) = base_dict {
            if dict.base_has_en_key(&key) {
                rejected_collisions += 1;
                continue;
            }
        }

        let entry = by_surface
            .entry(surface.to_string())
            .or_insert_with(|| CandidateAcc {
                surface: surface.to_string(),
                key,
                priority_boost: tok.boost,
                frequency_count: 0,
            });
        entry.priority_boost = entry.priority_boost.max(tok.boost);
        entry.frequency_count += 1;
    }

    // Deduplicate by lowercase key keeping the highest-scored surface variant.
    let mut by_key: HashMap<String, CandidateAcc> = HashMap::new();
    for acc in by_surface.into_values() {
        let key = acc.key.clone();
        match by_key.get(&key) {
            Some(prev) => {
                let prev_score = prev.priority_boost + prev.frequency_count;
                let cur_score = acc.priority_boost + acc.frequency_count;
                if cur_score > prev_score
                    || (cur_score == prev_score && acc.surface < prev.surface)
                {
                    by_key.insert(key, acc);
                }
            }
            None => {
                by_key.insert(key, acc);
            }
        }
    }

    let mut ranked: Vec<CandidateAcc> = by_key.into_values().collect();
    ranked.sort_by(|a, b| {
        let sa = a.priority_boost + a.frequency_count;
        let sb = b.priority_boost + b.frequency_count;
        sb.cmp(&sa).then_with(|| a.surface.cmp(&b.surface))
    });

    let entry_limit = opts.max_entries.min(MAX_PACK_ENTRIES);
    ranked.truncate(entry_limit);

    let dir_name = fs::canonicalize(&opts.repo_root)
        .ok()
        .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()))
        .filter(|s| !s.is_empty());
    let base_name = dir_name
        .or(root_manifest_name)
        .unwrap_or_else(|| "local".to_string());

    let slug = match opts.slug.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(explicit) if is_valid_pack_slug(explicit) => explicit.to_string(),
        Some(explicit) => sanitize_project_slug(explicit),
        None => sanitize_project_slug(&base_name),
    };

    let raw_title = opts
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(&base_name);
    let title = sanitize_pack_title(raw_title, 48, "Local Project");
    let title_en = sanitize_pack_title(raw_title, 64, "Local Project");
    let description = sanitize_pack_description(
        &format!("Project terms extracted from {}", title),
        "Local project terms pack",
    );

    let mut en_entries: Vec<PackEnEntry> = ranked
        .into_iter()
        .map(|c| PackEnEntry {
            key: c.key,
            surface: c.surface,
            source_note: String::new(),
        })
        .collect();

    let pack = build_validated_pack(slug, title, title_en, description, &mut en_entries, &mut rejected_invalid)?;

    Ok(ProjectPackReport {
        pack,
        files_scanned,
        candidates_extracted,
        rejected_secrets,
        rejected_collisions,
        rejected_invalid,
    })
}

fn build_validated_pack(
    slug: String,
    title: String,
    title_en: String,
    description: String,
    en_entries: &mut Vec<PackEnEntry>,
    rejected_invalid: &mut usize,
) -> Result<CommunityPack, String> {
    // Filter individually first so validation never drops the whole pack on an unexpected edge case.
    let mut filtered = Vec::with_capacity(en_entries.len());
    let mut seen = HashSet::new();
    for entry in en_entries.drain(..) {
        let key = entry.key.trim().to_ascii_lowercase();
        let surface = entry.surface.trim();
        let single_ok = validate_pack_en_key(&key)
            && validate_pack_surface(surface)
            && CommunityPack {
                schema_version: 1,
                slug: slug.clone(),
                title: title.clone(),
                title_en: title_en.clone(),
                category: "project".to_string(),
                description: description.clone(),
                license: "CC0-1.0".to_string(),
                maintainers: vec!["local".to_string()],
                version: "local-1".to_string(),
                ja: Vec::new(),
                en: vec![PackEnEntry {
                    key: key.clone(),
                    surface: surface.to_string(),
                    source_note: String::new(),
                }],
            }
            .validated()
            .is_ok();
        if single_ok && seen.insert(key.clone()) {
            filtered.push(PackEnEntry {
                key,
                surface: surface.to_string(),
                source_note: String::new(),
            });
        } else if !single_ok {
            *rejected_invalid += 1;
        }
    }

    CommunityPack {
        schema_version: 1,
        slug,
        title,
        title_en,
        category: "project".to_string(),
        description,
        license: "CC0-1.0".to_string(),
        maintainers: vec!["local".to_string()],
        version: "local-1".to_string(),
        ja: Vec::new(),
        en: filtered,
    }
    .validated()
}

fn sanitize_pack_title(raw: &str, max_chars: usize, fallback: &str) -> String {
    let mut cleaned = String::new();
    let mut prev_space = true;
    for ch in raw.chars() {
        let mapped = if is_allowed_pack_surface_char(ch) {
            ch
        } else {
            ' '
        };
        if mapped == ' ' {
            if !prev_space {
                cleaned.push(' ');
                prev_space = true;
            }
        } else {
            cleaned.push(mapped);
            prev_space = false;
        }
    }
    let truncated: String = cleaned.trim().chars().take(max_chars).collect();
    let trimmed = truncated.trim();
    if trimmed.is_empty()
        || !trimmed.chars().all(is_allowed_pack_surface_char)
        || contains_pii_or_spam(trimmed)
    {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

fn sanitize_pack_description(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| {
            !c.is_control()
                && !matches!(
                    c,
                    '\u{200B}'..='\u{200F}'
                        | '\u{202A}'..='\u{202E}'
                        | '\u{2060}'..='\u{2069}'
                        | '\u{FEFF}'
                )
        })
        .take(200)
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() || contains_pii_or_spam(trimmed) {
        fallback.to_string()
    } else {
        trimmed.to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileKind {
    CargoToml,
    PackageJson,
    PyprojectToml,
    GoMod,
    PackageSwift,
    Code(CodeLang),
    Markdown,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CodeLang {
    Rust,
    Python,
    CStyle,
}

fn classify_path(rel_path: &Path) -> Option<FileKind> {
    let file_name = rel_path.file_name()?.to_str()?;
    match file_name {
        "Cargo.toml" => return Some(FileKind::CargoToml),
        "package.json" => return Some(FileKind::PackageJson),
        "pyproject.toml" => return Some(FileKind::PyprojectToml),
        "go.mod" => return Some(FileKind::GoMod),
        "Package.swift" => return Some(FileKind::PackageSwift),
        _ => {}
    }

    if file_name.eq_ignore_ascii_case("README.md") {
        return Some(FileKind::Markdown);
    }

    let ext = rel_path.extension()?.to_str()?.to_ascii_lowercase();
    if ext == "md" && is_under_docs_dir(rel_path) {
        return Some(FileKind::Markdown);
    }

    match ext.as_str() {
        "rs" => Some(FileKind::Code(CodeLang::Rust)),
        "py" => Some(FileKind::Code(CodeLang::Python)),
        "swift" | "ts" | "tsx" | "js" | "jsx" | "go" | "kt" | "java" | "c" | "cpp" | "h" => {
            Some(FileKind::Code(CodeLang::CStyle))
        }
        _ => None,
    }
}

fn is_under_docs_dir(rel_path: &Path) -> bool {
    let mut comps = rel_path.components().peekable();
    while let Some(c) = comps.next() {
        if let Component::Normal(seg) = c {
            if comps.peek().is_some() && seg.to_string_lossy().eq_ignore_ascii_case("docs") {
                return true;
            }
        }
    }
    false
}

fn discover_files(repo_root: &Path, max_files: usize) -> Vec<PathBuf> {
    if max_files == 0 {
        return Vec::new();
    }
    if let Some(git_files) = discover_files_git(repo_root, max_files) {
        if !git_files.is_empty() || repo_root.join(".git").exists() {
            return git_files;
        }
    }
    discover_files_walk(repo_root, max_files)
}

fn discover_files_git(repo_root: &Path, max_files: usize) -> Option<Vec<PathBuf>> {
    let output = Command::new("git")
        .arg("-C")
        .arg(repo_root)
        .args(["ls-files", "-z", "--cached", "--others", "--exclude-standard"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }

    let mut paths = Vec::new();
    for chunk in output.stdout.split(|b| *b == 0) {
        if chunk.is_empty() {
            continue;
        }
        if let Some(p) = bytes_to_rel_path(chunk) {
            paths.push(p);
        }
    }
    paths.sort_by(|a, b| {
        a.components()
            .count()
            .cmp(&b.components().count())
            .then_with(|| a.cmp(b))
    });
    paths.truncate(max_files);
    Some(paths)
}

#[cfg(unix)]
fn bytes_to_rel_path(bytes: &[u8]) -> Option<PathBuf> {
    use std::ffi::OsStr;
    use std::os::unix::ffi::OsStrExt;
    Some(PathBuf::from(OsStr::from_bytes(bytes)))
}

#[cfg(not(unix))]
fn bytes_to_rel_path(bytes: &[u8]) -> Option<PathBuf> {
    std::str::from_utf8(bytes).ok().map(PathBuf::from)
}

fn discover_files_walk(repo_root: &Path, max_files: usize) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let mut queue = VecDeque::new();
    queue.push_back(PathBuf::new());

    while let Some(rel_dir) = queue.pop_front() {
        if files.len() >= max_files {
            break;
        }
        let abs_dir = if rel_dir.as_os_str().is_empty() {
            repo_root.to_path_buf()
        } else {
            repo_root.join(&rel_dir)
        };
        let Ok(rd) = fs::read_dir(&abs_dir) else {
            continue;
        };
        let mut entries: Vec<(String, PathBuf, fs::FileType)> = Vec::new();
        for item in rd.flatten() {
            let Ok(ft) = item.file_type() else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            let name = item.file_name().to_string_lossy().into_owned();
            let child_rel = if rel_dir.as_os_str().is_empty() {
                PathBuf::from(&name)
            } else {
                rel_dir.join(&name)
            };
            entries.push((name, child_rel, ft));
        }
        entries.sort_by(|a, b| a.0.cmp(&b.0));

        for (name, child_rel, ft) in entries {
            if ft.is_dir() {
                if !is_skipped_dir_name(&name) {
                    queue.push_back(child_rel);
                }
            } else if ft.is_file() {
                files.push(child_rel);
                if files.len() >= max_files {
                    break;
                }
            }
        }
    }
    files
}

fn is_skipped_dir_name(name: &str) -> bool {
    SKIPPED_DIRS.contains(&name)
}

fn should_skip_rel_path(rel_path: &Path) -> bool {
    let mut comps = rel_path.components().peekable();
    let mut has_normal = false;
    while let Some(comp) = comps.next() {
        match comp {
            Component::Normal(seg) => {
                has_normal = true;
                let s = seg.to_string_lossy();
                let is_last = comps.peek().is_none();
                if !is_last && is_skipped_dir_name(&s) {
                    return true;
                }
                if is_secret_path_component(&s) {
                    return true;
                }
                if is_last && is_secret_file_name(&s) {
                    return true;
                }
            }
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => return true,
            Component::CurDir => {}
        }
    }
    !has_normal
}

fn is_secret_path_component(comp: &str) -> bool {
    let lower = comp.to_ascii_lowercase();
    lower == ".env" || lower.starts_with(".env.")
}

fn is_secret_file_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower == ".env"
        || lower.starts_with(".env.")
        || lower.ends_with(".pem")
        || lower.ends_with(".key")
        || lower.ends_with(".p12")
        || lower.ends_with(".pfx")
        || lower.ends_with(".jks")
        || lower.contains("secret")
        || lower.contains("credential")
        || lower.contains("password")
        || lower.starts_with("id_rsa")
        || lower.starts_with("id_ed25519")
}

fn read_text_file_bounded(path: &Path, max_bytes: usize) -> Option<String> {
    let mut file = File::open(path).ok()?;
    let mut sniff = [0u8; BINARY_SNIFF_BYTES];
    let n = file.read(&mut sniff).ok()?;
    if sniff[..n].contains(&0u8) {
        return None;
    }
    if n > max_bytes {
        return None;
    }

    let mut buf = Vec::with_capacity(n);
    buf.extend_from_slice(&sniff[..n]);
    if n == BINARY_SNIFF_BYTES && n < max_bytes {
        let remaining = max_bytes - n;
        let mut limited = file.take(remaining as u64 + 1);
        limited.read_to_end(&mut buf).ok()?;
        if buf.len() > max_bytes {
            return None;
        }
    }
    String::from_utf8(buf).ok()
}

fn extract_from_file(kind: FileKind, text: &str) -> RawExtraction {
    match kind {
        FileKind::CargoToml => extract_cargo_toml(text),
        FileKind::PackageJson => extract_package_json(text),
        FileKind::PyprojectToml => extract_pyproject_toml(text),
        FileKind::GoMod => extract_go_mod(text),
        FileKind::PackageSwift => extract_package_swift(text),
        FileKind::Code(lang) => extract_code_definitions(text, lang),
        FileKind::Markdown => extract_markdown_identifiers(text),
    }
}

fn strip_toml_comment(line: &str) -> &str {
    let mut in_double = false;
    let mut in_single = false;
    let mut escaped = false;
    for (idx, ch) in line.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
        } else if in_single {
            if ch == '\'' {
                in_single = false;
            }
        } else {
            match ch {
                '"' => in_double = true,
                '\'' => in_single = true,
                '#' => return &line[..idx],
                _ => {}
            }
        }
    }
    line
}

fn parse_toml_string_val(raw: &str) -> Option<String> {
    let t = raw.trim();
    if t.len() >= 2
        && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\'')))
    {
        Some(t[1..t.len() - 1].to_string())
    } else {
        None
    }
}

fn extract_toml_section_names(text: &str, allowed_sections: &[&str]) -> RawExtraction {
    let mut out = RawExtraction::default();
    let mut section = String::new();
    for line in text.lines() {
        let clean = strip_toml_comment(line).trim();
        if clean.is_empty() {
            continue;
        }
        if clean.starts_with('[') && clean.ends_with(']') {
            section = clean.to_string();
            continue;
        }
        if allowed_sections.contains(&section.as_str()) {
            if let Some((k, v)) = clean.split_once('=') {
                if k.trim() == "name" {
                    if let Some(name) = parse_toml_string_val(v) {
                        if (section == "[package]" || section == "[project]")
                            && out.project_name_hint.is_none()
                        {
                            out.project_name_hint = Some(name.clone());
                        }
                        out.tokens.push(ExtractedRaw {
                            surface: name,
                            boost: BOOST_MANIFEST,
                        });
                    }
                }
            }
        }
    }
    out
}

fn extract_cargo_toml(text: &str) -> RawExtraction {
    extract_toml_section_names(text, &["[package]", "[[bin]]", "[lib]"])
}

fn extract_pyproject_toml(text: &str) -> RawExtraction {
    extract_toml_section_names(text, &["[project]"])
}

fn extract_package_json(text: &str) -> RawExtraction {
    let mut out = RawExtraction::default();
    let Ok(val) = serde_json::from_str::<serde_json::Value>(text) else {
        return out;
    };
    if let Some(raw_name) = val
        .as_object()
        .and_then(|obj| obj.get("name"))
        .and_then(|v| v.as_str())
    {
        let trimmed = raw_name.trim();
        let pkg_name = if let Some(rest) = trimmed.strip_prefix('@') {
            rest.split_once('/').map(|(_, pkg)| pkg).unwrap_or(rest)
        } else {
            trimmed
        };
        if !pkg_name.is_empty() {
            out.project_name_hint = Some(pkg_name.to_string());
            out.tokens.push(ExtractedRaw {
                surface: pkg_name.to_string(),
                boost: BOOST_MANIFEST,
            });
        }
    }
    out
}

fn extract_go_mod(text: &str) -> RawExtraction {
    let mut out = RawExtraction::default();
    for line in text.lines() {
        let code = line.split("//").next().unwrap_or("").trim();
        if let Some(rest) = code.strip_prefix("module ") {
            let mod_path = rest.trim().trim_matches('"');
            let mut segments: Vec<&str> = mod_path.split('/').filter(|s| !s.is_empty()).collect();
            if let Some(last) = segments.last().copied() {
                if last.starts_with('v')
                    && last.len() >= 2
                    && last[1..].bytes().all(|b| b.is_ascii_digit())
                    && segments.len() >= 2
                {
                    segments.pop();
                }
            }
            if let Some(seg) = segments.last() {
                out.project_name_hint = Some((*seg).to_string());
                out.tokens.push(ExtractedRaw {
                    surface: (*seg).to_string(),
                    boost: BOOST_MANIFEST,
                });
            }
            break;
        }
    }
    out
}

fn extract_package_swift(text: &str) -> RawExtraction {
    let mut out = RawExtraction::default();
    let stripped = strip_c_comments(text);
    let bytes = stripped.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'"' {
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' {
                    i += 2;
                    continue;
                }
                if bytes[i] == b'"' {
                    i += 1;
                    break;
                }
                i += 1;
            }
            continue;
        }
        if stripped[i..].starts_with("name")
            && (i == 0 || !is_ident_byte(bytes[i - 1]))
            && bytes.get(i + 4).copied().is_none_or(|b| !is_ident_byte(b))
        {
            let prev_call = preceding_swift_call(&stripped[..i]);
            let mut j = i + 4;
            while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                j += 1;
            }
            if j < bytes.len() && bytes[j] == b':' {
                j += 1;
                while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    let start = j + 1;
                    j = start;
                    while j < bytes.len() && bytes[j] != b'"' && bytes[j] != b'\n' {
                        if bytes[j] == b'\\' {
                            j += 2;
                            continue;
                        }
                        j += 1;
                    }
                    if j < bytes.len() && bytes[j] == b'"' {
                        let name = &stripped[start..j];
                        let is_dep = matches!(prev_call.as_deref(), Some("product" | "package"));
                        if !is_dep && !name.is_empty() {
                            if prev_call.as_deref() == Some("Package")
                                && out.project_name_hint.is_none()
                            {
                                out.project_name_hint = Some(name.to_string());
                            }
                            out.tokens.push(ExtractedRaw {
                                surface: name.to_string(),
                                boost: BOOST_MANIFEST,
                            });
                        }
                        i = j + 1;
                        continue;
                    }
                }
            }
        }
        i += 1;
    }
    out
}

fn preceding_swift_call(before: &str) -> Option<String> {
    let mut depth = 0i32;
    let bytes = before.as_bytes();
    let mut idx = bytes.len();
    while idx > 0 {
        idx -= 1;
        match bytes[idx] {
            b')' => depth += 1,
            b'(' => {
                if depth == 0 {
                    let mut end = idx;
                    while end > 0 && bytes[end - 1].is_ascii_whitespace() {
                        end -= 1;
                    }
                    let mut start = end;
                    while start > 0 && is_ident_byte(bytes[start - 1]) {
                        start -= 1;
                    }
                    if start < end {
                        return Some(before[start..end].to_string());
                    }
                    return None;
                }
                depth -= 1;
            }
            _ => {}
        }
    }
    None
}

fn strip_c_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let bytes = text.as_bytes();
    let mut i = 0usize;
    let mut in_string = false;
    let mut in_block = false;
    while i < bytes.len() {
        if in_block {
            if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                in_block = false;
                i += 2;
                out.push(' ');
            } else {
                if bytes[i] == b'\n' {
                    out.push('\n');
                }
                i += 1;
            }
            continue;
        }
        if in_string {
            let ch = text[i..].chars().next().unwrap_or('\0');
            out.push(ch);
            if ch == '\\' && i + 1 < bytes.len() {
                let next = text[i + 1..].chars().next().unwrap_or('\0');
                out.push(next);
                i += 1 + next.len_utf8();
                continue;
            }
            if ch == '"' {
                in_string = false;
            }
            i += ch.len_utf8();
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            in_block = true;
            i += 2;
            continue;
        }
        if bytes[i] == b'"' {
            in_string = true;
            out.push('"');
            i += 1;
            continue;
        }
        let ch = text[i..].chars().next().unwrap_or('\0');
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn extract_code_definitions(text: &str, lang: CodeLang) -> RawExtraction {
    let mut out = RawExtraction::default();
    let mut in_block_comment = false;
    let mut py_docstring_delim: Option<&'static str> = None;

    for raw_line in text.lines() {
        let line = match lang {
            CodeLang::Python => {
                if let Some(delim) = py_docstring_delim {
                    if let Some(pos) = raw_line.find(delim) {
                        py_docstring_delim = None;
                        &raw_line[pos + delim.len()..]
                    } else {
                        continue;
                    }
                } else {
                    let trimmed = raw_line.trim_start();
                    if let Some(delim) = if trimmed.starts_with("\"\"\"") {
                        Some("\"\"\"")
                    } else if trimmed.starts_with("'''") {
                        Some("'''")
                    } else {
                        None
                    } {
                        let after = &trimmed[delim.len()..];
                        if !after.contains(delim) {
                            py_docstring_delim = Some(delim);
                        }
                        continue;
                    }
                    if trimmed.starts_with('#') {
                        continue;
                    }
                    trimmed.split('#').next().unwrap_or("")
                }
            }
            CodeLang::Rust | CodeLang::CStyle => {
                let mut rest = raw_line;
                if in_block_comment {
                    if let Some(end) = rest.find("*/") {
                        in_block_comment = false;
                        rest = &rest[end + 2..];
                    } else {
                        continue;
                    }
                }
                let trimmed = rest.trim_start();
                if trimmed.starts_with("//") {
                    continue;
                }
                if let Some(after_open) = trimmed.strip_prefix("/*") {
                    if let Some(end) = after_open.find("*/") {
                        &after_open[end + 2..]
                    } else {
                        in_block_comment = true;
                        continue;
                    }
                } else {
                    trimmed
                }
            }
        };

        if let Some(ident) = parse_definition_identifier(line, lang) {
            out.tokens.push(ExtractedRaw {
                surface: ident,
                boost: BOOST_CODE_DEF,
            });
        }
    }
    out
}

fn parse_definition_identifier(line: &str, lang: CodeLang) -> Option<String> {
    let mut s = line.trim_start();
    if s.is_empty() {
        return None;
    }

    // Skip leading Swift/Kotlin/Java/TS annotations like `@MainActor` or `@objc(...)`.
    while s.starts_with('@') {
        s = &s[1..];
        let end = s
            .find(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
            .unwrap_or(s.len());
        if end == 0 {
            return None;
        }
        s = s[end..].trim_start();
        if s.starts_with('(') {
            s = skip_balanced_parens(s)?.trim_start();
        }
    }

    let mut saw_export = false;
    loop {
        if let Some(after) = consume_keyword(s, "pub") {
            let trimmed_after = after.trim_start();
            if trimmed_after.starts_with('(') {
                s = skip_balanced_parens(trimmed_after)?.trim_start();
                continue;
            }
            if after.starts_with(char::is_whitespace) {
                s = trimmed_after;
                continue;
            }
        }
        let mut matched_mod = false;
        for modifier in [
            "export",
            "default",
            "declare",
            "public",
            "private",
            "fileprivate",
            "internal",
            "protected",
            "open",
            "final",
            "abstract",
            "sealed",
            "data",
            "value",
            "static",
            "async",
            "unsafe",
            "override",
            "mutating",
            "suspend",
            "inline",
            "extern",
            "typedef",
        ] {
            if let Some(after) = consume_keyword_ws(s, modifier) {
                if modifier == "export" {
                    saw_export = true;
                }
                s = after;
                matched_mod = true;
                break;
            }
        }
        if !matched_mod {
            // `const fn foo` in Rust or `export const Foo` in TS/JS
            if let Some(after) = consume_keyword_ws(s, "const") {
                if saw_export || consume_keyword_ws(after, "fn").is_some() {
                    if saw_export && consume_keyword_ws(after, "fn").is_none() {
                        return read_ident_prefix(after);
                    }
                    s = after;
                    continue;
                }
            }
            break;
        }
    }

    let keywords: &[&str] = match lang {
        CodeLang::Rust => &["struct", "enum", "trait", "type", "fn", "mod"],
        CodeLang::Python => &["class", "def"],
        CodeLang::CStyle => &[
            "struct",
            "enum",
            "class",
            "protocol",
            "interface",
            "type",
            "func",
            "function",
            "actor",
            "fun",
        ],
    };

    for kw in keywords {
        if let Some(mut after) = consume_keyword_ws(s, kw) {
            if *kw == "func" && after.starts_with('(') {
                // Go method receiver: `func (r *Repo) MethodName(...)`
                after = skip_balanced_parens(after)?.trim_start();
            }
            return read_ident_prefix(after);
        }
    }
    None
}

fn consume_keyword<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(kw)?;
    if rest.is_empty() || !is_ident_byte(rest.as_bytes()[0]) {
        Some(rest)
    } else {
        None
    }
}

fn consume_keyword_ws<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(kw)?;
    let first = rest.chars().next()?;
    if first.is_whitespace() {
        Some(rest.trim_start())
    } else {
        None
    }
}

fn skip_balanced_parens(s: &str) -> Option<&str> {
    if !s.starts_with('(') {
        return None;
    }
    let mut depth = 0i32;
    for (idx, ch) in s.char_indices() {
        match ch {
            '(' => depth += 1,
            ')' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&s[idx + 1..]);
                }
            }
            _ => {}
        }
    }
    None
}

fn read_ident_prefix(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let first = *bytes.first()?;
    if !(first.is_ascii_alphabetic() || first == b'_') {
        return None;
    }
    let mut end = 1usize;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    Some(s[..end].to_string())
}

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn extract_markdown_identifiers(text: &str) -> RawExtraction {
    let mut out = RawExtraction::default();
    let mut in_fence = false;

    for line in text.lines() {
        let trimmed = line.trim_start();
        if trimmed.starts_with("```") || trimmed.starts_with("~~~") {
            in_fence = !in_fence;
            continue;
        }
        if in_fence {
            continue;
        }

        let bytes = line.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            if bytes[i] == b'`' {
                // Skip multi-backtick spans (` ``...`` `).
                if bytes.get(i + 1) == Some(&b'`') {
                    while i < bytes.len() && bytes[i] == b'`' {
                        i += 1;
                    }
                    continue;
                }
                let start = i + 1;
                if let Some(rel_end) = line[start..].find('`') {
                    let span = &line[start..start + rel_end];
                    i = start + rel_end + 1;
                    if span.is_empty() || span.chars().any(char::is_whitespace) {
                        continue;
                    }
                    if is_secret_or_pii_token(span) || is_valid_markdown_ident(span) {
                        out.tokens.push(ExtractedRaw {
                            surface: span.to_string(),
                            boost: BOOST_MARKDOWN,
                        });
                    }
                } else {
                    break;
                }
            } else {
                i += 1;
            }
        }
    }
    out
}

fn is_valid_markdown_ident(s: &str) -> bool {
    let b = s.as_bytes();
    if !(3..=32).contains(&b.len()) {
        return false;
    }
    if !b[0].is_ascii_alphabetic() {
        return false;
    }
    if !b[1..]
        .iter()
        .all(|c| c.is_ascii_alphanumeric() || *c == b'_' || *c == b'-')
    {
        return false;
    }
    b.iter()
        .any(|c| c.is_ascii_uppercase() || *c == b'_' || *c == b'-')
}

fn is_boilerplate_key(lower: &str) -> bool {
    BOILERPLATE_KEYS.contains(&lower)
}

fn is_secret_or_pii_token(token: &str) -> bool {
    let trimmed = token.trim();
    if trimmed.is_empty() {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.starts_with("sk-")
        || lower.starts_with("ghp_")
        || lower.starts_with("gho_")
        || lower.starts_with("github_pat_")
        || trimmed.starts_with("AKIA")
        || lower.starts_with("xoxb-")
        || trimmed.starts_with("AIza")
        || lower.starts_with("ya29.")
        || lower.starts_with("glpat-")
    {
        return true;
    }

    if trimmed.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }

    if lower.contains("://") || lower.starts_with("mailto:") || contains_pii_or_spam(trimmed) {
        return true;
    }

    if trimmed.len() >= 20 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return true;
    }

    if trimmed.len() >= 24 && is_high_entropy_token(trimmed) {
        return true;
    }

    false
}

fn is_high_entropy_token(s: &str) -> bool {
    if s.contains('+') || s.contains('/') || s.contains('=') {
        return true;
    }

    let has_delim = s.contains('_') || s.contains('-');
    if has_delim {
        let segs: Vec<&str> = s.split(['_', '-']).filter(|seg| !seg.is_empty()).collect();
        if segs.len() >= 2 {
            let digits: usize = s.bytes().filter(|b| b.is_ascii_digit()).count();
            let all_segs_word_like = segs.iter().all(|seg| {
                seg.len() < 20 && seg.bytes().all(|b| b.is_ascii_alphanumeric())
            });
            if all_segs_word_like && digits * 4 <= s.len() {
                return false;
            }
        }
    }

    let digit_count = s.bytes().filter(|b| b.is_ascii_digit()).count();
    if digit_count >= 4 {
        return true;
    }

    !has_word_like_camel_boundaries(s)
}

fn has_word_like_camel_boundaries(s: &str) -> bool {
    let bytes = s.as_bytes();
    if !bytes.iter().all(|b| b.is_ascii_alphanumeric()) {
        return false;
    }
    let mut chunks: Vec<&str> = Vec::new();
    let mut start = 0usize;
    for i in 1..bytes.len() {
        let prev = bytes[i - 1];
        let cur = bytes[i];
        let next = bytes.get(i + 1).copied();
        let lower_to_upper = prev.is_ascii_lowercase() && cur.is_ascii_uppercase();
        let acronym_end = prev.is_ascii_uppercase()
            && cur.is_ascii_uppercase()
            && next.is_some_and(|n| n.is_ascii_lowercase());
        if lower_to_upper || acronym_end {
            chunks.push(&s[start..i]);
            start = i;
        }
    }
    chunks.push(&s[start..]);

    if chunks.len() < 2 {
        return s.bytes().any(|b| b.is_ascii_lowercase()) && shannon_entropy(s) < 4.3;
    }

    let readable_chunks = chunks
        .iter()
        .filter(|c| c.len() >= 3 && c.bytes().filter(|b| b.is_ascii_lowercase()).count() >= 2)
        .count();
    readable_chunks * 2 >= chunks.len() && shannon_entropy(s) < 4.5
}

fn shannon_entropy(s: &str) -> f64 {
    if s.is_empty() {
        return 0.0;
    }
    let mut counts = [0usize; 256];
    for b in s.bytes() {
        counts[b as usize] += 1;
    }
    let len = s.len() as f64;
    let mut entropy = 0.0f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) / len;
            entropy -= p * p.log2();
        }
    }
    entropy
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU64, Ordering};

    use super::*;
    use crate::builder::build_mini_test_dict;

    static NEXT_TEST_DIR_ID: AtomicU64 = AtomicU64::new(1);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let id = NEXT_TEST_DIR_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "yaime_{}_{}_{}",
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

    #[test]
    fn test_sanitize_project_slug_constraints() {
        for (input, expected) in [
            ("my_app", "project-my-app"),
            ("My Cool Repo!!", "project-my-cool-repo"),
            ("project-existing", "project-existing"),
            ("---", "project-local"),
            ("日本語", "project-local"),
        ] {
            let slug = sanitize_project_slug(input);
            assert_eq!(slug, expected);
            assert!(is_valid_pack_slug(&slug), "invalid slug: {}", slug);
        }

        let long_slug = sanitize_project_slug(&"a".repeat(100));
        assert_eq!(long_slug.len(), 48);
        assert!(is_valid_pack_slug(&long_slug));

        let dash_boundary = sanitize_project_slug(&format!("{}-tail", "b".repeat(39)));
        assert!(!dash_boundary.ends_with('-'));
        assert!(is_valid_pack_slug(&dash_boundary));
    }

    #[test]
    fn test_generate_project_pack_extracts_filters_secrets_and_collisions() {
        let tmp = TempDir::new("project_pack");
        let root = &tmp.path;
        fs::create_dir_all(root.join("src")).unwrap();
        fs::create_dir_all(root.join("docs")).unwrap();
        fs::create_dir_all(root.join("target")).unwrap();

        fs::write(
            root.join("Cargo.toml"),
            r#"
[package]
name = "yaime-lattice-demo"
version = "0.1.0"

[dependencies]
serde = "1.0"
"#,
        )
        .unwrap();

        fs::write(
            root.join("src/lib.rs"),
            r#"
pub struct LatticeBeamNode {
    pub value: usize,
}

pub enum CandidateKind {
    ExactMatch,
}

pub fn build_prefix_index() {}
pub fn main() {}
pub fn new() {}
pub fn Tokio() {}
"#,
        )
        .unwrap();

        fs::write(
            root.join("README.md"),
            r#"
# Yaime Demo

Use `LatticeBeamNode`, `ProjectToolbar`, `GitHub`, `TypeScript`, and `Tokio`.
Do not leak `sk-test1234567890abcdef1234567890` or `ghp_1234567890abcdef1234567890`.
Also avoid `0123456789abcdef0123456789abcdef` and `dGVzdHNlY3JldHRva2VuMTIzNDU2`.
Plain words like `hello` without caps or delimiters are ignored.

```rust
let IgnoredFenceCode = 1;
```
"#,
        )
        .unwrap();

        fs::write(
            root.join("docs/arch.md"),
            "See `BeamScorer` and `user@example.com`.\n",
        )
        .unwrap();

        fs::write(
            root.join(".env"),
            "OPENAI_API_KEY=sk-test1234567890abcdef1234567890\n",
        )
        .unwrap();
        fs::write(root.join("secret_notes.txt"), "struct ShouldNeverBeScanned\n").unwrap();
        fs::write(root.join("target/generated.rs"), "pub struct TargetGenerated {}\n").unwrap();
        fs::write(root.join("src/blob.rs"), b"\x00\x01\x02pub struct BinaryBlob {}").unwrap();

        let mini_dict = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
        let opts = ProjectPackOptions {
            repo_root: root.clone(),
            slug: None,
            title: Some("YAIME Demo".to_string()),
            ..Default::default()
        };

        let report = generate_project_pack(&opts, Some(&mini_dict)).expect("generate pack");
        assert!(report.pack.clone().validated().is_ok());
        assert_eq!(report.pack.category, "project");
        assert_eq!(report.pack.license, "CC0-1.0");
        assert_eq!(report.pack.title, "YAIME Demo");
        assert!(is_valid_pack_slug(&report.pack.slug));
        assert_eq!(report.files_scanned, 4);

        let keys: HashSet<&str> = report.pack.en.iter().map(|e| e.key.as_str()).collect();
        let surfaces: HashSet<&str> = report.pack.en.iter().map(|e| e.surface.as_str()).collect();

        // Expected valid extractions
        assert!(keys.contains("yaime-lattice-demo"));
        assert!(surfaces.contains("LatticeBeamNode"));
        assert!(surfaces.contains("CandidateKind"));
        assert!(surfaces.contains("build_prefix_index"));
        assert!(surfaces.contains("ProjectToolbar"));
        assert!(surfaces.contains("BeamScorer"));

        // Excluded: target/, binary, fence, boilerplate, romaji, dependencies
        assert!(!surfaces.contains("TargetGenerated"));
        assert!(!surfaces.contains("BinaryBlob"));
        assert!(!surfaces.contains("IgnoredFenceCode"));
        assert!(!surfaces.contains("ShouldNeverBeScanned"));
        assert!(!keys.contains("serde"));
        assert!(!keys.contains("main"));
        assert!(!keys.contains("tokio"));

        // Excluded: secrets & PII
        assert!(report.rejected_secrets >= 5);
        assert!(!report
            .pack
            .en
            .iter()
            .any(|e| e.surface.contains("sk-") || e.surface.contains("ghp_")));

        // Excluded: base_dict collisions (`GitHub`, `TypeScript`)
        assert!(report.rejected_collisions >= 2);
        assert!(!keys.contains("github"));
        assert!(!keys.contains("typescript"));
    }

    #[test]
    fn test_extract_multi_language_manifests_and_definitions() {
        let tmp = TempDir::new("multi_lang");
        let root = &tmp.path;

        fs::write(
            root.join("package.json"),
            r#"{"name": "@acme/ime-toolbar-ui"}"#,
        )
        .unwrap();
        fs::write(
            root.join("pyproject.toml"),
            "[project]\nname = \"py-ime-trainer\"\n",
        )
        .unwrap();
        fs::write(
            root.join("go.mod"),
            "module github.com/acme/yaime-daemon/v2\n",
        )
        .unwrap();
        fs::write(
            root.join("Package.swift"),
            r#"
let package = Package(
    name: "YaimeKit",
    targets: [
        .target(name: "YaimeBridge"),
        .product(name: "ExternalDep", package: "ext"),
    ]
)
"#,
        )
        .unwrap();
        fs::write(
            root.join("app.ts"),
            "export const CandidateHud = () => null;\nexport interface HudMetrics {}\n",
        )
        .unwrap();
        fs::write(
            root.join("service.go"),
            "type DaemonConfig struct {}\nfunc (d *DaemonConfig) HandleFrame() {}\n",
        )
        .unwrap();
        fs::write(
            root.join("trainer.py"),
            "\"\"\"\nclass IgnoredDocstring\n\"\"\"\nclass RerankModel:\n    async def train_batch(self):\n        pass\n",
        )
        .unwrap();
        fs::write(
            root.join("widget.swift"),
            "@MainActor final class CandidatePopover {}\nactor DictLoader {}\n",
        )
        .unwrap();

        let opts = ProjectPackOptions {
            repo_root: root.clone(),
            slug: Some("custom-project".to_string()),
            title: Some("Unsafe: Title!".to_string()),
            ..Default::default()
        };
        let report = generate_project_pack(&opts, None).expect("generate multi-lang pack");
        assert_eq!(report.pack.slug, "custom-project");
        assert_eq!(report.pack.title, "Unsafe Title");
        assert!(report.pack.clone().validated().is_ok());

        let surfaces: HashSet<&str> = report.pack.en.iter().map(|e| e.surface.as_str()).collect();
        assert!(surfaces.contains("ime-toolbar-ui"));
        assert!(surfaces.contains("py-ime-trainer"));
        assert!(surfaces.contains("yaime-daemon"));
        assert!(surfaces.contains("YaimeKit"));
        assert!(surfaces.contains("YaimeBridge"));
        assert!(!surfaces.contains("ExternalDep"));
        assert!(surfaces.contains("CandidateHud"));
        assert!(surfaces.contains("HudMetrics"));
        assert!(surfaces.contains("DaemonConfig"));
        assert!(surfaces.contains("HandleFrame"));
        assert!(surfaces.contains("RerankModel"));
        assert!(surfaces.contains("train_batch"));
        assert!(!surfaces.contains("IgnoredDocstring"));
        assert!(surfaces.contains("CandidatePopover"));
        assert!(surfaces.contains("DictLoader"));
    }

    #[test]
    fn test_git_ls_files_respects_gitignore() {
        let tmp = TempDir::new("git_repo");
        let root = &tmp.path;

        let init = Command::new("git").arg("-C").arg(root).arg("init").output();
        let Ok(out) = init else {
            return;
        };
        if !out.status.success() {
            return;
        }

        fs::write(root.join(".gitignore"), "ignored_dir/\n").unwrap();
        fs::create_dir_all(root.join("ignored_dir")).unwrap();
        fs::write(
            root.join("ignored_dir/skip.rs"),
            "pub struct IgnoredGitStruct {}\n",
        )
        .unwrap();
        fs::write(root.join("lib.rs"), "pub struct TrackedGitStruct {}\n").unwrap();

        let opts = ProjectPackOptions {
            repo_root: root.clone(),
            ..Default::default()
        };
        let report = generate_project_pack(&opts, None).expect("git repo pack");
        let surfaces: HashSet<&str> = report.pack.en.iter().map(|e| e.surface.as_str()).collect();
        assert!(surfaces.contains("TrackedGitStruct"));
        assert!(!surfaces.contains("IgnoredGitStruct"));
    }

    #[test]
    fn test_bounds_ranking_and_additional_secret_patterns() {
        assert!(generate_project_pack(
            &ProjectPackOptions {
                repo_root: PathBuf::from("/nonexistent/yaime/repo/path/xyz"),
                ..Default::default()
            },
            None
        )
        .is_err());

        let tmp = TempDir::new("bounds_and_secrets");
        let root = &tmp.path;

        fs::write(
            root.join("Cargo.toml"),
            "[package]\nname = \"priority-crate-name\"\n",
        )
        .unwrap();
        fs::write(
            root.join("code.rs"),
            "pub struct AlphaPrimaryNode {}\npub struct AlphaPrimaryNode {}\npub struct BetaSecondaryNode {}\n",
        )
        .unwrap();
        fs::write(
            root.join("README.md"),
            concat!(
                "Ignore `GammaDocOnlyTerm` when capped.\n",
                "Secrets: `AKIAIOSFODNN7EXAMPLE` `AIzaSyDaGmWKa4JsXZ-HjGw7ISLn_3nam` ",
                "`ya29.a0AfH6SMBxSecretToken` `glpat-1234567890abcdefghij` ",
                "`xoxb-123456789012-123456789012-abcdef` `gho_1234567890abcdef1234567890` ",
                "`github_pat_11AAAAAA0123456789` `4111111111111111` `https://evil.example/path`.\n"
            ),
        )
        .unwrap();
        fs::write(root.join("id_rsa"), "struct SshPrivateKeyToken\n").unwrap();
        fs::write(root.join("cert.pem"), "struct CertPemToken\n").unwrap();
        fs::write(root.join("db_credentials.rs"), "pub struct DbCredentialStruct {}\n").unwrap();
        fs::write(root.join("oversized.rs"), format!("pub struct OversizedTerm {{}}\n{}", " ".repeat(4096))).unwrap();

        let report = generate_project_pack(
            &ProjectPackOptions {
                repo_root: root.clone(),
                max_entries: 2,
                max_file_bytes: 1024,
                ..Default::default()
            },
            None,
        )
        .expect("bounded pack");

        assert_eq!(report.pack.en.len(), 2);
        let surfaces: HashSet<&str> = report.pack.en.iter().map(|e| e.surface.as_str()).collect();
        assert!(surfaces.contains("priority-crate-name"));
        assert!(surfaces.contains("AlphaPrimaryNode"));
        assert!(!surfaces.contains("GammaDocOnlyTerm"));
        assert!(!surfaces.contains("OversizedTerm"));
        assert!(!surfaces.contains("DbCredentialStruct"));
        assert!(report.rejected_secrets >= 9);
    }
}
