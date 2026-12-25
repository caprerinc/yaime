use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::process;
use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use yaime_core::{
    build_mini_test_dict, default_platform_data_dir, generate_project_pack, save_project_pack,
    CommunityPack, Dictionary, EngineResponse, LogicalKey, PackBundle, ProjectPackOptions,
    SurroundingContext, UserProfile, YaimeEngine, YaimeSession, MOD_SHIFT,
};

struct CliExtras<'a> {
    overlay_path: Option<&'a Path>,
    packs_path: Option<&'a Path>,
    enable_packs: &'a [String],
    project_pack_paths: &'a [PathBuf],
    profile_role: Option<&'a str>,
    reranker_path: Option<&'a Path>,
    code_safe: bool,
    autosuggest: bool,
    seed_phrases: usize,
    lm_fusion_beta: Option<f32>,
    lm_fusion_skip_margin: Option<f32>,
    mixed_short_span: bool,
    pass2_max_cands: Option<usize>,
    pass2_tau: Option<f32>,
    pass2_margin: Option<f32>,
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let subcmd = args.get(1).map(|s| s.as_str()).unwrap_or("repl");

    match subcmd {
        "repl" => {
            let dict_path = parse_flag(&args[2..], "--dict");
            let data_dir = parse_flag(&args[2..], "--data-dir");
            let reranker_path = parse_flag(&args[2..], "--reranker");
            let overlay_path = parse_flag(&args[2..], "--overlay");
            let packs_path = parse_flag(&args[2..], "--packs");
            let enable_packs = parse_string_flags(&args[2..], "--enable-pack");
            let project_pack_paths = parse_path_flags(&args[2..], "--project-pack");
            let profile_role = parse_flag(&args[2..], "--profile-role");
            let code_safe = has_flag(&args[2..], "--code-safe");
            let autosuggest = has_flag(&args[2..], "--autosuggest");
            let seed_phrases = parse_usize_flag(&args[2..], "--seed-phrases").unwrap_or(0);
            let extras = CliExtras {
                overlay_path: overlay_path.as_deref(),
                packs_path: packs_path.as_deref(),
                enable_packs: &enable_packs,
                project_pack_paths: &project_pack_paths,
                profile_role: profile_role.as_deref().and_then(|s| s.to_str()),
                reranker_path: reranker_path.as_deref(),
                code_safe,
                autosuggest,
                seed_phrases,
                lm_fusion_beta: None,
                lm_fusion_skip_margin: None,
                mixed_short_span: false,
                pass2_max_cands: None,
                pass2_tau: None,
                pass2_margin: None,
            };
            run_repl(dict_path.as_deref(), data_dir, &extras);
        }
        "bench" => {
            validate_bench_args(&args[2..]);
            let dict_path = parse_flag(&args[2..], "--dict");
            let data_dir = parse_flag(&args[2..], "--data-dir");
            let paced_ms = parse_usize_flag(&args[2..], "--paced-ms").unwrap_or(0) as u64;
            let corpus_path = parse_flag(&args[2..], "--corpus")
                .unwrap_or_else(|| PathBuf::from("data/eval_corpus.tsv"));
            let reranker_path = parse_flag(&args[2..], "--reranker");
            let overlay_path = parse_flag(&args[2..], "--overlay");
            let packs_path = parse_flag(&args[2..], "--packs");
            let enable_packs = parse_string_flags(&args[2..], "--enable-pack");
            let project_pack_paths = parse_path_flags(&args[2..], "--project-pack");
            let profile_role = parse_flag(&args[2..], "--profile-role");
            let allow_fail = has_flag(&args[2..], "--allow-fail");
            let code_safe = has_flag(&args[2..], "--code-safe");
            let autosuggest = has_flag(&args[2..], "--autosuggest");
            let seed_phrases = parse_usize_flag(&args[2..], "--seed-phrases").unwrap_or(0);
            let lm_fusion_beta = parse_f32_flag(&args[2..], "--lm-fusion-beta");
            let lm_fusion_skip_margin = parse_f32_flag(&args[2..], "--lm-fusion-skip-margin");
            let mixed_short_span = has_flag(&args[2..], "--mixed-short-span");
            let pass2_max_cands = parse_usize_flag(&args[2..], "--pass2-max-cands");
            let pass2_tau = parse_f32_flag(&args[2..], "--pass2-tau");
            let pass2_margin = parse_f32_flag(&args[2..], "--pass2-margin");
            let extras = CliExtras {
                overlay_path: overlay_path.as_deref(),
                packs_path: packs_path.as_deref(),
                enable_packs: &enable_packs,
                project_pack_paths: &project_pack_paths,
                profile_role: profile_role.as_deref().and_then(|s| s.to_str()),
                reranker_path: reranker_path.as_deref(),
                code_safe,
                autosuggest,
                seed_phrases,
                lm_fusion_beta,
                lm_fusion_skip_margin,
                mixed_short_span,
                pass2_max_cands,
                pass2_tau,
                pass2_margin,
            };
            let code = run_bench(
                dict_path.as_deref(),
                &corpus_path,
                data_dir.as_deref(),
                paced_ms,
                &extras,
                allow_fail,
            );
            process::exit(code);
        }
        "generate-project-pack" => {
            let dict_path = parse_flag(&args[2..], "--dict");
            let repo_root =
                parse_flag(&args[2..], "--repo").unwrap_or_else(|| PathBuf::from("."));
            let out_path = parse_flag(&args[2..], "--out");
            let slug = parse_string_flags(&args[2..], "--slug").into_iter().next();
            let title = parse_string_flags(&args[2..], "--name").into_iter().next();
            let max_entries =
                match parse_string_flags(&args[2..], "--max-entries").into_iter().next() {
                    Some(raw) => match raw.parse::<usize>() {
                        Ok(n) if n > 0 => n,
                        _ => {
                            eprintln!("Invalid --max-entries '{}'", raw);
                            process::exit(2);
                        }
                    },
                    None => 200,
                };
            let data_dir = parse_flag(&args[2..], "--data-dir");
            let install = has_flag(&args[2..], "--install");
            let code = run_generate_project_pack(
                dict_path.as_deref(),
                &repo_root,
                out_path.as_deref(),
                slug,
                title,
                max_entries,
                data_dir.as_deref(),
                install,
            );
            process::exit(code);
        }
        "verify-pack" => {
            let dict_path = parse_flag(&args[2..], "--dict");
            let Some(pack_path) = parse_flag(&args[2..], "--pack") else {
                eprintln!("Missing --pack PATH");
                process::exit(2);
            };
            let corpora = parse_path_flags(&args[2..], "--corpus");
            let code = run_verify_pack(dict_path.as_deref(), &pack_path, &corpora);
            process::exit(code);
        }
        "demo-frames" => {
            let dict_path = parse_flag(&args[2..], "--dict");
            let overlay_path = parse_flag(&args[2..], "--overlay");
            let out_path = parse_flag(&args[2..], "--out")
                .unwrap_or_else(|| PathBuf::from("build/demo-frames.json"));
            let code = run_demo_frames(
                dict_path.as_deref(),
                overlay_path.as_deref(),
                &out_path,
            );
            process::exit(code);
        }
        "dump-pool" => {
            let dict_path = parse_flag(&args[2..], "--dict");
            let overlay_path = parse_flag(&args[2..], "--overlay");
            let reranker_path = parse_flag(&args[2..], "--reranker");
            let Some(input_path) = parse_flag(&args[2..], "--input") else {
                eprintln!("Missing --input PATH");
                process::exit(2);
            };
            let Some(out_path) = parse_flag(&args[2..], "--out") else {
                eprintln!("Missing --out PATH");
                process::exit(2);
            };
            let limit = parse_usize_flag(&args[2..], "--limit").unwrap_or(0);
            let code = run_dump_pool(
                dict_path.as_deref(),
                overlay_path.as_deref(),
                reranker_path.as_deref(),
                &input_path,
                &out_path,
                limit,
            );
            process::exit(code);
        }
        "diagnose-reachability" => {
            let dict_path = parse_flag(&args[2..], "--dict");
            let overlay_path = parse_flag(&args[2..], "--overlay");
            let Some(corpus_path) = parse_flag(&args[2..], "--corpus") else {
                eprintln!("Missing --corpus PATH");
                process::exit(2);
            };
            let out_path = parse_flag(&args[2..], "--out");
            let code = run_diagnose_reachability(
                dict_path.as_deref(),
                overlay_path.as_deref(),
                &corpus_path,
                out_path.as_deref(),
            );
            process::exit(code);
        }
        "probe-pool-oracle" => {
            let dict_path = parse_flag(&args[2..], "--dict");
            let overlay_path = parse_flag(&args[2..], "--overlay");
            let reranker_path = parse_flag(&args[2..], "--reranker");
            let Some(corpus_path) = parse_flag(&args[2..], "--corpus") else {
                eprintln!("Missing --corpus PATH");
                process::exit(2);
            };
            let Some(out_path) = parse_flag(&args[2..], "--out") else {
                eprintln!("Missing --out PATH");
                process::exit(2);
            };
            let beta = parse_f32_flag(&args[2..], "--lm-fusion-beta").unwrap_or(0.5);
            let skip_margin = parse_f32_flag(&args[2..], "--lm-fusion-skip-margin").unwrap_or(2.5);
            let code = run_probe_pool_oracle(
                dict_path.as_deref(),
                overlay_path.as_deref(),
                reranker_path.as_deref(),
                &corpus_path,
                &out_path,
                beta,
                skip_margin,
            );
            process::exit(code);
        }
        "score-reranker" => {
            let Some(reranker_path) = parse_flag(&args[2..], "--reranker") else {
                eprintln!("Missing --reranker GGUF");
                process::exit(2);
            };
            let Some(reading) = parse_string_flags(&args[2..], "--reading").into_iter().next() else {
                eprintln!("Missing --reading TEXT");
                process::exit(2);
            };
            let ctx = parse_string_flags(&args[2..], "--ctx")
                .into_iter()
                .next()
                .unwrap_or_default();
            let hists = parse_string_flags(&args[2..], "--hist");
            let cands = parse_string_flags(&args[2..], "--cand");
            if cands.is_empty() {
                eprintln!("Missing at least one --cand TEXT");
                process::exit(2);
            }
            let code = run_score_reranker(&reranker_path, &reading, &ctx, &hists, &cands);
            process::exit(code);
        }
        "--help" | "-h" => {
            println!("Usage:");
            println!("  yaime-cli repl [--dict PATH] [--overlay JSON] [--packs BUNDLE] [--enable-pack SLUG] [--project-pack JSON] [--profile-role ROLE] [--code-safe] [--autosuggest] [--seed-phrases N]");
            println!("  yaime-cli bench [--dict PATH] [--corpus TSV] [--data-dir DIR] [--paced-ms MS] [--overlay JSON] [--packs BUNDLE] [--enable-pack SLUG] [--project-pack JSON] [--profile-role ROLE] [--code-safe] [--autosuggest] [--seed-phrases N] [--lm-fusion-beta F32] [--lm-fusion-skip-margin F32] [--mixed-short-span] [--pass2-max-cands USIZE] [--pass2-tau F32] [--pass2-margin F32] [--allow-fail]");
            println!("  yaime-cli dump-pool [--dict PATH] [--overlay JSON] [--reranker GGUF] --input PATH --out PATH [--limit N]");
            println!("  yaime-cli diagnose-reachability [--dict PATH] [--overlay JSON] --corpus TSV [--out JSONL]");
            println!("  yaime-cli probe-pool-oracle [--dict PATH] [--overlay JSON] [--reranker GGUF] --corpus TSV --out JSONL [--lm-fusion-beta F32] [--lm-fusion-skip-margin F32]");
            println!("  yaime-cli score-reranker --reranker GGUF --reading TEXT [--ctx TEXT] [--hist TEXT]... --cand TEXT [--cand TEXT ...]");
            println!("  yaime-cli generate-project-pack [--repo DIR] [--dict PATH] [--slug SLUG] [--name TITLE] [--max-entries N] [--out JSON] [--install] [--data-dir DIR]");
            println!("  yaime-cli verify-pack [--dict PATH] --pack PACK_JSON [--corpus TSV ...]");
        }
        other => {
            eprintln!("Unknown subcommand: {}", other);
            process::exit(2);
        }
    }
}

fn validate_bench_args(args: &[String]) {
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--dict"
            | "--corpus"
            | "--data-dir"
            | "--paced-ms"
            | "--reranker"
            | "--overlay"
            | "--packs"
            | "--enable-pack"
            | "--project-pack"
            | "--profile-role"
            | "--seed-phrases"
            | "--lm-fusion-beta"
            | "--lm-fusion-skip-margin"
            | "--pass2-max-cands"
            | "--pass2-tau"
            | "--pass2-margin" => {
                if i + 1 >= args.len() {
                    eprintln!("[yaime] missing value for {}", args[i]);
                    process::exit(2);
                }
                i += 2;
            }
            "--allow-fail" | "--code-safe" | "--autosuggest" | "--mixed-short-span" => {
                i += 1;
            }
            other => {
                eprintln!("[yaime] unknown flag in bench: {}", other);
                process::exit(2);
            }
        }
    }
}

fn parse_flag(args: &[String], flag: &str) -> Option<PathBuf> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return Some(PathBuf::from(&args[i + 1]));
        }
        i += 1;
    }
    None
}

fn parse_usize_flag(args: &[String], flag: &str) -> Option<usize> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            match args[i + 1].parse::<usize>() {
                Ok(n) => return Some(n),
                Err(_) => {
                    eprintln!("Invalid {} '{}'", flag, args[i + 1]);
                    process::exit(2);
                }
            }
        }
        i += 1;
    }
    None
}

fn parse_f32_flag(args: &[String], flag: &str) -> Option<f32> {
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            match args[i + 1].parse::<f32>() {
                Ok(v) if v.is_finite() => return Some(v),
                _ => {
                    eprintln!("Invalid {} '{}'", flag, args[i + 1]);
                    process::exit(2);
                }
            }
        }
        i += 1;
    }
    None
}

fn parse_path_flags(args: &[String], flag: &str) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            out.push(PathBuf::from(&args[i + 1]));
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn parse_string_flags(args: &[String], flag: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == flag && i + 1 < args.len() {
            out.push(args[i + 1].clone());
            i += 2;
        } else {
            i += 1;
        }
    }
    out
}

fn apply_cli_extras(
    engine: &Arc<YaimeEngine>,
    extras: &CliExtras<'_>,
    verbose: bool,
) -> Result<(), i32> {
    if let Some(ov) = extras.overlay_path {
        match engine.reload_overlay_dict(ov) {
            Ok(ver) => {
                if verbose {
                    eprintln!("[yaime] loaded overlay dict {} ({})", ov.display(), ver);
                }
            }
            Err(e) => {
                eprintln!("[yaime] failed to load overlay {}: {}", ov.display(), e);
                return Err(2);
            }
        }
    }
    if let Some(pk) = extras.packs_path {
        match engine.reload_packs_bundle(pk, &[]) {
            Ok(ver) => {
                if verbose {
                    eprintln!("[yaime] loaded packs bundle {} ({})", pk.display(), ver);
                }
            }
            Err(e) => {
                eprintln!("[yaime] failed to load packs bundle {}: {}", pk.display(), e);
                return Err(2);
            }
        }
    }
    let mut enabled_packs: Vec<String> = extras.enable_packs.to_vec();
    for pk_path in extras.project_pack_paths {
        match engine.load_project_pack_file(pk_path) {
            Ok(slug) => {
                if verbose {
                    eprintln!(
                        "[yaime] loaded project pack {} ({})",
                        pk_path.display(),
                        slug
                    );
                }
                if !enabled_packs.iter().any(|s| s == &slug) {
                    enabled_packs.push(slug);
                }
            }
            Err(e) => {
                eprintln!(
                    "[yaime] failed to load project pack {}: {}",
                    pk_path.display(),
                    e
                );
                return Err(2);
            }
        }
    }
    if !enabled_packs.is_empty() {
        let mut cfg = engine.get_config();
        cfg.packs_enabled = true;
        cfg.enabled_packs = enabled_packs;
        if !engine.update_config_json(&cfg.to_json()) {
            eprintln!("[yaime] failed to apply enabled packs");
            return Err(2);
        }
    }
    if let Some(role) = extras.profile_role {
        let prof = UserProfile {
            version: 1,
            enabled: true,
            roles: vec![role.to_string()],
            ..Default::default()
        };
        if let Err(e) = engine.set_profile(prof) {
            eprintln!("[yaime] invalid --profile-role '{}': {}", role, e);
            return Err(2);
        }
    }
    if let Some(beta) = extras.lm_fusion_beta {
        engine.set_lm_fusion_beta(beta);
        if verbose {
            eprintln!("[yaime] lm_fusion_beta={}", engine.lm_fusion_beta());
        }
    }
    if let Some(margin) = extras.lm_fusion_skip_margin {
        engine.set_lm_fusion_skip_margin(margin);
        if verbose {
            eprintln!(
                "[yaime] lm_fusion_skip_margin={}",
                engine.lm_fusion_skip_margin()
            );
        }
    }
    if extras.mixed_short_span {
        engine.set_mixed_short_span_rerank(true);
        if verbose {
            eprintln!("[yaime] mixed_short_span_rerank=true");
        }
    }
    if let Some(n) = extras.pass2_max_cands {
        engine.set_pass2_max_cands(n);
        if verbose {
            eprintln!("[yaime] pass2_max_cands={}", engine.pass2_max_cands());
        }
    }
    if let Some(tau) = extras.pass2_tau {
        engine.set_pass2_tau(tau);
        if verbose {
            eprintln!("[yaime] pass2_tau={}", engine.pass2_tau());
        }
    }
    if let Some(margin) = extras.pass2_margin {
        engine.set_pass2_margin(margin);
        if verbose {
            eprintln!("[yaime] pass2_margin={}", engine.pass2_margin());
        }
    }
    if let Some(rr_path) = extras.reranker_path {
        if engine.load_reranker(rr_path) {
            if verbose {
                if let Some(info) = engine.get_reranker_info() {
                    println!(
                        "Reranker: {} ({}, {}L, vocab {})",
                        info.model_name, info.quant_type, info.layers, info.vocab_size
                    );
                }
            }
        } else {
            eprintln!("Failed to load reranker from {}", rr_path.display());
            return Err(1);
        }
    }
    if extras.autosuggest {
        let mut cfg = engine.get_config();
        cfg.autosuggest_enabled = true;
        if !engine.update_config_json(&cfg.to_json()) {
            eprintln!("[yaime] failed to enable --autosuggest");
            return Err(2);
        }
    }
    if extras.seed_phrases > 0 {
        let now_ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        const SYL: &[&str] = &[
            "あ", "い", "う", "え", "お", "か", "き", "く", "け", "こ", "さ", "し", "す", "せ",
            "そ", "た",
        ];
        const SUR: &[&str] = &[
            "案", "意", "右", "絵", "音", "可", "機", "区", "研", "考", "作", "指", "図", "整",
            "想", "多",
        ];
        let mut pstore = engine.phrase_store.write().unwrap();
        // Realistic phrases first, then deterministic clean-JA fillers up to target N
        let curated = [
            ("おせわになっております", "お世話になっております"),
            ("よろしくおねがいします", "よろしくお願いします"),
            ("かくにんしてごれんらくします", "確認してご連絡します"),
            ("ごかくにんのほどよろしく", "ご確認のほどよろしく"),
            ("きょうはかいぎしりょうです", "今日は会議資料です"),
        ];
        for (r, s) in curated.iter().take(extras.seed_phrases) {
            pstore.seed_promoted_for_bench(r, s, 4, now_ts);
        }
        let mut seq = 0usize;
        while pstore.promoted_len() < extras.seed_phrases {
            let mut reading = String::new();
            let mut surface = String::from("定型");
            let mut v = seq;
            for _ in 0..7 {
                let d = v & 0x0F;
                reading.push_str(SYL[d]);
                surface.push_str(SUR[d]);
                v >>= 4;
            }
            pstore.seed_promoted_for_bench(&reading, &surface, 3, now_ts);
            seq += 1;
        }
        pstore.seed_pending_for_bench(30_000, now_ts);
    }
    Ok(())
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn load_dict(path: Option<&Path>) -> (Dictionary, u128, String) {
    let started = Instant::now();
    let chosen = path
        .map(|p| p.to_path_buf())
        .or_else(|| {
            let default = PathBuf::from("build/yaime.dict");
            if default.exists() {
                Some(default)
            } else {
                None
            }
        });

    if let Some(p) = chosen {
        match Dictionary::open(&p) {
            Ok(d) => {
                let ms = started.elapsed().as_millis();
                return (d, ms, format!("{}", p.display()));
            }
            Err(e) => {
                eprintln!("Failed to open {}: {}", p.display(), e);
                process::exit(1);
            }
        }
    }

    let d = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
    let ms = started.elapsed().as_millis();
    (d, ms, "embedded-mini-test-dict".to_string())
}

fn run_repl(dict_path: Option<&Path>, data_dir: Option<PathBuf>, extras: &CliExtras<'_>) {
    let (dict, load_ms, label) = load_dict(dict_path);
    println!("=== YAIME Interactive REPL ===");
    println!("Dictionary: {} (loaded in {} ms)", label, load_ms);

    let engine = YaimeEngine::new(dict, data_dir);
    if let Err(code) = apply_cli_extras(&engine, extras, true) {
        process::exit(code);
    }
    println!("Examples: kyouhagithubdekensaku | kyuohagithbudekensaku | Reactnohookswotsukau | hello world");
    println!("Commands: :space :enter :rerank :bs :esc :left :right :sleft :sright :down :up :f6 :f7 :f8 :f9 :f10 :ctx L|R :quit");
    let mut session = engine.new_session();
    if extras.code_safe {
        session.set_code_safe(true);
    }
    let mut ctx = SurroundingContext::default();
    let stdin = io::stdin();

    loop {
        print!("yaime> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed == ":quit" || trimmed == ":q" {
            break;
        }
        if let Some(rest) = trimmed.strip_prefix(":ctx ") {
            let (l, r) = rest.split_once('|').unwrap_or((rest, ""));
            ctx = SurroundingContext {
                left: if l.is_empty() { None } else { Some(l.to_string()) },
                right: if r.is_empty() { None } else { Some(r.to_string()) },
            };
            println!("  context set: left={:?} right={:?}", ctx.left, ctx.right);
            continue;
        }

        let resp = match trimmed {
            ":space" => session.process_logical_key(LogicalKey::Space, 0, ctx.clone()),
            ":enter" => session.process_logical_key(LogicalKey::Enter, 0, ctx.clone()),
            ":rerank" => session.apply_idle_rerank(ctx.clone()),
            ":bs" => session.process_logical_key(LogicalKey::Backspace, 0, ctx.clone()),
            ":esc" => session.process_logical_key(LogicalKey::Escape, 0, ctx.clone()),
            ":left" => session.process_logical_key(LogicalKey::Left, 0, ctx.clone()),
            ":right" => session.process_logical_key(LogicalKey::Right, 0, ctx.clone()),
            ":sleft" => session.process_logical_key(LogicalKey::Left, MOD_SHIFT, ctx.clone()),
            ":sright" => session.process_logical_key(LogicalKey::Right, MOD_SHIFT, ctx.clone()),
            ":down" => session.process_logical_key(LogicalKey::Down, 0, ctx.clone()),
            ":up" => session.process_logical_key(LogicalKey::Up, 0, ctx.clone()),
            ":f6" => session.process_logical_key(LogicalKey::F6Hiragana, 0, ctx.clone()),
            ":f7" => session.process_logical_key(LogicalKey::F7Katakana, 0, ctx.clone()),
            ":f8" => session.process_logical_key(LogicalKey::F8HalfKatakana, 0, ctx.clone()),
            ":f9" => session.process_logical_key(LogicalKey::F9FullAlnum, 0, ctx.clone()),
            ":f10" => session.process_logical_key(LogicalKey::F10HalfAlnum, 0, ctx.clone()),
            text => {
                let mut last = session.force_commit(ctx.clone());
                for ch in text.chars() {
                    if ch == ' ' {
                        last = session.process_logical_key(LogicalKey::Space, 0, ctx.clone());
                    } else {
                        let mods = if ch.is_ascii_uppercase() { MOD_SHIFT } else { 0 };
                        last = session.process_logical_key(
                            LogicalKey::Printable(ch),
                            mods,
                            ctx.clone(),
                        );
                    }
                }
                last
            }
        };

        print_resp(&resp);
    }
}

fn print_resp(resp: &EngineResponse) {
    println!(
        "  [{}] preedit='{}' raw='{}' committed='{}' ({} us, page {}/{}, total {})",
        resp.mode_badge,
        resp.preedit,
        resp.raw_romaji,
        resp.committed,
        resp.latency_us,
        if resp.total_pages == 0 { 0 } else { resp.page + 1 },
        resp.total_pages,
        resp.total_candidates
    );
    if !resp.clauses.is_empty() {
        let clause_desc: Vec<String> = resp
            .clauses
            .iter()
            .map(|c| {
                let mark = if c.focused { "*" } else { "" };
                format!("{}[{}:+{}]", mark, c.start_utf16, c.len_utf16)
            })
            .collect();
        println!("  clauses: {}", clause_desc.join(" "));
    }
    for (idx, c) in resp.candidates.iter().enumerate() {
        let marker = if idx == resp.selected_index { "▶" } else { " " };
        println!(
            "   {} {}. '{}' [{}] {}",
            marker,
            idx + 1,
            c.surface,
            c.source,
            c.annotation
        );
    }
}

struct EvalCase {
    category: String,
    input: String,
    left_ctx: String,
    right_ctx: String,
    expected_top: String,
    notes: String,
}

fn parse_eval_corpus(path: &Path) -> Result<Vec<EvalCase>, String> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read corpus {:?}: {}", path, e))?;
    let mut cases = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.trim().is_empty() || trimmed.trim_start().starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 5 {
            continue;
        }
        cases.push(EvalCase {
            category: cols[0].to_string(),
            input: cols[1].to_string(),
            left_ctx: cols[2].to_string(),
            right_ctx: cols[3].to_string(),
            expected_top: cols[4].to_string(),
            notes: cols.get(5).copied().unwrap_or("").to_string(),
        });
    }
    Ok(cases)
}

fn run_bench(
    dict_path: Option<&Path>,
    corpus_path: &Path,
    data_dir: Option<&Path>,
    paced_ms: u64,
    extras: &CliExtras<'_>,
    allow_fail: bool,
) -> i32 {
    let (dict, load_ms, label) = load_dict(dict_path);
    let cases = match parse_eval_corpus(corpus_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{}", e);
            return 1;
        }
    };

    let engine = YaimeEngine::new(dict, data_dir.map(|p| p.to_path_buf()));
    if let Err(code) = apply_cli_extras(&engine, extras, false) {
        return code;
    }
    engine.reset_k2k_telemetry();
    let mut latencies_us: Vec<u64> = Vec::with_capacity(2048);
    let mut rerank_latencies_us: Vec<u64> = Vec::with_capacity(512);
    let mut enter_latencies_us: Vec<u64> = Vec::with_capacity(512);
    let mut wysiwyg_mismatches = 0usize;
    let mut cat_stats: BTreeMap<String, (usize, usize)> = BTreeMap::new();
    let mut passed = 0usize;
    let total = cases.len();

    println!("=== YAIME Benchmark ===");
    println!("Dictionary: {} (load: {} ms)", label, load_ms);
    if let Some(info) = engine.get_reranker_info() {
        println!(
            "Reranker: {} ({}, {}L, vocab {})",
            info.model_name, info.quant_type, info.layers, info.vocab_size
        );
    }
    if extras.autosuggest || extras.seed_phrases > 0 {
        let pstore = engine.phrase_store.read().unwrap();
        println!(
            "Autosuggest: enabled={} (promoted={}, pending={})",
            engine.get_config().autosuggest_enabled,
            pstore.promoted_len(),
            pstore.pending_len()
        );
    }
    println!("Corpus: {} ({} cases)\n", corpus_path.display(), total);

    let mut ghost_keystrokes = 0usize;
    for case in &cases {
        let mut sess = YaimeSession::new(Arc::clone(&engine));
        if extras.code_safe {
            sess.set_code_safe(true);
        }
        let ctx = SurroundingContext {
            left: if case.left_ctx.is_empty() {
                None
            } else {
                Some(case.left_ctx.clone())
            },
            right: if case.right_ctx.is_empty() {
                None
            } else {
                Some(case.right_ctx.clone())
            },
        };

        let mut committed = String::new();
        let mut last_preedit = String::new();
        for ch in case.input.chars() {
            let resp = if ch == ' ' {
                sess.process_logical_key(LogicalKey::Space, 0, ctx.clone())
            } else {
                let mods = if ch.is_ascii_uppercase() { MOD_SHIFT } else { 0 };
                sess.process_logical_key(LogicalKey::Printable(ch), mods, ctx.clone())
            };
            latencies_us.push(resp.latency_us);
            if resp.ghost.is_some() {
                ghost_keystrokes += 1;
            }
            if !resp.committed.is_empty() {
                committed.push_str(&resp.committed);
            }
            if !resp.preedit.is_empty() {
                last_preedit = resp.preedit;
            }
        }
        let displayed_before_enter = if extras.reranker_path.is_some() {
            let rr_resp = sess.apply_idle_rerank(ctx.clone());
            if rr_resp.handled {
                rerank_latencies_us.push(rr_resp.latency_us);
                Some(rr_resp.preedit)
            } else {
                Some(last_preedit)
            }
        } else {
            Some(last_preedit)
        };
        let end_resp = sess.process_logical_key(LogicalKey::Enter, 0, ctx);
        enter_latencies_us.push(end_resp.latency_us);
        if let Some(ref preedit) = displayed_before_enter {
            if !preedit.is_empty()
                && end_resp.committed.trim_end_matches(' ') != preedit.trim_end_matches(' ')
            {
                wysiwyg_mismatches += 1;
                println!(
                    "WARN WYSIWYG [{}] '{}': preedit='{}' != commit='{}'",
                    case.category, case.input, preedit, end_resp.committed
                );
            }
        }
        committed.push_str(&end_resp.committed);
        if paced_ms > 0 {
            std::thread::sleep(Duration::from_millis(paced_ms));
        }

        let ok = committed == case.expected_top;
        let entry = cat_stats.entry(case.category.clone()).or_insert((0, 0));
        entry.1 += 1;
        if ok {
            passed += 1;
            entry.0 += 1;
            println!(
                "PASS [{}] '{}' -> '{}'",
                case.category, case.input, committed
            );
        } else {
            println!(
                "FAIL [{}] '{}' -> got '{}' | expected '{}' ({})",
                case.category, case.input, committed, case.expected_top, case.notes
            );
        }
    }

    if data_dir.is_some() {
        engine.flush_now();
    }

    let pct_of = |v: &mut Vec<u64>, p: usize| -> u64 {
        if v.is_empty() {
            return 0;
        }
        v.sort_unstable();
        let idx = ((v.len() - 1) * p) / 100;
        v[idx]
    };

    println!("\n--- Category Summary ---");
    for (cat, (p, t)) in &cat_stats {
        println!(
            "  {:<18} {}/{} ({:.1}%)",
            cat,
            p,
            t,
            (*p as f64) * 100.0 / (*t as f64)
        );
    }
    println!(
        "\nTOTAL: {}/{} ({:.1}%)",
        passed,
        total,
        (passed as f64) * 100.0 / (total.max(1) as f64)
    );
    let over_10ms = latencies_us.iter().filter(|&&v| v > 10_000).count();
    let k50 = pct_of(&mut latencies_us, 50);
    let k95 = pct_of(&mut latencies_us, 95);
    let k99 = pct_of(&mut latencies_us, 99);
    let kmax = latencies_us.last().copied().unwrap_or(0);
    println!(
        "KEYSTROKE LATENCY: p50={} us | p95={} us | p99={} us | max={} us | >10ms={} (wysiwyg_mismatches={}, ghost_hits={})",
        k50, k95, k99, kmax, over_10ms, wysiwyg_mismatches, ghost_keystrokes
    );
    let e50 = pct_of(&mut enter_latencies_us, 50);
    let e95 = pct_of(&mut enter_latencies_us, 95);
    let emax = enter_latencies_us.last().copied().unwrap_or(0);
    println!(
        "ENTER LATENCY: p50={} us | p95={} us | max={} us",
        e50, e95, emax
    );
    if !rerank_latencies_us.is_empty() {
        let r50 = pct_of(&mut rerank_latencies_us, 50);
        let r95 = pct_of(&mut rerank_latencies_us, 95);
        let rmax = rerank_latencies_us.last().copied().unwrap_or(0);
        println!(
            "IDLE RERANK LATENCY: p50={} us | p95={} us | max={} us (count={}, wysiwyg_mismatches={})",
            r50,
            r95,
            rmax,
            rerank_latencies_us.len(),
            wysiwyg_mismatches
        );
    }
    if extras.reranker_path.is_some() {
        let tel = engine.k2k_telemetry();
        let lm_total = tel.lm_called + tel.lm_skipped;
        let lm_skip_pct = if lm_total > 0 {
            (tel.lm_skipped as f64) * 100.0 / (lm_total as f64)
        } else {
            0.0
        };
        println!(
            "TELEMETRY: pool_calls={} lm_called={} lm_skipped={} ({:.1}%) k2k_changed={} nn_alt_pools={} nn_alt_wins={} pass2_trig={} pass2_cands={} pass2_wins={} trie_batched={}/{} trie_fallback_single={} trie_fallback_kv_cap={} trie_max_kv_needed={}",
            tel.pool_calls,
            tel.lm_called,
            tel.lm_skipped,
            lm_skip_pct,
            tel.k2k_changed,
            tel.nn_alt_pools,
            tel.nn_alt_wins,
            tel.pass2_triggered,
            tel.pass2_cands_scored,
            tel.pass2_wins,
            tel.trie.trie_batched,
            tel.trie.trie_calls,
            tel.trie.trie_fallback_single_node,
            tel.trie.trie_fallback_kv_cap,
            tel.trie.trie_max_kv_needed,
        );
    }

    if passed == total || allow_fail {
        0
    } else {
        1
    }
}

fn convert_case_committed(
    engine: &Arc<YaimeEngine>,
    input: &str,
    left_ctx: &str,
    right_ctx: &str,
) -> String {
    let mut sess = YaimeSession::new(Arc::clone(engine));
    let ctx = SurroundingContext {
        left: (!left_ctx.is_empty()).then(|| left_ctx.to_string()),
        right: (!right_ctx.is_empty()).then(|| right_ctx.to_string()),
    };
    let mut committed = String::new();
    for ch in input.chars() {
        let resp = if ch == ' ' {
            sess.process_logical_key(LogicalKey::Space, 0, ctx.clone())
        } else {
            let mods = if ch.is_ascii_uppercase() { MOD_SHIFT } else { 0 };
            sess.process_logical_key(LogicalKey::Printable(ch), mods, ctx.clone())
        };
        if !resp.committed.is_empty() {
            committed.push_str(&resp.committed);
        }
    }
    let end_resp = sess.process_logical_key(LogicalKey::Enter, 0, ctx);
    committed.push_str(&end_resp.committed);
    committed
}

fn hiragana_to_romaji(kana: &str) -> String {
    let chars: Vec<char> = kana.chars().collect();
    let mut out = String::new();
    let mut i = 0usize;
    let map_digraph = |pair: (char, char)| -> Option<&'static str> {
        Some(match pair {
            ('き', 'ゃ') => "kya", ('き', 'ゅ') => "kyu", ('き', 'ょ') => "kyo",
            ('ぎ', 'ゃ') => "gya", ('ぎ', 'ゅ') => "gyu", ('ぎ', 'ょ') => "gyo",
            ('し', 'ゃ') => "sha", ('し', 'ゅ') => "shu", ('し', 'ぇ') => "she", ('し', 'ょ') => "sho",
            ('じ', 'ゃ') => "ja",  ('じ', 'ゅ') => "ju",  ('じ', 'ぇ') => "je",  ('じ', 'ょ') => "jo",
            ('ち', 'ゃ') => "cha", ('ち', 'ゅ') => "chu", ('ち', 'ぇ') => "che", ('ち', 'ょ') => "cho",
            ('に', 'ゃ') => "nya", ('に', 'ゅ') => "nyu", ('に', 'ょ') => "nyo",
            ('ひ', 'ゃ') => "hya", ('ひ', 'ゅ') => "hyu", ('ひ', 'ょ') => "hyo",
            ('び', 'ゃ') => "bya", ('び', 'ゅ') => "byu", ('び', 'ょ') => "byo",
            ('ぴ', 'ゃ') => "pya", ('ぴ', 'ゅ') => "pyu", ('ぴ', 'ょ') => "pyo",
            ('み', 'ゃ') => "mya", ('み', 'ゅ') => "myu", ('み', 'ょ') => "myo",
            ('り', 'ゃ') => "rya", ('り', 'ゅ') => "ryu", ('り', 'ょ') => "ryo",
            ('ふ', 'ぁ') => "fa",  ('ふ', 'ぃ') => "fi",  ('ふ', 'ぇ') => "fe",  ('ふ', 'ぉ') => "fo",
            ('て', 'ぃ') => "thi", ('で', 'ぃ') => "dhi", ('う', 'ぃ') => "wi",  ('う', 'ぇ') => "we",
            ('う', 'ぉ') => "who", ('ゔ', 'ぁ') => "va",  ('ゔ', 'ぃ') => "vi",  ('ゔ', 'ぇ') => "ve", ('ゔ', 'ぉ') => "vo",
            _ => return None,
        })
    };
    let map_single = |c: char| -> &'static str {
        match c {
            'あ' => "a", 'い' => "i", 'う' => "u", 'え' => "e", 'お' => "o",
            'か' => "ka", 'き' => "ki", 'く' => "ku", 'け' => "ke", 'こ' => "ko",
            'が' => "ga", 'ぎ' => "gi", 'ぐ' => "gu", 'げ' => "ge", 'ご' => "go",
            'さ' => "sa", 'し' => "shi", 'す' => "su", 'せ' => "se", 'そ' => "so",
            'ざ' => "za", 'じ' => "ji", 'ず' => "zu", 'ぜ' => "ze", 'ぞ' => "zo",
            'た' => "ta", 'ち' => "chi", 'つ' => "tsu", 'て' => "te", 'と' => "to",
            'だ' => "da", 'ぢ' => "di", 'づ' => "du", 'で' => "de", 'ど' => "do",
            'な' => "na", 'に' => "ni", 'ぬ' => "nu", 'ね' => "ne", 'の' => "no",
            'は' => "ha", 'ひ' => "hi", 'ふ' => "fu", 'へ' => "he", 'ほ' => "ho",
            'ば' => "ba", 'び' => "bi", 'ぶ' => "bu", 'べ' => "be", 'ぼ' => "bo",
            'ぱ' => "pa", 'ぴ' => "pi", 'ぷ' => "pu", 'ぺ' => "pe", 'ぽ' => "po",
            'ま' => "ma", 'み' => "mi", 'む' => "mu", 'め' => "me", 'も' => "mo",
            'や' => "ya", 'ゆ' => "yu", 'よ' => "yo",
            'ら' => "ra", 'り' => "ri", 'る' => "ru", 'れ' => "re", 'ろ' => "ro",
            'わ' => "wa", 'を' => "wo", 'ゔ' => "vu", 'ん' => "nn", 'ー' => "-",
            'ぁ' => "xa", 'ぃ' => "xi", 'ぅ' => "xu", 'ぇ' => "xe", 'ぉ' => "xo",
            'ゃ' => "xya", 'ゅ' => "xyu", 'ょ' => "xyo", 'っ' => "xtsu",
            _ => "",
        }
    };
    while i < chars.len() {
        let c = chars[i];
        if c == 'っ' && i + 1 < chars.len() {
            let next_seg = if i + 2 < chars.len() {
                map_digraph((chars[i + 1], chars[i + 2])).unwrap_or_else(|| map_single(chars[i + 1]))
            } else {
                map_single(chars[i + 1])
            };
            if let Some(first) = next_seg.as_bytes().first() {
                if first.is_ascii_alphabetic() && !matches!(first, b'a' | b'i' | b'u' | b'e' | b'o' | b'n') {
                    out.push(*first as char);
                    i += 1;
                    continue;
                }
            }
        }
        if i + 1 < chars.len() {
            if let Some(dg) = map_digraph((c, chars[i + 1])) {
                out.push_str(dg);
                i += 2;
                continue;
            }
        }
        out.push_str(map_single(c));
        i += 1;
    }
    out
}

fn run_verify_pack(dict_path: Option<&Path>, pack_path: &Path, corpora: &[PathBuf]) -> i32 {
    let bytes = match fs::read(pack_path) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("Failed to read pack {}: {}", pack_path.display(), e);
            return 2;
        }
    };
    let pack = match CommunityPack::from_json_bytes(&bytes) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("L1 pack validation failed for {}: {}", pack_path.display(), e);
            return 1;
        }
    };
    let (dict, _, _) = load_dict(dict_path);
    let base_eng = YaimeEngine::new(dict.clone(), None);

    // L2.1: No base dictionary hijack / existing full-kanji phrase override
    let mut violations = Vec::new();
    for entry in &pack.en {
        if dict.base_has_en_key(&entry.key) {
            violations.push(format!("EN key '{}' collides with base dictionary", entry.key));
        }
    }
    for entry in &pack.ja {
        let romaji = hiragana_to_romaji(&entry.reading);
        let base_out = convert_case_committed(&base_eng, &romaji, "", "");
        let has_fallback_hira = base_out.chars().any(|c| ('\u{3041}'..='\u{3096}').contains(&c));
        let has_kanji = base_out.chars().any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
        let exact_in_base = dict.base_ja_min_cost(&entry.reading).is_some();
        if (exact_in_base || (has_kanji && !has_fallback_hira)) && base_out != entry.surface {
            violations.push(format!(
                "JA '{}' -> '{}' conflicts with base conversion '{}'",
                entry.reading, entry.surface, base_out
            ));
        }
    }
    if !violations.is_empty() {
        for v in &violations {
            eprintln!("[L2-HIJACK] {}", v);
        }
        return 1;
    }

    // L2.2: Non-interference on all supplied corpora (OFF vs ON must produce 0 diffs)
    let slug = pack.slug.clone();
    let bundle = PackBundle {
        schema_version: 1,
        version: pack.version.clone(),
        packs: vec![pack],
        revoked: Vec::new(),
    };
    let pack_eng = YaimeEngine::new(dict, None);
    pack_eng.reload_packs_bundle_value(bundle, &[]);
    let mut cfg = pack_eng.get_config();
    cfg.packs_enabled = true;
    cfg.enabled_packs = vec![slug.clone()];
    pack_eng.update_config_json(&cfg.to_json());

    let mut total_rows = 0usize;
    let mut diffs = 0usize;
    for corpus in corpora {
        let cases = match parse_eval_corpus(corpus) {
            Ok(c) => c,
            Err(e) => {
                eprintln!("{}", e);
                return 2;
            }
        };
        for c in &cases {
            total_rows += 1;
            let off_out = convert_case_committed(&base_eng, &c.input, &c.left_ctx, &c.right_ctx);
            let on_out = convert_case_committed(&pack_eng, &c.input, &c.left_ctx, &c.right_ctx);
            if off_out != on_out {
                diffs += 1;
                eprintln!(
                    "[L2-DIFF] ({}) '{}' off='{}' vs on='{}'",
                    corpus.display(),
                    c.input,
                    off_out,
                    on_out
                );
            }
        }
    }
    println!(
        "verify-pack [{}]: L1=OK L2-hijack=0 corpora={} rows={} diffs={}",
        slug,
        corpora.len(),
        total_rows,
        diffs
    );
    if diffs == 0 { 0 } else { 1 }
}

fn run_demo_frames(
    dict_path: Option<&Path>,
    overlay_path: Option<&Path>,
    out_path: &Path,
) -> i32 {
    let (dict, _, label) = load_dict(dict_path);
    let engine = YaimeEngine::new(dict, None);
    let mut overlay_ver: Option<String> = None;
    if let Some(ov) = overlay_path {
        match engine.reload_overlay_dict(ov) {
            Ok(ver) => overlay_ver = Some(ver),
            Err(e) => {
                eprintln!("[yaime] failed to load overlay {}: {}", ov.display(), e);
                return 2;
            }
        }
    }

    let scenarios = [
        (
            "agent_at_path",
            "@path + 日本語",
            "@path + JA",
            "Claude Codede@src/main.rswoyonde",
            "コード参照（@src/main.rs）と日本語助詞を切替なしで入力",
            "Keep file references like @src/main.rs intact inline with Japanese particles",
        ),
        (
            "agent_slash",
            "/command 混在",
            "Inline /command",
            "claudecodede/planwotsukau",
            "AI ツール名とスラッシュコマンドを文中でそのまま保持",
            "Preserve AI tool names and slash commands inside a Japanese sentence",
        ),
        (
            "typo_badge",
            "誤字自動補正",
            "Subtle typo fix",
            "githbudePRwokakuninsite",
            "スペルミス（githbu → GitHub）を自動修復し、控えめな通知でお知らせ",
            "Fix minor English typos (githbu -> GitHub) with a subtle undoable pill",
        ),
        (
            "tech_brand",
            "和欧スペース自動整形",
            "Auto spacing",
            "nextjsnoapprouterwotsukau",
            "ブランド名（Next.js / App Router）と前後スペースを自動整形",
            "Automatically format brand casing and configurable JA/EN spacing",
        ),
        (
            "agent_skill",
            "$skill 指定",
            "Agent $skill",
            "Cursorde$skillwotsukau",
            "エージェントスキル記法（$skill）も崩さず確定",
            "Preserve agent skill references ($skill) without switching input modes",
        ),
    ];

    let ctx = SurroundingContext::default();
    let mut scenario_json = Vec::new();
    for (id, title, title_en, input, caption, caption_en) in scenarios {
        let mut s = engine.new_session();
        let mut frames = Vec::new();
        let mut raw_acc = String::new();
        for ch in input.chars() {
            raw_acc.push(ch);
            let key = if ch == ' ' {
                LogicalKey::Space
            } else {
                LogicalKey::Printable(ch)
            };
            let resp = s.process_logical_key(key, 0, ctx.clone());
            frames.push(serde_json::json!({
                "raw": raw_acc,
                "preedit": resp.preedit,
                "mode_badge": resp.mode_badge,
                "committed": false,
                "correction_notice": resp.correction_notice,
            }));
        }
        let enter_resp = s.process_logical_key(LogicalKey::Enter, 0, ctx.clone());
        let final_surface = enter_resp.committed.clone();
        frames.push(serde_json::json!({
            "raw": input,
            "preedit": final_surface,
            "mode_badge": enter_resp.mode_badge,
            "committed": true,
            "correction_notice": serde_json::Value::Null,
        }));
        scenario_json.push(serde_json::json!({
            "id": id,
            "title": title,
            "title_en": title_en,
            "input": input,
            "output": final_surface,
            "caption": caption,
            "caption_en": caption_en,
            "frames": frames,
        }));
    }

    let payload = serde_json::json!({
        "generated_by": "yaime-cli demo-frames",
        "dictionary": label,
        "overlay_version": overlay_ver,
        "scenarios": scenario_json,
    });
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let body = serde_json::to_string_pretty(&payload).expect("serialize demo-frames");
    if let Err(e) = fs::write(out_path, format!("{}\n", body)) {
        eprintln!("[yaime] failed to write {}: {}", out_path.display(), e);
        return 2;
    }
    eprintln!("[yaime] wrote {}", out_path.display());
    0
}

#[allow(clippy::too_many_arguments)]
fn run_generate_project_pack(
    dict_path: Option<&Path>,
    repo_root: &Path,
    out_path: Option<&Path>,
    slug: Option<String>,
    title: Option<String>,
    max_entries: usize,
    data_dir: Option<&Path>,
    install: bool,
) -> i32 {
    let (dict, _, label) = load_dict(dict_path);
    let opts = ProjectPackOptions {
        repo_root: repo_root.to_path_buf(),
        slug,
        title,
        max_entries,
        ..Default::default()
    };
    let report = match generate_project_pack(&opts, Some(&dict)) {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[yaime] failed to generate project pack: {}", e);
            return 2;
        }
    };
    let body = match serde_json::to_string_pretty(&report.pack) {
        Ok(s) => s,
        Err(e) => {
            eprintln!("[yaime] failed to serialize project pack: {}", e);
            return 2;
        }
    };
    eprintln!(
        "[yaime] generated project pack slug='{}' entries={} (files={}, extracted={}, rejected: secrets={}, collisions={}, invalid={}, dict={})",
        report.pack.slug,
        report.pack.en.len(),
        report.files_scanned,
        report.candidates_extracted,
        report.rejected_secrets,
        report.rejected_collisions,
        report.rejected_invalid,
        label
    );

    if let Some(out) = out_path {
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        if let Err(e) = fs::write(out, format!("{}\n", body)) {
            eprintln!("[yaime] failed to write {}: {}", out.display(), e);
            return 2;
        }
        eprintln!("[yaime] wrote {}", out.display());
    }
    if install {
        let resolved = data_dir
            .map(|p| p.to_path_buf())
            .or_else(default_platform_data_dir);
        let Some(dir) = resolved else {
            eprintln!("[yaime] could not resolve platform data_dir for --install");
            return 2;
        };
        match save_project_pack(&dir, &report.pack) {
            Ok(saved_path) => eprintln!("[yaime] installed {}", saved_path.display()),
            Err(e) => {
                eprintln!("[yaime] failed to install project pack: {}", e);
                return 2;
            }
        }
    }
    if out_path.is_none() && !install {
        println!("{}", body);
    }
    0
}

fn run_dump_pool(
    dict_path: Option<&Path>,
    overlay_path: Option<&Path>,
    reranker_path: Option<&Path>,
    input_path: &Path,
    out_path: &Path,
    limit: usize,
) -> i32 {
    let (dict, load_ms, label) = load_dict(dict_path);
    let engine = YaimeEngine::new(dict, None);
    if let Some(ov) = overlay_path {
        if let Err(e) = engine.reload_overlay_dict(ov) {
            eprintln!("[yaime] failed to load overlay {}: {}", ov.display(), e);
            return 2;
        }
    }
    if let Some(rr) = reranker_path {
        if !engine.load_reranker(rr) {
            eprintln!("[yaime] failed to load reranker {}", rr.display());
            return 1;
        }
    }
    let in_file = match fs::File::open(input_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[yaime] failed to open input {}: {}", input_path.display(), e);
            return 2;
        }
    };
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let out_file = match fs::File::create(out_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[yaime] failed to create output {}: {}", out_path.display(), e);
            return 2;
        }
    };
    let reader = io::BufReader::new(in_file);
    let mut writer = io::BufWriter::new(out_file);

    let mut processed = 0usize;
    let mut emitted = 0usize;
    let mut multi_cand = 0usize;

    for line in reader.lines() {
        let Ok(raw_line) = line else {
            continue;
        };
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let (reading, gold, ctx) = if trimmed.starts_with('{') {
            let Ok(val) = serde_json::from_str::<serde_json::Value>(trimmed) else {
                continue;
            };
            let Some(r) = val.get("reading").and_then(|v| v.as_str()) else {
                continue;
            };
            let g = val
                .get("surface")
                .or_else(|| val.get("gold"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let c = val.get("ctx").and_then(|v| v.as_str()).unwrap_or("");
            (r.to_string(), g.to_string(), c.to_string())
        } else {
            if trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = raw_line.trim_end_matches(&['\r', '\n'][..]).split('\t').collect();
            if cols.len() < 2 {
                continue;
            }
            (
                cols[0].to_string(),
                cols[1].to_string(),
                cols.get(2).copied().unwrap_or("").to_string(),
            )
        };

        processed += 1;
        let Some(dump) = engine.dump_k2k_pool(&reading, &ctx) else {
            continue;
        };
        if dump.candidates.len() >= 2 {
            multi_cand += 1;
        }
        let row = serde_json::json!({
            "ctx": ctx,
            "reading": dump.reading,
            "gold": gold,
            "base_surface": dump.base_surface,
            "base_cost": dump.base_cost,
            "has_fallback": dump.has_fallback,
            "candidates": dump.candidates,
        });
        if let Err(e) = writeln!(writer, "{}", row) {
            eprintln!("[yaime] failed to write output: {}", e);
            return 2;
        }
        emitted += 1;
        if limit > 0 && emitted >= limit {
            break;
        }
    }
    if let Err(e) = writer.flush() {
        eprintln!("[yaime] failed to flush output: {}", e);
        return 2;
    }
    eprintln!(
        "[yaime] dump-pool done: dict={} ({} ms) processed={} emitted={} multi_cand={} -> {}",
        label,
        load_ms,
        processed,
        emitted,
        multi_cand,
        out_path.display()
    );
    0
}

fn run_diagnose_reachability(
    dict_path: Option<&Path>,
    overlay_path: Option<&Path>,
    corpus_path: &Path,
    out_path: Option<&Path>,
) -> i32 {
    let (dict, load_ms, label) = load_dict(dict_path);
    let cases = match parse_eval_corpus(corpus_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{}", e);
            return 1;
        }
    };
    let engine = YaimeEngine::new(dict, None);
    if let Some(ov) = overlay_path {
        if let Err(e) = engine.reload_overlay_dict(ov) {
            eprintln!("[yaime] failed to load overlay {}: {}", ov.display(), e);
            return 2;
        }
    }
    let mut writer = if let Some(out) = out_path {
        if let Some(parent) = out.parent() {
            if !parent.as_os_str().is_empty() {
                let _ = fs::create_dir_all(parent);
            }
        }
        match fs::File::create(out) {
            Ok(f) => Some(io::BufWriter::new(f)),
            Err(e) => {
                eprintln!("[yaime] failed to create output {}: {}", out.display(), e);
                return 2;
            }
        }
    } else {
        None
    };

    let buckets = [
        "in_pool",
        "off_pool_in_nbest64",
        "off_nbest64_dict_reachable",
        "not_dict_reachable",
    ];
    let mut total_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut cat_counts: BTreeMap<String, BTreeMap<String, usize>> = BTreeMap::new();
    let mut cat_totals: BTreeMap<String, usize> = BTreeMap::new();

    for case in &cases {
        let diag = engine.diagnose_span_reachability(&case.input, &case.left_ctx, &case.expected_top);
        *total_counts.entry(diag.bucket.clone()).or_insert(0) += 1;
        *cat_counts
            .entry(case.category.clone())
            .or_default()
            .entry(diag.bucket.clone())
            .or_insert(0) += 1;
        *cat_totals.entry(case.category.clone()).or_insert(0) += 1;

        if let Some(w) = writer.as_mut() {
            let row = serde_json::json!({
                "category": case.category,
                "input": diag.input,
                "left_ctx": case.left_ctx,
                "reading": diag.reading,
                "reading_len": diag.reading_len,
                "base_surface": diag.base_surface,
                "gold_surface": diag.gold_surface,
                "pool_size": diag.pool_size,
                "has_fallback": diag.has_fallback,
                "base_nodes_len": diag.base_nodes_len,
                "in_pool": diag.in_pool,
                "in_nbest_16": diag.in_nbest_16,
                "in_nbest_64": diag.in_nbest_64,
                "in_dict_dp": diag.in_dict_dp,
                "bucket": diag.bucket,
            });
            if let Err(e) = writeln!(w, "{}", row) {
                eprintln!("[yaime] failed to write diagnostic row: {}", e);
                return 2;
            }
        }
    }
    if let Some(w) = writer.as_mut() {
        if let Err(e) = w.flush() {
            eprintln!("[yaime] failed to flush diagnostic output: {}", e);
            return 2;
        }
    }

    let n = cases.len().max(1) as f64;
    println!("=== YAIME Reachability Diagnostic ===");
    println!("Dictionary: {} (load: {} ms)", label, load_ms);
    println!("Corpus: {} ({} cases)\n", corpus_path.display(), cases.len());
    println!("--- Overall ---");
    for b in buckets {
        let c = total_counts.get(b).copied().unwrap_or(0);
        println!("  {:<28} {:>4}/{} ({:>5.1}%)", b, c, cases.len(), (c as f64) * 100.0 / n);
    }
    println!("\n--- By Category ---");
    for (cat, tot) in &cat_totals {
        let map = cat_counts.get(cat);
        let parts: Vec<String> = buckets
            .iter()
            .map(|b| {
                let c = map.and_then(|m| m.get(*b)).copied().unwrap_or(0);
                format!("{}={} ({:.1}%)", b, c, (c as f64) * 100.0 / ((*tot).max(1) as f64))
            })
            .collect();
        println!("  {:<18} n={:<4} {}", cat, tot, parts.join(" | "));
    }
    0
}

fn run_probe_pool_oracle(
    dict_path: Option<&Path>,
    overlay_path: Option<&Path>,
    reranker_path: Option<&Path>,
    corpus_path: &Path,
    out_path: &Path,
    lm_fusion_beta: f32,
    lm_fusion_skip_margin: f32,
) -> i32 {
    let (dict, load_ms, label) = load_dict(dict_path);
    let cases = match parse_eval_corpus(corpus_path) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("{}", e);
            return 1;
        }
    };
    let engine = YaimeEngine::new(dict, None);
    if let Some(ov) = overlay_path {
        if let Err(e) = engine.reload_overlay_dict(ov) {
            eprintln!("[yaime] failed to load overlay {}: {}", ov.display(), e);
            return 2;
        }
    }
    if let Some(rp) = reranker_path {
        if !engine.load_reranker(rp) {
            eprintln!("[yaime] failed to load reranker {}", rp.display());
            return 2;
        }
    }
    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    let out_file = match fs::File::create(out_path) {
        Ok(f) => f,
        Err(e) => {
            eprintln!("[yaime] failed to create {}: {}", out_path.display(), e);
            return 2;
        }
    };
    let mut writer = io::BufWriter::new(out_file);
    let mut n_oracle = 0usize;
    let mut n_pass1 = 0usize;
    for (idx, case) in cases.iter().enumerate() {
        let diag = engine.probe_pool_oracle(
            &case.input,
            &case.left_ctx,
            &case.expected_top,
            lm_fusion_beta,
            lm_fusion_skip_margin,
        );
        if diag.pass1_ran {
            n_pass1 += 1;
        }
        if diag.oracle_ran {
            n_oracle += 1;
        }
        let mut row = serde_json::to_value(&diag).unwrap_or_default();
        if let Some(obj) = row.as_object_mut() {
            obj.insert("idx".to_string(), serde_json::json!(idx));
            obj.insert("category".to_string(), serde_json::json!(case.category));
            obj.insert("left_ctx".to_string(), serde_json::json!(case.left_ctx));
        }
        if let Err(e) = writeln!(writer, "{}", row) {
            eprintln!("[yaime] write error: {}", e);
            return 2;
        }
        if (idx + 1) % 500 == 0 || idx + 1 == cases.len() {
            eprintln!(
                "[probe-pool-oracle] {}/{} (pass1_ran={}, oracle_ran={})",
                idx + 1,
                cases.len(),
                n_pass1,
                n_oracle
            );
        }
    }
    if let Err(e) = writer.flush() {
        eprintln!("[yaime] flush error: {}", e);
        return 2;
    }
    eprintln!(
        "[yaime] probe-pool-oracle done: dict={} ({} ms) n={} pass1={} oracle={} -> {}",
        label,
        load_ms,
        cases.len(),
        n_pass1,
        n_oracle,
        out_path.display()
    );
    0
}

fn run_score_reranker(
    reranker_path: &Path,
    reading: &str,
    ctx: &str,
    hists: &[String],
    cands: &[String],
) -> i32 {
    let dict = Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict");
    let engine = YaimeEngine::new(dict, None);
    if !engine.load_reranker(reranker_path) {
        eprintln!("[yaime] failed to load reranker {}", reranker_path.display());
        return 1;
    }
    let Some(rr) = engine.active_reranker() else {
        eprintln!("[yaime] reranker unavailable after load");
        return 1;
    };
    let hist_refs: Vec<&str> = hists.iter().map(|s| s.as_str()).collect();
    let cand_refs: Vec<&str> = cands.iter().map(|s| s.as_str()).collect();
    let s_k2k = rr.score_kana_candidates_with_history(ctx, reading, &cand_refs, &hist_refs);
    let s_lm = rr.score_lm_candidates_with_history(ctx, &cand_refs, &hist_refs);
    let task = if rr.is_kana_to_kanji() {
        "kana2kanji"
    } else {
        "causal_reranker"
    };
    let payload = serde_json::json!({
        "s_k2k": s_k2k,
        "s_lm": s_lm,
        "task": task,
    });
    match serde_json::to_string(&payload) {
        Ok(line) => {
            println!("{}", line);
            0
        }
        Err(e) => {
            eprintln!("[yaime] failed to serialize scores: {}", e);
            1
        }
    }
}
