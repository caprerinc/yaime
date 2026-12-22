use std::env;
use std::fs;
use std::path::PathBuf;
use std::process;

use yaime_dict::build_dict_from_files;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mozc_dir = PathBuf::from("data/upstream/mozc");
    let mut scowl_dir = PathBuf::from("data/upstream/scowl");
    let mut dev_glossary = PathBuf::from("data/dev_glossary.tsv");
    let mut kana_typos = PathBuf::from("data/kana_typos.tsv");
    let mut out_path = PathBuf::from("build/yaime.dict");

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--mozc-dir" if i + 1 < args.len() => {
                mozc_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--scowl-dir" if i + 1 < args.len() => {
                scowl_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--dev-glossary" if i + 1 < args.len() => {
                dev_glossary = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--kana-typos" if i + 1 < args.len() => {
                kana_typos = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out" if i + 1 < args.len() => {
                out_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--help" | "-h" => {
                println!(
                    "Usage: yaime-dict-builder [--mozc-dir DIR] [--scowl-dir DIR] [--dev-glossary TSV] [--kana-typos TSV] [--out FILE]"
                );
                return;
            }
            other => {
                eprintln!("Unknown argument: {}", other);
                process::exit(2);
            }
        }
    }

    match build_dict_from_files(&mozc_dir, &scowl_dir, &dev_glossary, &kana_typos) {
        Ok((bytes, stats)) => {
            if let Some(parent) = out_path.parent() {
                if let Err(e) = fs::create_dir_all(parent) {
                    eprintln!("Failed to create output directory {:?}: {}", parent, e);
                    process::exit(1);
                }
            }
            if let Err(e) = fs::write(&out_path, &bytes) {
                eprintln!("Failed to write {:?}: {}", out_path, e);
                process::exit(1);
            }
            println!(
                "Built {:?}: {:.2} MB | pos_size={} | ja_readings={} | ja_entries={} | ja_corrections={} | en_entries={} | symspell_pairs={} | {} ms",
                out_path,
                (stats.total_bytes as f64) / (1024.0 * 1024.0),
                stats.pos_size,
                stats.ja_readings,
                stats.ja_entries,
                stats.ja_corrections,
                stats.en_entries,
                stats.symspell_pairs,
                stats.elapsed_ms,
            );
        }
        Err(err) => {
            eprintln!("Dictionary build failed: {}", err);
            process::exit(1);
        }
    }
}
