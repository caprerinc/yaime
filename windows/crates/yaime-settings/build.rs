use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn find_windows_rc() -> String {
    if let Ok(explicit) = env::var("RC") {
        if !explicit.trim().is_empty() {
            return explicit;
        }
    }
    if cfg!(windows) {
        if Command::new("rc.exe").arg("/?").output().is_ok() {
            return "rc.exe".to_string();
        }
        for root_var in ["ProgramFiles(x86)", "ProgramFiles"] {
            if let Some(base) = env::var_os(root_var) {
                let bin_dir = PathBuf::from(base).join("Windows Kits").join("10").join("bin");
                if let Ok(entries) = fs::read_dir(&bin_dir) {
                    let mut versions: Vec<PathBuf> = entries
                        .flatten()
                        .map(|e| e.path().join("x64").join("rc.exe"))
                        .filter(|p| p.is_file())
                        .collect();
                    versions.sort();
                    if let Some(newest) = versions.pop() {
                        return newest.to_string_lossy().to_string();
                    }
                }
            }
        }
        return "llvm-rc".to_string();
    }
    env::var("LLVM_RC").unwrap_or_else(|_| "llvm-rc".to_string())
}

fn main() {
    println!("cargo:rerun-if-changed=yaime.rc");
    println!("cargo:rerun-if-changed=yaime.manifest");
    println!("cargo:rerun-if-changed=../../assets/yaime.ico");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let res_path = out_dir.join("yaime.res");

    let rc_compiler = find_windows_rc();
    let status = Command::new(&rc_compiler)
        .current_dir(&manifest_dir)
        .arg("/nologo")
        .arg("/fo")
        .arg(&res_path)
        .arg("yaime.rc")
        .status()
        .unwrap_or_else(|e| panic!("Failed to invoke {rc_compiler}: {e}"));

    assert!(
        status.success(),
        "{rc_compiler} failed with status {status}"
    );
    println!("cargo:rustc-link-arg-bin=yaime-settings={}", res_path.display());
}
