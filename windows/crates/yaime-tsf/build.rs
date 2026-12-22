use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=yaime_tsf.def");
    if env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
        let def_path = manifest_dir.join("yaime_tsf.def");
        println!("cargo:rustc-cdylib-link-arg=/DEF:{}", def_path.display());
    }
}
