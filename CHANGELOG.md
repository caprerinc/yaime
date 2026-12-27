# Changelog

All notable changes to YAIME are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.7.3] - 2026-12-27

### Added
- **Windows US-Keyboard IME Toggle (`Alt+\`` & Configurable `Ctrl+Space`)**: Registered Windows TSF preserved keys (`ITfKeystrokeMgr::PreserveKey` / `OnPreservedKey`) for `Alt+\``, `半角/全角` (`VK_KANJI`, `VK_OEM_AUTO`, `VK_OEM_ENLW`), `IME ON`/`OFF`, and configurable bare `Ctrl+Space` (`ctrl_space_switch`, enabled by default; `Ctrl+Shift+Space` / `Ctrl+Alt+Space` remain untouched for IDE hints) so host apps no longer swallow language-toggle shortcuts. Added the corresponding checkbox in Windows Settings and real-DLL `OnPreservedKey` assertions in `com_tsf_smoke`.
- **Training & Evaluation Infrastructure**: Added pure-JAX Llama training stack (`schedules.py`, `jax_model.py`, `jax_export.py`, `jax_train.py`, `jax_stage3.py`), Muon/WSD schedules and unconditional full-dev KL-drift early stopping across JAX and PyTorch trainers, strict safetensors validation in `export_gguf.py`, pure-stdlib Colab runner / CPU-pinned eval sidecar, and Bootstrap/McNemar statistical evaluation utilities.

### Changed / Fixed
- **Release Optimization & Hot-Path Zero-Alloc**: Enabled `[profile.release]` (`opt-level = 3`, `lto = "fat"`, `codegen-units = 1`) for macOS and Windows release builds, eliminated per-layer/per-call heap allocations in `yaime-reranker`, added multi-thread FNV-1a determinism gates, and fixed a UTF-8 slicing panic during embedded English compound scanning on mixed Japanese/ASCII inputs.

## [0.7.2] - 2026-12-26

### Fixed
- **Numeric Dimension / Unit Suffixes (`3D`, `3DCG`, `1F`, `3LDK`, `4K`, `5G`)**: Added numeric unit recognition for dimension, floor, and technical suffixes (`D`, `d`, `DCG`, `F`, `LDK`, `SLDK`, `DK`, `DPI`, `PPI`, `RPM`, `BPM`, `dB`) and allowed uppercase single-letter units before Japanese vowels (`3Danime`, `4Keizou`, `5Geria`) while preserving Japanese counters (`3do`, `3dai`, `3de`, `4kai`, `3gatu`) and English/acronym tokens (`3Days`, `3GPP`). Fixes `3D` + Space + `moderu` dropping `D` (`3 モデル` → `3D モデル`) and continuous inputs like `3Dmoderu`, `3dmoderu`, and `3DCGwo`.
- **Katakana Chōonpu After Numeric Units & Uppercase Stray Guard**: Prevented `is_hyphen_code_or_en` from swallowing hyphenated katakana after numeric units (`2Dge-mu` → `2D ゲーム`, `3Dge-mu` → `3D ゲーム`) while keeping `3d-model` / `2d-array`, and prevented Layer 1 key-bounce typo deletion from deleting Shift-typed uppercase letters (`3Dmoderu,` → `3D モデル、`).

## [0.7.1] - 2026-12-25

### Fixed
- **English-Phrase Left Context & Katakana Long-Vowel Hyphens**: Prevented TitleCase or Japanese-mixed left context (such as `Gemini に Decisions API `) from trapping subsequent Japanese input in raw ASCII until Space, and fixed katakana long-vowel hyphen words (`ko-do`, `mo-do`, `supe-su`, etc.) while keeping English hyphenated compounds (`to-do`, `go-to`, `in-app`, `re-run`, `react-dom`).
- **Digit + Particle + TitleCase & CamelCase+Digit Conversion**: Fixed tokenizer boundary detection so mixed version/brand phrases (`UE5toUnity6notigaiha?`, `GPT4toClaude3notigaiha?`, `2026noGoogle`, `iPhone16wo`) convert naturally to Japanese while preserving code identifiers (`useState`, `toBase64`, `toString`, `iPhone16`).
- **Uppercase Single Letters & Capitalized English Word Casing**: Preserved user capitalization on non-proper English words (`A`, `Test`, `TEST`, `Config`, `Deploy`, `Commit`) instead of lowercasing them (`a`, `test`, `config`), kept proper/acronym canonicalization (`GitHub`, `API`), and added single uppercase ASCII `EnWord` handling so `E`, `O`, `U`, `Option E`, `Plan O`, `Type U`, and `A to E` stay uppercase Latin while lowercase `a`/`o`/`u` and TitleCase Japanese words (`Ame`, `Eki`, `Umi`) continue converting normally.

## [0.7.0] - 2026-12-23

### Added
- **Initial Apache-2.0 Open-Source Release**: Aligned source code licensing under Apache-2.0 with full `NOTICE`, `THIRD_PARTY_LICENSES.md`, `CONTRIBUTING.md`, `SECURITY.md`, and separate neural weight attribution (`models/ATTRIBUTION.md`, `models/LICENSE-CC-BY-SA-4.0.txt`).
- **Pure-Rust Neural Converter & Reranker Enhancements**: Added Stage 0 SIMD/KV-trie acceleration (512 trie slots), short-reading fusion boost, `nn` alternate-reading candidate admission, reachability diagnostics (`diagnose-reachability`), opt-in Pass-2 pool-reachability (`--pass2-max-cands`, `p1`-agreement tie-breaking and bucket cap), and runtime `<Y_HIST>` history conditioning.
- **Training Pipeline & Corpus Loaders**: Added `FineWeb2-HQ`, `FineWeb2-Edu Japanese`, `e-Gov`, and `MDN Web Docs Japanese` loaders for future/custom builds alongside the 3 datasets used in the shipped v0.7.0 model (`FineWeb-2`, `Aozora Bunko 新字新仮名`, and `Japanese Wikipedia` `CC-BY-SA-4.0` track), plus `<Y_HIST>` tokenization, `large16` zero-init expansion, Stage 3 MWER alignment, and dataset attribution guards.
- **Opt-In Local Ghost Autosuggest**: Floating-chip phrase suggestion learned strictly from local committed history (default OFF; never injects unconfirmed text into app marked text).
- **Safe macOS IMK Wrapper & v2 Signed Updates**: Objective-C exception isolation, range clamping, zero-text diagnostics builder, dedicated Ed25519 v2 app-update signing, and `converter_v2` OTA model slot.
- **Windows 4-Layer Prevention & CI**: Real-DLL COM/TSF smoke harness (`com_tsf_smoke.rs`), silent install / locked `/UPDATE` / uninstall verifier (`verify-windows-install.ps1`), PE32+ static CRT import gate, UTF-16LE installer string check, and zero-text panic diagnostics.

### Fixed
- **macOS `Shift+Arrow` Clause Resize & Highlight**: Fixed clause boundary resizing, initial clause focus, and IMK clause highlight behavior.
- **Lattice UTF-8 Safety & Loanword Handling**: Prevented UTF-8 slice panics and loanword katakana fallback swallowing.
- **Windows NSIS Mojibake & TSF Crashes**: Added UTF-8 BOM + `/INPUTCHARSET UTF8` to NSIS builds, switched to static CRT (`+crt-static`), fixed `IEnumTfDisplayAttributeInfo::Next` / `S_FALSE` HRESULT handling, eliminated lock-inversion deadlocks in `apply_engine_response`, and fixed `DllCanUnloadNow` / `HINSTANCE` handling.
- **Release & CI Hygiene**: Resolved `clippy` lints across root and Windows workspaces and handled Windows drive letters in app-update manifest signing.

## [0.6.0] - 2026-12-18

### Added
- Backward-compatible OTA converter model channel, updated UI labels, and release preparation.

## [0.5.0] - 2026-12-17

### Added
- Integrated community dictionary pack validation into macOS CI builds.

## [0.4.0] - 2026-12-17

### Added
- Agent notation recognition rules, overlay dictionary hardening, typo correction badge, local lite profile, and expanded evaluation probes.

## [0.3.3] - 2026-12-17

### Fixed
- Checked `com.apple.inputsources` during upgrades and enabled automatic Developer ID signing detection on macOS.

## [0.3.2] - 2026-12-17

### Fixed
- Hyphenated English connectors, stray katakana guards, and table suffix (`表`) conversion.

## [0.3.1] - 2026-12-17

### Added
- Round 3 YAIME app icons and zero-logout Homebrew upgrade registration fix.

## [0.3.0] - 2026-12-17

### Fixed
- Release builds verify and fetch the base dictionary from the Ed25519-signed manifest instead of ephemeral CI artifacts.

## [0.2.0] - 2026-12-17

### Added
- GUI dictionary/learning editor, OTA dictionary update client, and improved person-name candidate ranking.

## [0.1.0] - 2026-12-16

### Added
- Initial YAIME macOS/Windows unified bilingual Japanese-English IME engine, dictionary compiler, OTA dictionary update verification, and CI/CD pipelines.
