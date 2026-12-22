# Contributing to YAIME

Thank you for your interest in contributing to **YAIME (Yet Another IME)**!

## Development Setup

### Prerequisites
- Rust toolchain (stable) with `clippy`
- Node.js (for pack validation scripts)
- macOS 14+ with Xcode Command Line Tools (`swiftc`), `git`, `curl`, and `python3` for macOS frontend builds (`make dicts` fetches upstream dictionaries over the network)
- Windows 10/11 with MSVC (`x86_64-pc-windows-msvc`) + NSIS (`makensis`), or MinGW cross-toolchain (`windows/scripts/build-windows-cross.sh`), for Windows TSF builds

### Common Commands

```bash
# Build base dictionary from permissive upstream sources (Mozc dictionary_oss + SCOWL)
make dicts

# Run all workspace unit tests
cargo test --workspace --locked

# Enforce zero Clippy warnings across all targets
cargo clippy --workspace --all-targets --locked -- -D warnings

# Run accuracy and latency benchmarks
make bench

# Launch interactive REPL
make repl
```

## Community Dictionary Packs

If you want to contribute domain-specific vocabulary without touching core engine code, please follow the pack contribution guidelines and automated non-interference gates in [packs/CONTRIBUTING.md](packs/CONTRIBUTING.md).

## Licensing & Contribution Policy

- **Apache License, Version 2.0**: By submitting a contribution to this repository, you agree that your contribution is licensed under the [Apache License, Version 2.0](LICENSE) (see Section 5, *Submission of Contributions*). Adding a Developer Certificate of Origin sign-off (`Signed-off-by: Name <email>`) is recommended.
- **Trademarks**: The YAIME name and logo are excluded from the Apache-2.0 license grant (see Section 6, *Trademarks*).
- **Permissive Sources Only**:
  - Do **not** submit code, base dictionaries, community packs, evaluation fixtures, test assets, or probes under copyleft licenses (`GPL`, `AGPL`, `LGPL`) or ShareAlike licenses (`CC-BY-SA`, including Wikipedia or **Wiktionary** text or headword extractions).
  - Wikipedia and MDN training support in `training/neural_converter/` applies strictly to separately tagged **CC-BY-SA 4.0** model weights (accompanied by `models/ATTRIBUTION.md` and `models/LICENSE-CC-BY-SA-4.0.txt`), never to core engine source code, base dictionaries, community packs, or evaluation fixtures.
  - **Independent weights policy**: Do **not** submit or train on third-party IME model datasets, weights, or outputs (including `zenz`/`nagamochi`), proprietary source code, proprietary dictionary exports, or synthetic sentences distilled from commercial LLM APIs.
  - **No model weight PRs**: Pull requests containing binary model weights are not accepted; model training must remain reproducible from public scripts in `training/neural_converter/`.
  - When adding a new third-party dependency, tool, or dataset, verify its exact upstream license and update [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (and [NOTICE](NOTICE) when required).
- **Privacy Hygiene**:
  - Do **not** commit API keys, signing private keys, personal email addresses, or absolute local machine paths (`/Users/...`, `C:\Users\...`).
  - Keep evaluation fixtures free of private or sensitive text.

## Forks & Update Endpoints

Prebuilt official builds verify over-the-air updates against Caprer Inc.'s endpoints (`https://yaime.caprer.co.jp/...`) and Ed25519 public keys. If you distribute a fork, please override `YAIME_DICT_MANIFEST_URL`, `YAIME_DICT_PUBLIC_KEY`, `YAIME_APP_UPDATE_URL`, and `YAIME_APP_UPDATE_PUBLIC_KEY` at build time so your users do not poll Caprer's servers.

## Pull Request Checklist

1. Run `cargo test --workspace --locked` and `cargo clippy --workspace --all-targets --locked -- -D warnings`.
2. Verify any dictionary/conversion change does not regress `make bench` or break WYSIWYG guarantees.
3. Update relevant documentation and license ledgers if behavior or dependencies change.
4. Keep pull requests focused and include a concise summary of what changed and how you verified it.
