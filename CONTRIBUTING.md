# Contributing to YAIME

Thank you for your interest in contributing to **YAIME (Yet Another IME)**!

## Development Setup

### Prerequisites
- Rust toolchain (stable) with `clippy`
- Node.js (for pack validation scripts)
- macOS 14+ with Xcode Command Line Tools (`swiftc`) for macOS frontend builds
- Windows / MinGW cross-toolchain + NSIS (`makensis`) for Windows TSF builds

### Common Commands

```bash
# Build base dictionary from permissive upstream sources (Mozc dictionary_oss + SCOWL)
make dicts

# Run all workspace unit tests
cargo test --workspace

# Enforce zero Clippy warnings across all targets
cargo clippy --workspace --all-targets -- -D warnings

# Run accuracy and latency benchmarks
make bench

# Launch interactive REPL
make repl
```

## Community Dictionary Packs

If you want to contribute domain-specific vocabulary without touching core engine code, please follow the pack contribution guidelines and automated non-interference gates in [packs/CONTRIBUTING.md](packs/CONTRIBUTING.md).

## Licensing & Clean-Room Policy

- **Apache License, Version 2.0 & DCO**: By submitting a contribution to this repository, you agree that your contribution is licensed under the [Apache License, Version 2.0](LICENSE) (see Section 5, *Submission of Contributions*) and certify origin via a Developer Certificate of Origin sign-off (`Signed-off-by: Name <email>`).
- **Trademarks**: The YAIME name and logo are excluded from the Apache-2.0 license grant (see Section 6, *Trademarks*).
- **Permissive & Clean-Room Only**:
  - Do **not** submit code, base dictionaries, community packs, evaluation fixtures, test assets, or probes under copyleft licenses (`GPL`, `AGPL`, `LGPL`) or ShareAlike licenses (`CC-BY-SA`, including Wikipedia or **Wiktionary** text or headword extractions).
  - Wikipedia training support in `training/neural_converter/` (`--wiki-ratio` / `--max-wikipedia-docs`) applies strictly to separately tagged **CC-BY-SA 4.0** model weights (accompanied by `models/ATTRIBUTION.md` and `models/LICENSE-CC-BY-SA-4.0.txt`), never to core engine source code, base dictionaries, community packs, or evaluation fixtures.
  - **Independence policy**: Do **not** submit or train on **`zenz` datasets, weights, or outputs**, proprietary source code, proprietary dictionary exports, or weights/outputs derived from third-party models or commercial LLM APIs.
  - **No model weight PRs**: Pull requests containing binary model weights are not accepted; model training must remain reproducible from public scripts in `training/neural_converter/`.
  - When adding a new third-party dependency, tool, or dataset, verify its exact upstream license and update [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) (and [NOTICE](NOTICE) when required).
- **Privacy Hygiene**:
  - Do **not** commit API keys, signing private keys, personal email addresses, or absolute local machine paths (`/Users/...`, `C:\Users\...`).
  - Keep evaluation fixtures free of private or sensitive text.

## Pull Request Checklist

1. Run `cargo test --workspace` and `cargo clippy --workspace --all-targets -- -D warnings`.
2. Verify any dictionary/conversion change does not regress `make bench` or break WYSIWYG guarantees.
3. Update relevant documentation and license ledgers if behavior or dependencies change.
4. Keep pull requests focused and include a concise summary of what changed and how you verified it.
