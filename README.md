# YAIME (Yet Another IME)

**YAIME** is an open-source, modeless Japanese/English Input Method Editor designed for developers and bilingual writers. An OS-agnostic Rust engine solves a unified Japanese–English Viterbi lattice in under a millisecond with WYSIWYG safety, optionally enhanced by a clean-room pure-Rust GGUF neural converter and context reranker. Native frontends ship for **macOS** (`InputMethodKit` + SwiftUI) and **Windows** (`Text Services Framework` COM DLL + tray settings).

## Key Features

- **Unified Bilingual Lattice (Modeless JA/EN)**: Evaluates Japanese morphemes (Mozc `dictionary_oss` + connection matrix) alongside English words (SCOWL + developer glossary) and code identifiers (`./path`, `camelCase`, `snake_case`, `100ms`, `PR`) in a single Viterbi + A\* N-best pass.
- **Pure-Rust Neural Kana-to-Kanji Converter & Reranker**: Runs quantized GGUF Transformer models locally via `crates/yaime-reranker` with zero C/C++ or `llama.cpp` runtime dependencies. Trained cleanly from scratch in `training/neural_converter/` without third-party model weights or proprietary datasets (`ODC-By 1.0` / `CC-BY 4.0` baseline track, plus `CC-BY-SA 4.0` Wikipedia-augmented model track; core engine code remains `Apache-2.0`).
- **ASCII-First Code-Safe Mode**: Detects editors/terminals and protects code syntax, paths, CLI flags, and identifiers from unwanted conversion.
- **English Space Continuation**: When the top incremental conversion is English (`hello`, `make`, `git`), pressing `Space` appends a space so you can continue English phrases (`hello world`, `make install`, `git commit -m`) without toggling modes. Use `Tab` / `↓` / `F6` to view or switch to kana candidates.
- **Surrounding-Context Auto-Spacing**: Automatically inserts half-width spaces between Japanese text and Latin words/numbers (`今日は GitHub で 3 件 review した`, `「GitHub」を使う。`) using safe surrounding-text inspection.
- **Three-Layer Typo Correction**:
  1. Romaji keystroke repair (adjacent consonant/vowel transpositions, key-bounce collapse).
  2. SymSpell Damerau–Levenshtein distance-1 English spelling repair (`githbu` → `GitHub`, `typscript` → `TypeScript`).
  3. Japanese misreading & orthography correction (`ふいんき` → `雰囲気`, `〜づつ` → `〜ずつ`).
- **Opt-In Local Ghost Autosuggest & Learning**: Floating-chip phrase suggestions learned strictly from local committed history (default OFF; never injects unconfirmed text into app marked text) plus time-decayed atomic user learning.
- **Project & Community Packs**: Curated, non-interfering `CC0-1.0` / `MIT` domain vocabulary packs (`packs/`) verified by CI non-interference gates.
- **Full IME Editing**: Incremental (real-time) conversion, clause focus (`←`/`→`), clause boundary resizing (`Shift+←`/`→`), candidate paging (`1`–`9`), non-committing `F6`–`F10` script conversion, and Emacs Ctrl shortcuts while composing.

## Workspace Layout

- `crates/yaime-dict/` — Binary dictionary compiler (`yaime-dict-builder`), `memmap2` reader, SymSpell index, atomic user dictionary, phrase store & learning store.
- `crates/yaime-spacing/` — Surrounding-context aware CJK–Latin spacing formatter.
- `crates/yaime-lattice/` — Romaji parser, code/number tokenizer, bilingual lattice, A\* N-best decoder, and `AsyncReranker` extension trait.
- `crates/yaime-reranker/` — Pure-Rust GGUF Transformer neural context reranker and Kana-to-Kanji converter.
- `crates/yaime-core/` — OS-agnostic IME state machine, per-client `YaimeSession`, config, keymap (`macOS` + `Win32`), and background persistence worker.
- `crates/yaime-ffi/` & `include/yaime_core.h` — C ABI layer for native frontends.
- `crates/yaime-cli/` — Interactive `repl`, automated `bench` runner, and pack/pool verification utilities.
- `macos/` — Native macOS `InputMethodKit` + SwiftUI candidate panel, ghost chip, updater & settings UI.
- `windows/` — Native Windows `Text Services Framework` (TSF) COM DLL, tray settings app & NSIS installer.
- `packs/` — Opt-in community/domain vocabulary packs (`CC0-1.0` / `MIT`).
- `training/neural_converter/` — Clean-room Kana-to-Kanji corpus preparation, training, evaluation & GGUF export scripts.

## Build, Benchmark & Install

```bash
# 1. Fetch permissive upstream dictionaries (Mozc dictionary_oss + SCOWL) & build build/yaime.dict
make dicts

# 2. Run workspace tests, clippy, and evaluation benchmark
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
make bench

# 3. Try interactive CLI REPL
make repl

# 4. Build macOS app bundle (build/YAIME.app) and install to ~/Library/Input Methods/
make install
```

After the first `make install` on macOS, log out and log back in, then add **YAIME（日英自動）** under **System Settings → Keyboard → Input Sources → Edit… → Japanese**. Subsequent updates can be applied with `make reload`.

## Contributing & Security

- Please read [CONTRIBUTING.md](CONTRIBUTING.md) before submitting pull requests (and [packs/CONTRIBUTING.md](packs/CONTRIBUTING.md) for dictionary pack PRs).
- Please review [SECURITY.md](SECURITY.md) for privacy guarantees and vulnerability reporting instructions.

## License

YAIME source code is licensed under the [Apache License, Version 2.0](LICENSE). Bundled base dictionaries remain under their respective upstream permissive licenses (Mozc `dictionary_oss` BSD-3-Clause, IPAdic NAIST/ICOT, Okinawa Dictionary Public Domain, and SCOWL; see [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).

Neural model weights are distributed separately from the Apache-2.0 source code in two explicitly tagged tracks:
- **Permissive baseline track**: Trained on `HuggingFaceFW/fineweb-2` (`ODC-By 1.0`, Wikimedia/Wikipedia domains excluded) and `globis-university/aozorabunko-clean` (`CC-BY 4.0`).
- **Wikipedia-augmented track (`CC-BY-SA 4.0`)**: Trained with Japanese Wikipedia (`wikimedia/wikipedia`, `20231101.ja`) in addition to the datasets above, shipped alongside [models/ATTRIBUTION.md](models/ATTRIBUTION.md) and [models/LICENSE-CC-BY-SA-4.0.txt](models/LICENSE-CC-BY-SA-4.0.txt).

Text you type and convert with YAIME belongs to you; the project does not consider ordinary IME output to be subject to ShareAlike obligations (this states the project's position and is not legal advice).

## Acknowledgments & Prior Art

YAIME is built with deep respect for the open-source projects, datasets, researchers, and pioneering Japanese IMEs that shaped modern Japanese–English text input:

- **Lexical Data**: Google **Mozc (`dictionary_oss`)** (`BSD-3-Clause`), **IPAdic** (`NAIST-2003` / `ICOT Free Software`), the **Okinawa Dictionary** (`Public Domain`), and **SCOWLv2 / ESDB** by Kevin Atkinson / Alan Beale.
- **Neural & NLP Ecosystem**: **KazumaNaka/nazuna** (`Apache-2.0`), **ggml / llama.cpp** (`MIT`, GGUF & K-quant specification), **SudachiPy / SudachiDict** (Works Applications Co., Ltd., `Apache-2.0`), **SentencePiece** (Google LLC, `Apache-2.0`), **HuggingFaceFW/fineweb-2** (`ODC-By 1.0`), and **globis-university/aozorabunko-clean** (`CC-BY 4.0`).
- **Pioneering Japanese IMEs**: **azooKey** and **Zenzai** (`Miwa-Keita/zenz`), **Google Japanese Input / Mozc**, **SKK / macSKK / AquaSKK / CorvusSKK**, **ATOK** (JustSystems), and **Apple Japanese Input** — whose innovations in modeless bilingual entry, real-time incremental conversion, typo recovery, and local neural disambiguation inspired the problem space.

YAIME is an independent clean-room implementation written in Rust, Swift, and Win32/TSF, and is not affiliated with, endorsed by, or derived from proprietary source code or weights of those vendors or projects.
