# YAIME (Yet Another IME)

[![CI](https://github.com/caprerinc/yaime/actions/workflows/ci.yml/badge.svg)](https://github.com/caprerinc/yaime/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/caprerinc/yaime)](https://github.com/caprerinc/yaime/releases/latest)

**YAIME** is an open-source, modeless Japanese/English Input Method Editor designed for developers and bilingual writers. An OS-agnostic Rust engine solves a unified Japanese–English Viterbi lattice in under a millisecond on Apple Silicon (lattice-only CLI measurement: `p50 = 72 µs`, `p95 = 712 µs` across the 419-sentence public evaluation suite), optionally enhanced by local pure-Rust GGUF neural conversion and context reranking. Native frontends ship for **macOS** (`InputMethodKit` + SwiftUI) and **Windows** (`Text Services Framework` COM DLL + tray settings).

Website: [https://yaime.caprer.co.jp/](https://yaime.caprer.co.jp/)

## Install

### macOS (Apple Silicon / macOS 14+)

```bash
brew install --cask caprerinc/tap/yaime
```

Or download the notarized `.pkg` / `.dmg` from [GitHub Releases](https://github.com/caprerinc/yaime/releases/latest) or [yaime.caprer.co.jp](https://yaime.caprer.co.jp/).

After your first install, log out and log back in, then add **YAIME（日英自動）** under **System Settings → Keyboard → Input Sources → Edit… → Japanese**. Subsequent upgrades via `brew upgrade --cask yaime` register automatically without logging out.

### Windows 10 / 11 (x64 — Preview)

Download `YAIME-*-x64-setup.exe` or `YAIME-*-x64-portable.zip` from [GitHub Releases](https://github.com/caprerinc/yaime/releases/latest) or [yaime.caprer.co.jp/windows/](https://yaime.caprer.co.jp/windows/).

- Windows builds are currently **preview releases prior to OSS code signing** (SmartScreen may show an unknown publisher warning; choose *More info → Run anyway*).
- CI verifies COM/TSF smoke tests, silent install, locked `/UPDATE`, and uninstall on `windows-latest`.
- Switch between Auto (Japanese/English) and Direct English using **`Alt+\``** (US keyboards), **`Ctrl+Space`** (configurable in Settings, enabled by default), or **`半角/全角`** (JIS keyboards), registered as TSF preserved keys so host apps do not swallow them.
- Optional local neural conversion and context reranking (`converter_v2` GGUF) is supported in v0.7.0.

## Key Features

- **Unified Bilingual Lattice (Modeless JA/EN)**: Evaluates Japanese morphemes ([Mozc `dictionary_oss`](https://github.com/google/mozc) + connection matrix) alongside English words ([SCOWL](https://github.com/en-wl/wordlist) + developer glossary) and code identifiers (`./path`, `camelCase`, `snake_case`, `100ms`, `PR`) in a single Viterbi + A\* N-best pass.
- **Pure-Rust Neural Kana-to-Kanji Converter & Reranker**: Runs quantized GGUF Transformer models locally via `crates/yaime-reranker` with zero C/C++ or `llama.cpp` runtime dependencies.
  - Kana-to-Kanji converter weights (`converter_v2`, `CC-BY-SA 4.0`) are trained from scratch in `training/neural_converter/`.
  - Optional context reranking (`reranker`, `Apache-2.0`) uses unmodified [`KazumaNaka/nazuna`](https://huggingface.co/KazumaNaka/nazuna) (`nazuna-xsmall`).
- **ASCII-First Code-Safe Mode**: Detects editors/terminals and protects code syntax, paths, CLI flags, and identifiers from unwanted conversion.
- **English Space Continuation**: When the top incremental conversion is English (`hello`, `make`, `git`), pressing `Space` appends a space so you can continue English phrases (`hello world`, `make install`, `git commit -m`) without toggling modes. Use `Tab` / `↓` / `F6` to view or switch to kana candidates.
- **Surrounding-Context Auto-Spacing**: Automatically inserts half-width spaces between Japanese text and Latin words/numbers (`今日は GitHub で 3 件 review した`, `「GitHub」を使う。`) using safe surrounding-text inspection.
- **Three-Layer Typo Correction**:
  1. Romaji keystroke repair (adjacent consonant/vowel transpositions, key-bounce collapse).
  2. Distance-1 English spelling repair inspired by [SymSpell](https://github.com/wolfgarbe/SymSpell) (`githbu` → `GitHub`, `typscript` → `TypeScript`).
  3. Japanese misreading & orthography correction (`ふいんき` → `雰囲気`, `〜づつ` → `〜ずつ`).
- **Opt-In Local Ghost Autosuggest & Learning**: Floating-chip phrase suggestions learned strictly from local committed history (default OFF; never injects unconfirmed text into app marked text) plus time-decayed atomic user learning.
- **Project & Community Packs**: Curated, non-interfering `CC0-1.0` / `MIT` domain vocabulary packs (`packs/`) verified by CI non-interference gates.
- **Full IME Editing**: Incremental (real-time) conversion, clause focus (`←`/`→`), clause boundary resizing (`Shift+←`/`→`), candidate paging (`1`–`9`), non-committing `F6`–`F10` script conversion, and Emacs Ctrl shortcuts while composing.

## Workspace Layout

- `crates/yaime-dict/` — Binary dictionary compiler (`yaime-dict-builder`), `memmap2` reader, SymSpell-style index, atomic user dictionary, phrase store & learning store.
- `crates/yaime-spacing/` — Surrounding-context aware CJK–Latin spacing formatter.
- `crates/yaime-lattice/` — Romaji parser, code/number tokenizer, bilingual lattice, A\* N-best decoder, and `AsyncReranker` extension trait.
- `crates/yaime-reranker/` — Pure-Rust GGUF Transformer neural context reranker and Kana-to-Kanji converter.
- `crates/yaime-core/` — OS-agnostic IME state machine, per-client `YaimeSession`, config, keymap (`macOS` + `Win32`), and background persistence worker.
- `crates/yaime-ffi/` & `include/yaime_core.h` — C ABI layer for native frontends.
- `crates/yaime-cli/` — Interactive `repl`, automated `bench` runner, and pack/pool verification utilities.
- `macos/` — Native macOS `InputMethodKit` + SwiftUI candidate panel, ghost chip, updater & settings UI.
- `windows/` — Native Windows `Text Services Framework` (TSF) COM DLL, tray settings app & [NSIS](https://nsis.sourceforge.io/Main_Page) installer.
- `packs/` — Opt-in community/domain vocabulary packs (`CC0-1.0` / `MIT`).
- `training/neural_converter/` — Kana-to-Kanji corpus preparation, training, evaluation & GGUF export scripts.

## Build from Source

### Prerequisites
- Rust toolchain (stable) with `clippy`
- Node.js, `git`, `curl`, and `python3` (`make dicts` downloads pinned upstream dictionaries from GitHub)
- macOS: macOS 14+ with Xcode Command Line Tools (`swiftc`)
- Windows: MSVC (`x86_64-pc-windows-msvc`) + [NSIS](https://nsis.sourceforge.io/Main_Page) (`makensis`), or MinGW cross-toolchain (`windows/scripts/build-windows-cross.sh`)

### macOS / Core CLI

```bash
# 1. Fetch permissive upstream dictionaries (Mozc dictionary_oss + SCOWL) & build build/yaime.dict
make dicts

# 2. Run workspace tests and clippy
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings

# 3. Reproduce the 419-sentence public lattice-only benchmark
cargo build --release -p yaime-cli --locked
cat data/eval_corpus.tsv data/heldout_eval.tsv data/agent_notation.tsv data/code_safe_eval.tsv > /tmp/yaime-pub-419.tsv
./target/release/yaime-cli bench --dict build/yaime.dict --overlay data/overlay_dict.json --corpus /tmp/yaime-pub-419.tsv --allow-fail
rm -f /tmp/yaime-pub-419.tsv

# 4. Try interactive CLI REPL or build/install macOS bundle
make repl
make install
```

### Windows (TSF DLL + Settings + NSIS Installer)

```powershell
# Run tests and clippy
cd windows
cargo test --workspace --locked
cargo clippy --workspace --all-targets --locked -- -D warnings

# Build installer & portable ZIP (requires build/yaime.dict)
pwsh -File scripts/build-windows.ps1 -Version "0.7.0" -BuildNumber "1" -DictPath "..\build\yaime.dict"
```

### Optional Neural Model Weights

Prebuilt GGUF model assets (including `yaime-k2k-large-p2-s3-mwer-wiki-ccbysa-q4_k_m.gguf`) are attached to [GitHub Releases](https://github.com/caprerinc/yaime/releases/latest) and synced automatically via the Settings app. You can also test a local model file via `yaime-cli bench --reranker path/to/model.gguf`.

### Forks & Update Endpoints

Official builds check `https://yaime.caprer.co.jp/` and verify signatures with Caprer Inc.'s Ed25519 public keys. If you distribute a fork, override `YAIME_DICT_MANIFEST_URL`, `YAIME_DICT_PUBLIC_KEY`, `YAIME_APP_UPDATE_URL`, and `YAIME_APP_UPDATE_PUBLIC_KEY` at build time (see [CONTRIBUTING.md](CONTRIBUTING.md)).

## Contributing & Security

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening pull requests (and [packs/CONTRIBUTING.md](packs/CONTRIBUTING.md) for dictionary pack PRs).
- Review [SECURITY.md](SECURITY.md) for privacy details and vulnerability reporting.
- Participation is governed by [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).

## License

YAIME source code is licensed under the [Apache License, Version 2.0](LICENSE). Bundled base dictionaries remain under their respective upstream permissive licenses ([Mozc `dictionary_oss`](https://github.com/google/mozc) `BSD-3-Clause`, [IPAdic](https://taku910.github.io/mecab/) `NAIST-2003 / ICOT Free Software`, [Okinawa Dictionary](https://github.com/google/mozc/tree/master/src/data/dictionary_oss) `Public Domain`, and [SCOWL](https://github.com/en-wl/wordlist); see [NOTICE](NOTICE) and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)).

Neural model weights are distributed separately from the Apache-2.0 source code:
- **Shipped v0.7.0 converter (`converter_v2`, `CC-BY-SA 4.0`)**: Trained from scratch on **3 datasets** — [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`ODC-By 1.0`, Wikimedia domains excluded), [`globis-university/aozorabunko-clean`](https://huggingface.co/datasets/globis-university/aozorabunko-clean) (`CC-BY 4.0`, `新字新仮名` only), and Japanese Wikipedia ([`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), `20231101.ja`, `CC-BY-SA 4.0`). Shipped alongside [models/ATTRIBUTION.md](models/ATTRIBUTION.md) and [models/LICENSE-CC-BY-SA-4.0.txt](models/LICENSE-CC-BY-SA-4.0.txt).
- **Optional context reranker (`reranker`, `Apache-2.0`)**: Unmodified [`KazumaNaka/nazuna`](https://huggingface.co/KazumaNaka/nazuna) (`nazuna-xsmall`).
- **Additional datasets supported by `training/neural_converter/` (not in v0.7.0 shipped weights)**: [`epfml/FineWeb2-HQ`](https://huggingface.co/datasets/epfml/FineWeb2-HQ), [`hotchpotch/fineweb-2-edu-japanese`](https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese), [`nlp-waseda/e_gov`](https://huggingface.co/datasets/nlp-waseda/e_gov), and [`mdn/translated-content`](https://github.com/mdn/translated-content) (`files/ja`).

Text you type and convert with YAIME belongs to you; the project does not consider ordinary IME output to be subject to ShareAlike obligations (this states the project's position and is not legal advice).

## How YAIME Differs from Existing IMEs

There are already several excellent Japanese IMEs. Rather than trying to replace all of them, YAIME focuses on mixing Japanese, English, and developer/agent notation without mode switches on a pure-Rust, Apache-2.0 core with transparent network behavior.

| Project | Where It Shines | YAIME's Approach |
| --- | --- | --- |
| [azooKey](https://azookey.com/) / [Zenzai](https://github.com/azooKey/AzooKeyKanaKanjiConverter) / [Nagamochi](https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2) (`MIT`) | A pioneer of on-device neural Kana-to-Kanji conversion. Strong in expressive Japanese and personalization on macOS / iOS, with Live Conversion, RWKV-7 history-learning models (Nagamochi), AZIK, and LLM-assisted conversions. | Focuses on modeless JA/EN + developer-notation mixing in a single unified lattice, sharing one pure-Rust core across macOS and Windows with no C/C++ runtime dependency. |
| [Meltype](https://meltype.moe/) (`GPL-3.0`) | Fully local, modeless JA/EN IME integrating Mozc and Zenzai across Windows, macOS, and Linux. Covers editor comment/string awareness, in-game chat support, and broad domain dictionaries such as medical and IT. | Also fully local, but built as a single pure-Rust core + YAIME-trained model + Apache-2.0 source with no separate Mozc engine or `llama.cpp` runtime, tuned for CLI and AI-agent workflows (Code-Safe terminals, typo pill with `Space` undo, 3-way spacing). |
| [Mozc](https://github.com/google/mozc) / Google Japanese Input (`BSD-3-Clause`) | A battle-tested engine known for reliable conversion stability and broad lexical coverage. YAIME's bundled base lexicon is also built on Mozc `dictionary_oss`. | Layers SCOWLv2 English vocabulary, developer-notation tokenization, optional local neural conversion/reranking, and automatic CJK–Latin spacing on top of Mozc dictionary data. |
| [SKK](https://github.com/skk-dev/ddskk) / [macSKK](https://github.com/mtgto/macSKK) / [AquaSKK](https://github.com/codefirst/aquaskk) / [CorvusSKK](https://github.com/nathancorvussolis/corvusskk) | A respected lineage offering fast, predictable input with explicit `Shift`-triggered conversion and zero unwanted conversions. | Aims to deliver bilingual mixing, code protection, and real-time conversion while keeping standard romaji typing habits unchanged. |
| [Apple Japanese Input](https://support.apple.com/guide/japanese-input-method/welcome/mac) / Microsoft IME / [ATOK](https://www.atok.com/) | OS-native stability and Live Conversion on macOS, plus ATOK's decades of proofreading tools, specialist dictionaries, and conversion quality, remain hard to beat for general everyday and business writing. | Open-source under Apache-2.0 so behavior and network paths are fully auditable, prioritizing the small daily frictions of developers: mode toggling, mangled code or `/plan` syntax, and CJK–Latin spacing. |

*These projects are actively developed and evolving. Please check each project's official site for the latest features and OS support.*

## Acknowledgments & Related Projects

YAIME's design and direction were heavily inspired by [azooKey](https://azookey.com/) ([Zenzai](https://github.com/azooKey/AzooKeyKanaKanjiConverter) / [Nagamochi](https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2)) for compact on-device neural Kana-to-Kanji conversion and [Meltype](https://meltype.moe/) for seamless Japanese/English typing. We are deeply grateful to their creators for building and sharing such inspiring work.

- **Lexical Data**: [Mozc (`dictionary_oss`)](https://github.com/google/mozc) (`BSD-3-Clause`), [IPAdic](https://taku910.github.io/mecab/) (`NAIST-2003` / `ICOT Free Software`), [Okinawa Dictionary](https://github.com/google/mozc/tree/master/src/data/dictionary_oss) (`Public Domain`), and [SCOWLv2 / ESDB](https://github.com/en-wl/wordlist) (Kevin Atkinson / Alan Beale).
- **Models, Inference & NLP Tooling**: [KazumaNaka/nazuna](https://huggingface.co/KazumaNaka/nazuna) (`Apache-2.0`), [ggml](https://github.com/ggml-org/ggml) / [llama.cpp](https://github.com/ggml-org/llama.cpp) (`MIT`, GGUF & K-quant specification), [SymSpell](https://github.com/wolfgarbe/SymSpell) (Wolf Garbe), [SudachiPy](https://github.com/WorksApplications/Sudachi) / [SudachiDict](https://github.com/WorksApplications/SudachiDict) (`Apache-2.0`), [SentencePiece](https://github.com/google/sentencepiece) (`Apache-2.0`), and [NSIS](https://nsis.sourceforge.io/Main_Page).
- **Related Japanese IMEs & Research**: [azooKey](https://azookey.com/) ([Desktop](https://github.com/azooKey/azooKey-Desktop)), [Zenzai / AzooKeyKanaKanjiConverter](https://github.com/azooKey/AzooKeyKanaKanjiConverter) ([Miwa-Keita](https://huggingface.co/Miwa-Keita)), [Nagamochi](https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2) (RWKV-7 history-learning Kana-to-Kanji model), [Meltype](https://meltype.moe/), [Mozc](https://github.com/google/mozc) / Google Japanese Input, [SKK](https://github.com/skk-dev/ddskk) / [macSKK](https://github.com/mtgto/macSKK) / [AquaSKK](https://github.com/codefirst/aquaskk) / [CorvusSKK](https://github.com/nathancorvussolis/corvusskk), [ATOK](https://www.atok.com/) (JustSystems), and [Apple Japanese Input](https://support.apple.com/guide/japanese-input-method/welcome/mac).

YAIME is an independent implementation in Rust, Swift, and Win32/TSF. It does not reuse proprietary or GPL/copyleft source code (including GPL SKK implementations), nor external IME model weights or datasets (aside from the unmodified Apache-2.0 `KazumaNaka/nazuna` reranker noted above), and is not affiliated with or endorsed by those projects or companies.
