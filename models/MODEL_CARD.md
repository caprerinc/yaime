# YAIME Neural Converter Model Card — v6.3 RC1 (`CC-BY-SA-4.0`)

## Artifacts

| Quant | Filename | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| `Q4_K_M` (RC asset) | `yaime-k2k-large-p2-s3-mwer-wiki-ccbysa-q4_k_m.gguf` | `55,369,216` | `caab0aefa200fea97426548a0351058664d2e4e9513c570d71e3ba010ddb453f` |
| `Q8_0` (archive) | `yaime-k2k-large-p2-s3-mwer-wiki-ccbysa-q8_0.gguf` | `90,365,440` | `dac1a36d27555b8b15d501e408055cb80113edfa0a3b9a1c4e73fbed2d33a8f0` |

## Architecture & Embedded Metadata

- Architecture: `LlamaForCausalLM`, 12 layers, 84,732,672 parameters, SentencePiece vocabulary size `12,000`
- Reading tokenization: `yaime.reading_mode = char_kana`, `yaime.add_dummy_prefix = false`
- Language metadata: `yaime.lang = ja`, `yaime.reading_charset = hiragana`
- Calibrated runtime fusion defaults (auto-loaded by the engine when unset):
  - `yaime.fusion.beta = 0.5`
  - `yaime.fusion.skip_margin = 4.0`
- Provenance tags embedded in GGUF:
  - `general.license = CC-BY-SA-4.0`
  - `general.license.link = https://creativecommons.org/licenses/by-sa/4.0/`
  - `yaime.train.datasets = FineWeb-2-ja,AozoraBunko,Wikipedia-ja-20231101`
  - `yaime.attribution = models/ATTRIBUTION.md`
  - `yaime.train.steps = 534000`, `yaime.train.best_step = 520000`
  - `yaime.train.tokenizer_sha256 = 50cc67ac5069fc3e320644a14f3b2842fbfc6e84b28683b9f023418c6a641285`

## Training Pipeline

Trained from scratch in three stages (no external IME model weights or outputs used):

1. **Stage 1 (LM Pretraining)**: 6B-token Japanese language model pretraining on cleaned FineWeb-2 (`jpn_Jpan`), Aozora Bunko (`新字新仮名`), and Japanese Wikipedia (`20231101.ja`).
2. **Stage 2 (K2K + LM-view Replay)**: 250M-example Kana-to-Kanji fine-tuning (`best_step = 520,000`) with position-aligned LM-view replay to eliminate long-context LM degradation.
3. **Stage 3 (Natural-Distribution MWER)**: Minimum Word Error Rate listwise refinement (`p2_stage3_mwer_n1_6k`, `best_step = 4,500`) over 267,030 natural-distribution lattice pools (`--no-balance-base`, `--easy-keep-ratio 1.0`, `lr = 5e-6`).

## Evaluation Summary (Pre-Unseal Locked Defaults: `beta=0.5`, `skip_margin=4.0`)

- Standard regression suites (local E2E, Q4 CPU, auto-loaded defaults, `--overlay data/overlay_dict.json`):
  - `data/eval_corpus.tsv`: `67/67 (100.0%)`
  - `data/agent_notation.tsv`: `202/202 (100.0%)`
  - `data/code_safe_eval.tsv`: `45/45 (100.0%)`
- Document-holdout candidate-pool benchmarks:
  - `val_dev_10k` (2,000 pools): `1704/2000 (85.20%)` (`harm = 0.121`)
  - `fw2_test_5k` (4,988 pools): `4256/4988 (85.32%)` (`harm = 0.132`)
- Sealed blind head-to-head benchmark (`ALL = 200`, `Pure-JA = 133`):
  - Full E2E (Q4 CPU, auto-loaded `beta=0.5`, `skip_margin=4.0`): `114/133 (85.7%)` Pure-JA, `172/200 (86.0%)` ALL
  - Latency: keystroke `p50 = 95 us`, `p95 = 1004 us`, `>10ms = 0`; idle rerank `p50 = 15.73 ms`, `p95 = 60.26 ms`; `wysiwyg_mismatches = 0`

### Known Limitations

- Long multi-clause business sentences (`>= 18` kana chars) still lose accuracy due to candidate-pool recall ceiling and formal collocation gaps (`基幹のデータベース`, `時間を延ばして`).
- Standalone neural conversion on `blind_typo_recovery` and `blind_numbers_time` relies on YAIME's lattice/rule stages in E2E operation.

## Compatibility Notice

**Requires YAIME engine `>= v0.7.0`.** Older clients (including `v0.6.0`) do not support `yaime.reading_mode = char_kana`, `yaime.add_dummy_prefix = false`, or `yaime.fusion.*` metadata auto-loading. Do **not** publish this artifact to legacy `manifest.converter` without version gating.

## License & Attribution

These model weights (and their embedded tokenizer) are distributed under **CC BY-SA 4.0**. See [ATTRIBUTION.md](ATTRIBUTION.md) for dataset credits and [LICENSE-CC-BY-SA-4.0.txt](LICENSE-CC-BY-SA-4.0.txt) for the full license text. YAIME engine source code remains under Apache-2.0 and is separate from the model weights.
