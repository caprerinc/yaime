# YAIME Neural Kana-to-Kanji Converter (`training/neural_converter`)

Training, quantization, and GGUF v3 export pipeline for YAIME's context-conditioned causal Kana-to-Kanji converter (`yaime.task = "kana2kanji"`), executed purely in Rust by [`crates/yaime-reranker`](../../crates/yaime-reranker/src/lib.rs).

## Model Tracks & Independence

- **Shipped v0.7.0 model (`CC-BY-SA-4.0` track)**: Trained from scratch on **3 datasets** — [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (`jpn_Jpan`, Wikimedia domains excluded), [`globis-university/aozorabunko-clean`](https://huggingface.co/datasets/globis-university/aozorabunko-clean) (`新字新仮名` only), and Japanese Wikipedia ([`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia), `20231101.ja`). Weights and embedded tokenizer are distributed separately under **CC BY-SA 4.0** alongside [`models/ATTRIBUTION.md`](../../models/ATTRIBUTION.md) and [`models/LICENSE-CC-BY-SA-4.0.txt`](../../models/LICENSE-CC-BY-SA-4.0.txt). Core engine and training code remain **Apache-2.0**.
- **Permissive baseline track**: `ODC-By 1.0` / `CC-BY 4.0` datasets only (Wikipedia/Wikimedia URLs excluded during corpus streaming).
- **No external IME weights or commercial LLM API outputs**: No copyleft code/data, third-party IME model weights/datasets (such as [`Zenzai`](https://github.com/azooKey/AzooKeyKanaKanjiConverter) or [`Nagamochi`](https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2)), or synthetic sentences distilled from commercial LLM APIs. (YAIME's optional context reranker slot uses unmodified Apache-2.0 [`KazumaNaka/nazuna`](https://huggingface.co/KazumaNaka/nazuna) separately.)
- **Zero benchmark contamination**: Every extracted `(reading, surface)` example is checked against `data/eval_corpus.tsv`, `data/heldout_eval.tsv`, and `data/agent_notation.tsv` and dropped if either `surface` or `reading` collides.

## License Matrix

| Component | Upstream / Source | License | Usage in Pipeline |
| :--- | :--- | :--- | :--- |
| **FineWeb-2 (`jpn_Jpan`)** | [`HuggingFaceFW/fineweb-2`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) (Wikimedia domains excluded) | ODC-By 1.0 | Shipped v0.7.0 base web text stream |
| **Aozora Bunko Clean** | [`globis-university/aozorabunko-clean`](https://huggingface.co/datasets/globis-university/aozorabunko-clean) (`新字新仮名` only) | CC-BY-4.0 | Shipped v0.7.0 modern-orthography literary prose |
| **Japanese Wikipedia *(SA track)*** | [`wikimedia/wikipedia`](https://huggingface.co/datasets/wikimedia/wikipedia) (`20231101.ja`) | CC-BY-SA-4.0 | Shipped v0.7.0 proper-noun coverage |
| **FineWeb2-HQ *(optional loader)*** | [`epfml/FineWeb2-HQ`](https://huggingface.co/datasets/epfml/FineWeb2-HQ) | ODC-By 1.0 | Pipeline-supported subset (not in v0.7.0 weights) |
| **FineWeb2-Edu Japanese *(optional loader)*** | [`hotchpotch/fineweb-2-edu-japanese`](https://huggingface.co/datasets/hotchpotch/fineweb-2-edu-japanese) | ODC-By 1.0 | Pipeline-supported subset (not in v0.7.0 weights) |
| **e-Gov Japanese Laws *(optional loader)*** | [`nlp-waseda/e_gov`](https://huggingface.co/datasets/nlp-waseda/e_gov) (Digital Agency PDL1.0 compatible) | CC-BY-4.0 | Pipeline-supported legal prose (not in v0.7.0 weights) |
| **MDN Web Docs Japanese *(optional loader, SA track)*** | [`mdn/translated-content`](https://github.com/mdn/translated-content) (`files/ja`; code examples CC0) | CC-BY-SA-2.5 → 4.0 | Pipeline-supported technical prose (not in v0.7.0 weights) |
| **SudachiPy & SudachiDict** | [`Sudachi`](https://github.com/WorksApplications/Sudachi) / [`SudachiDict`](https://github.com/WorksApplications/SudachiDict) (`SplitMode.C`) | Apache-2.0 | Morphological tokenization & hiragana reading extraction |
| **SentencePiece** | [`google/sentencepiece`](https://github.com/google/sentencepiece) (`Unigram`, `byte_fallback=True`) | Apache-2.0 | Subword tokenizer + `<Y_*>` control symbols |
| **PyTorch & NumPy** | Meta / NumPy | BSD-3-Clause | Model training & quantization |
| **HuggingFace `transformers` / `datasets` / `safetensors`** | Hugging Face | Apache-2.0 | `LlamaForCausalLM` training & streaming ingestion |
| **YAIME Converter Pipeline** | This directory | Apache-2.0 | Corpus prep, training, GGUF v3 export, verification |

## Model Architecture & Prompt Format

The runtime in `yaime-reranker` implements `LlamaForCausalLM` (RMSNorm, SwiGLU, GQA, adjacent-pair `LLAMA_ROPE_TYPE_NORM`, optional tied embeddings) with `max_seq_len <= 256` and `Q8_0` / `Q4_K` / `Q6_K` / `F16` / `F32` weights.

### Presets

| Preset | Layers | Hidden | FFN | Heads (`Q`/`KV`) | Approx. Params (`12k` tied vocab) | Target Hardware |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `tiny` | 2 | 64 | 128 | 2 / 2 | ~1.0M | Local CPU smoke tests |
| `small` | 10 | 384 | 1024 | 6 / 2 | ~21M | Interactive desktop IME |
| `medium` | 12 | 512 | 1408 | 8 / 4 | ~43M | High-accuracy desktop IME |
| `large` | 12 | 768 | 2048 | 12 / 4 | ~84.7M | Shipped v0.7.0 default (`Q4_K_M` 55.4 MB) |
| `large16` | 16 | 768 | 2048 | 12 / 4 | ~110M | High-capacity experimental preset |

### Tokenization & Sequence Layout (v0.7.0 / `12,000` Vocab)

Each `(hist, ctx, reading, surface)` sample uses a SentencePiece Unigram vocabulary (`12,000` pieces, `byte_fallback=True`, `unk_id=0`, `bos_id=1`, `eos_id=2`, `add_dummy_prefix=false`, `yaime.reading_mode=char_kana`, control symbols including `<Y_CTX>`, `<Y_READ>`, `<Y_OUT>`, `<Y_HIST>`, and `<Y_SEP>`).

Segments are encoded individually without leading-`▁` dummy prefix injection (`UnigramTokenizer::encode(seg, false)` in Rust), and hiragana readings are tokenized per character (`char_kana`) so lattice prefix scoring matches Python token-for-token:

```text
[<s>] + (<Y_HIST> + sp.encode(hist) + <Y_SEP> if hist) + (<Y_CTX> + sp.encode(ctx) if ctx) + [<Y_READ>] + char_kana(reading) + [<Y_OUT>] + sp.encode(surface) + [</s>]
```

- **Three-stage training pipeline**:
  1. **Stage 1 (LM Pretraining)**: 6B-token Japanese language model pretraining.
  2. **Stage 2 (K2K + LM-view Replay)**: 250M-example Kana-to-Kanji fine-tuning with position-aligned LM-view replay.
  3. **Stage 3 (Natural-Distribution MWER)**: Minimum Word Error Rate listwise refinement over natural-distribution lattice pools.
- **Prompt masking**: All tokens up to and including `<Y_OUT>` have label `-100` so cross-entropy loss is computed exclusively on `surface + [</s>]`.
- **RoPE permutation (`export_gguf.py`)**: HuggingFace Llama pairs `(d, d + head_dim // 2)` whereas `yaime-reranker` uses `LLAMA_ROPE_TYPE_NORM` adjacent pairs `(2i, 2i + 1)`. `export_gguf.py` permutes `blk.L.attn_q.weight` and `blk.L.attn_k.weight` rows via `(n_heads, 2, head_dim // 2, hidden) -> transpose(0, 2, 1, 3) -> reshape(n_heads * head_dim, hidden)`.

## Colab / Local Workflow

Open [`yaime_neural_converter_colab.ipynb`](yaime_neural_converter_colab.ipynb) in Google Colab (A100/L4 GPU recommended), or run each stage directly:

```bash
# 1. Prepare JSONL corpus (train.jsonl / val.jsonl)
python3 training/neural_converter/prepare_clean_corpus.py \
  --out-dir work/corpus \
  --max-fineweb-docs 250000 \
  --max-aozora-docs 12000

# 2. Train SentencePiece tokenizer + LlamaForCausalLM from scratch (BF16 AMP)
python3 training/neural_converter/train_converter.py \
  --train-jsonl work/corpus/train.jsonl \
  --val-jsonl work/corpus/val.jsonl \
  --out-dir work/ckpt_large \
  --preset large \
  --steps 20000 \
  --batch-size 64

# 3. Export GGUF v3 (Q4_K_M) for yaime-reranker
python3 training/neural_converter/export_gguf.py \
  --model-dir work/ckpt_large/final \
  --out build/models/yaime-k2k-large-q4_k_m.gguf \
  --quant q4_k_m

# 4. Compare baseline vs neural converter on YAIME eval suites
cargo build --release -p yaime-cli
node scripts/bench-neural-compare.mjs \
  --dict build/yaime.dict \
  --reranker build/models/yaime-k2k-large-q4_k_m.gguf \
  --out-md build/bench-compare.md \
  --out-json build/bench-compare.json
```

## Pure-JAX Training Stack, Colab Ops & Statistical Evaluation

Alongside the PyTorch scripts above, YAIME supports a pure-JAX training stack (`schedules.py`, `jax_model.py`, `jax_export.py`, `jax_train.py`, `jax_stage3.py`) with:

- **Muon + WSD schedule**: Muon optimizer updates paired with a Warmup–Stable–Decay (WSD) learning-rate schedule for high-throughput pretraining and controlled cooldown decay.
- **Unconditional Stage-3 KL-drift early stopping**: Stage-3 discriminative fine-tuning halts unconditionally when KL divergence from the reference snapshot exceeds the configured drift budget.

### Colab Runner & CPU-Pinned Evaluation Sidecar

- [`scripts/colab_runner.py`](../../scripts/colab_runner.py) (pure Python stdlib): Validates detected accelerator tags (`--allowed-hw-tags`), pins training CPUs (`--train-cpus` on Linux), restores and atomically saves persistent XLA/Inductor compiler cache archives (`JAX_COMPILATION_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`), mirrors checkpoints with SHA-256 verification and two-generation `.prev` atomic swaps (`mirror_sha256.json`), forwards `SIGTERM` with a grace period before `SIGKILL`, and supports optional `--auto-unassign`.
- [`scripts/eval_sidecar.py`](../../scripts/eval_sidecar.py) (pure Python stdlib): Runs strictly CPU-only (`CUDA_VISIBLE_DEVICES=""`, `JAX_PLATFORMS="cpu"`, optional `--sidecar-cpus`), discovers ready `step_<N>_hf` / `best_hf` / `final` snapshots (ignoring `.tmp` directories), tracks evaluated fingerprints in `sidecar_state.json`, appends durable JSONL evaluation records, and enforces strict non-relaxing `--min-acc` regression gates.

### Statistical Evaluation Harness

- [`eval_stats.py`](eval_stats.py) (pure Python stdlib): Provides deterministic nonparametric bootstrap confidence intervals (`bootstrap_proportion_ci`, `paired_bootstrap_diff_ci`), overflow-safe log-space exact two-sided McNemar tests (`exact_mcnemar_pvalue`), explicit `N=<n>` formatting with low-sample warnings for `N < 32` (`format_rate_with_ci`), and strict threshold assertions (`assert_eval_gate`).
- [`eval_pool_rerank.py`](eval_pool_rerank.py): Extends offline rerank & LM-fusion sweeps with per-config `ci_95`, `paired_vs_base` (`diff_pt`, `ci_95_pt`, `mcnemar_p`), and `low_n_warning` fields while preserving existing JSON keys and printing explicit `N=<n>`, 95% CI, and McNemar p-value columns.

## Standalone Pipeline Self-Check

Verify notebook JSON validity, URL/license filtering, eval-leak rejection, RoPE permutation bijection math, GGUF v3 layout, Colab ops, and statistical evaluation locally (no GPU or HuggingFace download required):

```bash
python3 training/neural_converter/test_pipeline.py
python3 -m unittest training/neural_converter/test_v8_pipeline.py training/neural_converter/test_tier3_corpus.py training/neural_converter/test_eval_stats.py training/neural_converter/test_colab_ops.py training/neural_converter/test_jax_pipeline.py
```

## Related Open-Source Work

- [`azooKey`](https://azookey.com/) / [`Zenzai`](https://github.com/azooKey/AzooKeyKanaKanjiConverter) (`Miwa-Keita`) — compact local neural Kana-to-Kanji conversion.
- [`Nagamochi`](https://huggingface.co/Miwa-Keita/nagamochi-v1-stage2) (`Miwa-Keita/nagamochi-v1-stage2`) — RWKV-7 history-learning neural Kana-to-Kanji model.
- [`Meltype`](https://meltype.moe/) — modeless Japanese/English Windows IME integrating local Zenzai GGUF models.
- [`ggml`](https://github.com/ggml-org/ggml) / [`llama.cpp`](https://github.com/ggml-org/llama.cpp) — GGUF container and K-quant specifications.
