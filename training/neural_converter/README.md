# YAIME Neural Kana-to-Kanji Converter (`training/neural_converter`)

Clean-room training, quantization, and GGUF v3 export pipeline for YAIME's context-conditioned causal Kana-to-Kanji converter (`yaime.task = "kana2kanji"`), executed purely in Rust by [`crates/yaime-reranker`](../../crates/yaime-reranker/src/lib.rs).

## Acknowledgments

We gratefully acknowledge **Zenzai** and **azooKey** for pioneering compact, local-first neural Kana-to-Kanji conversion and demonstrating how left-context-conditioned causal language models resolve homophones far better than n-gram lattices alone.

YAIME's `neural_converter` pipeline is an independent **clean-room** implementation with two cleanly separated model tracks:
- **Permissive baseline track**: `ODC-By 1.0` / `CC-BY 4.0` datasets only (Wikipedia, Wikimedia, Wiktionary, Wikisource, Wikibooks, and Wikiquote URLs are explicitly excluded during corpus streaming).
- **CC-BY-SA 4.0 augmented track**: Optionally adds Japanese Wikipedia (`wikimedia/wikipedia`, `20231101.ja`) and MDN Web Docs Japanese (`mdn/translated-content`, `files/ja`) for proper-noun and technical coverage; resulting weights (and embedded tokenizers) are distributed separately under **CC BY-SA 4.0** alongside [`models/ATTRIBUTION.md`](../../models/ATTRIBUTION.md) and [`models/LICENSE-CC-BY-SA-4.0.txt`](../../models/LICENSE-CC-BY-SA-4.0.txt). Core engine and training code remain **Apache-2.0**.
- **No GPL/AGPL/LGPL or commercial LLM API outputs**: No copyleft code/data, third-party model weights, `zenz` datasets/outputs, or synthetic sentences distilled from commercial LLM APIs.
- **Zero benchmark contamination**: Every extracted `(reading, surface)` example is checked against `data/eval_corpus.tsv`, `data/heldout_eval.tsv`, and `data/agent_notation.tsv` and dropped if either `surface` or `reading` collides.

## License Matrix

| Component | Upstream / Source | License | Usage in Pipeline |
| :--- | :--- | :--- | :--- |
| **FineWeb-2 (`jpn_Jpan`)** | `HuggingFaceFW/fineweb-2` (excluding Wikipedia / Wikimedia domains) | ODC-By 1.0 | Primary modern Japanese web text stream |
| **FineWeb2-HQ (`jpn_Jpan`)** | `epfml/FineWeb2-HQ` | ODC-By 1.0 | High-quality Japanese web text subset |
| **FineWeb2-Edu Japanese** | `hotchpotch/fineweb-2-edu-japanese` | ODC-By 1.0 | Educational Japanese web text subset |
| **Aozora Bunko Clean** | `globis-university/aozorabunko-clean` (`新字新仮名` subset only) | CC-BY-4.0 | Clean modern-orthography literary prose |
| **e-Gov Japanese Laws** | `nlp-waseda/e_gov` (Digital Agency PDL1.0 compatible) | CC-BY-4.0 | Formal modern statute prose |
| **Japanese Wikipedia *(SA track only)*** | `wikimedia/wikipedia` (`20231101.ja`) | CC-BY-SA-4.0 | Proper-noun coverage for separately tagged `CC-BY-SA-4.0` weights |
| **MDN Web Docs Japanese *(SA track only)*** | `mdn/translated-content` (`files/ja`; code examples CC0) | CC-BY-SA-2.5 → 4.0 | Technical prose (markdown & code blocks stripped) for `CC-BY-SA-4.0` weights |
| **Mozc** *(reference dictionary ecosystem)* | Google Mozc | BSD-3-Clause | Compatible open Japanese dictionary lineage |
| **SudachiPy & SudachiDict-core / full** | WorksApplications (`SplitMode.C`) | Apache-2.0 | Morphological tokenization & hiragana reading extraction |
| **SentencePiece** | Google (`Unigram`, `byte_fallback=True`) | Apache-2.0 | Subword tokenizer + `<Y_*>` control symbols |
| **PyTorch & NumPy** | Meta / NumPy | BSD-3-Clause | Model training & quantization |
| **HuggingFace `transformers` / `datasets` / `safetensors`** | Hugging Face | Apache-2.0 | `LlamaForCausalLM` training & streaming ingestion |
| **YAIME Converter Pipeline** | This directory | Apache-2.0 | Corpus prep, training, GGUF v3 export, verification |

## Model Architecture & Prompt Format

The runtime in `yaime-reranker` implements `LlamaForCausalLM` (RMSNorm, SwiGLU, GQA, adjacent-pair `LLAMA_ROPE_TYPE_NORM`, optional tied embeddings) with `max_seq_len <= 256` and `Q8_0` / `Q4_K` / `Q6_K` / `F16` / `F32` weights.

### Presets

| Preset | Layers | Hidden | FFN | Heads (`Q`/`KV`) | Approx. Params (16k tied vocab) | Target Hardware |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `tiny` | 2 | 64 | 128 | 2 / 2 | ~1.1M | Local CPU smoke tests |
| `small` | 10 | 384 | 1024 | 6 / 2 | ~22M | Interactive desktop IME (~Q8_0 ~24 MB) |
| `medium` | 12 | 512 | 1408 | 8 / 4 | ~45M | High-accuracy desktop IME (~Q8_0 ~47 MB) |
| `large` | 12 | 768 | 2048 | 12 / 4 | ~85M (12k vocab) | Desktop IME default (`Q4_K_M` ~53 MB) |
| `large16` | 16 | 768 | 2048 | 12 / 4 | ~110M (12k vocab) | High-capacity experimental preset (`Q4_K_M` ~67 MB) |

### Tokenization & Sequence Layout

Each `(ctx, reading, surface)` sample uses a SentencePiece Unigram vocabulary (`16,000` pieces, `byte_fallback=True`, `unk_id=0`, `bos_id=1`, `eos_id=2`, `user_defined_symbols=["<Y_CTX>", "<Y_READ>", "<Y_OUT>"]`).

Segments are encoded individually with SentencePiece's default leading-`▁` normalization so Python training matches Rust `UnigramTokenizer::encode(seg, true)` token-for-token:

```text
[<s>] + (<Y_CTX> + sp.encode(ctx) if ctx) + [<Y_READ>] + sp.encode(reading) + [<Y_OUT>] + sp.encode(surface) + [</s>]
```

- **Prompt masking**: All tokens up to and including `<Y_OUT>` have label `-100` so cross-entropy loss is computed exclusively on `surface + [</s>]`.
- **Context split**: 70% of extracted spans include up to 48 trailing characters of left context (`ctx`); 30% use empty context (`""`) so cold-start conversion without surrounding context stays sharp.
- **RoPE permutation (`export_gguf.py`)**: HuggingFace Llama pairs `(d, d + head_dim // 2)` whereas `yaime-reranker` uses `LLAMA_ROPE_TYPE_NORM` adjacent pairs `(2i, 2i + 1)`. `export_gguf.py` permutes `blk.L.attn_q.weight` and `blk.L.attn_k.weight` rows via `(n_heads, 2, head_dim // 2, hidden) -> transpose(0, 2, 1, 3) -> reshape(n_heads * head_dim, hidden)`.

## Colab Pro (A100 / L4) & Local Workflow

Open [`yaime_neural_converter_colab.ipynb`](yaime_neural_converter_colab.ipynb) in Google Colab Pro (A100 40GB/80GB or L4 24GB recommended), or run each stage directly:

```bash
# 1. Prepare clean-room JSONL corpus (train.jsonl / val.jsonl)
python3 training/neural_converter/prepare_clean_corpus.py \
  --out-dir work/corpus \
  --max-fineweb-docs 250000 \
  --max-aozora-docs 12000

# 2. Train SentencePiece tokenizer + LlamaForCausalLM from scratch (BF16 AMP)
python3 training/neural_converter/train_converter.py \
  --train-jsonl work/corpus/train.jsonl \
  --val-jsonl work/corpus/val.jsonl \
  --out-dir work/ckpt_small \
  --preset small \
  --steps 20000 \
  --batch-size 64

# 3. Export GGUF v3 (Q8_0) for yaime-reranker
python3 training/neural_converter/export_gguf.py \
  --model-dir work/ckpt_small/final \
  --out build/models/yaime-k2k-small-q8_0.gguf \
  --quant q8_0

# 4. Compare baseline vs neural converter on YAIME eval suites
cargo build --release -p yaime-cli
node scripts/bench-neural-compare.mjs \
  --dict build/yaime.dict \
  --reranker build/models/yaime-k2k-small-q8_0.gguf \
  --out-md build/bench-compare.md \
  --out-json build/bench-compare.json
```

## Standalone Pipeline Self-Check

Verify notebook JSON validity, URL/license filtering, eval-leak rejection, RoPE permutation bijection math, and GGUF v3 `Q8_0` binary layout locally (no GPU or HuggingFace download required):

```bash
python3 training/neural_converter/test_pipeline.py
```
