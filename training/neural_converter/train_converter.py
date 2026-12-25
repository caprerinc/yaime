#!/usr/bin/env python3
"""Train a clean-room LlamaForCausalLM Kana-to-Kanji converter from scratch.

Trains a SentencePiece Unigram tokenizer (16k vocab, byte_fallback=True,
user_defined_symbols=["<Y_CTX>", "<Y_READ>", "<Y_OUT>"]) and a LlamaForCausalLM
model with prompt-masked cross-entropy loss, BF16 AMP, AdamW, cosine LR decay,
and checkpoint save/resume for Colab Pro (A100/L4) or local runs.
"""

from __future__ import annotations

from array import array
import argparse
import json
import math
import random
import shutil
import signal
import tempfile
import time
from pathlib import Path

try:
    from schedules import (
        classify_param_group,
        compute_lr,
        cosine_lr,
        muon_rms_scale,
    )
except ImportError:
    if __package__:
        from .schedules import (
            classify_param_group,
            compute_lr,
            cosine_lr,
            muon_rms_scale,
        )
    else:
        import sys as _sys

        _script_dir = str(Path(__file__).resolve().parent)
        if _script_dir not in _sys.path:
            _sys.path.insert(0, _script_dir)
        from schedules import (
            classify_param_group,
            compute_lr,
            cosine_lr,
            muon_rms_scale,
        )

MODEL_PRESETS = {
    "tiny": {
        "n_layers": 2,
        "hidden_size": 64,
        "ffn_dim": 128,
        "n_heads": 2,
        "n_kv_heads": 2,
    },
    "small": {
        "n_layers": 10,
        "hidden_size": 384,
        "ffn_dim": 1024,
        "n_heads": 6,
        "n_kv_heads": 2,
    },
    "medium": {
        "n_layers": 12,
        "hidden_size": 512,
        "ffn_dim": 1408,
        "n_heads": 8,
        "n_kv_heads": 4,
    },
    "large": {
        "n_layers": 12,
        "hidden_size": 768,
        "ffn_dim": 2048,
        "n_heads": 12,
        "n_kv_heads": 4,
    },
    "large16": {
        "n_layers": 16,
        "hidden_size": 768,
        "ffn_dim": 2048,
        "n_heads": 12,
        "n_kv_heads": 4,
    },
}

USER_DEFINED_SYMBOLS = ["<Y_CTX>", "<Y_READ>", "<Y_OUT>"]
FUTURE_SPECIAL_SYMBOLS = [
    "<Y_HIST>",
    "<Y_SEP>",
    "<Y_SPARE_0>",
    "<Y_SPARE_1>",
    "<Y_SPARE_2>",
    "<Y_SPARE_3>",
]
HIRAGANA_READING_CHARS = [chr(c) for c in range(0x3041, 0x3097)] + ["ー", "ゝ", "ゞ"]
CHAR_KANA_SYMBOLS = [f"<Y_KANA_{ch}>" for ch in HIRAGANA_READING_CHARS]


def encode_reading_char_kana(sp, reading: str) -> list[int]:
    """Deterministically encodes hiragana reading chars using dedicated `<Y_KANA_x>` tokens."""
    ids: list[int] = []
    for ch in reading:
        tok = f"<Y_KANA_{ch}>"
        tid = sp.piece_to_id(tok)
        if tid != sp.unk_id():
            ids.append(tid)
        else:
            ids.extend(sp.encode(ch, out_type=int))
    return ids


def reservoir_sample_tokenizer_lines(
    jsonl_path: Path,
    max_lines: int = 500_000,
    seed: int = 42,
    reading_mode: str = "shared_spm",
) -> list[str]:
    """Uniformly reservoir-samples training text lines across the entire JSONL file."""
    rng = random.Random(seed)
    reservoir: list[str] = []
    seen = 0
    with jsonl_path.open("r", encoding="utf-8") as src:
        for line in src:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            reading = str(obj.get("reading", "")).strip()
            surface = str(obj.get("surface", "")).strip()
            ctx = str(obj.get("ctx", ""))
            if not reading or not surface:
                continue
            candidates = [surface]
            if ctx:
                candidates.append(ctx)
            if reading_mode != "char_kana":
                candidates.append(reading)
            for text in candidates:
                seen += 1
                if len(reservoir) < max_lines:
                    reservoir.append(text)
                else:
                    j = rng.randrange(seen)
                    if j < max_lines:
                        reservoir[j] = text
    return reservoir


def load_jsonl(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            reading = str(obj.get("reading", "")).strip()
            surface = str(obj.get("surface", "")).strip()
            ctx = str(obj.get("ctx", ""))
            if reading and surface:
                rows.append({"ctx": ctx, "reading": reading, "surface": surface})
    return rows


def train_sentencepiece_tokenizer(
    rows: list[dict[str, str]],
    model_prefix: Path,
    vocab_size: int = 16000,
    max_lines: int = 500_000,
) -> Path:
    import sentencepiece as spm

    model_file = Path(f"{model_prefix}.model")
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tmp_txt = Path(tf.name)
        written = 0
        for row in rows:
            if row["ctx"]:
                tf.write(row["ctx"] + "\n")
                written += 1
            tf.write(row["reading"] + "\n")
            tf.write(row["surface"] + "\n")
            written += 2
            if written >= max_lines:
                break

    try:
        spm.SentencePieceTrainer.train(
            input=str(tmp_txt),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="unigram",
            character_coverage=0.9995,
            byte_fallback=True,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=-1,
            user_defined_symbols=",".join(USER_DEFINED_SYMBOLS),
            hard_vocab_limit=False,
            num_threads=4,
            input_sentence_size=max_lines,
            shuffle_input_sentence=True,
        )
    finally:
        tmp_txt.unlink(missing_ok=True)
    return model_file


class PackedSamples:
    """Compact flat-array storage for tokenized (ids, prompt_len) examples.

    Avoids millions of per-sample Python list[int] objects so 5M+ spans fit under ~500 MB RAM.
    """

    def __init__(self, vocab_size: int) -> None:
        self.typecode = "H" if vocab_size <= 65535 else "I"
        self.tokens = array(self.typecode)
        self.offsets = array("Q", [0])
        self.prompt_lens = array("H")
        self.is_pure_hira = bytearray()

    def append(self, ids: list[int], prompt_len: int, pure_hira: bool = False) -> None:
        self.tokens.extend(ids)
        self.offsets.append(len(self.tokens))
        self.prompt_lens.append(prompt_len)
        self.is_pure_hira.append(1 if pure_hira else 0)

    def __len__(self) -> int:
        return len(self.prompt_lens)

    def is_pure_hira_at(self, idx: int) -> bool:
        return bool(self.is_pure_hira[idx]) if idx < len(self.is_pure_hira) else False

    def __getitem__(self, idx: int) -> tuple[array, int]:
        s = self.offsets[idx]
        e = self.offsets[idx + 1]
        return self.tokens[s:e], int(self.prompt_lens[idx])


class MemmapPackedSamples:
    """Zero-copy numpy memmap reader for pre-tokenized corpora (`pretokenize_memmap.py`)."""

    def __init__(self, packed_dir: Path) -> None:
        import numpy as np

        self.packed_dir = Path(packed_dir)
        meta = json.loads((self.packed_dir / "meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        dt = np.uint16 if meta.get("dtype", "uint16") == "uint16" else np.uint32
        self.count = int(meta["count"])
        self.tokens = np.memmap(self.packed_dir / "tokens.bin", dtype=dt, mode="r")
        self.offsets = np.memmap(
            self.packed_dir / "offsets.bin", dtype=np.uint64, mode="r", shape=(self.count + 1,)
        )
        self.prompt_lens = np.memmap(
            self.packed_dir / "prompt_lens.bin", dtype=np.uint16, mode="r", shape=(self.count,)
        )
        hira_path = self.packed_dir / "is_pure_hira.bin"
        self.is_pure_hira = (
            np.memmap(hira_path, dtype=np.uint8, mode="r", shape=(self.count,))
            if hira_path.exists()
            else None
        )

    def __len__(self) -> int:
        return self.count

    def is_pure_hira_at(self, idx: int) -> bool:
        if self.is_pure_hira is None:
            return False
        return bool(self.is_pure_hira[idx])

    def __getitem__(self, idx: int) -> tuple[list[int], int]:
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        return self.tokens[s:e].tolist(), int(self.prompt_lens[idx])


def train_sentencepiece_tokenizer_from_jsonl(
    jsonl_path: Path,
    model_prefix: Path,
    vocab_size: int = 16000,
    max_lines: int = 500_000,
    reading_mode: str = "shared_spm",
    add_dummy_prefix: bool = True,
    seed: int = 42,
    reserve_future_special_tokens: bool = False,
) -> Path:
    import sentencepiece as spm

    model_file = Path(f"{model_prefix}.model")
    sampled = reservoir_sample_tokenizer_lines(
        jsonl_path, max_lines=max_lines, seed=seed, reading_mode=reading_mode
    )
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".txt", delete=False) as tf:
        tmp_txt = Path(tf.name)
        for text in sampled:
            tf.write(text + "\n")

    user_syms = list(USER_DEFINED_SYMBOLS)
    if reserve_future_special_tokens:
        user_syms.extend(FUTURE_SPECIAL_SYMBOLS)
    norm_rule = "nfkc"
    if reading_mode == "char_kana":
        user_syms.extend(CHAR_KANA_SYMBOLS)
        norm_rule = "identity"

    try:
        spm.SentencePieceTrainer.train(
            input=str(tmp_txt),
            model_prefix=str(model_prefix),
            vocab_size=vocab_size,
            model_type="unigram",
            character_coverage=0.9995,
            byte_fallback=True,
            add_dummy_prefix=add_dummy_prefix,
            normalization_rule_name=norm_rule,
            unk_id=0,
            bos_id=1,
            eos_id=2,
            pad_id=-1,
            user_defined_symbols=",".join(user_syms),
            hard_vocab_limit=False,
            num_threads=4,
            input_sentence_size=max_lines,
            shuffle_input_sentence=True,
        )
    finally:
        tmp_txt.unlink(missing_ok=True)
    return model_file


def encode_hist_tokens(
    sp,
    hist: list[str] | None,
    hist_corr: list[list[str] | tuple[str, str]] | None,
    reading_mode: str = "char_kana",
    max_hist_tokens: int = 96,
) -> list[int]:
    """Encode `<Y_HIST>item1<Y_SEP>item2...` prefix with optional `reading<Y_SPARE_0>gold` corrections."""
    if (not hist and not hist_corr) or max_hist_tokens <= 1:
        return []
    unk_id = sp.unk_id()
    hist_id = sp.piece_to_id("<Y_HIST>")
    sep_id = sp.piece_to_id("<Y_SEP>")
    corr_id = sp.piece_to_id("<Y_SPARE_0>")
    if hist_id == unk_id:
        return []

    frag_items: list[list[int]] = []
    for frag in (hist or []):
        s = str(frag).strip()
        if not s:
            continue
        ids = sp.encode(s, out_type=int)
        if ids:
            frag_items.append(ids)

    corr_items: list[list[int]] = []
    if corr_id != unk_id:
        for pair in (hist_corr or []):
            if not isinstance(pair, (list, tuple)) or len(pair) < 2:
                continue
            r = str(pair[0]).strip()
            s = str(pair[1]).strip()
            if not r or not s:
                continue
            r_ids = (
                encode_reading_char_kana(sp, r)
                if reading_mode == "char_kana"
                else sp.encode(r, out_type=int)
            )
            s_ids = sp.encode(s, out_type=int)
            if r_ids and s_ids:
                corr_items.append(r_ids + [corr_id] + s_ids)

    if not frag_items and not corr_items:
        return []

    # Prioritize correction items; fill remaining budget with most recent document fragments.
    budget = max_hist_tokens - 1  # reserve leading <Y_HIST>
    kept_corr: list[list[int]] = []
    used = 0
    for item in reversed(corr_items):
        cost = len(item) + (1 if kept_corr else 0)
        if used + cost <= budget:
            kept_corr.append(item)
            used += cost
    kept_corr.reverse()

    kept_frags: list[list[int]] = []
    for item in reversed(frag_items):
        sep_cost = 1 if (kept_frags or kept_corr) else 0
        cost = len(item) + sep_cost
        if used + cost <= budget:
            kept_frags.append(item)
            used += cost
    kept_frags.reverse()

    ordered = kept_frags + kept_corr
    if not ordered:
        return []
    out = [hist_id]
    for i, item in enumerate(ordered):
        if i > 0 and sep_id != unk_id:
            out.append(sep_id)
        out.extend(item)
    return out if len(out) <= max_hist_tokens else []


def encode_example_packed(
    sp,
    ctx: str,
    reading: str,
    surface: str,
    max_seq_len: int,
    reading_mode: str = "shared_spm",
    ctx_lm_weight: float = 0.0,
    hist: list[str] | None = None,
    hist_corr: list[list[str] | tuple[str, str]] | None = None,
    max_hist_tokens: int = 96,
) -> tuple[list[int], int] | tuple[list[int], int, int, int] | None:
    """Encode an example returning `(input_ids, prompt_len)` (or 4-tuple when `ctx_lm_weight > 0`).

    Layout: `<s> [<Y_HIST> ... <Y_SEP> ...] [<Y_CTX> ...] <Y_READ> ... <Y_OUT> surface </s>`.
    """
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    read_id = sp.piece_to_id("<Y_READ>")
    out_id = sp.piece_to_id("<Y_OUT>")

    target_ids = sp.encode(surface, out_type=int) + [eos_id]
    if len(target_ids) >= max_seq_len - 4:
        return None

    read_tokens = (
        encode_reading_char_kana(sp, reading)
        if reading_mode == "char_kana"
        else sp.encode(reading, out_type=int)
    )
    read_part = [read_id] + read_tokens + [out_id]
    ctx_part: list[int] = []
    if ctx:
        ctx_encoded = sp.encode(ctx, out_type=int)
        budget = max_seq_len - len(read_part) - len(target_ids) - 2
        if budget > 0:
            ctx_part = [ctx_id] + ctx_encoded[-budget:]

    hist_part: list[int] = []
    if hist or hist_corr:
        rem = max_seq_len - 1 - len(ctx_part) - len(read_part) - len(target_ids)
        eff_max_hist = min(max_hist_tokens, rem)
        if eff_max_hist >= 2:
            hist_part = encode_hist_tokens(
                sp, hist, hist_corr, reading_mode=reading_mode, max_hist_tokens=eff_max_hist
            )

    prompt_ids = [bos_id] + hist_part + ctx_part + read_part
    if len(prompt_ids) + len(target_ids) > max_seq_len:
        return None

    if ctx_lm_weight > 0.0:
        ctx_start = (1 + len(hist_part) + 1) if ctx_part else 0
        ctx_end = (1 + len(hist_part) + len(ctx_part)) if ctx_part else 0
        return prompt_ids + target_ids, len(prompt_ids), ctx_start, ctx_end
    return prompt_ids + target_ids, len(prompt_ids)


def build_prompt_masked_labels(
    input_ids: list[int],
    prompt_len: int,
    ctx_start: int = 0,
    ctx_end: int = 0,
    ctx_lm_weight: float = 0.0,
) -> tuple[list[int], list[float]]:
    """Builds `(labels, token_weights)` keeping `<Y_READ>` masked `-100` while optionally
    applying auxiliary LM loss weight `ctx_lm_weight` to `<Y_CTX>` tokens.
    """
    seq_len = len(input_ids)
    labels = [-100] * seq_len
    weights = [0.0] * seq_len
    if ctx_lm_weight > 0.0 and ctx_end > ctx_start:
        for i in range(ctx_start, min(ctx_end, prompt_len)):
            labels[i] = input_ids[i]
            weights[i] = ctx_lm_weight
    for i in range(prompt_len, seq_len):
        labels[i] = input_ids[i]
        weights[i] = 1.0
    return labels, weights


def encode_example(
    sp,
    ctx: str,
    reading: str,
    surface: str,
    max_seq_len: int,
) -> tuple[list[int], list[int]] | None:
    """Encode an example matching yaime-reranker's exact segment-wise encoding."""
    res = encode_example_packed(sp, ctx, reading, surface, max_seq_len)
    if res is None:
        return None
    input_ids, prompt_len = res
    target_ids = input_ids[prompt_len:]
    labels = ([-100] * prompt_len) + target_ids
    return input_ids, labels


def load_packed_samples(
    jsonl_path: Path,
    sp,
    max_seq_len: int,
    label_name: str = "data",
    reading_mode: str = "shared_spm",
    lm_only: bool = False,
) -> PackedSamples:
    vocab_size = sp.get_piece_size()
    bos_id = sp.bos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    samples = PackedSamples(vocab_size)
    seen = 0
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            seen += 1
            if lm_only:
                text = str(obj.get("text") or obj.get("ctx") or obj.get("surface") or "").strip()
                if not text:
                    continue
                encoded = sp.encode(text, out_type=int)
                if len(encoded) < 2:
                    continue
                samples.append([bos_id, ctx_id] + encoded[: max_seq_len - 2], 2, pure_hira=False)
            else:
                reading = str(obj.get("reading", "")).strip()
                surface = str(obj.get("surface", "")).strip()
                if not reading or not surface:
                    continue
                ctx = str(obj.get("ctx", ""))
                enc = encode_example_packed(
                    sp,
                    ctx,
                    reading,
                    surface,
                    max_seq_len,
                    reading_mode=reading_mode,
                    hist=obj.get("hist"),
                    hist_corr=obj.get("hist_corr"),
                )
                if enc is not None:
                    samples.append(enc[0], enc[1], pure_hira=(surface == reading))
            if seen % 1_000_000 == 0:
                print(f"[data] {label_name}: scanned={seen:,}, kept={len(samples):,}")
    return samples


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train LlamaForCausalLM Kana-to-Kanji converter.")
    p.add_argument("--train-jsonl", type=str, default="", help="Path to train.jsonl (optional if --packed-dir is given)")
    p.add_argument("--val-jsonl", type=str, default="", help="Path to val.jsonl")
    p.add_argument("--packed-dir", type=str, default="", help="Pre-tokenized memmap dir from pretokenize_memmap.py")
    p.add_argument("--val-packed-dir", type=str, default="", help="Pre-tokenized validation memmap dir")
    p.add_argument("--out-dir", type=str, required=True, help="Output directory for checkpoints & final model")
    p.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="small")
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true", help="Resume from <out-dir>/checkpoint.pt if present")
    p.add_argument("--reset-schedule", action="store_true", help="Reset LR schedule to [start_step, steps) when resuming")
    p.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine", help="LR decay schedule")
    p.add_argument("--decay-frac", type=float, default=0.2, help="Final decay phase fraction for WSD schedule")
    p.add_argument("--min-lr-ratio", type=float, default=-1.0, help="Final LR / base LR ratio (< 0 uses schedule default: 0.1 cosine, 0.0 wsd)")
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw", help="Optimizer family")
    p.add_argument("--muon-lr", type=float, default=0.0, help="Muon peak LR for 2D hidden weights (<= 0 follows --lr)")
    p.add_argument("--muon-wd", type=float, default=0.1, help="Decoupled weight decay for Muon 2D hidden weights")
    p.add_argument("--muon-momentum", type=float, default=0.95, help="Nesterov momentum beta for Muon")
    p.add_argument("--muon-ns-steps", type=int, default=5, help="Newton-Schulz orthogonalization steps for Muon")
    p.add_argument("--muon-consistent-rms", type=float, default=0.2, help="Target RMS update scale for Muon")
    p.add_argument("--resume-cursor", type=int, default=-1, help="Cursor override when resuming a legacy checkpoint missing 'cursor'")
    p.add_argument("--snapshot-steps", type=str, default="", help="Comma-separated positive steps to snapshot as step_<N>_hf")
    p.add_argument("--init-from", type=str, default="", help="Optional Stage-1 HF bundle dir to initialize weights from")
    p.add_argument("--expand-layers-zero-init", action="store_true", help="Function-preserving zero-init residual layer expansion from --init-from to a deeper --preset (e.g., 12L -> 16L)")
    p.add_argument("--sp-model", type=str, default="", help="Optional pre-trained SentencePiece .model file to copy into <out-dir>/sp.model")
    p.add_argument("--lm-only", action="store_true", help="Stage-1 raw text LM training on <s><Y_CTX>text")
    p.add_argument("--lm-replay-dir", type=str, default="", help="Optional Stage-1 LM memmap dir for periodic replay during Stage 2 K2K")
    p.add_argument("--lm-replay-every", type=int, default=0, help="Every Nth optimizer step in Stage 2 K2K, train on a raw Stage-1 LM (or LM-view) batch to prevent LM forgetting")
    p.add_argument("--lm-replay-batch-size", type=int, default=128, help="Batch size for raw Stage-1 LM replay steps (fixed seq len)")
    p.add_argument("--lm-view-replay-dir", type=str, default="", help="Optional Context+Surface LM-view memmap dir (pretokenize_memmap --lm-view) to alternate with raw LM replay")
    p.add_argument("--lm-view-replay-batch-size", type=int, default=512, help="Batch size for variable-length LM-view replay steps")
    p.add_argument("--lm-val-packed-dir", type=str, default="", help="Optional Stage-1 LM val memmap dir for position-bucketed LM perplexity evaluation")
    p.add_argument("--pure-hira-loss-weight", type=float, default=1.0, help="Target loss multiplier for pure-hiragana spans (keep 1.0 to avoid ln(w) kanji log-odds bias; subsample trivial pure-hiragana at corpus time)")
    p.add_argument("--retrain-tokenizer", action="store_true", help="Force retrain SentencePiece tokenizer")
    p.add_argument("--reserve-future-special-tokens", action="store_true", help="Reserve <Y_HIST>, <Y_SEP>, and <Y_SPARE_0..3> in new tokenizers (opt-in for Phase 2)")
    p.add_argument("--reading-mode", choices=("shared_spm", "char_kana"), default="shared_spm", help="Reading tokenization mode")
    p.add_argument("--add-dummy-prefix", action=argparse.BooleanOptionalAction, default=True, help="SentencePiece add_dummy_prefix (set False for v6)")
    p.add_argument("--ctx-lm-weight", type=float, default=0.0, help="Auxiliary LM loss weight on <Y_CTX> tokens (0 = off)")
    p.add_argument("--eval-max-batches", type=int, default=0, help="Max validation batches per eval (0 = full val set)")
    p.add_argument("--lm-eval-max-batches", type=int, default=0, help="Max LM validation batches per eval (0 = full lm_val_samples)")
    p.add_argument("--length-bucket", action="store_true", help="Bucket samples by length within mega-batches for higher throughput")
    p.add_argument("--compile", action="store_true", help="Wrap training forward/backward with torch.compile(dynamic=True) on CUDA")
    p.add_argument("--tie-embeddings", action=argparse.BooleanOptionalAction, default=True)
    return p


def _make_index_permutation(n: int, seed: int):
    """Build a deterministic permutation of 0..n-1 using compact uint32 numpy arrays when available."""
    try:
        import numpy as np

        if n <= 0xFFFFFFFF:
            return np.random.default_rng(seed).permutation(n).astype(np.uint32)
    except ImportError:
        pass
    perm = list(range(n))
    random.Random(seed).shuffle(perm)
    return perm


def _collate_batch(batch_items, pad_id: int, device, fixed_len: int | None = None):
    import torch

    max_len = fixed_len if fixed_len is not None else max(len(x[0]) for x in batch_items)
    inp = torch.full((len(batch_items), max_len), pad_id, dtype=torch.long)
    lbl = torch.full((len(batch_items), max_len), -100, dtype=torch.long)
    mask = torch.zeros((len(batch_items), max_len), dtype=torch.long)
    n_tgt = 0
    for i, (ids, second) in enumerate(batch_items):
        seq_len = len(ids)
        t_ids = torch.tensor(ids, dtype=torch.long)
        inp[i, :seq_len] = t_ids
        if isinstance(second, int):
            p_len = second
            lbl[i, p_len:seq_len] = t_ids[p_len:]
            n_tgt += seq_len - p_len
        else:
            lbl[i, :seq_len] = torch.tensor(second, dtype=torch.long)
            n_tgt += sum(1 for v in second if v != -100)
        mask[i, :seq_len] = 1
    return (
        inp.to(device, non_blocking=True),
        lbl.to(device, non_blocking=True),
        mask.to(device, non_blocking=True),
        n_tgt,
    )


def _newton_schulz_5(
    g,
    steps: int = 5,
    eps: float = 1e-7,
    a: float = 3.4445,
    b: float = -4.7750,
    c: float = 2.0315,
):
    """Clean-room quintic Newton-Schulz orthogonalization in BF16 (FP32 fallback if CUDA lacks BF16)."""
    import torch

    if g.ndim != 2:
        raise ValueError(f"Expected 2D matrix for Newton-Schulz, got shape {tuple(g.shape)}")
    ns_dtype = (
        torch.bfloat16
        if (g.device.type != "cuda" or torch.cuda.is_bf16_supported())
        else torch.float32
    )
    x = g.float()
    transposed = x.size(0) > x.size(1)
    if transposed:
        x = x.mT.contiguous()
    x = (x / (x.norm() + eps)).to(dtype=ns_dtype)
    for _ in range(steps):
        a_mat = x @ x.mT
        b_mat = b * a_mat + c * (a_mat @ a_mat)
        x = a * x + b_mat @ x
    if transposed:
        x = x.mT
    return x


class HybridMuonAdamW:
    """Clean-room hybrid optimizer: Muon on 2D hidden weights, AdamW on embeddings/norms/other."""

    _step_supports_amp_scaling = False

    def __init__(
        self,
        model,
        adam_lr: float,
        weight_decay: float,
        muon_lr: float | None = None,
        muon_wd: float = 0.1,
        muon_momentum: float = 0.95,
        muon_ns_steps: int = 5,
        muon_consistent_rms: float = 0.2,
        betas: tuple[float, float] = (0.9, 0.95),
        fused: bool = False,
    ) -> None:
        import torch

        eff_muon_lr = float(adam_lr if muon_lr is None else muon_lr)
        muon_params = []
        muon_names: list[str] = []
        adamw_decay = []
        adamw_no_decay = []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            bucket = classify_param_group(name, tuple(param.shape))
            if bucket == "muon":
                muon_params.append(param)
                muon_names.append(name)
            elif bucket == "adamw_no_decay":
                adamw_no_decay.append(param)
            elif bucket == "adamw_decay":
                adamw_decay.append(param)
            else:
                raise ValueError(f"Unknown param group '{bucket}' for parameter '{name}'")

        self._muon_params = muon_params
        self._muon_names = muon_names
        self._muon_state: dict[int, object] = {}
        self._muon_group: dict = {
            "params": self._muon_params,
            "lr": eff_muon_lr,
            "weight_decay": float(muon_wd),
            "momentum": float(muon_momentum),
            "ns_steps": int(muon_ns_steps),
            "consistent_rms": float(muon_consistent_rms),
        }

        adamw_groups: list[dict] = []
        if adamw_decay:
            adamw_groups.append({"params": adamw_decay, "weight_decay": float(weight_decay)})
        if adamw_no_decay:
            adamw_groups.append({"params": adamw_no_decay, "weight_decay": 0.0})

        self.adamw = None
        if adamw_groups:
            if fused:
                try:
                    self.adamw = torch.optim.AdamW(
                        adamw_groups, lr=float(adam_lr), betas=betas, fused=True
                    )
                except TypeError:
                    self.adamw = torch.optim.AdamW(
                        adamw_groups, lr=float(adam_lr), betas=betas
                    )
            else:
                self.adamw = torch.optim.AdamW(
                    adamw_groups, lr=float(adam_lr), betas=betas
                )

    @property
    def param_groups(self) -> list[dict]:
        groups: list[dict] = []
        if self._muon_params:
            groups.append(self._muon_group)
        if self.adamw is not None:
            groups.extend(self.adamw.param_groups)
        return groups

    def set_lr(self, adam_lr: float, muon_lr: float | None = None) -> None:
        self._muon_group["lr"] = float(adam_lr if muon_lr is None else muon_lr)
        if self.adamw is not None:
            for g in self.adamw.param_groups:
                g["lr"] = float(adam_lr)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for p in self._muon_params:
            if set_to_none:
                p.grad = None
            elif p.grad is not None:
                p.grad.detach_()
                p.grad.zero_()
        if self.adamw is not None:
            self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        import torch

        loss = None
        if closure is not None:
            loss = closure()

        lr = float(self._muon_group["lr"])
        wd = float(self._muon_group["weight_decay"])
        momentum = float(self._muon_group["momentum"])
        ns_steps = int(self._muon_group["ns_steps"])
        consistent_rms = float(self._muon_group["consistent_rms"])

        with torch.no_grad():
            for idx, p in enumerate(self._muon_params):
                g = p.grad
                if g is None:
                    continue
                buf = self._muon_state.get(idx)
                if buf is None:
                    buf = torch.zeros_like(g, dtype=torch.float32)
                    self._muon_state[idx] = buf
                g_f32 = g.float()
                buf.mul_(momentum).add_(g_f32)
                update_in = g_f32.add(buf, alpha=momentum)
                ortho = _newton_schulz_5(update_in, steps=ns_steps)
                rows, cols = int(p.shape[0]), int(p.shape[1])
                scale = muon_rms_scale(rows, cols, consistent_rms)
                if wd > 0.0:
                    p.mul_(1.0 - lr * wd)
                p.add_(ortho.to(dtype=p.dtype), alpha=-lr * scale)

        if self.adamw is not None:
            self.adamw.step()
        return loss

    def state_dict(self) -> dict:
        return {
            "optimizer_type": "muon",
            "muon_state": {k: v.detach().clone().cpu() for k, v in self._muon_state.items()},
            "muon_names": list(self._muon_names),
            "muon_group": {k: v for k, v in self._muon_group.items() if k != "params"},
            "adamw": self.adamw.state_dict() if self.adamw is not None else None,
        }

    def load_state_dict(self, sd: dict) -> None:
        import torch

        if sd.get("optimizer_type") != "muon":
            raise ValueError(
                f"Cannot load optimizer state of type '{sd.get('optimizer_type')}' into HybridMuonAdamW"
            )
        saved_names = sd.get("muon_names")
        if saved_names is not None and list(saved_names) != self._muon_names:
            raise ValueError("Muon parameter name list mismatch when loading checkpoint")
        self._muon_state = {}
        for k, v in (sd.get("muon_state") or {}).items():
            idx = int(k)
            if 0 <= idx < len(self._muon_params):
                self._muon_state[idx] = v.to(
                    device=self._muon_params[idx].device, dtype=torch.float32
                )
        saved_mg = sd.get("muon_group") or {}
        for k in ("lr", "weight_decay", "momentum", "ns_steps", "consistent_rms"):
            if k in saved_mg:
                self._muon_group[k] = saved_mg[k]
        if self.adamw is not None and sd.get("adamw") is not None:
            self.adamw.load_state_dict(sd["adamw"])


def _compute_param_group_norms(model) -> dict[str, float]:
    """Compute L2 weight norms grouped into embeddings, 2D hidden matrices, and 1D norms/biases."""
    import torch

    sq = {"w_embed": 0.0, "w_hidden2d": 0.0, "w_norm1d": 0.0}
    with torch.no_grad():
        for name, param in model.named_parameters():
            bucket = classify_param_group(name, tuple(param.shape))
            val = float(param.detach().float().pow(2).sum().item())
            if bucket == "muon":
                sq["w_hidden2d"] += val
            elif param.ndim < 2 or "norm" in name.lower():
                sq["w_norm1d"] += val
            elif "embed" in name.lower() or "lm_head" in name.lower():
                sq["w_embed"] += val
            else:
                sq["w_hidden2d"] += val
    return {k: math.sqrt(v) for k, v in sq.items()}


def _build_adamw_param_groups(model, weight_decay: float) -> list[dict]:
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name.lower() or "embed" in name.lower():
            no_decay.append(param)
        else:
            decay.append(param)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


def _val_sample_indices(n: int, limit: int, seed: int = 20261223) -> list[int]:
    """Return sorted uniformly-sampled indices across [0, n) using a fixed seed."""
    if n <= 0:
        return []
    if limit <= 0 or limit >= n:
        return list(range(n))
    try:
        import numpy as np

        arr = np.random.default_rng(seed).choice(n, size=limit, replace=False)
        arr.sort()
        return [int(i) for i in arr]
    except ImportError:
        return sorted(random.Random(seed).sample(range(n), limit))


def _source_bucket_from_shard_name(name: str) -> str:
    for prefix in ("fw2_", "hq_", "edu_", "wiki_", "mdn_", "egov_", "aozora_", "con_"):
        if name.startswith(prefix):
            return prefix[:-1]
    return name


def evaluate(
    model,
    val_samples,
    pad_id: int,
    device,
    amp_dtype,
    batch_size: int,
    max_batches: int = 0,
    seed: int = 20261223,
    indices: list[int] | None = None,
) -> float:
    import torch

    if not val_samples:
        return float("nan")
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    if indices is None:
        limit = len(val_samples) if max_batches <= 0 else min(len(val_samples), batch_size * max_batches)
        idxs = _val_sample_indices(len(val_samples), limit, seed=seed)
    else:
        idxs = indices
    with torch.no_grad():
        for start in range(0, len(idxs), batch_size):
            batch_ids = idxs[start : start + batch_size]
            batch = [val_samples[j] for j in batch_ids]
            inp, lbl, mask, n_tgt = _collate_batch(batch, pad_id, device)
            if n_tgt == 0:
                continue
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(input_ids=inp, attention_mask=mask, labels=lbl)
            total_loss += float(out.loss.item()) * n_tgt
            total_tokens += n_tgt
    model.train()
    return total_loss / max(1, total_tokens)


def evaluate_by_source(
    model,
    val_samples,
    pad_id: int,
    device,
    amp_dtype,
    batch_size: int,
    per_source_limit: int = 2048,
    seed: int = 20261223,
) -> tuple[float, dict[str, float]]:
    """Evaluate uniformly per source group using shard_slices in meta.json, returning count-weighted loss."""
    meta = getattr(val_samples, "meta", None) or {}
    slices = meta.get("shard_slices") or []
    if not slices:
        return float("nan"), {}
    group_ranges: dict[str, list[tuple[int, int]]] = {}
    group_counts: dict[str, int] = {}
    offset = 0
    n_total = len(val_samples)
    for sl in slices:
        cnt = int(sl.get("count", 0))
        if cnt <= 0:
            continue
        end = min(n_total, offset + cnt)
        if end <= offset:
            break
        bucket = _source_bucket_from_shard_name(str(sl.get("name", "unknown")))
        group_ranges.setdefault(bucket, []).append((offset, end))
        group_counts[bucket] = group_counts.get(bucket, 0) + (end - offset)
        offset = end
    if not group_ranges:
        return float("nan"), {}

    per_source: dict[str, float] = {}
    w_sum = 0.0
    w_tot = 0
    for src_idx, bucket in enumerate(sorted(group_ranges.keys())):
        all_pos: list[int] = []
        for lo, hi in group_ranges[bucket]:
            all_pos.extend(range(lo, hi))
        if per_source_limit > 0 and len(all_pos) > per_source_limit:
            picks = _val_sample_indices(len(all_pos), per_source_limit, seed=seed + src_idx * 997)
            chosen = [all_pos[p] for p in picks]
        else:
            chosen = all_pos
        loss = evaluate(
            model,
            val_samples,
            pad_id,
            device,
            amp_dtype,
            batch_size,
            indices=chosen,
        )
        per_source[bucket] = loss
        if math.isfinite(loss):
            w = group_counts[bucket]
            w_sum += loss * w
            w_tot += w
    weighted = (w_sum / w_tot) if w_tot > 0 else float("nan")
    return weighted, per_source


def evaluate_lm_position_buckets(
    model,
    val_samples,
    pad_id: int,
    device,
    amp_dtype,
    batch_size: int,
    max_batches: int = 0,
    seed: int = 20261223,
) -> dict[str, float]:
    """Compute LM cross-entropy loss overall and split by target token position buckets."""
    import torch

    if not val_samples:
        return {}
    buckets: tuple[tuple[str, int, int], ...] = (
        ("0-32", 0, 32),
        ("32-64", 32, 64),
        ("64-128", 64, 128),
        ("128-256", 128, 256),
    )
    sums = {name: 0.0 for name, _, _ in buckets}
    cnts = {name: 0 for name, _, _ in buckets}
    overall_sum = 0.0
    overall_cnt = 0

    model.eval()
    limit = len(val_samples) if max_batches <= 0 else min(len(val_samples), batch_size * max_batches)
    idxs = _val_sample_indices(len(val_samples), limit, seed=seed)
    with torch.no_grad():
        for start in range(0, len(idxs), batch_size):
            batch_ids = idxs[start : start + batch_size]
            batch = [val_samples[j] for j in batch_ids]
            inp, lbl, mask, n_tgt = _collate_batch(batch, pad_id, device)
            if n_tgt == 0:
                continue
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                out = model(input_ids=inp, attention_mask=mask)
            logits = out.logits[:, :-1, :].float()
            shift_inp = inp[:, 1:]
            shift_lbl = lbl[:, 1:]
            ce = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                shift_inp.reshape(-1),
                reduction="none",
            ).view_as(shift_inp)
            valid = shift_lbl != -100
            if not bool(valid.any()):
                continue
            overall_sum += float(ce[valid].sum().item())
            overall_cnt += int(valid.sum().item())
            target_pos = torch.arange(1, inp.size(1), device=inp.device).unsqueeze(0)
            for name, lo, hi in buckets:
                bmask = valid & (target_pos >= lo) & (target_pos < hi)
                bc = int(bmask.sum().item())
                if bc > 0:
                    sums[name] += float(ce[bmask].sum().item())
                    cnts[name] += bc
    model.train()
    result: dict[str, float] = {"overall": overall_sum / max(1, overall_cnt)}
    for name, _, _ in buckets:
        result[name] = (sums[name] / cnts[name]) if cnts[name] > 0 else float("nan")
    return result


def _save_checkpoint_atomic(payload: dict, ckpt_path: Path) -> None:
    import os
    import torch

    tmp_path = ckpt_path.with_name(ckpt_path.name + ".tmp")
    prev_path = ckpt_path.with_name(ckpt_path.stem + ".prev" + ckpt_path.suffix)
    with tmp_path.open("wb") as f:
        torch.save(payload, f)
        f.flush()
        os.fsync(f.fileno())
    if ckpt_path.exists():
        os.replace(ckpt_path, prev_path)
    os.replace(tmp_path, ckpt_path)


def _resolve_resume_checkpoints(out_dir: Path) -> tuple[Path, Path, bool]:
    ckpt_path = out_dir / "checkpoint.pt"
    prev_ckpt_path = ckpt_path.with_name(ckpt_path.stem + ".prev" + ckpt_path.suffix)
    return ckpt_path, prev_ckpt_path, ckpt_path.exists() or prev_ckpt_path.exists()


def _load_resume_checkpoint(ckpt_path: Path, prev_ckpt_path: Path, map_location) -> tuple[dict, Path]:
    import torch

    candidates = [p for p in (ckpt_path, prev_ckpt_path) if p.exists()]
    last_exc: Exception | None = None
    for cand in candidates:
        try:
            print(f"[resume] loading checkpoint from {cand}")
            ckpt = torch.load(cand, map_location=map_location, weights_only=False)
            if cand != ckpt_path:
                print(f"[resume] WARNING: fell back to backup checkpoint {cand}")
            return ckpt, cand
        except Exception as exc:
            last_exc = exc
            print(f"[resume] WARNING: failed to load {cand}: {exc}")
    raise RuntimeError(f"Failed to load checkpoint ({candidates}): {last_exc}") from last_exc


def save_hf_bundle(
    model,
    sp_model_path: Path,
    target_dir: Path,
    preset_name: str,
    reading_mode: str = "shared_spm",
    add_dummy_prefix: bool = True,
    extra_meta: dict | None = None,
) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(target_dir), safe_serialization=True)
    shutil.copy2(sp_model_path, target_dir / "sp.model")
    meta = {
        "yaime_task": "kana2kanji",
        "preset": preset_name,
        "ctx_token": "<Y_CTX>",
        "read_token": "<Y_READ>",
        "out_token": "<Y_OUT>",
        "reading_mode": reading_mode,
        "add_dummy_prefix": add_dummy_prefix,
        "lang": "ja",
        "reading_charset": "hiragana",
    }
    if extra_meta:
        meta.update(extra_meta)
    (target_dir / "yaime_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def expand_llama_layers_zero_init(src_model, target_cfg):
    """Expand a LlamaForCausalLM to `target_cfg.num_hidden_layers` preserving step-0 logits exactly.

    Interleaves `extra = dst_n - src_n` cloned layers evenly across the source stack and zeroes
    their `self_attn.o_proj.weight` and `mlp.down_proj.weight` so each added residual branch is 0.
    """
    import torch
    from transformers import LlamaForCausalLM

    src_cfg = src_model.config
    for field in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
    ):
        if getattr(src_cfg, field) != getattr(target_cfg, field):
            raise RuntimeError(
                f"expand_llama_layers_zero_init mismatch on {field}: "
                f"{getattr(src_cfg, field)} != {getattr(target_cfg, field)}"
            )
    src_n = int(src_cfg.num_hidden_layers)
    dst_n = int(target_cfg.num_hidden_layers)
    if dst_n <= src_n:
        raise RuntimeError(f"Target layers ({dst_n}) must exceed source layers ({src_n})")
    extra = dst_n - src_n
    # Place extra layers evenly after source layers: e.g. 12 -> 16 adds after idx 2, 5, 8, 11.
    insert_after = {int((k + 1) * src_n // extra) - 1 for k in range(extra)}
    # Guard against collisions when extra > src_n by inserting sequentially via count map.
    inserts_per_src = [0] * src_n
    if len(insert_after) == extra:
        for s_idx in insert_after:
            inserts_per_src[max(0, min(src_n - 1, s_idx))] += 1
    else:
        for k in range(extra):
            s_idx = min(src_n - 1, int((k + 1) * src_n // extra) - 1)
            inserts_per_src[max(0, s_idx)] += 1

    dst_model = LlamaForCausalLM(target_cfg)
    with torch.no_grad():
        dst_model.model.embed_tokens.weight.copy_(src_model.model.embed_tokens.weight)
        dst_model.model.norm.weight.copy_(src_model.model.norm.weight)
        if not bool(getattr(target_cfg, "tie_word_embeddings", True)):
            dst_model.lm_head.weight.copy_(src_model.lm_head.weight)
        else:
            dst_model.tie_weights()

        dst_idx = 0
        for s_idx in range(src_n):
            src_sd = src_model.model.layers[s_idx].state_dict()
            dst_model.model.layers[dst_idx].load_state_dict(src_sd)
            dst_idx += 1
            for _ in range(inserts_per_src[s_idx]):
                layer = dst_model.model.layers[dst_idx]
                layer.load_state_dict(src_sd)
                layer.self_attn.o_proj.weight.zero_()
                layer.mlp.down_proj.weight.zero_()
                dst_idx += 1
        assert dst_idx == dst_n
    return dst_model


def main() -> None:
    import hashlib
    import sentencepiece as spm
    import torch
    from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM

    args = build_arg_parser().parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    packed_dir = Path(args.packed_dir) if args.packed_dir else None
    train_jsonl = Path(args.train_jsonl) if args.train_jsonl else None
    if packed_dir is None and (train_jsonl is None or not train_jsonl.exists()):
        raise RuntimeError(f"Training source not found (train_jsonl={train_jsonl}, packed_dir={packed_dir})")

    sp_prefix = out_dir / "sp"
    sp_model_path = Path(f"{sp_prefix}.model")
    if args.sp_model and not sp_model_path.exists():
        ext_sp = Path(args.sp_model)
        if not ext_sp.exists():
            raise RuntimeError(f"--sp-model not found: {ext_sp}")
        shutil.copy2(ext_sp, sp_model_path)
    if args.init_from and not sp_model_path.exists():
        init_sp = Path(args.init_from) / "sp.model"
        if init_sp.exists():
            shutil.copy2(init_sp, sp_model_path)
    if args.retrain_tokenizer or not sp_model_path.exists():
        if train_jsonl is None or not train_jsonl.exists():
            raise RuntimeError("Need --train-jsonl to train tokenizer when sp.model does not exist")
        print(
            f"[tokenizer] training SentencePiece Unigram vocab={args.vocab_size} "
            f"mode={args.reading_mode} dummy_prefix={args.add_dummy_prefix} -> {sp_model_path}"
        )
        train_sentencepiece_tokenizer_from_jsonl(
            train_jsonl,
            sp_prefix,
            vocab_size=args.vocab_size,
            reading_mode=args.reading_mode,
            add_dummy_prefix=args.add_dummy_prefix,
            seed=args.seed,
            reserve_future_special_tokens=args.reserve_future_special_tokens,
        )

    sp = spm.SentencePieceProcessor(model_file=str(sp_model_path))
    vocab_size = sp.get_piece_size()
    tok_sha256 = hashlib.sha256(sp_model_path.read_bytes()).hexdigest()
    print(f"[tokenizer] loaded vocab_size={vocab_size}, bos={sp.bos_id()}, eos={sp.eos_id()}, unk={sp.unk_id()}")

    if packed_dir is not None:
        train_samples = MemmapPackedSamples(packed_dir)
        meta_tok_sha = str(train_samples.meta.get("tokenizer_sha256") or "")
        if meta_tok_sha and meta_tok_sha != tok_sha256:
            raise RuntimeError(
                f"packed_dir tokenizer_sha256 mismatch: {meta_tok_sha} != {tok_sha256}"
            )
        print(f"[data] memmap train={len(train_samples):,} from {packed_dir}")
    else:
        assert train_jsonl is not None
        train_samples = load_packed_samples(
            train_jsonl, sp, args.max_seq_len, label_name="train", reading_mode=args.reading_mode, lm_only=args.lm_only
        )
    if len(train_samples) == 0:
        raise RuntimeError("Zero encoded training samples after sequence length filtering")

    val_packed_dir = Path(args.val_packed_dir) if args.val_packed_dir else None
    val_jsonl = Path(args.val_jsonl) if args.val_jsonl else None
    if val_packed_dir is not None and val_packed_dir.exists():
        val_samples = MemmapPackedSamples(val_packed_dir)
    elif val_jsonl is not None and val_jsonl.exists():
        val_samples = load_packed_samples(
            val_jsonl, sp, args.max_seq_len, label_name="val", reading_mode=args.reading_mode, lm_only=args.lm_only
        )
    else:
        val_samples = None
    print(
        f"[data] encoded train={len(train_samples)}, "
        f"val={len(val_samples) if val_samples is not None else 0}"
    )

    preset = MODEL_PRESETS[args.preset]
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=preset["hidden_size"],
        intermediate_size=preset["ffn_dim"],
        num_hidden_layers=preset["n_layers"],
        num_attention_heads=preset["n_heads"],
        num_key_value_heads=preset["n_kv_heads"],
        max_position_embeddings=args.max_seq_len,
        rms_norm_eps=1e-5,
        rope_theta=10000.0,
        hidden_act="silu",
        tie_word_embeddings=args.tie_embeddings,
        attention_bias=False,
        mlp_bias=False,
        bos_token_id=sp.bos_id(),
        eos_token_id=sp.eos_id(),
        pad_token_id=sp.eos_id(),
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = None
    use_scaler = False
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        if torch.cuda.is_bf16_supported():
            amp_dtype = torch.bfloat16
        else:
            amp_dtype = torch.float16
            use_scaler = True

    ckpt_path, prev_ckpt_path, has_any_ckpt = _resolve_resume_checkpoints(out_dir)
    if args.resume and not has_any_ckpt:
        raise FileNotFoundError(f"--resume requested but checkpoint not found: {ckpt_path} (or backup {prev_ckpt_path})")

    if args.init_from and not (args.resume and has_any_ckpt):
        print(f"[init] loading Stage-1 weights from {args.init_from}")
        init_model = AutoModelForCausalLM.from_pretrained(args.init_from)
        if init_model.config.vocab_size != vocab_size:
            raise RuntimeError(
                f"init-from vocab mismatch: {init_model.config.vocab_size} vs {vocab_size}"
            )
        if args.expand_layers_zero_init and init_model.config.num_hidden_layers < cfg.num_hidden_layers:
            print(
                f"[init] expanding layers {init_model.config.num_hidden_layers} -> "
                f"{cfg.num_hidden_layers} with zero-init residual branches"
            )
            model = expand_llama_layers_zero_init(init_model, cfg).to(device)
        else:
            if (
                init_model.config.hidden_size != cfg.hidden_size
                or init_model.config.num_hidden_layers != cfg.num_hidden_layers
            ):
                raise RuntimeError("init-from architecture mismatch with --preset")
            model = init_model.to(device)
    else:
        model = LlamaForCausalLM(cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[model] preset={args.preset}, params={n_params:,}, device={device}, amp={amp_dtype}")

    base_muon_lr = args.muon_lr if args.muon_lr > 0.0 else args.lr
    eff_min_ratio = None if args.min_lr_ratio < 0.0 else float(args.min_lr_ratio)
    if args.optimizer == "muon":
        optimizer = HybridMuonAdamW(
            model,
            adam_lr=args.lr,
            weight_decay=args.weight_decay,
            muon_lr=base_muon_lr,
            muon_wd=args.muon_wd,
            muon_momentum=args.muon_momentum,
            muon_ns_steps=args.muon_ns_steps,
            muon_consistent_rms=args.muon_consistent_rms,
            betas=(0.9, 0.95),
            fused=(device.type == "cuda"),
        )
        print(
            f"[optimizer] HybridMuonAdamW muon_lr={base_muon_lr:.2e} muon_wd={args.muon_wd} "
            f"momentum={args.muon_momentum} ns_steps={args.muon_ns_steps} "
            f"consistent_rms={args.muon_consistent_rms} adam_lr={args.lr:.2e} "
            f"adam_wd={args.weight_decay} muon_params={len(optimizer._muon_params)}"
        )
    else:
        param_groups = _build_adamw_param_groups(model, args.weight_decay)
        if device.type == "cuda":
            try:
                optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=True)
                print("[optimizer] AdamW fused=True")
            except TypeError:
                optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
        else:
            optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    start_step = 0
    best_val_loss = float("inf")
    best_step = 0
    order_seed = args.seed
    cursor = 0
    restored_rng_state = None
    lm_cursor = 0
    lm_order_seed = args.seed + 1_000_003
    lm_view_cursor = 0
    lm_view_order_seed = args.seed + 2_000_003
    lm_replay_toggle = 0
    if args.resume and has_any_ckpt:
        ckpt, _loaded_from = _load_resume_checkpoint(ckpt_path, prev_ckpt_path, device)
        ckpt_opt_type = str(ckpt.get("optimizer_type") or "adamw")
        if ckpt_opt_type != args.optimizer:
            raise RuntimeError(
                f"Checkpoint optimizer_type='{ckpt_opt_type}' does not match --optimizer='{args.optimizer}'"
            )
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_step = int(ckpt["step"])
        if ckpt.get("best_val_loss") is not None:
            best_val_loss = float(ckpt["best_val_loss"])
        best_step = int(ckpt.get("best_step", 0))
        order_seed = int(ckpt.get("order_seed", args.seed))
        if ckpt.get("cursor") is None and args.resume_cursor >= 0:
            cursor = int(args.resume_cursor)
        else:
            cursor = int(ckpt.get("cursor") or 0)
        lm_cursor = int(ckpt.get("lm_cursor") or 0)
        if ckpt.get("lm_order_seed") is not None:
            lm_order_seed = int(ckpt["lm_order_seed"])
        lm_view_cursor = int(ckpt.get("lm_view_cursor") or 0)
        if ckpt.get("lm_view_order_seed") is not None:
            lm_view_order_seed = int(ckpt["lm_view_order_seed"])
        lm_replay_toggle = int(ckpt.get("lm_replay_toggle") or 0)
        restored_rng_state = ckpt.get("rng_state")
        print(
            f"[resume] continuing from step={start_step} best_val_loss={best_val_loss:.4f} "
            f"best_step={best_step} order_seed={order_seed} cursor={cursor} "
            f"lm_cursor={lm_cursor} lm_view_cursor={lm_view_cursor} lm_toggle={lm_replay_toggle}"
        )

    lm_val_samples = None
    if args.lm_val_packed_dir:
        lm_val_path = Path(args.lm_val_packed_dir)
        if not lm_val_path.exists():
            raise FileNotFoundError(f"--lm-val-packed-dir not found: {lm_val_path}")
        lm_val_samples = MemmapPackedSamples(lm_val_path)
        lv_sha = str(lm_val_samples.meta.get("tokenizer_sha256") or "")
        if lv_sha and lv_sha != tok_sha256:
            raise RuntimeError(
                f"lm_val_packed_dir tokenizer_sha256 mismatch: {lv_sha} != {tok_sha256}"
            )
        print(f"[data] LM val memmap={len(lm_val_samples):,} from {lm_val_path}")

    train_model = model
    if args.compile and device.type == "cuda":
        if args.lm_only:
            print("[compile] wrapping model with torch.compile(dynamic=False) for static LM batches")
            train_model = torch.compile(model, dynamic=False)
        else:
            print("[compile] wrapping model with torch.compile(dynamic=True)")
            train_model = torch.compile(model, dynamic=True)

    pad_id = sp.eos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    read_id = sp.piece_to_id("<Y_READ>")
    model.train()
    order = _make_index_permutation(len(train_samples), order_seed)
    if cursor >= len(order):
        cursor = cursor % max(1, len(order))
    rng = random.Random(args.seed + start_step)
    if restored_rng_state is not None:
        rng.setstate(restored_rng_state)
    mega_batches: list[list[int]] = []

    lm_replay_samples = None
    lm_order = None
    if not args.lm_only and args.lm_replay_dir and args.lm_replay_every > 0:
        replay_path = Path(args.lm_replay_dir)
        lm_replay_samples = MemmapPackedSamples(replay_path)
        replay_tok_sha = str(lm_replay_samples.meta.get("tokenizer_sha256") or "")
        if replay_tok_sha and replay_tok_sha != tok_sha256:
            raise RuntimeError(
                f"lm_replay_dir tokenizer_sha256 mismatch: {replay_tok_sha} != {tok_sha256}"
            )
        lm_order = _make_index_permutation(len(lm_replay_samples), lm_order_seed)
        if lm_cursor >= len(lm_order):
            lm_cursor = lm_cursor % max(1, len(lm_order))
        print(
            f"[replay] Stage-1 LM replay enabled: {len(lm_replay_samples):,} seqs "
            f"from {replay_path} bs={args.lm_replay_batch_size} every {args.lm_replay_every} steps"
        )

    lm_view_replay_samples = None
    lm_view_order = None
    if not args.lm_only and args.lm_view_replay_dir and args.lm_replay_every > 0:
        lv_replay_path = Path(args.lm_view_replay_dir)
        lm_view_replay_samples = MemmapPackedSamples(lv_replay_path)
        lv_tok_sha = str(lm_view_replay_samples.meta.get("tokenizer_sha256") or "")
        if lv_tok_sha and lv_tok_sha != tok_sha256:
            raise RuntimeError(
                f"lm_view_replay_dir tokenizer_sha256 mismatch: {lv_tok_sha} != {tok_sha256}"
            )
        lm_view_order = _make_index_permutation(len(lm_view_replay_samples), lm_view_order_seed)
        if lm_view_cursor >= len(lm_view_order):
            lm_view_cursor = lm_view_cursor % max(1, len(lm_view_order))
        print(
            f"[replay] LM-view replay enabled: {len(lm_view_replay_samples):,} seqs "
            f"from {lv_replay_path} bs={args.lm_view_replay_batch_size} every {args.lm_replay_every} steps"
        )

    def _next_lm_index() -> int:
        nonlocal lm_cursor, lm_order, lm_order_seed
        assert lm_order is not None
        if lm_cursor >= len(lm_order):
            lm_order_seed += 1
            lm_order = _make_index_permutation(len(lm_order), lm_order_seed)
            lm_cursor = 0
        idx = int(lm_order[lm_cursor])
        lm_cursor += 1
        return idx

    def _next_lm_view_index() -> int:
        nonlocal lm_view_cursor, lm_view_order, lm_view_order_seed
        assert lm_view_order is not None
        if lm_view_cursor >= len(lm_view_order):
            lm_view_order_seed += 1
            lm_view_order = _make_index_permutation(len(lm_view_order), lm_view_order_seed)
            lm_view_cursor = 0
        idx = int(lm_view_order[lm_view_cursor])
        lm_view_cursor += 1
        return idx

    def next_lm_batch():
        assert lm_replay_samples is not None
        batch_indices = [_next_lm_index() for _ in range(max(1, args.lm_replay_batch_size))]
        batch_items = [lm_replay_samples[idx] for idx in batch_indices]
        inp, lbl, mask, _ = _collate_batch(
            batch_items, pad_id, device, fixed_len=args.max_seq_len
        )
        return inp, lbl, mask

    def next_lm_view_batch():
        assert lm_view_replay_samples is not None
        batch_indices = [_next_lm_view_index() for _ in range(max(1, args.lm_view_replay_batch_size))]
        batch_items = [lm_view_replay_samples[idx] for idx in batch_indices]
        inp, lbl, mask, _ = _collate_batch(batch_items, pad_id, device, fixed_len=None)
        return inp, lbl, mask

    def _next_index() -> int:
        nonlocal cursor, order, order_seed
        if cursor >= len(order):
            order_seed += 1
            order = _make_index_permutation(len(order), order_seed)
            cursor = 0
        idx = int(order[cursor])
        cursor += 1
        return idx

    def next_batch():
        nonlocal mega_batches
        if args.length_bucket:
            if not mega_batches:
                mega_size = args.batch_size * 32
                pool = [_next_index() for _ in range(mega_size)]
                pool.sort(key=lambda idx: len(train_samples[idx][0]))
                mega_batches = [pool[i : i + args.batch_size] for i in range(0, len(pool), args.batch_size)]
                rng.shuffle(mega_batches)
            batch_indices = mega_batches.pop()
        else:
            batch_indices = [_next_index() for _ in range(args.batch_size)]
        batch_items = [train_samples[idx] for idx in batch_indices]
        inp, lbl, mask, _ = _collate_batch(
            batch_items, pad_id, device, fixed_len=(args.max_seq_len if args.lm_only else None)
        )
        if args.pure_hira_loss_weight < 1.0 and not args.lm_only:
            sw = torch.tensor(
                [args.pure_hira_loss_weight if train_samples.is_pure_hira_at(idx) else 1.0 for idx in batch_indices],
                dtype=torch.float32,
                device=device,
            )
        else:
            sw = None
        return inp, lbl, mask, sw

    has_any_replay = lm_replay_samples is not None or lm_view_replay_samples is not None

    def compute_lm_ce_loss(inp, lbl, mask):
        out = train_model(input_ids=inp, attention_mask=mask)
        logits = out.logits[:, :-1, :].contiguous()
        shift_inp = inp[:, 1:].contiguous()
        shift_lbl = lbl[:, 1:].contiguous()
        ce = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            shift_inp.view(-1),
            reduction="none",
        ).view_as(shift_inp)
        w = (shift_lbl != -100).to(ce.dtype)
        return (ce * w).sum() / w.sum().clamp_min(1.0)

    def compute_weighted_loss(inp, lbl, mask, sample_weights=None):
        if args.lm_only:
            return train_model(input_ids=inp, labels=lbl, use_cache=False).loss
        if not has_any_replay and args.ctx_lm_weight <= 0.0 and sample_weights is None:
            return train_model(input_ids=inp, attention_mask=mask, labels=lbl).loss
        out = train_model(input_ids=inp, attention_mask=mask)
        logits = out.logits[:, :-1, :].contiguous()
        shift_inp = inp[:, 1:].contiguous()
        shift_lbl = lbl[:, 1:].contiguous()
        ce = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            shift_inp.view(-1),
            reduction="none",
        ).view_as(shift_inp)
        # Weight 1.0 (or pure_hira_loss_weight) on target tokens, ctx_lm_weight on <Y_CTX> tokens.
        w = (shift_lbl != -100).to(ce.dtype)
        if sample_weights is not None:
            w = w * sample_weights.to(ce.dtype).unsqueeze(1)
        if args.ctx_lm_weight > 0.0:
            pos = torch.arange(inp.size(1), device=inp.device).unsqueeze(0)
            has_ctx = (inp == ctx_id).any(dim=1, keepdim=True)
            has_read = (inp == read_id).any(dim=1, keepdim=True)
            ctx_pos = (inp == ctx_id).to(torch.int64).argmax(dim=1, keepdim=True)
            read_pos = (inp == read_id).to(torch.int64).argmax(dim=1, keepdim=True)
            in_ctx = has_ctx & has_read & (pos > ctx_pos) & (pos < read_pos)
            w = torch.where(in_ctx[:, 1:], torch.full_like(w, args.ctx_lm_weight), w)
        return (ce * w).sum() / w.sum().clamp_min(1.0)

    snapshot_steps = {
        int(x.strip()) for x in args.snapshot_steps.split(",") if x.strip() and int(x.strip()) > 0
    }
    t0 = time.time()
    running_k2k_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    running_k2k_steps = 0
    running_lm_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    running_lm_steps = 0
    running_lm_view_loss_t = torch.zeros((), device=device, dtype=torch.float32)
    running_lm_view_steps = 0
    def _save_atomic_and_latest(global_step: int) -> None:
        _save_checkpoint_atomic(
            {
                "step": global_step,
                "optimizer_type": args.optimizer,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "best_val_loss": best_val_loss if best_step > 0 else None,
                "best_step": best_step,
                "order_seed": order_seed,
                "cursor": cursor,
                "lm_cursor": lm_cursor,
                "lm_order_seed": lm_order_seed,
                "lm_view_cursor": lm_view_cursor,
                "lm_view_order_seed": lm_view_order_seed,
                "lm_replay_toggle": lm_replay_toggle,
                "rng_state": rng.getstate(),
            },
            ckpt_path,
        )
        save_hf_bundle(
            model, sp_model_path, out_dir / "latest_hf", args.preset, args.reading_mode, args.add_dummy_prefix
        )

    stop_requested = False
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_stop_signal(signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(
            f"[signal] received signal {signum}; will save checkpoint and stop after current step",
            flush=True,
        )

    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    try:
        for step in range(start_step, args.steps):
            if args.resume and args.reset_schedule and start_step > 0:
                sched_step = step - start_step
                sched_total = args.steps - start_step
            else:
                sched_step = step
                sched_total = args.steps
            lr = compute_lr(
                sched_step,
                sched_total,
                args.warmup_steps,
                args.lr,
                schedule=args.schedule,
                decay_frac=args.decay_frac,
                min_ratio=eff_min_ratio,
            )
            muon_lr_step = lr
            if args.optimizer == "muon":
                muon_lr_step = compute_lr(
                    sched_step,
                    sched_total,
                    args.warmup_steps,
                    base_muon_lr,
                    schedule=args.schedule,
                    decay_frac=args.decay_frac,
                    min_ratio=eff_min_ratio,
                )
                optimizer.set_lr(lr, muon_lr_step)
            else:
                for group in optimizer.param_groups:
                    group["lr"] = lr

            optimizer.zero_grad(set_to_none=True)
            is_lm_replay_step = (
                has_any_replay
                and args.lm_replay_every > 0
                and ((step + 1) % args.lm_replay_every == 0)
            )
            step_kind = "k2k"
            if is_lm_replay_step:
                if lm_replay_samples is not None and lm_view_replay_samples is not None:
                    step_kind = "lm" if (lm_replay_toggle % 2 == 0) else "lm_view"
                    lm_replay_toggle += 1
                elif lm_replay_samples is not None:
                    step_kind = "lm"
                else:
                    step_kind = "lm_view"

            step_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            for _ in range(args.grad_accum):
                if step_kind == "lm":
                    inp, lbl, mask = next_lm_batch()
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        loss = compute_lm_ce_loss(inp, lbl, mask) / float(args.grad_accum)
                elif step_kind == "lm_view":
                    inp, lbl, mask = next_lm_view_batch()
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        loss = compute_lm_ce_loss(inp, lbl, mask) / float(args.grad_accum)
                else:
                    inp, lbl, mask, sw = next_batch()
                    with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                        loss = compute_weighted_loss(inp, lbl, mask, sw) / float(args.grad_accum)
                if use_scaler:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                step_loss_t = step_loss_t + loss.detach().float()

            if step_kind == "lm":
                running_lm_loss_t = running_lm_loss_t + step_loss_t
                running_lm_steps += 1
            elif step_kind == "lm_view":
                running_lm_view_loss_t = running_lm_view_loss_t + step_loss_t
                running_lm_view_steps += 1
            else:
                running_k2k_loss_t = running_k2k_loss_t + step_loss_t
                running_k2k_steps += 1

            if use_scaler:
                scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            global_step = step + 1

            if global_step % args.log_every == 0 or global_step == args.steps:
                elapsed = time.time() - t0
                w_norms = _compute_param_group_norms(model)
                w_fmt = (
                    f"w_embed={w_norms['w_embed']:.2f} "
                    f"w_hidden2d={w_norms['w_hidden2d']:.2f} "
                    f"w_norm1d={w_norms['w_norm1d']:.2f}"
                )
                lr_fmt = (
                    f"lr={lr:.2e} | muon_lr={muon_lr_step:.2e}"
                    if args.optimizer == "muon"
                    else f"lr={lr:.2e}"
                )
                if has_any_replay:
                    k2k_s = f"{float(running_k2k_loss_t.item()) / running_k2k_steps:.4f}" if running_k2k_steps else "n/a"
                    lm_s = f"{float(running_lm_loss_t.item()) / running_lm_steps:.4f}" if running_lm_steps else "n/a"
                    lv_s = f"{float(running_lm_view_loss_t.item()) / running_lm_view_steps:.4f}" if running_lm_view_steps else "n/a"
                    print(
                        f"step {global_step}/{args.steps} | k2k_loss={k2k_s} | lm_loss={lm_s} | "
                        f"lm_view_loss={lv_s} | {lr_fmt} | {w_fmt} | elapsed={elapsed:.1f}s"
                    )
                else:
                    avg_loss = float(running_k2k_loss_t.item()) / max(1, running_k2k_steps)
                    print(
                        f"step {global_step}/{args.steps} | loss={avg_loss:.4f} | "
                        f"{lr_fmt} | {w_fmt} | elapsed={elapsed:.1f}s"
                    )
                running_k2k_loss_t.zero_()
                running_k2k_steps = 0
                running_lm_loss_t.zero_()
                running_lm_steps = 0
                running_lm_view_loss_t.zero_()
                running_lm_view_steps = 0

            if stop_requested:
                _save_atomic_and_latest(global_step)
                print(f"[signal] graceful checkpoint saved at step={global_step}", flush=True)
                return

            if (val_samples or lm_val_samples) and (global_step % args.eval_every == 0 or global_step == args.steps):
                if val_samples:
                    has_slices = bool((getattr(val_samples, "meta", None) or {}).get("shard_slices"))
                    if has_slices:
                        val_loss, src_losses = evaluate_by_source(
                            model, val_samples, pad_id, device, amp_dtype, args.batch_size
                        )
                        src_fmt = " | ".join(
                            f"{k}={v:.4f}" if math.isfinite(v) else f"{k}=n/a"
                            for k, v in src_losses.items()
                        )
                        print(f"[eval-src] step={global_step} | {src_fmt}")
                        print(f"[eval] step={global_step} | val_loss={val_loss:.4f} | ppl={math.exp(min(val_loss, 20.0)):.2f} (weighted)")
                    else:
                        val_loss = evaluate(
                            model, val_samples, pad_id, device, amp_dtype, args.batch_size, args.eval_max_batches
                        )
                        print(f"[eval] step={global_step} | val_loss={val_loss:.4f} | ppl={math.exp(min(val_loss, 20.0)):.2f}")
                    if math.isfinite(val_loss) and val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_step = global_step
                        save_hf_bundle(
                            model, sp_model_path, out_dir / "best_hf", args.preset, args.reading_mode, args.add_dummy_prefix
                        )
                if lm_val_samples:
                    lm_b = evaluate_lm_position_buckets(
                        model,
                        lm_val_samples,
                        pad_id,
                        device,
                        amp_dtype,
                        max(1, args.lm_replay_batch_size),
                        args.lm_eval_max_batches,
                    )
                    b_fmt = " | ".join(
                        f"{k}={v:.4f}(ppl={math.exp(min(v, 20.0)):.2f})" if math.isfinite(v) else f"{k}=n/a"
                        for k, v in lm_b.items()
                    )
                    print(f"[eval-lm] step={global_step} | {b_fmt}")

            if global_step % args.save_every == 0 or global_step == args.steps:
                _save_atomic_and_latest(global_step)
                print(f"[ckpt] saved step={global_step} -> {ckpt_path}")

            if global_step in snapshot_steps:
                snap_dir = out_dir / f"step_{global_step}_hf"
                save_hf_bundle(
                    model, sp_model_path, snap_dir, args.preset, args.reading_mode, args.add_dummy_prefix
                )
                print(f"[snapshot] saved step={global_step} -> {snap_dir}")
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    final_dir = out_dir / "final"
    save_hf_bundle(
        model, sp_model_path, final_dir, args.preset, args.reading_mode, args.add_dummy_prefix
    )
    run_meta = {
        "args": vars(args),
        "params": n_params,
        "vocab_size": vocab_size,
        "tokenizer_sha256": tok_sha256,
        "train_samples": len(train_samples),
        "val_samples": len(val_samples) if val_samples is not None else 0,
        "best_val_loss": best_val_loss if best_step > 0 else None,
        "best_step": best_step,
        "elapsed_sec": round(time.time() - t0, 2),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (out_dir / "run_metadata.json").write_text(
        json.dumps(run_meta, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[done] exported final HF bundle -> {final_dir} (best_step={best_step})")


if __name__ == "__main__":
    main()
