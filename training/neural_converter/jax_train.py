#!/usr/bin/env python3
"""Clean-room pure-JAX + Optax Stage-1/Stage-2 trainer for YAIME.

Supports:
  - Stage-1 raw-text LM training (``--lm-only``)
  - Stage-2 K2K training with periodic LM / LM-view replay, ``--ctx-lm-weight``,
    and ``--pure-hira-loss-weight``
  - Muon (BF16 5-step Newton-Schulz + consistent RMS scaling) or AdamW
  - WSD or cosine LR schedules via ``schedules.py``
  - Static sequence-length bucketing for low XLA recompilation overhead
  - Atomic pickle-free checkpoints with ``.prev`` rotation fallback and SIGTERM save
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import hashlib
import json
import math
from pathlib import Path
import random
import shutil
import signal
import sys
import time
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import optax

try:
    from .jax_export import (
        load_jax_checkpoint,
        load_jax_hf_bundle,
        save_jax_checkpoint_atomic,
        save_jax_hf_bundle,
    )
    from .jax_model import (
        LlamaJaxConfig,
        count_llama_params,
        expand_jax_layers_zero_init,
        init_llama_params,
        llama_forward,
    )
    from .schedules import classify_param_group, compute_lr, muon_rms_scale
    from .train_converter import (
        MODEL_PRESETS,
        MemmapPackedSamples,
        _make_index_permutation,
        _source_bucket_from_shard_name,
        _val_sample_indices,
        load_packed_samples,
        train_sentencepiece_tokenizer_from_jsonl,
    )
except ImportError:
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from jax_export import (
        load_jax_checkpoint,
        load_jax_hf_bundle,
        save_jax_checkpoint_atomic,
        save_jax_hf_bundle,
    )
    from jax_model import (
        LlamaJaxConfig,
        count_llama_params,
        expand_jax_layers_zero_init,
        init_llama_params,
        llama_forward,
    )
    from schedules import classify_param_group, compute_lr, muon_rms_scale
    from train_converter import (
        MODEL_PRESETS,
        MemmapPackedSamples,
        _make_index_permutation,
        _source_bucket_from_shard_name,
        _val_sample_indices,
        load_packed_samples,
        train_sentencepiece_tokenizer_from_jsonl,
    )

_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315


def resolve_compute_dtype(spec: str) -> str:
    """Resolve ``auto|bfloat16|float32`` against the active JAX backend."""
    mode = str(spec).lower()
    if mode in ("bfloat16", "float32", "float16"):
        return mode
    if mode == "auto":
        backend = jax.default_backend()
        return "bfloat16" if backend in ("gpu", "tpu") else "float32"
    raise ValueError(f"Unsupported --compute-dtype={spec!r}")


def newton_schulz5_jax(g: jax.Array, steps: int = 5, eps: float = 1e-7) -> jax.Array:
    """BF16 5-step quintic Newton-Schulz orthogonalization returning FP32."""
    if g.ndim != 2:
        raise ValueError(f"newton_schulz5_jax expects a 2D matrix, got shape {g.shape}")
    xf = g.astype(jnp.float32)
    transposed = xf.shape[0] > xf.shape[1]
    if transposed:
        xf = xf.T
    norm = jnp.maximum(jnp.linalg.norm(xf), jnp.float32(eps))
    x = (xf / norm).astype(jnp.bfloat16)
    a = jnp.bfloat16(_NS5_A)
    b = jnp.bfloat16(_NS5_B)
    c = jnp.bfloat16(_NS5_C)
    for _ in range(int(steps)):
        gram = jnp.matmul(x, x.T)
        b_mat = b * gram + c * jnp.matmul(gram, gram)
        x = a * x + jnp.matmul(b_mat, x)
    if transposed:
        x = x.T
    return x.astype(jnp.float32)


def muon_transform(
    learning_rate: float | Callable[[jax.Array], jax.Array],
    beta: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    weight_decay: float = 0.0,
    consistent_rms: float = 0.2,
    eps: float = 1e-7,
) -> optax.GradientTransformation:
    """Clean-room Muon Optax transform using dict state (pickle-free JSON friendly)."""

    def init_fn(params: Any) -> dict[str, Any]:
        trace = jax.tree_util.tree_map(
            lambda p: jnp.zeros_like(p, dtype=jnp.float32),
            params,
        )
        return {"trace": trace, "count": jnp.zeros((), dtype=jnp.int32)}

    def update_fn(updates: Any, state: dict[str, Any], params: Any = None):
        count = state["count"]
        lr_t = (
            jnp.asarray(learning_rate(count), dtype=jnp.float32)
            if callable(learning_rate)
            else jnp.asarray(learning_rate, dtype=jnp.float32)
        )
        beta_f = jnp.float32(beta)
        one_minus_beta = jnp.float32(1.0 - beta)
        wd_f = jnp.float32(weight_decay)

        def _update_leaf(g: jax.Array, m: jax.Array, p: jax.Array | None):
            gf = g.astype(jnp.float32)
            m_new = beta_f * m + one_minus_beta * gf
            u = (one_minus_beta * gf + beta_f * m_new) if nesterov else m_new
            if u.ndim == 2:
                ortho = newton_schulz5_jax(u, steps=ns_steps, eps=eps)
                scale = jnp.float32(muon_rms_scale(u.shape[0], u.shape[1], consistent_rms))
                step_dir = ortho * scale
            else:
                step_dir = u
            if p is not None and weight_decay != 0.0:
                step_dir = step_dir + wd_f * p.astype(jnp.float32)
            return (-lr_t * step_dir).astype(gf.dtype), m_new

        leaves_g, treedef = jax.tree_util.tree_flatten(updates)
        leaves_m = jax.tree_util.tree_leaves(state["trace"])
        leaves_p = (
            jax.tree_util.tree_leaves(params)
            if params is not None
            else [None] * len(leaves_g)
        )
        new_u_leaves = []
        new_m_leaves = []
        for g, m, p in zip(leaves_g, leaves_m, leaves_p):
            nu, nm = _update_leaf(g, m, p)
            new_u_leaves.append(nu)
            new_m_leaves.append(nm)
        return (
            jax.tree_util.tree_unflatten(treedef, new_u_leaves),
            {
                "trace": jax.tree_util.tree_unflatten(treedef, new_m_leaves),
                "count": count + jnp.int32(1),
            },
        )

    return optax.GradientTransformation(init_fn, update_fn)


def make_jax_lr_schedule(
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    schedule: str = "wsd",
    decay_frac: float = 0.2,
    min_ratio: float | None = None,
    step_offset: int = 0,
) -> Callable[[jax.Array], jax.Array]:
    """Build a JIT-traceable Optax schedule matching ``schedules.compute_lr``."""
    sched = str(schedule).lower()
    if sched not in ("cosine", "wsd"):
        raise ValueError(f"Unknown LR schedule: {schedule!r} (expected 'cosine' or 'wsd')")
    eff_min = (0.1 if sched == "cosine" else 0.0) if min_ratio is None else float(min_ratio)
    base = jnp.float32(base_lr)
    mr = jnp.float32(eff_min)
    warmup_f = jnp.float32(max(1, warmup_steps))
    total_i = int(total_steps)
    warmup_i = int(warmup_steps)
    offset_i = int(step_offset)

    if sched == "cosine":
        span = jnp.float32(max(1, total_i - warmup_i))

        def _cosine(count: jax.Array) -> jax.Array:
            s = jnp.maximum(0, count.astype(jnp.int32) - offset_i)
            sf = s.astype(jnp.float32)
            warm = base * (sf + 1.0) / warmup_f
            progress = jnp.clip((sf - float(warmup_i)) / span, 0.0, 1.0)
            cos_term = 0.5 * (1.0 + jnp.cos(jnp.float32(math.pi) * progress))
            dec = base * (mr + (1.0 - mr) * cos_term)
            return jnp.where((s < warmup_i) & (warmup_i > 0), warm, dec).astype(jnp.float32)

        return _cosine

    available = max(0, total_i - warmup_i)
    decay_steps = min(max(1, int(round(total_i * decay_frac))), available) if (total_i > warmup_i and decay_frac > 0.0) else 0
    decay_start = max(warmup_i, total_i - decay_steps)
    decay_denom = jnp.float32(max(1, decay_steps - 1))

    def _wsd(count: jax.Array) -> jax.Array:
        s = jnp.maximum(0, count.astype(jnp.int32) - offset_i)
        sf = s.astype(jnp.float32)
        warm = base * (sf + 1.0) / warmup_f
        if total_i <= warmup_i:
            post = base * mr
        elif decay_frac <= 0.0:
            post = base
        else:
            progress = jnp.where(
                decay_steps <= 1,
                jnp.float32(1.0),
                jnp.clip((sf - float(decay_start)) / decay_denom, 0.0, 1.0),
            )
            dec = base * (1.0 - progress * (1.0 - mr))
            post = jnp.where(s < decay_start, base, dec)
        return jnp.where((s < warmup_i) & (warmup_i > 0), warm, post).astype(jnp.float32)

    return _wsd


def build_jax_optimizer(
    params: dict[str, jax.Array],
    args: argparse.Namespace,
    lr_schedule_fn: Callable[[jax.Array], jax.Array],
    muon_lr_schedule_fn: Callable[[jax.Array], jax.Array] | None = None,
) -> optax.GradientTransformation:
    """Build partitioned Muon/AdamW optimizer with global norm clipping."""
    opt_name = str(getattr(args, "optimizer", "muon")).lower()
    weight_decay = float(getattr(args, "weight_decay", 0.05))
    muon_wd = float(getattr(args, "muon_wd", 0.0))
    muon_lr_val = float(getattr(args, "muon_lr", 0.0))
    base_lr_val = float(getattr(args, "lr", 4e-4))

    if muon_lr_schedule_fn is None:
        if muon_lr_val > 0.0 and base_lr_val > 0.0:
            ratio = muon_lr_val / base_lr_val
            eff_muon_lr_fn = lambda c: lr_schedule_fn(c) * jnp.float32(ratio)  # noqa: E731
        else:
            eff_muon_lr_fn = lr_schedule_fn
    else:
        eff_muon_lr_fn = muon_lr_schedule_fn

    labels: dict[str, str] = {}
    for name, arr in params.items():
        grp = classify_param_group(name, tuple(arr.shape))
        if opt_name != "muon" and grp == "muon":
            grp = "adamw_decay"
        labels[name] = grp

    transforms: dict[str, optax.GradientTransformation] = {
        "adamw_decay": optax.adamw(
            learning_rate=lr_schedule_fn,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=weight_decay,
        ),
        "adamw_no_decay": optax.adamw(
            learning_rate=lr_schedule_fn,
            b1=0.9,
            b2=0.95,
            eps=1e-8,
            weight_decay=0.0,
        ),
    }
    if opt_name == "muon":
        transforms["muon"] = muon_transform(
            learning_rate=eff_muon_lr_fn,
            beta=0.95,
            nesterov=True,
            ns_steps=5,
            weight_decay=muon_wd,
            consistent_rms=0.2,
        )
    return optax.chain(
        optax.clip_by_global_norm(1.0),
        optax.multi_transform(transforms, labels),
    )


def bucket_seq_len(raw_len: int, bucket_multiple: int, max_seq_len: int) -> int:
    """Pad sequence length up to a static bucket multiple capped at ``max_seq_len``."""
    clamped = min(max_seq_len, max(2, int(raw_len)))
    if bucket_multiple <= 1:
        return clamped
    rounded = ((clamped + bucket_multiple - 1) // bucket_multiple) * bucket_multiple
    return min(max_seq_len, rounded)


def collate_numpy_batch(
    batch_items: list[tuple[Any, Any]],
    pad_id: int,
    fixed_len: int | None = None,
    bucket_multiple: int = 32,
    max_seq_len: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Collate packed ``(ids, prompt_len_or_labels)`` items into padded NumPy arrays."""
    raw_max = max(len(x[0]) for x in batch_items)
    if fixed_len is not None:
        seq_len = int(fixed_len)
    else:
        seq_len = bucket_seq_len(raw_max, bucket_multiple, max_seq_len)

    bsz = len(batch_items)
    inp = np.full((bsz, seq_len), pad_id, dtype=np.int32)
    lbl = np.full((bsz, seq_len), -100, dtype=np.int32)
    mask = np.zeros((bsz, seq_len), dtype=np.int32)
    n_tgt = 0

    for i, (ids_raw, second) in enumerate(batch_items):
        ids = list(ids_raw)[:seq_len]
        slen = len(ids)
        inp[i, :slen] = np.asarray(ids, dtype=np.int32)
        mask[i, :slen] = 1
        if isinstance(second, int):
            plen = min(second, slen)
            lbl[i, plen:slen] = inp[i, plen:slen]
            n_tgt += max(0, slen - plen)
        else:
            sec = list(second)[:slen]
            lbl[i, :slen] = np.asarray(sec, dtype=np.int32)
            n_tgt += sum(1 for v in sec if v != -100)
    return inp, lbl, mask, n_tgt


def compute_group_weight_norms(params: dict[str, jax.Array]) -> dict[str, jax.Array]:
    """Compute L2 norms for embed/lm_head, hidden 2D matrices, and 1D/norm params."""
    emb_sq = jnp.float32(0.0)
    hid_sq = jnp.float32(0.0)
    norm_sq = jnp.float32(0.0)
    for name, arr in params.items():
        sq = jnp.sum(jnp.square(arr.astype(jnp.float32)))
        low = name.lower()
        if "embed" in low or "lm_head" in low:
            emb_sq = emb_sq + sq
        elif arr.ndim == 2 and "norm" not in low and "bias" not in low:
            hid_sq = hid_sq + sq
        else:
            norm_sq = norm_sq + sq
    return {
        "w_embed": jnp.sqrt(emb_sq),
        "w_hidden2d": jnp.sqrt(hid_sq),
        "w_norm1d": jnp.sqrt(norm_sq),
    }


def format_memory_stats() -> str:
    """Format backend peak/limit memory stats when exposed by JAX device."""
    try:
        stats = jax.local_devices()[0].memory_stats()
        if not stats:
            return "mem=n/a"
        peak = stats.get("peak_bytes_in_use")
        limit = stats.get("bytes_limit")
        if peak is not None and limit is not None and limit > 0:
            return f"mem={peak / (1024**3):.2f}/{limit / (1024**3):.2f}GiB"
        if peak is not None:
            return f"mem={peak / (1024**3):.2f}GiB"
    except Exception:
        pass
    return "mem=n/a"


def compute_token_ce_loss_jax(
    params: dict[str, jax.Array],
    cfg: LlamaJaxConfig,
    inp: jax.Array,
    lbl: jax.Array,
    mask: jax.Array,
    sample_weights: jax.Array | None = None,
    ctx_id: int = -1,
    read_id: int = -1,
    ctx_lm_weight: float = 0.0,
) -> jax.Array:
    """Compute prompt-masked FP32 cross-entropy loss with optional ``ctx_lm_weight``."""
    logits = llama_forward(params, cfg, inp, attention_mask=mask)
    shift_logits = logits[:, :-1, :]
    shift_inp = inp[:, 1:]
    shift_lbl = lbl[:, 1:]
    log_probs = jax.nn.log_softmax(shift_logits, axis=-1)
    tok_lp = jnp.take_along_axis(log_probs, shift_inp[..., None], axis=-1)[..., 0]
    ce = -tok_lp
    w = (shift_lbl != -100).astype(jnp.float32)
    if sample_weights is not None:
        w = w * sample_weights.astype(jnp.float32)[:, None]
    if ctx_lm_weight > 0.0 and ctx_id >= 0 and read_id >= 0:
        pos = jnp.arange(inp.shape[1])[None, :]
        has_ctx = jnp.any(inp == ctx_id, axis=1, keepdims=True)
        has_read = jnp.any(inp == read_id, axis=1, keepdims=True)
        ctx_pos = jnp.argmax((inp == ctx_id).astype(jnp.int32), axis=1, keepdims=True)
        read_pos = jnp.argmax((inp == read_id).astype(jnp.int32), axis=1, keepdims=True)
        in_ctx = has_ctx & has_read & (pos > ctx_pos) & (pos < read_pos)
        w = jnp.where(in_ctx[:, 1:], jnp.float32(ctx_lm_weight), w)
    return jnp.sum(ce * w) / jnp.maximum(jnp.sum(w), jnp.float32(1.0))


def _make_per_token_ce_fn(cfg: LlamaJaxConfig):
    @jax.jit
    def _per_tok_ce(params, inp, mask):
        logits = llama_forward(params, cfg, inp, attention_mask=mask)
        log_probs = jax.nn.log_softmax(logits[:, :-1, :], axis=-1)
        tok_lp = jnp.take_along_axis(log_probs, inp[:, 1:, None], axis=-1)[..., 0]
        return -tok_lp

    return _per_tok_ce


def evaluate_jax(
    params: dict[str, jax.Array],
    cfg: LlamaJaxConfig,
    val_samples,
    pad_id: int,
    batch_size: int,
    max_batches: int = 0,
    seed: int = 20261223,
    indices: list[int] | None = None,
    bucket_multiple: int = 32,
    max_seq_len: int = 256,
    _ce_fn=None,
) -> float:
    """Evaluate prompt-masked cross-entropy loss across a validation split."""
    if not val_samples:
        return float("nan")
    ce_fn = _ce_fn or _make_per_token_ce_fn(cfg)
    if indices is None:
        limit = len(val_samples) if max_batches <= 0 else min(len(val_samples), batch_size * max_batches)
        idxs = _val_sample_indices(len(val_samples), limit, seed=seed)
    else:
        idxs = indices

    total_loss = 0.0
    total_tokens = 0
    for start in range(0, len(idxs), max(1, batch_size)):
        batch_ids = idxs[start : start + max(1, batch_size)]
        batch = [val_samples[j] for j in batch_ids]
        inp, lbl, mask, n_tgt = collate_numpy_batch(
            batch, pad_id, fixed_len=None, bucket_multiple=bucket_multiple, max_seq_len=max_seq_len
        )
        if n_tgt == 0:
            continue
        ce = np.asarray(ce_fn(params, jnp.asarray(inp), jnp.asarray(mask)), dtype=np.float32)
        valid = lbl[:, 1:] != -100
        cnt = int(valid.sum())
        if cnt == 0:
            continue
        total_loss += float(ce[valid].sum())
        total_tokens += cnt
    return total_loss / max(1, total_tokens)


def evaluate_by_source(
    params: dict[str, jax.Array],
    cfg: LlamaJaxConfig,
    val_samples,
    pad_id: int,
    batch_size: int,
    per_source_limit: int = 2048,
    seed: int = 20261223,
    bucket_multiple: int = 32,
    max_seq_len: int = 256,
) -> tuple[float, dict[str, float]]:
    """Evaluate uniformly per source group using ``shard_slices`` in ``meta.json``."""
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

    ce_fn = _make_per_token_ce_fn(cfg)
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
        loss = evaluate_jax(
            params,
            cfg,
            val_samples,
            pad_id,
            batch_size,
            indices=chosen,
            bucket_multiple=bucket_multiple,
            max_seq_len=max_seq_len,
            _ce_fn=ce_fn,
        )
        per_source[bucket] = loss
        if math.isfinite(loss):
            w = group_counts[bucket]
            w_sum += loss * w
            w_tot += w
    weighted = (w_sum / w_tot) if w_tot > 0 else float("nan")
    return weighted, per_source


def evaluate_lm_position_buckets(
    params: dict[str, jax.Array],
    cfg: LlamaJaxConfig,
    val_samples,
    pad_id: int,
    batch_size: int,
    max_batches: int = 0,
    seed: int = 20261223,
    bucket_multiple: int = 32,
    max_seq_len: int = 256,
) -> dict[str, float]:
    """Compute LM cross-entropy overall and split into ``0-32``, ``32-64``, ``64-128``, ``128-256``."""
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

    ce_fn = _make_per_token_ce_fn(cfg)
    limit = len(val_samples) if max_batches <= 0 else min(len(val_samples), batch_size * max_batches)
    idxs = _val_sample_indices(len(val_samples), limit, seed=seed)
    for start in range(0, len(idxs), max(1, batch_size)):
        batch_ids = idxs[start : start + max(1, batch_size)]
        batch = [val_samples[j] for j in batch_ids]
        inp, lbl, mask, n_tgt = collate_numpy_batch(
            batch, pad_id, fixed_len=None, bucket_multiple=bucket_multiple, max_seq_len=max_seq_len
        )
        if n_tgt == 0:
            continue
        ce = np.asarray(ce_fn(params, jnp.asarray(inp), jnp.asarray(mask)), dtype=np.float32)
        valid = lbl[:, 1:] != -100
        if not bool(valid.any()):
            continue
        overall_sum += float(ce[valid].sum())
        overall_cnt += int(valid.sum())
        target_pos = np.arange(1, inp.shape[1])[None, :]
        for name, lo, hi in buckets:
            bmask = valid & (target_pos >= lo) & (target_pos < hi)
            bc = int(bmask.sum())
            if bc > 0:
                sums[name] += float(ce[bmask].sum())
                cnts[name] += bc
    result: dict[str, float] = {"overall": overall_sum / max(1, overall_cnt)}
    for name, _, _ in buckets:
        result[name] = (sums[name] / cnts[name]) if cnts[name] > 0 else float("nan")
    return result


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-JAX LlamaForCausalLM trainer for YAIME.")
    p.add_argument("--train-jsonl", type=str, default="")
    p.add_argument("--val-jsonl", type=str, default="")
    p.add_argument("--packed-dir", type=str, default="")
    p.add_argument("--val-packed-dir", type=str, default="")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--preset", choices=sorted(MODEL_PRESETS.keys()), default="small")
    p.add_argument("--vocab-size", type=int, default=16000)
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--muon-lr", type=float, default=0.0, help="Muon peak LR (0 = use --lr)")
    p.add_argument("--muon-wd", type=float, default=0.0, help="Decoupled weight decay for Muon group")
    p.add_argument("--optimizer", choices=("muon", "adamw"), default="muon")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--min-lr-ratio", type=float, default=-1.0, help="<0 uses schedule default (wsd=0.0, cosine=0.1)")
    p.add_argument("--qk-norm", action="store_true", default=False)
    p.add_argument("--bucket-multiple", type=int, default=32)
    p.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float32"), default="auto")
    p.add_argument("--eval-every", type=int, default=500)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--reset-schedule", action="store_true")
    p.add_argument("--resume-cursor", type=int, default=-1)
    p.add_argument("--snapshot-steps", type=str, default="")
    p.add_argument("--init-from", type=str, default="")
    p.add_argument("--expand-layers-zero-init", action="store_true")
    p.add_argument("--sp-model", type=str, default="")
    p.add_argument("--lm-only", action="store_true")
    p.add_argument("--lm-replay-dir", type=str, default="")
    p.add_argument("--lm-replay-every", type=int, default=0)
    p.add_argument("--lm-replay-batch-size", type=int, default=128)
    p.add_argument("--lm-view-replay-dir", type=str, default="")
    p.add_argument("--lm-view-replay-batch-size", type=int, default=512)
    p.add_argument("--lm-val-packed-dir", type=str, default="")
    p.add_argument("--lm-eval-max-batches", type=int, default=0, help="0 = full LM val evaluation")
    p.add_argument("--eval-max-batches", type=int, default=0)
    p.add_argument("--pure-hira-loss-weight", type=float, default=1.0)
    p.add_argument("--ctx-lm-weight", type=float, default=0.0)
    p.add_argument("--length-bucket", action="store_true")
    p.add_argument("--reading-mode", choices=("shared_spm", "char_kana"), default="shared_spm")
    p.add_argument("--add-dummy-prefix", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--tie-embeddings", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--retrain-tokenizer", action="store_true")
    p.add_argument("--reserve-future-special-tokens", action="store_true")
    return p


def _check_tok_sha(meta: dict[str, Any], expected_sha: str, label: str) -> None:
    meta_sha = str(meta.get("tokenizer_sha256") or "")
    if meta_sha and meta_sha != expected_sha:
        raise RuntimeError(f"{label} tokenizer_sha256 mismatch: {meta_sha} != {expected_sha}")


def main() -> None:
    import sentencepiece as spm

    args = build_arg_parser().parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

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
    print(
        f"[tokenizer] vocab_size={vocab_size} bos={sp.bos_id()} eos={sp.eos_id()} unk={sp.unk_id()}",
        flush=True,
    )

    if packed_dir is not None:
        train_samples = MemmapPackedSamples(packed_dir)
        _check_tok_sha(train_samples.meta, tok_sha256, "packed_dir")
        print(f"[data] memmap train={len(train_samples):,} from {packed_dir}", flush=True)
    else:
        assert train_jsonl is not None
        train_samples = load_packed_samples(
            train_jsonl, sp, args.max_seq_len, label_name="train",
            reading_mode=args.reading_mode, lm_only=args.lm_only,
        )
    if len(train_samples) == 0:
        raise RuntimeError("Zero encoded training samples")

    val_packed_dir = Path(args.val_packed_dir) if args.val_packed_dir else None
    val_jsonl = Path(args.val_jsonl) if args.val_jsonl else None
    if val_packed_dir is not None and val_packed_dir.exists():
        val_samples = MemmapPackedSamples(val_packed_dir)
        _check_tok_sha(val_samples.meta, tok_sha256, "val_packed_dir")
    elif val_jsonl is not None and val_jsonl.exists():
        val_samples = load_packed_samples(
            val_jsonl, sp, args.max_seq_len, label_name="val",
            reading_mode=args.reading_mode, lm_only=args.lm_only,
        )
    else:
        val_samples = None

    lm_val_samples = None
    if args.lm_val_packed_dir:
        lv_path = Path(args.lm_val_packed_dir)
        if not lv_path.exists():
            raise FileNotFoundError(f"--lm-val-packed-dir not found: {lv_path}")
        lm_val_samples = MemmapPackedSamples(lv_path)
        _check_tok_sha(lm_val_samples.meta, tok_sha256, "lm_val_packed_dir")

    compute_dtype = resolve_compute_dtype(args.compute_dtype)
    cfg = LlamaJaxConfig.from_preset(
        args.preset,
        vocab_size=vocab_size,
        max_position_embeddings=args.max_seq_len,
        tie_word_embeddings=args.tie_embeddings,
        qk_norm=args.qk_norm,
        bos_token_id=sp.bos_id(),
        eos_token_id=sp.eos_id(),
        pad_token_id=sp.eos_id(),
        compute_dtype=compute_dtype,
    )

    has_any_ckpt = any(
        (out_dir / n).exists()
        for n in ("checkpoint.safetensors", "checkpoint.prev.safetensors")
    )
    if args.resume and not has_any_ckpt:
        raise FileNotFoundError(f"--resume requested but no checkpoint found in {out_dir}")

    if args.init_from and not (args.resume and has_any_ckpt):
        print(f"[init] loading weights from {args.init_from}", flush=True)
        init_params, init_cfg, _ = load_jax_hf_bundle(args.init_from, compute_dtype=compute_dtype)
        if init_cfg.vocab_size != vocab_size:
            raise RuntimeError(f"init-from vocab mismatch: {init_cfg.vocab_size} vs {vocab_size}")
        if args.expand_layers_zero_init and init_cfg.num_hidden_layers < cfg.num_hidden_layers:
            print(
                f"[init] expanding layers {init_cfg.num_hidden_layers} -> "
                f"{cfg.num_hidden_layers} with zero-init residual branches",
                flush=True,
            )
            params = expand_jax_layers_zero_init(init_params, init_cfg, cfg)
        else:
            if (
                init_cfg.hidden_size != cfg.hidden_size
                or init_cfg.num_hidden_layers != cfg.num_hidden_layers
                or init_cfg.qk_norm != cfg.qk_norm
            ):
                raise RuntimeError("init-from architecture mismatch with --preset/--qk-norm")
            params = init_params
    else:
        params = init_llama_params(jax.random.PRNGKey(args.seed), cfg)

    n_params = count_llama_params(params)
    print(
        f"[model] backend={jax.default_backend()} preset={args.preset} params={n_params:,} "
        f"qk_norm={cfg.qk_norm} compute_dtype={compute_dtype} optimizer={args.optimizer} "
        f"schedule={args.schedule}",
        flush=True,
    )

    eff_min_ratio = None if args.min_lr_ratio < 0.0 else float(args.min_lr_ratio)
    peek_meta: dict[str, Any] = {}
    start_step = 0
    best_val_loss = float("inf")
    best_step = 0
    order_seed = args.seed
    cursor = 0
    lm_cursor = 0
    lm_order_seed = args.seed + 1_000_003
    lm_view_cursor = 0
    lm_view_order_seed = args.seed + 2_000_003
    lm_replay_toggle = 0

    def _build_opt(step_offset: int, total_s: int):
        lr_fn = make_jax_lr_schedule(
            total_steps=total_s,
            warmup_steps=args.warmup_steps,
            base_lr=args.lr,
            schedule=args.schedule,
            decay_frac=args.decay_frac,
            min_ratio=eff_min_ratio,
            step_offset=step_offset,
        )
        muon_fn = None
        if args.muon_lr > 0.0:
            muon_fn = make_jax_lr_schedule(
                total_steps=total_s,
                warmup_steps=args.warmup_steps,
                base_lr=args.muon_lr,
                schedule=args.schedule,
                decay_frac=args.decay_frac,
                min_ratio=eff_min_ratio,
                step_offset=step_offset,
            )
        return build_jax_optimizer(params, args, lr_fn, muon_lr_schedule_fn=muon_fn)

    optimizer = _build_opt(step_offset=0, total_s=args.steps)
    opt_state_template = optimizer.init(params)
    opt_state = opt_state_template

    if args.resume and has_any_ckpt:
        params, opt_state, peek_meta, loaded_path = load_jax_checkpoint(
            out_dir, opt_state_template=opt_state_template
        )
        start_step = int(peek_meta.get("step", 0))
        if peek_meta.get("best_val_loss") is not None:
            best_val_loss = float(peek_meta["best_val_loss"])
        best_step = int(peek_meta.get("best_step", 0))
        order_seed = int(peek_meta.get("order_seed", args.seed))
        if peek_meta.get("cursor") is None and args.resume_cursor >= 0:
            cursor = int(args.resume_cursor)
        else:
            cursor = int(peek_meta.get("cursor") or 0)
        lm_cursor = int(peek_meta.get("lm_cursor") or 0)
        lm_order_seed = int(peek_meta.get("lm_order_seed", lm_order_seed))
        lm_view_cursor = int(peek_meta.get("lm_view_cursor") or 0)
        lm_view_order_seed = int(peek_meta.get("lm_view_order_seed", lm_view_order_seed))
        lm_replay_toggle = int(peek_meta.get("lm_replay_toggle") or 0)
        if args.reset_schedule and start_step > 0:
            optimizer = _build_opt(step_offset=start_step, total_s=max(1, args.steps - start_step))
        print(
            f"[resume] loaded {loaded_path} step={start_step} best_val_loss={best_val_loss:.4f} "
            f"best_step={best_step} cursor={cursor}",
            flush=True,
        )

    pad_id = sp.eos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    read_id = sp.piece_to_id("<Y_READ>")

    order = _make_index_permutation(len(train_samples), order_seed)
    cursor = cursor % max(1, len(order))
    rng = random.Random(args.seed + start_step)
    mega_batches: list[list[int]] = []

    lm_replay_samples = None
    lm_order = None
    if not args.lm_only and args.lm_replay_dir and args.lm_replay_every > 0:
        lm_replay_samples = MemmapPackedSamples(Path(args.lm_replay_dir))
        _check_tok_sha(lm_replay_samples.meta, tok_sha256, "lm_replay_dir")
        lm_order = _make_index_permutation(len(lm_replay_samples), lm_order_seed)
        lm_cursor = lm_cursor % max(1, len(lm_order))

    lm_view_replay_samples = None
    lm_view_order = None
    if not args.lm_only and args.lm_view_replay_dir and args.lm_replay_every > 0:
        lm_view_replay_samples = MemmapPackedSamples(Path(args.lm_view_replay_dir))
        _check_tok_sha(lm_view_replay_samples.meta, tok_sha256, "lm_view_replay_dir")
        lm_view_order = _make_index_permutation(len(lm_view_replay_samples), lm_view_order_seed)
        lm_view_cursor = lm_view_cursor % max(1, len(lm_view_order))

    has_any_replay = lm_replay_samples is not None or lm_view_replay_samples is not None

    def _next_idx(kind: str) -> int:
        nonlocal cursor, order, order_seed
        nonlocal lm_cursor, lm_order, lm_order_seed
        nonlocal lm_view_cursor, lm_view_order, lm_view_order_seed
        if kind == "main":
            if cursor >= len(order):
                order_seed += 1
                order = _make_index_permutation(len(order), order_seed)
                cursor = 0
            idx = int(order[cursor])
            cursor += 1
            return idx
        if kind == "lm":
            assert lm_order is not None
            if lm_cursor >= len(lm_order):
                lm_order_seed += 1
                lm_order = _make_index_permutation(len(lm_order), lm_order_seed)
                lm_cursor = 0
            idx = int(lm_order[lm_cursor])
            lm_cursor += 1
            return idx
        assert lm_view_order is not None
        if lm_view_cursor >= len(lm_view_order):
            lm_view_order_seed += 1
            lm_view_order = _make_index_permutation(len(lm_view_order), lm_view_order_seed)
            lm_view_cursor = 0
        idx = int(lm_view_order[lm_view_cursor])
        lm_view_cursor += 1
        return idx

    def _next_batch(kind: str):
        nonlocal mega_batches
        if kind == "lm":
            assert lm_replay_samples is not None
            idxs = [_next_idx("lm") for _ in range(max(1, args.lm_replay_batch_size))]
            items = [lm_replay_samples[i] for i in idxs]
            inp, lbl, mask, _ = collate_numpy_batch(
                items, pad_id, fixed_len=args.max_seq_len,
                bucket_multiple=args.bucket_multiple, max_seq_len=args.max_seq_len,
            )
            return inp, lbl, mask, None
        if kind == "lm_view":
            assert lm_view_replay_samples is not None
            idxs = [_next_idx("lm_view") for _ in range(max(1, args.lm_view_replay_batch_size))]
            items = [lm_view_replay_samples[i] for i in idxs]
            inp, lbl, mask, _ = collate_numpy_batch(
                items, pad_id, fixed_len=None,
                bucket_multiple=args.bucket_multiple, max_seq_len=args.max_seq_len,
            )
            return inp, lbl, mask, None
        if args.length_bucket:
            if not mega_batches:
                mega_size = args.batch_size * 32
                pool = [_next_idx("main") for _ in range(mega_size)]
                pool.sort(key=lambda idx: len(train_samples[idx][0]))
                mega_batches = [
                    pool[i : i + args.batch_size]
                    for i in range(0, len(pool), args.batch_size)
                ]
                rng.shuffle(mega_batches)
            idxs = mega_batches.pop()
        else:
            idxs = [_next_idx("main") for _ in range(args.batch_size)]
        items = [train_samples[i] for i in idxs]
        inp, lbl, mask, _ = collate_numpy_batch(
            items, pad_id, fixed_len=(args.max_seq_len if args.lm_only else None),
            bucket_multiple=args.bucket_multiple, max_seq_len=args.max_seq_len,
        )
        sw = None
        if args.pure_hira_loss_weight < 1.0 and not args.lm_only:
            sw = np.asarray(
                [
                    args.pure_hira_loss_weight if train_samples.is_pure_hira_at(i) else 1.0
                    for i in idxs
                ],
                dtype=np.float32,
            )
        return inp, lbl, mask, sw

    @jax.jit
    def grad_fn_k2k(p, inp, lbl, mask, sw):
        def _loss(params_):
            return compute_token_ce_loss_jax(
                params_, cfg, inp, lbl, mask,
                sample_weights=sw,
                ctx_id=ctx_id,
                read_id=read_id,
                ctx_lm_weight=args.ctx_lm_weight,
            )
        return jax.value_and_grad(_loss)(p)

    @jax.jit
    def grad_fn_lm(p, inp, lbl, mask):
        def _loss(params_):
            return compute_token_ce_loss_jax(
                params_, cfg, inp, lbl, mask,
                sample_weights=None,
                ctx_id=-1,
                read_id=-1,
                ctx_lm_weight=0.0,
            )
        return jax.value_and_grad(_loss)(p)

    @jax.jit
    def apply_grads_fn(p, o_state, grads):
        g_norm = optax.global_norm(grads)
        updates, new_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        wn = compute_group_weight_norms(new_p)
        return new_p, new_state, g_norm, wn

    def _save_state(step_num: int) -> None:
        save_jax_checkpoint_atomic(
            params,
            opt_state,
            {
                "step": int(step_num),
                "best_val_loss": float(best_val_loss) if best_step > 0 else None,
                "best_step": int(best_step),
                "order_seed": int(order_seed),
                "cursor": int(cursor),
                "lm_cursor": int(lm_cursor),
                "lm_order_seed": int(lm_order_seed),
                "lm_view_cursor": int(lm_view_cursor),
                "lm_view_order_seed": int(lm_view_order_seed),
                "lm_replay_toggle": int(lm_replay_toggle),
                "schedule": args.schedule,
                "optimizer": args.optimizer,
                "qk_norm": bool(cfg.qk_norm),
            },
            out_dir,
        )
        save_jax_hf_bundle(
            params, cfg, sp_model_path, out_dir / "latest_hf",
            args.preset, args.reading_mode, args.add_dummy_prefix,
        )

    stop_requested = False

    def _handle_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[signal] received signal {signum}; will save and exit after current step", flush=True)

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
    prev_sigint = signal.signal(signal.SIGINT, _handle_stop)

    snapshot_steps = {
        int(x.strip()) for x in args.snapshot_steps.split(",") if x.strip() and int(x.strip()) > 0
    }
    t0 = time.time()
    k2k_sum, k2k_cnt = 0.0, 0
    lm_sum, lm_cnt = 0.0, 0
    lv_sum, lv_cnt = 0.0, 0
    last_step_done = start_step
    grad_accum = max(1, int(args.grad_accum))

    try:
        for step in range(start_step, args.steps):
            if args.resume and args.reset_schedule and start_step > 0:
                lr_val = compute_lr(
                    step - start_step, max(1, args.steps - start_step), args.warmup_steps,
                    args.lr, schedule=args.schedule, decay_frac=args.decay_frac, min_ratio=eff_min_ratio,
                )
            else:
                lr_val = compute_lr(
                    step, args.steps, args.warmup_steps, args.lr,
                    schedule=args.schedule, decay_frac=args.decay_frac, min_ratio=eff_min_ratio,
                )

            step_kind = "k2k"
            if (
                has_any_replay
                and args.lm_replay_every > 0
                and ((step + 1) % args.lm_replay_every == 0)
            ):
                if lm_replay_samples is not None and lm_view_replay_samples is not None:
                    step_kind = "lm" if (lm_replay_toggle % 2 == 0) else "lm_view"
                    lm_replay_toggle += 1
                elif lm_replay_samples is not None:
                    step_kind = "lm"
                else:
                    step_kind = "lm_view"

            acc_grads = None
            step_loss = 0.0
            for _ in range(grad_accum):
                inp_np, lbl_np, mask_np, sw_np = _next_batch(step_kind)
                inp_j = jnp.asarray(inp_np)
                lbl_j = jnp.asarray(lbl_np)
                mask_j = jnp.asarray(mask_np)
                if step_kind == "k2k" and not args.lm_only:
                    sw_j = (
                        jnp.asarray(sw_np)
                        if sw_np is not None
                        else jnp.ones((inp_np.shape[0],), dtype=jnp.float32)
                    )
                    loss_j, grads = grad_fn_k2k(params, inp_j, lbl_j, mask_j, sw_j)
                else:
                    loss_j, grads = grad_fn_lm(params, inp_j, lbl_j, mask_j)
                step_loss += float(loss_j) / float(grad_accum)
                acc_grads = grads if acc_grads is None else jax.tree_util.tree_map(jnp.add, acc_grads, grads)

            if grad_accum > 1:
                inv = jnp.float32(1.0 / float(grad_accum))
                acc_grads = jax.tree_util.tree_map(lambda g: g * inv, acc_grads)

            params, opt_state, g_norm, w_norms = apply_grads_fn(params, opt_state, acc_grads)
            global_step = step + 1
            last_step_done = global_step

            if step_kind == "lm":
                lm_sum += step_loss
                lm_cnt += 1
            elif step_kind == "lm_view":
                lv_sum += step_loss
                lv_cnt += 1
            else:
                k2k_sum += step_loss
                k2k_cnt += 1

            if global_step % args.log_every == 0 or global_step == args.steps or stop_requested:
                elapsed = time.time() - t0
                gn_s = float(g_norm)
                wn_s = (
                    f"w_embed={float(w_norms['w_embed']):.2f} "
                    f"w_hidden2d={float(w_norms['w_hidden2d']):.2f} "
                    f"w_norm1d={float(w_norms['w_norm1d']):.2f} "
                    f"g_norm={gn_s:.3f}"
                )
                mem_s = format_memory_stats()
                if has_any_replay:
                    ks = f"{k2k_sum / k2k_cnt:.4f}" if k2k_cnt else "n/a"
                    ls = f"{lm_sum / lm_cnt:.4f}" if lm_cnt else "n/a"
                    vs = f"{lv_sum / lv_cnt:.4f}" if lv_cnt else "n/a"
                    print(
                        f"step {global_step}/{args.steps} | k2k_loss={ks} | lm_loss={ls} | "
                        f"lm_view_loss={vs} | lr={lr_val:.2e} | {wn_s} | {mem_s} | elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                else:
                    avg_l = k2k_sum / max(1, k2k_cnt)
                    print(
                        f"step {global_step}/{args.steps} | loss={avg_l:.4f} | lr={lr_val:.2e} | "
                        f"{wn_s} | {mem_s} | elapsed={elapsed:.1f}s",
                        flush=True,
                    )
                k2k_sum = lm_sum = lv_sum = 0.0
                k2k_cnt = lm_cnt = lv_cnt = 0

            if (val_samples or lm_val_samples) and (
                global_step % args.eval_every == 0 or global_step == args.steps
            ):
                if val_samples:
                    has_slices = bool((getattr(val_samples, "meta", None) or {}).get("shard_slices"))
                    if has_slices:
                        val_loss, src_losses = evaluate_by_source(
                            params, cfg, val_samples, pad_id, args.batch_size,
                            bucket_multiple=args.bucket_multiple, max_seq_len=args.max_seq_len,
                        )
                        src_fmt = " | ".join(
                            f"{k}={v:.4f}" if math.isfinite(v) else f"{k}=n/a"
                            for k, v in src_losses.items()
                        )
                        print(f"[eval-src] step={global_step} | {src_fmt}", flush=True)
                        print(
                            f"[eval] step={global_step} | val_loss={val_loss:.4f} | "
                            f"ppl={math.exp(min(val_loss, 20.0)):.2f} (weighted)",
                            flush=True,
                        )
                    else:
                        val_loss = evaluate_jax(
                            params, cfg, val_samples, pad_id, args.batch_size,
                            max_batches=args.eval_max_batches,
                            bucket_multiple=args.bucket_multiple, max_seq_len=args.max_seq_len,
                        )
                        print(
                            f"[eval] step={global_step} | val_loss={val_loss:.4f} | "
                            f"ppl={math.exp(min(val_loss, 20.0)):.2f}",
                            flush=True,
                        )
                    if math.isfinite(val_loss) and val_loss < best_val_loss:
                        best_val_loss = val_loss
                        best_step = global_step
                        save_jax_hf_bundle(
                            params, cfg, sp_model_path, out_dir / "best_hf",
                            args.preset, args.reading_mode, args.add_dummy_prefix,
                        )
                if lm_val_samples:
                    lm_b = evaluate_lm_position_buckets(
                        params, cfg, lm_val_samples, pad_id, max(1, args.lm_replay_batch_size),
                        max_batches=args.lm_eval_max_batches,
                        bucket_multiple=args.bucket_multiple, max_seq_len=args.max_seq_len,
                    )
                    b_fmt = " | ".join(
                        f"{k}={v:.4f}(ppl={math.exp(min(v, 20.0)):.2f})" if math.isfinite(v) else f"{k}=n/a"
                        for k, v in lm_b.items()
                    )
                    print(f"[eval-lm] step={global_step} | {b_fmt}", flush=True)

            if global_step % args.save_every == 0 or global_step == args.steps or stop_requested:
                _save_state(global_step)
                print(f"[ckpt] saved step={global_step} -> {out_dir}", flush=True)

            if global_step in snapshot_steps:
                snap_dir = out_dir / f"step_{global_step}_hf"
                save_jax_hf_bundle(
                    params, cfg, sp_model_path, snap_dir,
                    args.preset, args.reading_mode, args.add_dummy_prefix,
                )
                print(f"[snapshot] saved step={global_step} -> {snap_dir}", flush=True)

            if stop_requested:
                break
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    if not stop_requested:
        final_dir = out_dir / "final"
        save_jax_hf_bundle(
            params, cfg, sp_model_path, final_dir,
            args.preset, args.reading_mode, args.add_dummy_prefix,
        )
        run_meta = {
            "framework": "jax",
            "args": vars(args),
            "params": n_params,
            "vocab_size": vocab_size,
            "tokenizer_sha256": tok_sha256,
            "train_samples": len(train_samples),
            "val_samples": len(val_samples) if val_samples is not None else 0,
            "best_val_loss": best_val_loss if best_step > 0 else None,
            "best_step": best_step,
            "last_step": last_step_done,
            "elapsed_sec": round(time.time() - t0, 2),
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        (out_dir / "run_metadata.json").write_text(
            json.dumps(run_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[done] exported final HF bundle -> {final_dir} (best_step={best_step})", flush=True)
    else:
        print(f"[stopped] graceful exit at step={last_step_done}", flush=True)


if __name__ == "__main__":
    main()
