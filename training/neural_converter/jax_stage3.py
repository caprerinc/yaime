#!/usr/bin/env python3
"""Clean-room pure-JAX Stage-3 fused discriminative trainer for YAIME.

Supports ``fused_margin``, ``mwer``, and ``k2k_only`` modes over candidate pools
with exact FP32 ``log_softmax`` scoring, ``lm_skip_margin``, per-candidate readings,
optional ``<Y_HIST>`` prefixes, mandatory MLE/LM anchors, WSD/cosine schedules,
optional decay-phase KL annealing, and an unconditional full-dev KL-drift early
stopping guard.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import shutil
import signal
import sys
import time
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax

try:
    from .jax_export import (
        load_jax_hf_bundle,
        save_jax_checkpoint_atomic,
        save_jax_hf_bundle,
    )
    from .jax_model import LlamaJaxConfig, llama_forward
    from .jax_train import (
        bucket_seq_len,
        build_jax_optimizer,
        collate_numpy_batch,
        compute_group_weight_norms,
        compute_token_ce_loss_jax,
        format_memory_stats,
        make_jax_lr_schedule,
        resolve_compute_dtype,
    )
    from .schedules import compute_lr, decay_phase_anneal
    from .train_converter import MemmapPackedSamples
    from .train_stage3_fused import (
        _encode_k2k_candidate,
        _encode_lm_candidate,
        _format_dev_eval_log,
        _validate_stage3_anchors,
        compute_lattice_penalty_nats,
        effective_fusion_beta,
        load_pools,
    )
except ImportError:
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from jax_export import (
        load_jax_hf_bundle,
        save_jax_checkpoint_atomic,
        save_jax_hf_bundle,
    )
    from jax_model import LlamaJaxConfig, llama_forward
    from jax_train import (
        bucket_seq_len,
        build_jax_optimizer,
        collate_numpy_batch,
        compute_group_weight_norms,
        compute_token_ce_loss_jax,
        format_memory_stats,
        make_jax_lr_schedule,
        resolve_compute_dtype,
    )
    from schedules import compute_lr, decay_phase_anneal
    from train_converter import MemmapPackedSamples
    from train_stage3_fused import (
        _encode_k2k_candidate,
        _encode_lm_candidate,
        _format_dev_eval_log,
        _validate_stage3_anchors,
        compute_lattice_penalty_nats,
        effective_fusion_beta,
        load_pools,
    )


def compute_jax_stage3_disc_loss(
    s_k: jax.Array,
    s_l: jax.Array,
    lat_pen: jax.Array,
    gold_idx: int,
    neg_mask: jax.Array,
    ref_scores: jax.Array | None = None,
    is_easy: bool = False,
    mode: str = "fused_margin",
    beta: float = 1.0,
    gamma: float = 1.0,
    margin: float = 1.0,
    margin_cap: float = 4.0,
    k2k_aux_weight: float = 0.25,
    kl_weight: float = 0.1,
    mwer_temp: float = 2.5,
) -> tuple[jax.Array, dict[str, jax.Array]]:
    """Compute Stage-3 discriminative loss and diagnostics in FP32 for one pool."""
    sk = jnp.asarray(s_k, dtype=jnp.float32)
    sl = jnp.asarray(s_l, dtype=jnp.float32)
    lp = jnp.asarray(lat_pen, dtype=jnp.float32)
    nm = jnp.asarray(neg_mask, dtype=jnp.bool_)
    zero = jnp.float32(0.0)
    n_cands = sk.shape[0]
    has_neg = jnp.any(nm)
    has_neg_f = has_neg.astype(jnp.float32)

    s_k_g = sk[gold_idx]
    s_k_neg_masked = jnp.where(nm, sk, jnp.float32(-1e9))
    k2k_margin = jax.lax.stop_gradient(s_k_g - jnp.max(s_k_neg_masked))
    k2k_active = (k2k_margin < jnp.float32(margin_cap)).astype(jnp.float32) * has_neg_f
    k2k_lse = jax.scipy.special.logsumexp(jnp.where(nm, sk + jnp.float32(margin), jnp.float32(-1e9)))
    l_k2k = jax.nn.softplus(k2k_lse - s_k_g) * k2k_active

    if mode == "k2k_only":
        return l_k2k, {
            "active": k2k_active,
            "top2_margin": k2k_margin * has_neg_f,
            "l_main": l_k2k,
            "l_k2k": l_k2k,
            "l_kl": zero,
        }

    s = sk + jnp.float32(beta) * sl - jnp.float32(gamma) * lp
    s_g = s[gold_idx]
    s_neg_masked = jnp.where(nm, s, jnp.float32(-1e9))
    fused_margin = jax.lax.stop_gradient(s_g - jnp.max(s_neg_masked))
    active = (fused_margin < jnp.float32(margin_cap)).astype(jnp.float32) * has_neg_f
    valid_mask = nm.at[gold_idx].set(True)

    if mode == "fused_margin":
        fused_lse = jax.scipy.special.logsumexp(
            jnp.where(nm, s + jnp.float32(margin), jnp.float32(-1e9))
        )
        l_main = jax.nn.softplus(fused_lse - s_g) * active
    elif mode == "mwer":
        s_valid = jnp.where(valid_mask, s / jnp.float32(mwer_temp), jnp.float32(-1e9))
        probs = jax.nn.softmax(s_valid, axis=0)
        err = jnp.where(jnp.arange(n_cands) == gold_idx, zero, jnp.float32(1.0))
        err = err * valid_mask.astype(jnp.float32)
        l_main = jnp.sum(probs * err) * has_neg_f
    else:
        raise ValueError(f"Unknown Stage-3 mode: {mode!r}")

    l_kl = zero
    if is_easy and ref_scores is not None and kl_weight > 0.0:
        ref_v = jax.lax.stop_gradient(jnp.asarray(ref_scores, dtype=jnp.float32))
        ref_masked = jnp.where(valid_mask, ref_v, jnp.float32(-1e9))
        s_masked = jnp.where(valid_mask, s, jnp.float32(-1e9))
        p_ref = jnp.where(valid_mask, jax.nn.softmax(ref_masked, axis=0), zero)
        log_p_ref = jax.nn.log_softmax(ref_masked, axis=0)
        log_p_s = jax.nn.log_softmax(s_masked, axis=0)
        l_kl = jnp.sum(jnp.where(valid_mask, p_ref * (log_p_ref - log_p_s), zero)) * has_neg_f

    total = l_main + jnp.float32(k2k_aux_weight) * l_k2k + jnp.float32(kl_weight) * l_kl
    return total, {
        "active": active,
        "top2_margin": fused_margin * has_neg_f,
        "l_main": l_main,
        "l_k2k": l_k2k,
        "l_kl": l_kl,
    }


def should_stop_kl_drift(
    kl_history: list[float],
    max_kl_drift: float,
    patience: int,
) -> bool:
    """Return True when the last ``patience`` dev KL-drift values exceed ``max_kl_drift``."""
    if max_kl_drift <= 0.0 or patience <= 0 or len(kl_history) < patience:
        return False
    return all((not math.isfinite(v)) or (v > max_kl_drift) for v in kl_history[-patience:])


def _softmax_list(values: list[float]) -> list[float]:
    if not values:
        return []
    m = max(values)
    exps = [math.exp(v - m) for v in values]
    z = sum(exps)
    return [e / z for e in exps] if z > 0.0 else [1.0 / len(values)] * len(values)


def mean_kl_divergence(
    ref_dists: list[list[float]],
    cur_dists: list[list[float]],
    eps: float = 1e-12,
) -> float:
    """Compute mean ``KL(p_ref || p_cur)`` across aligned pool distributions."""
    if not ref_dists or len(ref_dists) != len(cur_dists):
        return float("nan")
    total = 0.0
    for pr, pc in zip(ref_dists, cur_dists):
        if len(pr) != len(pc):
            return float("nan")
        s = 0.0
        for p, q in zip(pr, pc):
            if p > 0.0:
                s += p * (math.log(max(p, eps)) - math.log(max(q, eps)))
        total += s
    return total / float(len(ref_dists))


def load_pools_with_hist(pool_jsonl: Path, max_pools: int = 0) -> list[dict[str, Any]]:
    """Reuse ``train_stage3_fused.load_pools`` and preserve optional ``hist``/``hist_corr``."""
    rows = load_pools(pool_jsonl, max_pools=max_pools)
    hist_extras: list[tuple[Any, Any]] = []
    with pool_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            cands_in = obj.get("candidates") or []
            gold = str(obj.get("gold", ""))
            if not gold or len(cands_in) < 2:
                continue
            gold_idx = next((i for i, c in enumerate(cands_in) if c.get("surface") == gold), -1)
            if gold_idx < 0:
                continue
            has_real_neg = any(
                i != gold_idx and not bool(c.get("same_lexeme", False))
                for i, c in enumerate(cands_in)
            )
            if not has_real_neg:
                continue
            hist_extras.append((obj.get("hist"), obj.get("hist_corr")))
            if max_pools > 0 and len(hist_extras) >= max_pools:
                break
    if len(hist_extras) == len(rows):
        for row, (hist, hist_corr) in zip(rows, hist_extras):
            if hist is not None:
                row["hist"] = hist
            if hist_corr is not None:
                row["hist_corr"] = hist_corr
    return rows


def _pack_encoded_candidates(
    encoded: list[tuple[list[int], int]],
    pad_id: int,
    bucket_multiple: int,
    max_seq_len: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    raw_max = max(len(ids) for ids, _ in encoded)
    seq_len = bucket_seq_len(raw_max, bucket_multiple, max_seq_len)
    n = len(encoded)
    inp = np.full((n, seq_len), pad_id, dtype=np.int32)
    mask = np.zeros((n, seq_len), dtype=np.int32)
    plens = np.zeros((n,), dtype=np.int32)
    lens = np.zeros((n,), dtype=np.int32)
    for i, (ids, plen) in enumerate(encoded):
        slen = min(len(ids), seq_len)
        inp[i, :slen] = np.asarray(ids[:slen], dtype=np.int32)
        mask[i, :slen] = 1
        plens[i] = min(plen, slen)
        lens[i] = slen
    return inp, mask, plens, lens


def score_encoded_batch_jax(
    params: dict[str, jax.Array],
    cfg: LlamaJaxConfig,
    inp: jax.Array,
    mask: jax.Array,
    plens: jax.Array,
    lens: jax.Array,
) -> jax.Array:
    """Vectorized exact FP32 ``log_softmax`` sum over target span tokens."""
    logits = llama_forward(params, cfg, inp, attention_mask=mask)
    shift_logits = logits[:, :-1, :]
    shift_tgt = inp[:, 1:]
    log_probs = jax.nn.log_softmax(shift_logits, axis=-1)
    tok_lp = jnp.take_along_axis(log_probs, shift_tgt[..., None], axis=-1)[..., 0]
    pos = jnp.arange(shift_tgt.shape[1])[None, :]
    starts = jnp.maximum(0, plens - 1)[:, None]
    ends = jnp.maximum(starts[:, 0], lens - 1)[:, None]
    span_mask = ((pos >= starts) & (pos < ends)).astype(jnp.float32)
    return jnp.sum(tok_lp * span_mask, axis=1)


def _encode_pool_batch(
    sp,
    pool_rows: list[dict[str, Any]],
    reading_mode: str,
    max_seq_len: int,
    need_lm: bool,
):
    all_k2k: list[tuple[list[int], int]] = []
    all_lm: list[tuple[list[int], int]] = []
    slices: list[tuple[int, int] | None] = []
    for row in pool_rows:
        ctx = row["ctx"]
        reading = row["reading"]
        hist = row.get("hist")
        hist_corr = row.get("hist_corr")
        k2k_enc: list[tuple[list[int], int]] = []
        lm_enc: list[tuple[list[int], int]] = []
        ok = True
        for c_obj in row["candidates"]:
            c = str(c_obj["surface"])
            cand_reading = str(c_obj.get("reading") or reading)
            ek = _encode_k2k_candidate(
                sp, ctx, cand_reading, c, max_seq_len,
                reading_mode=reading_mode, hist=hist, hist_corr=hist_corr,
            )
            el = (
                _encode_lm_candidate(
                    sp, ctx, c, max_seq_len,
                    hist=hist, hist_corr=hist_corr, reading_mode=reading_mode,
                )
                if need_lm
                else ([1, 2], 1)
            )
            if ek is None or el is None:
                ok = False
                break
            k2k_enc.append(ek)
            lm_enc.append(el)
        if not ok or not k2k_enc:
            slices.append(None)
            continue
        start = len(all_k2k)
        all_k2k.extend(k2k_enc)
        if need_lm:
            all_lm.extend(lm_enc)
        slices.append((start, start + len(k2k_enc)))
    return all_k2k, all_lm, slices


def evaluate_stage3_dev_pools_jax(
    params: dict[str, jax.Array],
    cfg: LlamaJaxConfig,
    sp,
    dev_pools: list[dict[str, Any]],
    beta: float,
    gamma: float,
    reading_mode: str = "char_kana",
    max_seq_len: int = 256,
    batch_pools: int = 32,
    lm_skip_margin: float = 2.5,
    short_reading_beta_min: float = 1.0,
    bucket_multiple: int = 32,
    _score_fn=None,
) -> tuple[dict[str, float], list[list[float]]]:
    """Evaluate all dev pools and return ``(metrics_dict, fused_softmax_dists)``."""
    if not dev_pools:
        return {}, []
    score_fn = _score_fn or jax.jit(
        lambda p, inp, mask, plens, lens: score_encoded_batch_jax(p, cfg, inp, mask, plens, lens)
    )
    pad_id = sp.eos_id()
    n = 0
    base_ok = k2k_ok = fused_ok = runtime_ok = lm_skipped = fixed = broke = 0
    margin_sum = 0.0
    margin_cnt = 0
    dists: list[list[float]] = []

    for start in range(0, len(dev_pools), max(1, batch_pools)):
        chunk = dev_pools[start : start + max(1, batch_pools)]
        all_k2k, all_lm, slices = _encode_pool_batch(sp, chunk, reading_mode, max_seq_len, need_lm=True)
        if not all_k2k:
            continue
        k_inp, k_mask, k_plens, k_lens = _pack_encoded_candidates(all_k2k, pad_id, bucket_multiple, max_seq_len)
        l_inp, l_mask, l_plens, l_lens = _pack_encoded_candidates(all_lm, pad_id, bucket_multiple, max_seq_len)
        flat_k = np.asarray(
            score_fn(params, jnp.asarray(k_inp), jnp.asarray(k_mask), jnp.asarray(k_plens), jnp.asarray(k_lens)),
            dtype=np.float32,
        )
        flat_l = np.asarray(
            score_fn(params, jnp.asarray(l_inp), jnp.asarray(l_mask), jnp.asarray(l_plens), jnp.asarray(l_lens)),
            dtype=np.float32,
        )

        for row, sl in zip(chunk, slices):
            if sl is None:
                continue
            a, b = sl
            sk_list = [float(x) for x in flat_k[a:b].tolist()]
            sl_list = [float(x) for x in flat_l[a:b].tolist()]
            cands = row["candidates"]
            has_ctx = bool(row["ctx"].strip())
            eff_beta = effective_fusion_beta(beta, row["ctx"], row["reading"], short_reading_beta_min)
            has_multi_reading = any(
                str(c.get("reading") or row["reading"]) != row["reading"] for c in cands
            )
            lat_list = [
                compute_lattice_penalty_nats(int(c.get("lattice_cost", 0)), row["base_cost"], has_ctx)
                for c in cands
            ]
            k2k_lat_list = [sk_list[i] - float(gamma) * lat_list[i] for i in range(len(cands))]
            fused_list = [
                sk_list[i] + float(eff_beta) * sl_list[i] - float(gamma) * lat_list[i]
                for i in range(len(cands))
            ]
            dists.append(_softmax_list(fused_list))

            gold_idx = row["gold_idx"]
            base_idx = next((i for i, c in enumerate(cands) if c.get("source") == "base_path"), 0)
            k2k_pred = max(range(len(cands)), key=lambda i: sk_list[i])
            k2k_lat_sorted = sorted(k2k_lat_list, reverse=True)
            k2k_lat_margin = (k2k_lat_sorted[0] - k2k_lat_sorted[1]) if len(k2k_lat_sorted) >= 2 else None
            skip_lm = (
                eff_beta > 0.0
                and lm_skip_margin > 0.0
                and (not has_multi_reading)
                and k2k_lat_margin is not None
                and k2k_lat_margin >= lm_skip_margin
            )
            fused_pred = max(range(len(cands)), key=lambda i: fused_list[i])
            runtime_pred = max(range(len(cands)), key=lambda i: k2k_lat_list[i]) if skip_lm else fused_pred

            b_hit = base_idx == gold_idx
            n += 1
            base_ok += int(b_hit)
            k2k_ok += int(k2k_pred == gold_idx)
            fused_ok += int(fused_pred == gold_idx)
            runtime_ok += int(runtime_pred == gold_idx)
            lm_skipped += int(skip_lm)
            if (not b_hit) and runtime_pred == gold_idx:
                fixed += 1
            elif b_hit and runtime_pred != gold_idx:
                broke += 1

            neg_scores = [
                fused_list[i]
                for i, c in enumerate(cands)
                if i != gold_idx and not bool(c.get("same_lexeme", False))
            ]
            if neg_scores:
                margin_sum += fused_list[gold_idx] - max(neg_scores)
                margin_cnt += 1

    if n == 0:
        return {"n": 0.0}, dists
    return {
        "n": float(n),
        "baseline_acc": base_ok / float(n),
        "k2k_acc": k2k_ok / float(n),
        "fused_acc": fused_ok / float(n),
        "runtime_acc": runtime_ok / float(n),
        "lm_skip_frac": lm_skipped / float(n),
        "fixed": float(fixed),
        "broke": float(broke),
        "harm_rate": (broke / float(fixed)) if fixed > 0 else (float(broke) if broke > 0 else 0.0),
        "mean_top2_margin": (margin_sum / float(margin_cnt)) if margin_cnt > 0 else 0.0,
    }, dists


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Pure-JAX Stage-3 fused discriminative trainer.")
    p.add_argument("--mode", choices=("fused_margin", "mwer", "k2k_only"), default="fused_margin")
    p.add_argument("--pool-jsonl", required=True)
    p.add_argument("--dev-pool-jsonl", type=str, default="")
    p.add_argument("--dev-max-pools", type=int, default=0, help="0 = full dev pools for KL-drift guard")
    p.add_argument("--init-from", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--mle-packed-dir", type=str, default="")
    p.add_argument("--lm-packed-dir", type=str, default="")
    p.add_argument("--allow-no-anchors", action="store_true")
    p.add_argument("--reading-mode", choices=("shared_spm", "char_kana"), default="char_kana")
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--short-reading-beta-min", type=float, default=1.0)
    p.add_argument("--lm-skip-margin", type=float, default=2.5)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--margin-cap", type=float, default=4.0)
    p.add_argument("--k2k-aux-weight", type=float, default=0.25)
    p.add_argument("--disc-weight", type=float, default=0.5)
    p.add_argument("--kl-weight", type=float, default=0.1)
    p.add_argument("--anneal-kl-floor", type=float, default=-1.0, help=">=0 anneals kl_weight down across WSD decay phase")
    p.add_argument("--max-kl-drift", type=float, default=0.25, help="Unconditional full-dev KL(p_ref||p_cur) guard (0 disables)")
    p.add_argument("--kl-drift-patience", type=int, default=2)
    p.add_argument("--mwer-temp", type=float, default=2.5)
    p.add_argument("--lm-anchor-every", type=int, default=5)
    p.add_argument("--lm-anchor-batch-size", type=int, default=64)
    p.add_argument("--ctx-lm-weight", type=float, default=0.3)
    p.add_argument("--optimizer", choices=("adamw", "muon"), default="adamw")
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--muon-lr", type=float, default=0.0)
    p.add_argument("--muon-wd", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--schedule", choices=("wsd", "cosine"), default="wsd")
    p.add_argument("--decay-frac", type=float, default=0.2)
    p.add_argument("--min-lr-ratio", type=float, default=-1.0)
    p.add_argument("--compute-dtype", choices=("auto", "bfloat16", "float32"), default="auto")
    p.add_argument("--bucket-multiple", type=int, default=32)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--mle-batch-size", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=4000)
    p.add_argument("--max-pools", type=int, default=0)
    p.add_argument("--seed", type=int, default=42)
    return p


def main() -> None:
    import sentencepiece as spm

    args = build_arg_parser().parse_args()
    _validate_stage3_anchors(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    init_dir = Path(args.init_from)
    sp_path = out_dir / "sp.model"
    if not sp_path.exists():
        shutil.copy2(init_dir / "sp.model", sp_path)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    pools = load_pools_with_hist(Path(args.pool_jsonl), max_pools=args.max_pools)
    if not pools:
        raise RuntimeError("No usable pools found in --pool-jsonl")
    dev_pools = (
        load_pools_with_hist(Path(args.dev_pool_jsonl), max_pools=args.dev_max_pools)
        if args.dev_pool_jsonl
        else []
    )
    print(
        f"[stage3-jax] mode={args.mode} pools={len(pools):,} dev_pools={len(dev_pools):,}",
        flush=True,
    )

    mle_samples = MemmapPackedSamples(Path(args.mle_packed_dir)) if args.mle_packed_dir else None
    lm_samples = MemmapPackedSamples(Path(args.lm_packed_dir)) if args.lm_packed_dir else None

    compute_dtype = resolve_compute_dtype(args.compute_dtype)
    params, cfg, ymeta = load_jax_hf_bundle(init_dir, compute_dtype=compute_dtype)
    preset = str(ymeta.get("preset", "large"))
    add_dummy_prefix = bool(ymeta.get("add_dummy_prefix", False))

    eff_min_ratio = None if args.min_lr_ratio < 0.0 else float(args.min_lr_ratio)
    lr_fn = make_jax_lr_schedule(
        total_steps=args.steps,
        warmup_steps=args.warmup_steps,
        base_lr=args.lr,
        schedule=args.schedule,
        decay_frac=args.decay_frac,
        min_ratio=eff_min_ratio,
    )
    muon_fn = (
        make_jax_lr_schedule(
            total_steps=args.steps,
            warmup_steps=args.warmup_steps,
            base_lr=args.muon_lr,
            schedule=args.schedule,
            decay_frac=args.decay_frac,
            min_ratio=eff_min_ratio,
        )
        if args.muon_lr > 0.0
        else None
    )
    optimizer = build_jax_optimizer(params, args, lr_fn, muon_lr_schedule_fn=muon_fn)
    opt_state = optimizer.init(params)

    pad_id = sp.eos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    read_id = sp.piece_to_id("<Y_READ>")
    eff_eval_every = args.eval_every if args.eval_every > 0 else args.save_every

    @jax.jit
    def score_fn(p, inp, mask, plens, lens):
        return score_encoded_batch_jax(p, cfg, inp, mask, plens, lens)

    @jax.jit
    def mle_grad_fn(p, inp, lbl, mask):
        return jax.value_and_grad(
            lambda p_: compute_token_ce_loss_jax(
                p_, cfg, inp, lbl, mask,
                ctx_id=ctx_id, read_id=read_id, ctx_lm_weight=args.ctx_lm_weight,
            )
        )(p)

    @jax.jit
    def lm_grad_fn(p, inp, lbl, mask):
        return jax.value_and_grad(
            lambda p_: compute_token_ce_loss_jax(
                p_, cfg, inp, lbl, mask,
                ctx_id=-1, read_id=-1, ctx_lm_weight=0.0,
            )
        )(p)

    @jax.jit
    def apply_grads_fn(p, o_state, grads):
        g_norm = optax.global_norm(grads)
        updates, new_state = optimizer.update(grads, o_state, p)
        new_p = optax.apply_updates(p, updates)
        wn = compute_group_weight_norms(new_p)
        return new_p, new_state, g_norm, wn

    ref_dev_dists: list[list[float]] = []
    if dev_pools:
        init_stats, ref_dev_dists = evaluate_stage3_dev_pools_jax(
            params, cfg, sp, dev_pools,
            beta=args.beta, gamma=args.gamma,
            reading_mode=args.reading_mode, max_seq_len=args.max_seq_len,
            lm_skip_margin=args.lm_skip_margin,
            short_reading_beta_min=args.short_reading_beta_min,
            bucket_multiple=args.bucket_multiple, _score_fn=score_fn,
        )
        print(_format_dev_eval_log(0, init_stats) + " | kl_drift=0.0000", flush=True)

    stop_requested = False

    def _handle_stop(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[signal] received signal {signum}; saving and exiting after step", flush=True)

    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)
    prev_sigint = signal.signal(signal.SIGINT, _handle_stop)

    kl_history: list[float] = []
    best_key: tuple[float, float, float] | None = None
    best_step = 0
    t0 = time.time()
    loss_sum = margin_sum = active_sum = 0.0
    n_seen = 0
    last_step_done = 0

    try:
        for step in range(args.steps):
            lr_val = compute_lr(
                step, args.steps, args.warmup_steps, args.lr,
                schedule=args.schedule, decay_frac=args.decay_frac, min_ratio=eff_min_ratio,
            )
            eff_kl_weight = (
                decay_phase_anneal(step, args.steps, args.decay_frac, args.kl_weight, args.anneal_kl_floor)
                if args.anneal_kl_floor >= 0.0
                else float(args.kl_weight)
            )
            step_rows = [pools[rng.randrange(len(pools))] for _ in range(args.batch_size)]
            need_lm = args.mode != "k2k_only"
            all_k2k, all_lm, slices = _encode_pool_batch(
                sp, step_rows, args.reading_mode, args.max_seq_len, need_lm=need_lm
            )

            meta_entries = []
            if all_k2k:
                for row, sl in zip(step_rows, slices):
                    if sl is None:
                        continue
                    cands = row["candidates"]
                    has_ctx = bool(row["ctx"].strip())
                    lat_vals = [
                        compute_lattice_penalty_nats(int(c.get("lattice_cost", 0)), row["base_cost"], has_ctx)
                        for c in cands
                    ]
                    neg_vals = [
                        i != row["gold_idx"] and not bool(c.get("same_lexeme", False))
                        for i, c in enumerate(cands)
                    ]
                    if not any(neg_vals):
                        continue
                    eff_beta = effective_fusion_beta(
                        args.beta, row["ctx"], row["reading"], args.short_reading_beta_min
                    )
                    has_multi_reading = any(
                        str(c.get("reading") or row["reading"]) != row["reading"] for c in cands
                    )
                    ref_arr = None
                    if all(
                        isinstance(c.get("s_k2k"), (int, float))
                        and isinstance(c.get("s_lm"), (int, float))
                        for c in cands
                    ):
                        ref_arr = jnp.asarray(
                            [
                                float(c["s_k2k"]) + eff_beta * float(c["s_lm"]) - args.gamma * lat_vals[i]
                                for i, c in enumerate(cands)
                            ],
                            dtype=jnp.float32,
                        )
                    meta_entries.append(
                        (
                            sl,
                            row["gold_idx"],
                            jnp.asarray(lat_vals, dtype=jnp.float32),
                            jnp.asarray(neg_vals, dtype=jnp.bool_),
                            ref_arr,
                            bool(row["is_easy"]),
                            eff_beta,
                            has_multi_reading,
                        )
                    )

            acc_grads = None
            step_loss = 0.0
            valid_in_step = len(meta_entries)

            if meta_entries:
                k_inp, k_mask, k_plens, k_lens = _pack_encoded_candidates(
                    all_k2k, pad_id, args.bucket_multiple, args.max_seq_len
                )
                k_inp_j, k_mask_j = jnp.asarray(k_inp), jnp.asarray(k_mask)
                k_pl_j, k_ln_j = jnp.asarray(k_plens), jnp.asarray(k_lens)
                if need_lm:
                    l_inp, l_mask, l_plens, l_lens = _pack_encoded_candidates(
                        all_lm, pad_id, args.bucket_multiple, args.max_seq_len
                    )
                    l_inp_j, l_mask_j = jnp.asarray(l_inp), jnp.asarray(l_mask)
                    l_pl_j, l_ln_j = jnp.asarray(l_plens), jnp.asarray(l_lens)
                else:
                    l_inp_j = l_mask_j = l_pl_j = l_ln_j = None

                # Precompute skip-LM mode decisions cleanly from detached K2K scores.
                sk_det = np.asarray(score_fn(params, k_inp_j, k_mask_j, k_pl_j, k_ln_j), dtype=np.float32)
                resolved_modes: list[str] = []
                for (a, b), _g, lat_arr, _neg, _ref, _easy, _eb, has_mr in meta_entries:
                    pool_mode = args.mode
                    if need_lm and args.lm_skip_margin > 0.0 and (not has_mr) and (b - a) >= 2:
                        kl = sk_det[a:b] - float(args.gamma) * np.asarray(lat_arr, dtype=np.float32)
                        top2 = np.sort(kl)[-2:]
                        if float(top2[1] - top2[0]) >= args.lm_skip_margin:
                            pool_mode = "k2k_only"
                    resolved_modes.append(pool_mode)

                def _disc_loss(p_):
                    flat_k = score_encoded_batch_jax(p_, cfg, k_inp_j, k_mask_j, k_pl_j, k_ln_j)
                    flat_l = (
                        score_encoded_batch_jax(p_, cfg, l_inp_j, l_mask_j, l_pl_j, l_ln_j)
                        if need_lm
                        else jnp.zeros_like(flat_k)
                    )
                    total_b = jnp.float32(0.0)
                    m_sum = jnp.float32(0.0)
                    a_sum = jnp.float32(0.0)
                    for entry, pool_mode in zip(meta_entries, resolved_modes):
                        (a, b), g_idx, lat_arr, neg_arr, ref_arr, is_easy, eb, _mr = entry
                        ploss, stats = compute_jax_stage3_disc_loss(
                            flat_k[a:b], flat_l[a:b], lat_arr, g_idx, neg_arr,
                            ref_scores=ref_arr, is_easy=is_easy, mode=pool_mode,
                            beta=eb, gamma=args.gamma, margin=args.margin,
                            margin_cap=args.margin_cap, k2k_aux_weight=args.k2k_aux_weight,
                            kl_weight=eff_kl_weight, mwer_temp=args.mwer_temp,
                        )
                        total_b = total_b + ploss
                        m_sum = m_sum + stats["top2_margin"]
                        a_sum = a_sum + stats["active"]
                    scaled = (total_b / jnp.float32(max(1, valid_in_step))) * jnp.float32(args.disc_weight)
                    return scaled, (m_sum, a_sum)

                (disc_val, (m_sum_j, a_sum_j)), disc_grads = jax.value_and_grad(_disc_loss, has_aux=True)(params)
                acc_grads = disc_grads
                step_loss += float(disc_val)
                margin_sum += float(m_sum_j)
                active_sum += float(a_sum_j)
                n_seen += valid_in_step

            if mle_samples is not None:
                idxs = [rng.randrange(len(mle_samples)) for _ in range(args.mle_batch_size)]
                inp, lbl, mask, _ = collate_numpy_batch(
                    [mle_samples[i] for i in idxs], pad_id,
                    bucket_multiple=args.bucket_multiple, max_seq_len=args.max_seq_len,
                )
                mle_val, mle_grads = mle_grad_fn(params, jnp.asarray(inp), jnp.asarray(lbl), jnp.asarray(mask))
                step_loss += float(mle_val)
                acc_grads = mle_grads if acc_grads is None else jax.tree_util.tree_map(jnp.add, acc_grads, mle_grads)

            if lm_samples is not None and args.lm_anchor_every > 0 and ((step + 1) % args.lm_anchor_every == 0):
                idxs = [rng.randrange(len(lm_samples)) for _ in range(max(1, args.lm_anchor_batch_size))]
                inp, lbl, mask, _ = collate_numpy_batch(
                    [lm_samples[i] for i in idxs], pad_id,
                    bucket_multiple=args.bucket_multiple, max_seq_len=args.max_seq_len,
                )
                lm_val, lm_grads = lm_grad_fn(params, jnp.asarray(inp), jnp.asarray(lbl), jnp.asarray(mask))
                step_loss += float(lm_val)
                acc_grads = lm_grads if acc_grads is None else jax.tree_util.tree_map(jnp.add, acc_grads, lm_grads)

            g_norm_s = 0.0
            w_norms = None
            if acc_grads is not None:
                params, opt_state, g_norm_j, w_norms = apply_grads_fn(params, opt_state, acc_grads)
                g_norm_s = float(g_norm_j)
                loss_sum += step_loss

            global_step = step + 1
            last_step_done = global_step

            if global_step % args.log_every == 0 or global_step == args.steps or stop_requested:
                avg_l = loss_sum / max(1, args.log_every)
                avg_m = margin_sum / max(1, n_seen)
                avg_a = active_sum / max(1, n_seen)
                wn_s = (
                    f"w_embed={float(w_norms['w_embed']):.2f} "
                    f"w_hidden2d={float(w_norms['w_hidden2d']):.2f} "
                    f"w_norm1d={float(w_norms['w_norm1d']):.2f} "
                    f"g_norm={g_norm_s:.3f}"
                    if w_norms is not None
                    else "w_norm=n/a"
                )
                print(
                    f"step {global_step}/{args.steps} | loss={avg_l:.4f} | kl_w={eff_kl_weight:.4f} "
                    f"| mean_top2_margin={avg_m:.3f} | active={avg_a:.2f} | lr={lr_val:.2e} "
                    f"| {wn_s} | {format_memory_stats()} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )
                loss_sum = margin_sum = active_sum = 0.0
                n_seen = 0

            kl_stop = False
            if dev_pools and (global_step % eff_eval_every == 0 or global_step == args.steps):
                dev_stats, cur_dev_dists = evaluate_stage3_dev_pools_jax(
                    params, cfg, sp, dev_pools,
                    beta=args.beta, gamma=args.gamma,
                    reading_mode=args.reading_mode, max_seq_len=args.max_seq_len,
                    lm_skip_margin=args.lm_skip_margin,
                    short_reading_beta_min=args.short_reading_beta_min,
                    bucket_multiple=args.bucket_multiple, _score_fn=score_fn,
                )
                dev_kl = mean_kl_divergence(ref_dev_dists, cur_dev_dists)
                kl_history.append(dev_kl)
                print(
                    _format_dev_eval_log(global_step, dev_stats) + f" | kl_drift={dev_kl:.4f}",
                    flush=True,
                )
                within_kl = args.max_kl_drift <= 0.0 or (math.isfinite(dev_kl) and dev_kl <= args.max_kl_drift)
                if within_kl and dev_stats.get("n", 0.0) > 0.0:
                    cand_key = (
                        float(dev_stats.get("runtime_acc", 0.0)),
                        float(dev_stats.get("fused_acc", 0.0)),
                        float(dev_stats.get("mean_top2_margin", 0.0)),
                    )
                    if best_key is None or cand_key > best_key:
                        best_key = cand_key
                        best_step = global_step
                        save_jax_hf_bundle(
                            params, cfg, sp_path, out_dir / "best_hf",
                            preset, args.reading_mode, add_dummy_prefix,
                            extra_meta={"stage3_kl_drift": dev_kl, "best_step": best_step},
                        )
                if should_stop_kl_drift(kl_history, args.max_kl_drift, args.kl_drift_patience):
                    print(
                        f"[kl-guard] EARLY STOP at step={global_step}: last {args.kl_drift_patience} "
                        f"dev KL drifts {kl_history[-args.kl_drift_patience:]} exceeded "
                        f"max_kl_drift={args.max_kl_drift}",
                        flush=True,
                    )
                    kl_stop = True

            if global_step % args.save_every == 0 or global_step == args.steps or stop_requested or kl_stop:
                save_jax_checkpoint_atomic(
                    params,
                    opt_state,
                    {
                        "step": int(global_step),
                        "best_step": int(best_step),
                        "kl_history": [float(v) for v in kl_history],
                        "mode": args.mode,
                    },
                    out_dir,
                )
                save_jax_hf_bundle(
                    params, cfg, sp_path, out_dir / "latest_hf",
                    preset, args.reading_mode, add_dummy_prefix,
                )
                if not kl_stop:
                    save_jax_hf_bundle(
                        params, cfg, sp_path, out_dir / f"step_{global_step}_hf",
                        preset, args.reading_mode, add_dummy_prefix,
                    )
                print(f"[ckpt] saved step={global_step}", flush=True)

            if stop_requested or kl_stop:
                break
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    if not stop_requested and not kl_stop:
        save_jax_hf_bundle(
            params, cfg, sp_path, out_dir / "final",
            preset, args.reading_mode, add_dummy_prefix,
        )
        print(
            f"[done] Stage-3 JAX ({args.mode}) step={last_step_done} best_step={best_step} "
            f"-> {out_dir / 'final'}",
            flush=True,
        )
    elif kl_stop:
        print(
            f"[stopped] KL-drift early stop at step={last_step_done}; "
            f"preserving best_hf (best_step={best_step})",
            flush=True,
        )
    else:
        print(f"[stopped] graceful exit at step={last_step_done}", flush=True)


if __name__ == "__main__":
    main()
