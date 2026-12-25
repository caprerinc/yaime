#!/usr/bin/env python3
"""Stage-3 fused discriminative trainer for YAIME v6.3.

Supports three experimental conditions over `yaime-cli dump-pool --reranker` JSONL pools:
  - fused_margin (Condition A): margin listwise CE on runtime fused score
      s(c) = s_k(c) + beta * s_l(c) - gamma * delta_lat(c)
    with K2K auxiliary loss, 4.0-nat stop-grad saturation, KL anchor to mining-time
    scores on easy pools, and MLE / LM anchor batches.
  - mwer (Condition B): lexeme-error MWER on softmax(s / mwer_temp) + K2K aux + KL + MLE.
  - k2k_only (Condition C): K2K-only margin listwise CE control (beta=0, gamma=0).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import shutil
import signal
import time
from pathlib import Path

try:
    from schedules import compute_lr, decay_phase_anneal
except ImportError:
    if __package__:
        from .schedules import compute_lr, decay_phase_anneal
    else:
        import sys as _sys

        _script_dir = str(Path(__file__).resolve().parent)
        if _script_dir not in _sys.path:
            _sys.path.insert(0, _script_dir)
        from schedules import compute_lr, decay_phase_anneal

from train_converter import (
    MemmapPackedSamples,
    _build_adamw_param_groups,
    _collate_batch,
    cosine_lr,
    encode_hist_tokens,
    encode_reading_char_kana,
    save_hf_bundle,
)


def compute_dev_kl_drift(
    ref_probs_list: list[list[float]],
    cur_scores_list: list[list[float]],
) -> float:
    """Pure-Python mean KL(p_ref || softmax(cur_scores)) across valid dev pools."""
    total_kl = 0.0
    valid = 0
    for p_ref, scores in zip(ref_probs_list, cur_scores_list):
        if len(p_ref) < 2 or len(scores) < 2 or len(p_ref) != len(scores):
            continue
        max_s = max(float(s) for s in scores)
        if not math.isfinite(max_s):
            return float("nan")
        exps = [math.exp(float(s) - max_s) for s in scores]
        lse = max_s + math.log(sum(exps))
        kl = 0.0
        for p, s in zip(p_ref, scores):
            pf = float(p)
            if pf <= 0.0:
                continue
            log_p = math.log(max(pf, 1e-12))
            log_q = float(s) - lse
            kl += pf * (log_p - log_q)
        total_kl += max(0.0, kl)
        valid += 1
    return (total_kl / float(valid)) if valid > 0 else float("nan")


def should_stop_on_kl_drift(
    kl_history: list[float],
    max_kl_drift: float,
    patience: int,
) -> bool:
    """Return True when the last `patience` dev KL values are non-finite or exceed `max_kl_drift`."""
    if max_kl_drift <= 0.0 or patience < 1 or len(kl_history) < patience:
        return False
    return all(
        (not math.isfinite(float(v))) or (float(v) > float(max_kl_drift))
        for v in kl_history[-patience:]
    )


def compute_lattice_penalty_nats(lat_cost: int, base_cost: int, has_ctx: bool) -> float:
    """Matches crates/yaime-core/src/engine.rs runtime lattice penalty constants."""
    max_gap = 900.0 if has_ctx else 1400.0
    weight = 1600.0 if has_ctx else 1450.0
    clamped = min(max(float(lat_cost - base_cost), 0.0), max_gap)
    return clamped / weight


def effective_fusion_beta(
    beta: float,
    ctx: str,
    reading: str,
    short_reading_beta_min: float = 1.0,
) -> float:
    """Matches runtime short-reading LM fusion boost: max(beta, min) for ctx + len(reading) <= 6."""
    if beta > 0.0 and short_reading_beta_min > 0.0 and ctx.strip() and len(reading) <= 6:
        return max(float(beta), float(short_reading_beta_min))
    return float(beta)


def _encode_k2k_candidate(
    sp,
    ctx: str,
    reading: str,
    cand: str,
    max_seq_len: int,
    reading_mode: str = "char_kana",
    hist: list[str] | None = None,
    hist_corr: list[list[str] | tuple[str, str]] | None = None,
    max_hist_tokens: int = 96,
) -> tuple[list[int], int] | None:
    bos_id = sp.bos_id()
    eos_id = sp.eos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    read_id = sp.piece_to_id("<Y_READ>")
    out_id = sp.piece_to_id("<Y_OUT>")

    tgt = sp.encode(cand, out_type=int) + [eos_id]
    read_ids = (
        encode_reading_char_kana(sp, reading)
        if reading_mode == "char_kana"
        else sp.encode(reading, out_type=int)
    )
    read_part = [read_id] + read_ids + [out_id]
    ctx_part: list[int] = []
    if ctx.strip():
        ctx_ids = sp.encode(ctx, out_type=int)
        budget = max_seq_len - (2 + len(read_part) + len(tgt))
        if budget > 0:
            ctx_part = [ctx_id] + ctx_ids[-budget:]
    hist_part: list[int] = []
    if hist or hist_corr:
        rem = max_seq_len - 1 - len(ctx_part) - len(read_part) - len(tgt)
        eff_max_hist = min(max_hist_tokens, rem)
        if eff_max_hist >= 2:
            hist_part = encode_hist_tokens(
                sp, hist, hist_corr, reading_mode=reading_mode, max_hist_tokens=eff_max_hist
            )
    prefix = [bos_id] + hist_part + ctx_part + read_part
    if len(prefix) + len(tgt) > max_seq_len:
        return None
    return prefix + tgt, len(prefix)


def _encode_lm_candidate(
    sp,
    ctx: str,
    cand: str,
    max_seq_len: int,
    hist: list[str] | None = None,
    hist_corr: list[list[str] | tuple[str, str]] | None = None,
    reading_mode: str = "char_kana",
    max_hist_tokens: int = 96,
) -> tuple[list[int], int] | None:
    """Matches NeuralReranker::score_lm_candidates_with_history (no <EOS>)."""
    bos_id = sp.bos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    tgt = sp.encode(cand, out_type=int)
    if not tgt:
        return None
    ctx_part = [ctx_id]
    if ctx.strip():
        ctx_ids = sp.encode(ctx, out_type=int)
        budget = max_seq_len - (2 + len(tgt))
        if budget > 0:
            ctx_part.extend(ctx_ids[-budget:])
    hist_part: list[int] = []
    if hist or hist_corr:
        rem = max_seq_len - 1 - len(ctx_part) - len(tgt)
        eff_max_hist = min(max_hist_tokens, rem)
        if eff_max_hist >= 2:
            hist_part = encode_hist_tokens(
                sp, hist, hist_corr, reading_mode=reading_mode, max_hist_tokens=eff_max_hist
            )
    prefix = [bos_id] + hist_part + ctx_part
    if len(prefix) + len(tgt) > max_seq_len:
        return None
    return prefix + tgt, len(prefix)


def _score_encoded_batch_fp32(model, encoded: list[tuple[list[int], int]], pad_id: int, device, amp_dtype):
    import torch
    import torch.nn.functional as F

    max_len = max(len(ids) for ids, _ in encoded)
    n = len(encoded)
    inp = torch.full((n, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((n, max_len), dtype=torch.long, device=device)
    plens: list[int] = []
    lens: list[int] = []
    for i, (ids, plen) in enumerate(encoded):
        inp[i, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
        mask[i, : len(ids)] = 1
        plens.append(plen)
        lens.append(len(ids))

    with torch.amp.autocast(
        device_type=device.type,
        dtype=amp_dtype,
        enabled=(amp_dtype is not None and device.type == "cuda"),
    ):
        logits = model(input_ids=inp, attention_mask=mask).logits

    # Always compute log_softmax in float32 to avoid bf16 sum drift on long spans.
    shift_logits = logits[:, :-1, :].float()
    shift_tgt = inp[:, 1:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = log_probs.gather(-1, shift_tgt.unsqueeze(-1)).squeeze(-1)

    scores = []
    for i in range(n):
        start = max(0, plens[i] - 1)
        end = max(start, lens[i] - 1)
        scores.append(tok_lp[i, start:end].sum())
    return torch.stack(scores)


def score_pool_candidates_fp32(
    model,
    sp,
    ctx: str,
    reading: str,
    candidates: list[str],
    device,
    amp_dtype=None,
    reading_mode: str = "char_kana",
    max_seq_len: int = 256,
    need_lm: bool = True,
    candidate_readings: list[str] | None = None,
    hist: list[str] | None = None,
    hist_corr: list[list[str] | tuple[str, str]] | None = None,
):
    import torch

    pad_id = sp.eos_id()
    k2k_enc: list[tuple[list[int], int]] = []
    lm_enc: list[tuple[list[int], int]] = []
    for idx, c in enumerate(candidates):
        cand_reading = (
            candidate_readings[idx]
            if (candidate_readings is not None and idx < len(candidate_readings) and candidate_readings[idx])
            else reading
        )
        ek = _encode_k2k_candidate(
            sp,
            ctx,
            cand_reading,
            c,
            max_seq_len,
            reading_mode=reading_mode,
            hist=hist,
            hist_corr=hist_corr,
        )
        el = (
            _encode_lm_candidate(
                sp,
                ctx,
                c,
                max_seq_len,
                hist=hist,
                hist_corr=hist_corr,
                reading_mode=reading_mode,
            )
            if need_lm
            else ([1, 2], 1)
        )
        if ek is None or el is None:
            return None, None
        k2k_enc.append(ek)
        lm_enc.append(el)

    s_k = _score_encoded_batch_fp32(model, k2k_enc, pad_id, device, amp_dtype)
    if need_lm:
        s_l = _score_encoded_batch_fp32(model, lm_enc, pad_id, device, amp_dtype)
    else:
        s_l = torch.zeros_like(s_k)
    return s_k, s_l


def compute_stage3_disc_loss(
    s_k,
    s_l,
    lat_pen,
    gold_idx: int,
    neg_mask,
    ref_scores=None,
    is_easy: bool = False,
    mode: str = "fused_margin",
    beta: float = 1.0,
    gamma: float = 1.0,
    margin: float = 1.0,
    margin_cap: float = 4.0,
    k2k_aux_weight: float = 0.25,
    kl_weight: float = 0.1,
    mwer_temp: float = 2.5,
):
    """Computes Stage-3 discriminative loss and diagnostics for one candidate pool.

    All arithmetic is performed in float32.
    """
    import torch
    import torch.nn.functional as F

    sk = s_k.float()
    sl = s_l.float()
    lp = lat_pen.float()
    nm = neg_mask.bool()
    zero = sk.sum() * 0.0

    if int(nm.sum().item()) == 0:
        return zero, {"active": 0.0, "top2_margin": 0.0, "l_main": 0.0, "l_k2k": 0.0, "l_kl": 0.0}

    s_k_g = sk[gold_idx]
    s_k_neg = sk[nm]
    k2k_margin = (s_k_g - s_k_neg.max()).detach()
    k2k_active = 1.0 if float(k2k_margin.item()) < margin_cap else 0.0
    l_k2k = F.softplus(torch.logsumexp(s_k_neg + margin, dim=0) - s_k_g) * k2k_active

    if mode == "k2k_only":
        return l_k2k, {
            "active": k2k_active,
            "top2_margin": float(k2k_margin.item()),
            "l_main": float(l_k2k.detach().item()),
            "l_k2k": float(l_k2k.detach().item()),
            "l_kl": 0.0,
        }

    s = sk + float(beta) * sl - float(gamma) * lp
    s_g = s[gold_idx]
    s_neg = s[nm]
    fused_margin = (s_g - s_neg.max()).detach()
    active = 1.0 if float(fused_margin.item()) < margin_cap else 0.0

    valid_mask = nm.clone()
    valid_mask[gold_idx] = True

    if mode == "fused_margin":
        l_main = F.softplus(torch.logsumexp(s_neg + margin, dim=0) - s_g) * active
    elif mode == "mwer":
        s_valid = s[valid_mask]
        probs = F.softmax(s_valid / float(mwer_temp), dim=0)
        err = torch.ones_like(probs)
        # Locate gold inside valid_mask slice
        gold_pos = int(valid_mask[:gold_idx].sum().item())
        err[gold_pos] = 0.0
        l_main = (probs * err).sum()
    else:
        raise ValueError(f"Unknown Stage-3 mode: {mode}")

    l_kl = zero
    if is_easy and ref_scores is not None and kl_weight > 0.0:
        ref_v = ref_scores.detach().float()[valid_mask]
        s_v = s[valid_mask]
        p_ref = F.softmax(ref_v, dim=0)
        log_p_ref = F.log_softmax(ref_v, dim=0)
        log_p_s = F.log_softmax(s_v, dim=0)
        l_kl = (p_ref * (log_p_ref - log_p_s)).sum()

    total = l_main + float(k2k_aux_weight) * l_k2k + float(kl_weight) * l_kl
    return total, {
        "active": active,
        "top2_margin": float(fused_margin.item()),
        "l_main": float(l_main.detach().item()),
        "l_k2k": float(l_k2k.detach().item()),
        "l_kl": float(l_kl.detach().item()),
    }


def score_multi_pools_fp32(
    model,
    sp,
    pool_rows: list[dict],
    device,
    amp_dtype=None,
    reading_mode: str = "char_kana",
    max_seq_len: int = 256,
    need_lm: bool = True,
) -> list[tuple[object | None, object | None]]:
    """Score multiple candidate pools in one K2K forward pass and one LM forward pass (S3-5)."""
    import torch

    pad_id = sp.eos_id()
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
                sp,
                ctx,
                cand_reading,
                c,
                max_seq_len,
                reading_mode=reading_mode,
                hist=hist,
                hist_corr=hist_corr,
            )
            el = (
                _encode_lm_candidate(
                    sp,
                    ctx,
                    c,
                    max_seq_len,
                    hist=hist,
                    hist_corr=hist_corr,
                    reading_mode=reading_mode,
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

    if not all_k2k:
        return [(None, None)] * len(pool_rows)

    flat_k = _score_encoded_batch_fp32(model, all_k2k, pad_id, device, amp_dtype)
    flat_l = (
        _score_encoded_batch_fp32(model, all_lm, pad_id, device, amp_dtype)
        if need_lm
        else torch.zeros_like(flat_k)
    )
    results: list[tuple[object | None, object | None]] = []
    for sl in slices:
        if sl is None:
            results.append((None, None))
        else:
            a, b = sl
            results.append((flat_k[a:b], flat_l[a:b]))
    return results


def evaluate_stage3_dev_pools(
    model,
    sp,
    dev_pools: list[dict],
    device,
    amp_dtype,
    beta: float,
    gamma: float,
    reading_mode: str = "char_kana",
    max_seq_len: int = 256,
    batch_pools: int = 32,
    lm_skip_margin: float = 2.5,
    short_reading_beta_min: float = 1.0,
    ref_probs_out: list[list[float]] | None = None,
    ref_probs_in: list[list[float]] | None = None,
) -> dict[str, float]:
    """Evaluate Stage-3 dev pools: fused/runtime/k2k/baseline acc, skip frac, harm, margin (S3-4)."""
    import torch

    if not dev_pools:
        return {}
    was_training = model.training
    model.eval()
    n = 0
    base_ok = 0
    k2k_ok = 0
    fused_ok = 0
    runtime_ok = 0
    lm_skipped = 0
    fixed = 0
    broke = 0
    margin_sum = 0.0
    margin_cnt = 0
    cur_fused_scores: list[list[float]] = []

    with torch.no_grad():
        for start in range(0, len(dev_pools), max(1, batch_pools)):
            chunk = dev_pools[start : start + max(1, batch_pools)]
            scored = score_multi_pools_fp32(
                model,
                sp,
                chunk,
                device,
                amp_dtype=amp_dtype,
                reading_mode=reading_mode,
                max_seq_len=max_seq_len,
                need_lm=True,
            )
            for row, (s_k, s_l) in zip(chunk, scored):
                if s_k is None or s_l is None:
                    continue
                cands = row["candidates"]
                has_ctx = bool(row["ctx"].strip())
                eff_beta = effective_fusion_beta(
                    beta, row["ctx"], row["reading"], short_reading_beta_min
                )
                has_multi_reading = any(
                    str(c.get("reading") or row["reading"]) != row["reading"] for c in cands
                )
                sk_list = [float(x) for x in s_k.float().cpu().tolist()]
                sl_list = [float(x) for x in s_l.float().cpu().tolist()]
                lat_list = [
                    compute_lattice_penalty_nats(int(c.get("lattice_cost", 0)), row["base_cost"], has_ctx)
                    for c in cands
                ]
                k2k_lat_list = [
                    sk_list[i] - float(gamma) * lat_list[i] for i in range(len(cands))
                ]
                fused_list = [
                    sk_list[i] + float(eff_beta) * sl_list[i] - float(gamma) * lat_list[i]
                    for i in range(len(cands))
                ]
                if ref_probs_out is not None:
                    max_f = max(fused_list)
                    exps = [math.exp(v - max_f) for v in fused_list]
                    z = sum(exps)
                    ref_probs_out.append([e / z for e in exps])
                if ref_probs_in is not None:
                    cur_fused_scores.append(fused_list)
                gold_idx = row["gold_idx"]
                base_idx = next((i for i, c in enumerate(cands) if c.get("source") == "base_path"), 0)
                k2k_pred = max(range(len(cands)), key=lambda i: sk_list[i])
                k2k_lat_sorted = sorted(k2k_lat_list, reverse=True)
                k2k_lat_margin = (
                    (k2k_lat_sorted[0] - k2k_lat_sorted[1]) if len(k2k_lat_sorted) >= 2 else None
                )
                skip_lm = (
                    eff_beta > 0.0
                    and lm_skip_margin > 0.0
                    and (not has_multi_reading)
                    and k2k_lat_margin is not None
                    and k2k_lat_margin >= lm_skip_margin
                )
                fused_pred = max(range(len(cands)), key=lambda i: fused_list[i])
                runtime_pred = (
                    max(range(len(cands)), key=lambda i: k2k_lat_list[i])
                    if skip_lm
                    else fused_pred
                )

                b_hit = base_idx == gold_idx
                k_hit = k2k_pred == gold_idx
                f_hit = fused_pred == gold_idx
                r_hit = runtime_pred == gold_idx
                n += 1
                if b_hit:
                    base_ok += 1
                if k_hit:
                    k2k_ok += 1
                if f_hit:
                    fused_ok += 1
                if r_hit:
                    runtime_ok += 1
                if skip_lm:
                    lm_skipped += 1
                if (not b_hit) and r_hit:
                    fixed += 1
                elif b_hit and (not r_hit):
                    broke += 1

                neg_scores = [
                    fused_list[i]
                    for i, c in enumerate(cands)
                    if i != gold_idx and not bool(c.get("same_lexeme", False))
                ]
                if neg_scores:
                    margin_sum += fused_list[gold_idx] - max(neg_scores)
                    margin_cnt += 1

    if was_training:
        model.train()
    if n == 0:
        return {"n": 0.0}
    result = {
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
    }
    if ref_probs_in is not None:
        result["dev_kl"] = compute_dev_kl_drift(ref_probs_in, cur_fused_scores)
    return result


def load_pools(pool_jsonl: Path, max_pools: int = 0) -> list[dict]:
    rows: list[dict] = []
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
            cands: list[dict] = []
            for c in cands_in:
                item = dict(c)
                item["same_lexeme"] = bool(c.get("same_lexeme", False))
                cands.append(item)
            gold_idx = next((i for i, c in enumerate(cands) if c.get("surface") == gold), -1)
            if gold_idx < 0:
                continue
            # S3-1: drop pools where every non-gold candidate is merely a same-lexeme spelling variant.
            has_real_neg = any(
                i != gold_idx and not c["same_lexeme"] for i, c in enumerate(cands)
            )
            if not has_real_neg:
                continue
            rows.append(
                {
                    "ctx": str(obj.get("ctx", "")),
                    "reading": str(obj.get("reading", "")),
                    "base_cost": int(obj.get("base_cost", 0)),
                    "gold_idx": gold_idx,
                    "is_easy": bool(obj.get("is_easy", False)),
                    "candidates": cands,
                }
            )
            if max_pools > 0 and len(rows) >= max_pools:
                break
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Stage-3 fused discriminative trainer (YAIME v6.3).")
    p.add_argument("--mode", choices=("fused_margin", "mwer", "k2k_only"), default="fused_margin")
    p.add_argument("--pool-jsonl", required=True, help="Scored pool JSONL from mine_stage3_pools.py / yaime-cli dump-pool --reranker")
    p.add_argument("--dev-pool-jsonl", type=str, default="", help="Optional heldout dev pool JSONL for periodic Stage-3 evaluation (S3-4)")
    p.add_argument("--dev-max-pools", type=int, default=0, help="Max dev pools to evaluate (0 = all)")
    p.add_argument("--init-from", required=True, help="Stage-2 HF bundle directory")
    p.add_argument("--out-dir", required=True, help="Output directory")
    p.add_argument("--mle-packed-dir", type=str, default="", help="Stage-2 K2K memmap dir for MLE anchor (required for fused_margin/mwer)")
    p.add_argument("--lm-packed-dir", type=str, default="", help="Raw-text LM memmap dir for LM anchor (required for fused_margin/mwer)")
    p.add_argument("--allow-no-anchors", action="store_true", help="Bypass mandatory anchor check (for tiny unit tests only)")
    p.add_argument("--reading-mode", choices=("shared_spm", "char_kana"), default="char_kana")
    p.add_argument("--max-seq-len", type=int, default=256)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--short-reading-beta-min", type=float, default=1.0, help="Runtime floor beta for ctx + len(reading) <= 6 (0 disables)")
    p.add_argument("--lm-skip-margin", type=float, default=2.5, help="Runtime K2K+lat top2 margin at which LM is skipped (0 disables)")
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--margin", type=float, default=1.0)
    p.add_argument("--margin-cap", type=float, default=4.0)
    p.add_argument("--k2k-aux-weight", type=float, default=0.25)
    p.add_argument("--disc-weight", type=float, default=0.5)
    p.add_argument("--kl-weight", type=float, default=0.1, help="KL weight inside disc loss; effective weight is disc_weight * kl_weight (use 0.2 for effective 0.1 at disc_weight=0.5)")
    p.add_argument("--mwer-temp", type=float, default=2.5)
    p.add_argument("--lm-anchor-every", type=int, default=5)
    p.add_argument("--lm-anchor-batch-size", type=int, default=64, help="Batch size for raw-text LM anchor batches")
    p.add_argument("--ctx-lm-weight", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--schedule", choices=("cosine", "wsd"), default="cosine", help="LR decay schedule")
    p.add_argument("--decay-frac", type=float, default=0.2, help="Final decay phase fraction for WSD schedule / KL annealing")
    p.add_argument("--min-lr-ratio", type=float, default=-1.0, help="Final LR / base LR ratio (< 0 uses schedule default)")
    p.add_argument("--anneal-kl-floor", type=float, default=-1.0, help=">= 0 anneals kl_weight from --kl-weight down to this floor during decay phase")
    p.add_argument("--max-kl-drift", type=float, default=0.25, help="Unconditional dev KL drift ceiling against step-0 fused distribution (0.0 disables)")
    p.add_argument("--kl-drift-patience", type=int, default=2, help="Consecutive evals exceeding --max-kl-drift before early stop")
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=500)
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch-size", type=int, default=8, help="Number of pools per step (cross-pool batched)")
    p.add_argument("--mle-batch-size", type=int, default=64)
    p.add_argument("--eval-every", type=int, default=0, help="Dev pool eval interval (0 = follow --save-every)")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=4000)
    p.add_argument("--max-pools", type=int, default=0)
    p.add_argument("--compile", action="store_true", help="Wrap training forward/backward with torch.compile(dynamic=True) on CUDA")
    p.add_argument("--seed", type=int, default=42)
    return p


def _validate_stage3_anchors(args: argparse.Namespace) -> None:
    if args.mode in ("fused_margin", "mwer") and not args.allow_no_anchors:
        if not args.mle_packed_dir or not Path(args.mle_packed_dir).exists():
            raise ValueError(
                f"Stage-3 mode '{args.mode}' requires an existing --mle-packed-dir anchor (S3-3)"
            )
        if not args.lm_packed_dir or not Path(args.lm_packed_dir).exists():
            raise ValueError(
                f"Stage-3 mode '{args.mode}' requires an existing --lm-packed-dir anchor (S3-3)"
            )


def _format_dev_eval_log(step: int, stats: dict[str, float]) -> str:
    if not stats or stats.get("n", 0.0) <= 0.0:
        return f"[eval-s3] step={step} | n=0"
    rt_part = (
        f"rt={stats['runtime_acc']*100:.2f}% | skip={stats['lm_skip_frac']*100:.1f}% | "
        if "runtime_acc" in stats
        else ""
    )
    kl_part = f" | dev_kl={stats['dev_kl']:.4f}" if "dev_kl" in stats else ""
    return (
        f"[eval-s3] step={step} | n={int(stats['n'])} | "
        f"{rt_part}fused={stats['fused_acc']*100:.2f}% | k2k={stats['k2k_acc']*100:.2f}% | "
        f"base={stats['baseline_acc']*100:.2f}% | +{int(stats['fixed'])}/-{int(stats['broke'])} | "
        f"harm={stats['harm_rate']:.3f} | mean_top2_margin={stats['mean_top2_margin']:.3f}{kl_part}"
    )


def main() -> None:
    import sentencepiece as spm
    import torch
    from transformers import AutoModelForCausalLM

    args = build_arg_parser().parse_args()
    _validate_stage3_anchors(args)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    init_dir = Path(args.init_from)
    sp_path = out_dir / "sp.model"
    if not sp_path.exists():
        shutil.copy2(init_dir / "sp.model", sp_path)
    sp = spm.SentencePieceProcessor(model_file=str(sp_path))

    pools = load_pools(Path(args.pool_jsonl), max_pools=args.max_pools)
    if not pools:
        raise RuntimeError("No usable pools found in --pool-jsonl")
    print(f"[stage3] mode={args.mode} pools={len(pools):,}")

    dev_pools = (
        load_pools(Path(args.dev_pool_jsonl), max_pools=args.dev_max_pools)
        if args.dev_pool_jsonl
        else []
    )
    if dev_pools:
        print(f"[stage3] dev_pools={len(dev_pools):,} from {args.dev_pool_jsonl}")

    mle_samples = MemmapPackedSamples(Path(args.mle_packed_dir)) if args.mle_packed_dir else None
    lm_samples = MemmapPackedSamples(Path(args.lm_packed_dir)) if args.lm_packed_dir else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else None
    model = AutoModelForCausalLM.from_pretrained(str(init_dir)).to(device)
    model.train()

    meta_in = init_dir / "yaime_meta.json"
    preset = "large"
    add_dummy_prefix = False
    if meta_in.exists():
        m = json.loads(meta_in.read_text(encoding="utf-8"))
        preset = str(m.get("preset", preset))
        add_dummy_prefix = bool(m.get("add_dummy_prefix", False))

    param_groups = _build_adamw_param_groups(model, args.weight_decay)
    if device.type == "cuda":
        try:
            optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95), fused=True)
            print("[optimizer] AdamW fused=True")
        except TypeError:
            optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
    else:
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))

    train_model = model
    if args.compile and device.type == "cuda":
        print("[compile] wrapping Stage-3 model with torch.compile(dynamic=True)")
        train_model = torch.compile(model, dynamic=True)

    pad_id = sp.eos_id()
    ctx_id = sp.piece_to_id("<Y_CTX>")
    read_id = sp.piece_to_id("<Y_READ>")
    eff_eval_every = args.eval_every if args.eval_every > 0 else args.save_every
    eff_min_ratio = None if args.min_lr_ratio < 0.0 else float(args.min_lr_ratio)
    dev_ref_probs: list[list[float]] = []
    kl_history: list[float] = []
    best_runtime_acc = -1.0

    if dev_pools:
        init_stats = evaluate_stage3_dev_pools(
            model,
            sp,
            dev_pools,
            device,
            amp_dtype,
            beta=args.beta,
            gamma=args.gamma,
            reading_mode=args.reading_mode,
            max_seq_len=args.max_seq_len,
            lm_skip_margin=args.lm_skip_margin,
            short_reading_beta_min=args.short_reading_beta_min,
            ref_probs_out=dev_ref_probs,
        )
        print(_format_dev_eval_log(0, init_stats), flush=True)
        if "runtime_acc" in init_stats:
            best_runtime_acc = float(init_stats["runtime_acc"])
            save_hf_bundle(
                model, sp_path, out_dir / "best_hf", preset, args.reading_mode, add_dummy_prefix
            )

    t0 = time.time()
    margin_sum = 0.0
    loss_sum = 0.0
    active_sum = 0.0
    n_seen = 0

    stop_requested = False
    prev_sigterm = signal.getsignal(signal.SIGTERM)
    prev_sigint = signal.getsignal(signal.SIGINT)

    def _handle_stop_signal(signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(
            f"[signal] received signal {signum}; will save latest_hf and stop after current step",
            flush=True,
        )

    signal.signal(signal.SIGTERM, _handle_stop_signal)
    signal.signal(signal.SIGINT, _handle_stop_signal)

    try:
        for step in range(args.steps):
            lr = compute_lr(
                step,
                args.steps,
                args.warmup_steps,
                args.lr,
                schedule=args.schedule,
                decay_frac=args.decay_frac,
                min_ratio=eff_min_ratio,
            )
            cur_kl_weight = (
                decay_phase_anneal(
                    step, args.steps, args.decay_frac, args.kl_weight, args.anneal_kl_floor
                )
                if args.anneal_kl_floor >= 0.0
                else args.kl_weight
            )
            for g in optimizer.param_groups:
                g["lr"] = lr
            optimizer.zero_grad(set_to_none=True)

            step_rows = [pools[rng.randrange(len(pools))] for _ in range(args.batch_size)]
            scored_batch = score_multi_pools_fp32(
                train_model,
                sp,
                step_rows,
                device,
                amp_dtype=amp_dtype,
                reading_mode=args.reading_mode,
                max_seq_len=args.max_seq_len,
                need_lm=(args.mode != "k2k_only"),
            )

            batch_loss = torch.zeros((), dtype=torch.float32, device=device)
            valid_in_step = 0
            for row, (s_k, s_l) in zip(step_rows, scored_batch):
                if s_k is None or s_l is None:
                    continue
                cands = row["candidates"]
                has_ctx = bool(row["ctx"].strip())
                lat_pen = torch.tensor(
                    [compute_lattice_penalty_nats(int(c.get("lattice_cost", 0)), row["base_cost"], has_ctx) for c in cands],
                    dtype=torch.float32,
                    device=device,
                )
                neg_mask = torch.tensor(
                    [i != row["gold_idx"] and not bool(c.get("same_lexeme", False)) for i, c in enumerate(cands)],
                    dtype=torch.bool,
                    device=device,
                )
                if not bool(neg_mask.any()):
                    continue

                ref_scores = None
                eff_beta = effective_fusion_beta(
                    args.beta, row["ctx"], row["reading"], args.short_reading_beta_min
                )
                has_multi_reading = any(
                    str(c.get("reading") or row["reading"]) != row["reading"] for c in cands
                )
                if all(isinstance(c.get("s_k2k"), (int, float)) and isinstance(c.get("s_lm"), (int, float)) for c in cands):
                    ref_vals = [
                        float(c["s_k2k"]) + eff_beta * float(c["s_lm"]) - args.gamma * float(lat_pen[i].item())
                        for i, c in enumerate(cands)
                    ]
                    ref_scores = torch.tensor(ref_vals, dtype=torch.float32, device=device)

                pool_mode = args.mode
                if args.mode != "k2k_only" and args.lm_skip_margin > 0.0 and not has_multi_reading and len(cands) >= 2:
                    k2k_lat_vals = (s_k.detach().float() - float(args.gamma) * lat_pen)
                    top2 = torch.topk(k2k_lat_vals, k=2).values
                    if float((top2[0] - top2[1]).item()) >= args.lm_skip_margin:
                        pool_mode = "k2k_only"

                ploss, stats = compute_stage3_disc_loss(
                    s_k,
                    s_l,
                    lat_pen,
                    row["gold_idx"],
                    neg_mask,
                    ref_scores=ref_scores,
                    is_easy=row["is_easy"],
                    mode=pool_mode,
                    beta=eff_beta,
                    gamma=args.gamma,
                    margin=args.margin,
                    margin_cap=args.margin_cap,
                    k2k_aux_weight=args.k2k_aux_weight,
                    kl_weight=cur_kl_weight,
                    mwer_temp=args.mwer_temp,
                )
                batch_loss = batch_loss + ploss
                margin_sum += stats["top2_margin"]
                active_sum += stats["active"]
                valid_in_step += 1

            total_loss = (batch_loss / max(1, valid_in_step)) * float(args.disc_weight)

            if mle_samples is not None:
                idxs = [rng.randrange(len(mle_samples)) for _ in range(args.mle_batch_size)]
                inp, lbl, mask, _ = _collate_batch([mle_samples[i] for i in idxs], pad_id, device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out = train_model(input_ids=inp, attention_mask=mask)
                    logits = out.logits[:, :-1, :].contiguous()
                    shift_inp = inp[:, 1:].contiguous()
                    shift_lbl = lbl[:, 1:].contiguous()
                    ce = torch.nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)), shift_inp.view(-1), reduction="none"
                    ).view_as(shift_inp)
                    w = (shift_lbl != -100).to(ce.dtype)
                    if args.ctx_lm_weight > 0.0:
                        pos = torch.arange(inp.size(1), device=inp.device).unsqueeze(0)
                        has_c = (inp == ctx_id).any(dim=1, keepdim=True)
                        has_r = (inp == read_id).any(dim=1, keepdim=True)
                        c_pos = (inp == ctx_id).to(torch.int64).argmax(dim=1, keepdim=True)
                        r_pos = (inp == read_id).to(torch.int64).argmax(dim=1, keepdim=True)
                        in_ctx = has_c & has_r & (pos > c_pos) & (pos < r_pos)
                        w = torch.where(in_ctx[:, 1:], torch.full_like(w, args.ctx_lm_weight), w)
                    total_loss = total_loss + ((ce * w).sum() / w.sum().clamp_min(1.0)).float()

            if lm_samples is not None and args.lm_anchor_every > 0 and ((step + 1) % args.lm_anchor_every == 0):
                idxs = [rng.randrange(len(lm_samples)) for _ in range(max(1, args.lm_anchor_batch_size))]
                inp, lbl, mask, _ = _collate_batch([lm_samples[i] for i in idxs], pad_id, device)
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    out_lm = train_model(input_ids=inp, attention_mask=mask)
                    lm_logits = out_lm.logits[:, :-1, :].contiguous()
                    lm_shift_inp = inp[:, 1:].contiguous()
                    lm_shift_lbl = lbl[:, 1:].contiguous()
                    lm_ce = torch.nn.functional.cross_entropy(
                        lm_logits.view(-1, lm_logits.size(-1)), lm_shift_inp.view(-1), reduction="none"
                    ).view_as(lm_shift_inp)
                    lm_w = (lm_shift_lbl != -100).to(lm_ce.dtype)
                    total_loss = total_loss + ((lm_ce * lm_w).sum() / lm_w.sum().clamp_min(1.0)).float()

            if valid_in_step > 0 or mle_samples is not None:
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                loss_sum += float(total_loss.detach().item())
                n_seen += valid_in_step

            global_step = step + 1
            if global_step % args.log_every == 0 or global_step == args.steps:
                avg_l = loss_sum / max(1, args.log_every)
                avg_m = margin_sum / max(1, n_seen)
                avg_a = active_sum / max(1, n_seen)
                kl_w_fmt = f" | kl_w={cur_kl_weight:.4f}" if args.anneal_kl_floor >= 0.0 else ""
                print(
                    f"step {global_step}/{args.steps} | loss={avg_l:.4f} | mean_top2_margin={avg_m:.3f} "
                    f"| active={avg_a:.2f} | lr={lr:.2e}{kl_w_fmt} | elapsed={time.time()-t0:.1f}s"
                )
                loss_sum = 0.0
                margin_sum = 0.0
                active_sum = 0.0
                n_seen = 0

            if stop_requested:
                save_hf_bundle(
                    model, sp_path, out_dir / "latest_hf", preset, args.reading_mode, add_dummy_prefix
                )
                print(f"[signal] graceful checkpoint saved at step={global_step}", flush=True)
                return

            if dev_pools and (global_step % eff_eval_every == 0 or global_step == args.steps):
                dev_stats = evaluate_stage3_dev_pools(
                    model,
                    sp,
                    dev_pools,
                    device,
                    amp_dtype,
                    beta=args.beta,
                    gamma=args.gamma,
                    reading_mode=args.reading_mode,
                    max_seq_len=args.max_seq_len,
                    lm_skip_margin=args.lm_skip_margin,
                    short_reading_beta_min=args.short_reading_beta_min,
                    ref_probs_in=dev_ref_probs if dev_ref_probs else None,
                )
                print(_format_dev_eval_log(global_step, dev_stats), flush=True)
                dev_kl = float(dev_stats.get("dev_kl", 0.0))
                if "dev_kl" in dev_stats:
                    kl_history.append(dev_kl)
                rt_acc = float(dev_stats.get("runtime_acc", -1.0))
                if rt_acc > best_runtime_acc and (args.max_kl_drift <= 0.0 or dev_kl <= args.max_kl_drift):
                    best_runtime_acc = rt_acc
                    save_hf_bundle(
                        model, sp_path, out_dir / "best_hf", preset, args.reading_mode, add_dummy_prefix
                    )
                    print(
                        f"[best] step={global_step} runtime_acc={rt_acc*100:.2f}% "
                        f"dev_kl={dev_kl:.4f} -> {out_dir / 'best_hf'}",
                        flush=True,
                    )
                if should_stop_on_kl_drift(kl_history, args.max_kl_drift, args.kl_drift_patience):
                    save_hf_bundle(
                        model, sp_path, out_dir / "latest_hf", preset, args.reading_mode, add_dummy_prefix
                    )
                    print(
                        f"[early-stop] dev KL drift exceeded {args.max_kl_drift:.4f} for "
                        f"{args.kl_drift_patience} consecutive evals "
                        f"(last={[round(x, 4) for x in kl_history[-args.kl_drift_patience:]]}) "
                        f"at step={global_step}",
                        flush=True,
                    )
                    return

            if global_step % args.save_every == 0 or global_step == args.steps:
                save_hf_bundle(
                    model, sp_path, out_dir / f"step_{global_step}_hf", preset, args.reading_mode, add_dummy_prefix
                )
                print(f"[ckpt] saved step={global_step}")
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)

    save_hf_bundle(model, sp_path, out_dir / "final", preset, args.reading_mode, add_dummy_prefix)
    print(f"[done] Stage-3 ({args.mode}) -> {out_dir / 'final'}")


if __name__ == "__main__":
    main()
