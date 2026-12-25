#!/usr/bin/env python3
"""Offline rerank & LM-fusion evaluator over `yaime-cli dump-pool --reranker` JSONL.

Reuses `compute_lattice_penalty_nats` from `train_stage3_fused.py` so offline
out-of-sample beta/gamma sweeps and high-margin LM-skip simulations match the
Rust runtime fusion formula (`s_k2k + beta * s_lm - gamma * delta_lat`).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

if __package__:
    from .eval_stats import (
        MIN_RECOMMENDED_N,
        bootstrap_proportion_ci,
        paired_bootstrap_diff_ci,
    )
else:
    from eval_stats import (
        MIN_RECOMMENDED_N,
        bootstrap_proportion_ci,
        paired_bootstrap_diff_ci,
    )

if __package__:
    from .train_stage3_fused import compute_lattice_penalty_nats, effective_fusion_beta
else:
    from train_stage3_fused import compute_lattice_penalty_nats, effective_fusion_beta

DEFAULT_BETAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
DEFAULT_GAMMAS = (1.0,)
DEFAULT_LM_SKIP_THRESHOLDS = (2.0, 3.0, 4.0, 5.0, 6.0)


def _parse_float_list(raw: str) -> list[float]:
    vals: list[float] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        v = float(s)
        if not math.isfinite(v):
            raise ValueError(f"Non-finite float in list: {part!r}")
        vals.append(v)
    if not vals:
        raise ValueError(f"Empty float list: {raw!r}")
    return vals


def load_scored_pools(path: Path, skip_unscored: bool = False) -> tuple[list[dict[str, Any]], int]:
    """Load and validate scored pool JSONL rows from `yaime-cli dump-pool --reranker`."""
    rows: list[dict[str, Any]] = []
    skipped = 0
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            raw = line.strip()
            if not raw:
                continue
            obj = json.loads(raw)
            cands = obj.get("candidates") or []
            gold = str(obj.get("gold", ""))
            if not gold or not cands:
                skipped += 1
                continue
            row_reading = str(obj.get("reading", ""))
            valid_cands: list[dict[str, Any]] = []
            unscored = False
            for c in cands:
                sk = c.get("s_k2k")
                sl = c.get("s_lm")
                if sk is None or sl is None:
                    unscored = True
                    break
                sk_f = float(sk)
                sl_f = float(sl)
                if not (math.isfinite(sk_f) and math.isfinite(sl_f)):
                    unscored = True
                    break
                valid_cands.append(
                    {
                        "surface": str(c["surface"]),
                        "reading": str(c.get("reading") or row_reading),
                        "lattice_cost": int(c["lattice_cost"]),
                        "source": str(c.get("source", "")),
                        "s_k2k": sk_f,
                        "s_lm": sl_f,
                    }
                )
            if unscored:
                if skip_unscored:
                    skipped += 1
                    continue
                raise ValueError(
                    f"{path}:{line_no}: candidate missing finite s_k2k/s_lm "
                    "(run `yaime-cli dump-pool --reranker ...` or pass --skip-unscored)"
                )
            has_ctx = bool(str(obj.get("ctx", "")).strip())
            base_cost = int(obj.get("base_cost", valid_cands[0]["lattice_cost"]))
            base_surface = str(obj.get("base_surface", valid_cands[0]["surface"]))
            for c in valid_cands:
                c["delta_lat"] = compute_lattice_penalty_nats(c["lattice_cost"], base_cost, has_ctx)
            rows.append(
                {
                    "ctx": str(obj.get("ctx", "")),
                    "reading": row_reading,
                    "gold": gold,
                    "base_surface": base_surface,
                    "base_cost": base_cost,
                    "has_ctx": has_ctx,
                    "has_multi_reading": any(c["reading"] != row_reading for c in valid_cands),
                    "candidates": valid_cands,
                }
            )
    return rows, skipped


def _argmax_and_margin(scores: list[float]) -> tuple[int, float | None]:
    """Return `(best_idx, top1 - top2)` breaking exact ties by lowest index."""
    best_idx = 0
    best_val = scores[0]
    second_val = float("-inf")
    for idx in range(1, len(scores)):
        val = scores[idx]
        if val > best_val:
            second_val = best_val
            best_val = val
            best_idx = idx
        elif val > second_val:
            second_val = val
    margin = (best_val - second_val) if len(scores) >= 2 else None
    return best_idx, margin


def _score_config(
    rows: list[dict[str, Any]],
    score_fn,
    *,
    name: str,
    beta: float | None = None,
    gamma: float | None = None,
    lm_skip_thresholds: tuple[float, ...] = (),
    lm_skip_gamma: float | None = None,
) -> dict[str, Any]:
    total = len(rows)
    base_passed = 0
    passed = 0
    fixed = 0
    broke = 0
    gold_in_pool = 0
    rare_total = 0
    rare_passed = 0
    margins: list[float] = []
    multi_cand_total = 0
    base_hits: list[int] = []
    pred_hits: list[int] = []

    skip_stats: dict[float, dict[str, int]] = {}
    if lm_skip_thresholds and lm_skip_gamma is not None:
        for th in lm_skip_thresholds:
            skip_stats[th] = {
                "skipped_all": 0,
                "skipped_multi": 0,
                "rank_flips": 0,
                "skipped_passed": 0,
                "gold_lost": 0,
                "gold_gained": 0,
            }

    for row in rows:
        gold = row["gold"]
        base_ok = row["base_surface"] == gold
        if base_ok:
            base_passed += 1

        cands = row["candidates"]
        in_pool = any(c["surface"] == gold for c in cands)
        if in_pool:
            gold_in_pool += 1
        is_rare = in_pool and (not base_ok)
        if is_rare:
            rare_total += 1

        scores = [float(score_fn(row, c)) for c in cands]
        pred_idx, margin = _argmax_and_margin(scores)
        pred_surface = cands[pred_idx]["surface"]
        pred_ok = pred_surface == gold
        base_hits.append(1 if base_ok else 0)
        pred_hits.append(1 if pred_ok else 0)

        if pred_ok:
            passed += 1
            if is_rare:
                rare_passed += 1
        if pred_ok and not base_ok:
            fixed += 1
        elif base_ok and not pred_ok:
            broke += 1

        if margin is not None:
            multi_cand_total += 1
            margins.append(margin)

        if skip_stats and lm_skip_gamma is not None:
            k2k_scores = [c["s_k2k"] - lm_skip_gamma * c["delta_lat"] for c in cands]
            k2k_idx, k2k_margin = _argmax_and_margin(k2k_scores)
            k2k_surface = cands[k2k_idx]["surface"]
            k2k_ok = k2k_surface == gold
            has_multi_reading = bool(row.get("has_multi_reading", False))
            for th, st in skip_stats.items():
                if (not has_multi_reading) and (k2k_margin is None or k2k_margin >= th):
                    st["skipped_all"] += 1
                    if k2k_margin is not None:
                        st["skipped_multi"] += 1
                    chosen_idx = k2k_idx
                    chosen_ok = k2k_ok
                else:
                    chosen_idx = pred_idx
                    chosen_ok = pred_ok
                if chosen_idx != pred_idx:
                    st["rank_flips"] += 1
                if chosen_ok:
                    st["skipped_passed"] += 1
                if pred_ok and not chosen_ok:
                    st["gold_lost"] += 1
                elif chosen_ok and not pred_ok:
                    st["gold_gained"] += 1

    net = fixed - broke
    harm_rate = (broke / fixed) if fixed > 0 else None
    ci_95 = bootstrap_proportion_ci(pred_hits)
    paired = paired_bootstrap_diff_ci(base_hits, pred_hits)
    paired_vs_base: dict[str, Any] = {
        **paired,
        "diff_pt": 100.0 * paired["diff"],
        "ci_95_pt": [100.0 * paired["ci_low"], 100.0 * paired["ci_high"]],
    }
    result: dict[str, Any] = {
        "name": name,
        "beta": beta,
        "gamma": gamma,
        "passed": passed,
        "total": total,
        "pct": (100.0 * passed / total) if total else 0.0,
        "base_passed": base_passed,
        "fixed": fixed,
        "broke": broke,
        "net": net,
        "net_pt": (100.0 * net / total) if total else 0.0,
        "harm_rate": harm_rate,
        "gold_in_pool": gold_in_pool,
        "oracle_pct": (100.0 * gold_in_pool / total) if total else 0.0,
        "rare_sense_passed": rare_passed,
        "rare_sense_total": rare_total,
        "rare_sense_pct": (100.0 * rare_passed / rare_total) if rare_total else 0.0,
        "multi_cand_total": multi_cand_total,
        "mean_top2_margin": (sum(margins) / len(margins)) if margins else None,
        "ci_95": ci_95,
        "paired_vs_base": paired_vs_base,
        "low_n_warning": total < MIN_RECOMMENDED_N,
    }
    if skip_stats:
        sim_rows: list[dict[str, Any]] = []
        for th in lm_skip_thresholds:
            st = skip_stats[th]
            sim_rows.append(
                {
                    "threshold": th,
                    "skip_count_all": st["skipped_all"],
                    "skip_frac_all": (st["skipped_all"] / total) if total else 0.0,
                    "skip_count_multi": st["skipped_multi"],
                    "skip_frac_multi": (st["skipped_multi"] / multi_cand_total) if multi_cand_total else 0.0,
                    "rank_flips": st["rank_flips"],
                    "flip_frac": (st["rank_flips"] / total) if total else 0.0,
                    "skipped_passed": st["skipped_passed"],
                    "skipped_pct": (100.0 * st["skipped_passed"] / total) if total else 0.0,
                    "delta_passed": st["skipped_passed"] - passed,
                    "delta_pt": (100.0 * (st["skipped_passed"] - passed) / total) if total else 0.0,
                    "gold_lost": st["gold_lost"],
                    "gold_gained": st["gold_gained"],
                }
            )
        result["lm_skip_simulation"] = sim_rows
    return result


def evaluate_pools(
    rows: list[dict[str, Any]],
    betas: tuple[float, ...] = DEFAULT_BETAS,
    gammas: tuple[float, ...] = DEFAULT_GAMMAS,
    lm_skip_thresholds: tuple[float, ...] = DEFAULT_LM_SKIP_THRESHOLDS,
    short_reading_beta_min: float = 1.0,
) -> dict[str, Any]:
    """Evaluate baseline, K2K-raw, LM-raw, fused beta/gamma sweep, and LM-skip simulation."""
    if not rows:
        raise ValueError("No scored pool rows to evaluate")

    total = len(rows)
    base_passed = sum(1 for r in rows if r["base_surface"] == r["gold"])
    gold_in_pool = sum(1 for r in rows if any(c["surface"] == r["gold"] for c in r["candidates"]))
    rare_total = sum(
        1
        for r in rows
        if r["base_surface"] != r["gold"] and any(c["surface"] == r["gold"] for c in r["candidates"])
    )
    multi_cand_total = sum(1 for r in rows if len(r["candidates"]) >= 2)

    k2k_raw = _score_config(rows, lambda _r, c: c["s_k2k"], name="k2k_raw")
    lm_raw = _score_config(rows, lambda _r, c: c["s_lm"], name="lm_raw")

    sweep: list[dict[str, Any]] = []
    for gamma in gammas:
        for beta in betas:
            res = _score_config(
                rows,
                lambda r, c, b=beta, g=gamma, smin=short_reading_beta_min: (
                    c["s_k2k"]
                    + effective_fusion_beta(b, r["ctx"], r["reading"], smin) * c["s_lm"]
                    - g * c["delta_lat"]
                ),
                name=f"fused_g{gamma:g}_b{beta:g}",
                beta=beta,
                gamma=gamma,
                lm_skip_thresholds=lm_skip_thresholds if beta > 0.0 else (),
                lm_skip_gamma=gamma if beta > 0.0 else None,
            )
            sweep.append(res)

    best_fused = max(sweep, key=lambda r: (r["passed"], -r["broke"], -(r["beta"] or 0.0)))
    return {
        "summary": {
            "total": total,
            "multi_cand_total": multi_cand_total,
            "lattice_baseline_passed": base_passed,
            "lattice_baseline_pct": 100.0 * base_passed / total,
            "gold_in_pool": gold_in_pool,
            "oracle_pct": 100.0 * gold_in_pool / total,
            "rare_sense_total": rare_total,
        },
        "k2k_raw": k2k_raw,
        "lm_raw": lm_raw,
        "sweep": sweep,
        "best_fused": {
            "name": best_fused["name"],
            "beta": best_fused["beta"],
            "gamma": best_fused["gamma"],
            "passed": best_fused["passed"],
            "pct": best_fused["pct"],
            "net_pt": best_fused["net_pt"],
            "harm_rate": best_fused["harm_rate"],
        },
    }


def _fmt_harm(res: dict[str, Any]) -> str:
    if res["harm_rate"] is None:
        return "inf" if res["broke"] > 0 else "0.000"
    return f"{res['harm_rate']:.3f}"


def _fmt_pvalue(p: float) -> str:
    if p < 1e-3:
        return f"{p:.2e}"
    return f"{p:.4f}"


def _print_report(report: dict[str, Any], skipped: int) -> None:
    sm = report["summary"]
    warn = f" [WARN: N={sm['total']} < {MIN_RECOMMENDED_N}]" if sm["total"] < MIN_RECOMMENDED_N else ""
    print(
        f"Pools: N={sm['total']} (skipped={skipped}, multi_cand={sm['multi_cand_total']}){warn}, "
        f"lattice_base={sm['lattice_baseline_passed']}/{sm['total']} ({sm['lattice_baseline_pct']:.1f}%), "
        f"oracle_in_pool={sm['gold_in_pool']}/{sm['total']} ({sm['oracle_pct']:.1f}%), "
        f"rare_sense_total={sm['rare_sense_total']}"
    )
    print(
        f"{'config':<18} {'acc':>13} {'95% CI':>16} {'fix/brk':>9} {'net_pt':>7} "
        f"{'McNemar p':>10} {'harm':>6} {'rare':>12} {'margin':>7}"
    )
    for row in [report["k2k_raw"], report["lm_raw"], *report["sweep"]]:
        margin_s = f"{row['mean_top2_margin']:.3f}" if row["mean_top2_margin"] is not None else "n/a"
        rare_s = (
            f"{row['rare_sense_passed']}/{row['rare_sense_total']}"
            if row["rare_sense_total"] > 0
            else "0/0"
        )
        acc_s = f"{row['passed']}/{row['total']} ({row['pct']:.1f}%)"
        ci = row["ci_95"]
        ci_s = f"[{ci['ci_low'] * 100.0:.1f},{ci['ci_high'] * 100.0:.1f}%]"
        p_s = _fmt_pvalue(float(row["paired_vs_base"]["mcnemar_p"]))
        fb_s = f"+{row['fixed']}/-{row['broke']}"
        print(
            f"{row['name']:<18} {acc_s:>13} {ci_s:>16} {fb_s:>9} {row['net_pt']:>+6.2f}p "
            f"{p_s:>10} {_fmt_harm(row):>6} {rare_s:>12} {margin_s:>7}"
        )

    best = report["best_fused"]
    print(
        f"Best fused: {best['name']} -> {best['passed']}/{sm['total']} ({best['pct']:.1f}%, "
        f"net {best['net_pt']:+.2f} pt, N={sm['total']}){warn}"
    )

    sim_targets = [r for r in report["sweep"] if r.get("lm_skip_simulation")]
    if sim_targets:
        print("\nHigh-margin LM-skip simulation (skip LM when K2K+lat top2 margin >= threshold):")
        print(f"{'config':<18} {'thr':>5} {'skip_all':>10} {'skip_multi':>10} {'flips':>6} {'d_acc':>8} {'lost/gain':>9}")
        for r in sim_targets:
            if r["beta"] not in (0.5, 1.0, 1.5, 2.0) and r["name"] != best["name"]:
                continue
            for sr in r["lm_skip_simulation"]:
                print(
                    f"{r['name']:<18} {sr['threshold']:>5.1f} "
                    f"{sr['skip_frac_all']*100:>9.1f}% {sr['skip_frac_multi']*100:>9.1f}% "
                    f"{sr['rank_flips']:>6} {sr['delta_pt']:>+7.2f}p "
                    f"{sr['gold_lost']}/{sr['gold_gained']:>3}"
                )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate offline fused reranking over dump-pool JSONL.")
    p.add_argument("--input", required=True, help="Scored pool JSONL from yaime-cli dump-pool --reranker")
    p.add_argument("--betas", default=",".join(f"{b:g}" for b in DEFAULT_BETAS))
    p.add_argument("--gammas", default=",".join(f"{g:g}" for g in DEFAULT_GAMMAS))
    p.add_argument(
        "--lm-skip-thresholds",
        default=",".join(f"{t:g}" for t in DEFAULT_LM_SKIP_THRESHOLDS),
    )
    p.add_argument(
        "--short-reading-beta-min",
        type=float,
        default=1.0,
        help="Runtime short-reading beta floor for ctx + len(reading) <= 6 (0 disables)",
    )
    p.add_argument("--skip-unscored", action="store_true", help="Skip rows missing finite s_k2k/s_lm")
    p.add_argument("--out-json", default="", help="Optional path to write full JSON report")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    betas = tuple(_parse_float_list(args.betas))
    gammas = tuple(_parse_float_list(args.gammas))
    thresholds = tuple(_parse_float_list(args.lm_skip_thresholds))

    rows, skipped = load_scored_pools(Path(args.input), skip_unscored=args.skip_unscored)
    report = evaluate_pools(
        rows,
        betas=betas,
        gammas=gammas,
        lm_skip_thresholds=thresholds,
        short_reading_beta_min=args.short_reading_beta_min,
    )
    report["skipped_rows"] = skipped
    _print_report(report, skipped)

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote JSON report -> {out_path}")


if __name__ == "__main__":
    main()
