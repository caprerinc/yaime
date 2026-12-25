#!/usr/bin/env python3
# Copyright 2026 YAIME Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib statistical evaluation utilities for YAIME converter experiments."""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

MIN_RECOMMENDED_N = 32


def _normalize_outcomes(outcomes: Sequence[int | bool]) -> list[int]:
    """Validate and coerce binary outcomes to a list of 0/1 integers."""
    normalized: list[int] = []
    for idx, value in enumerate(outcomes):
        if isinstance(value, bool):
            normalized.append(1 if value else 0)
        elif isinstance(value, int) and value in (0, 1):
            normalized.append(value)
        else:
            raise ValueError(f"Outcome at index {idx} must be bool or 0/1 int, got {value!r}")
    return normalized


def _validate_bootstrap_args(n_resamples: int, alpha: float) -> None:
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError(f"n_resamples must be a positive int, got {n_resamples!r}")
    if not math.isfinite(alpha) or not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be strictly between 0 and 1, got {alpha!r}")


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Linear-interpolated percentile matching standard quantile conventions."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def exact_mcnemar_pvalue(fixed: int, broke: int) -> float:
    """Exact two-sided McNemar p-value computed in log-space without overflow.

    Evaluates P(|X - n/2| >= |k - n/2|) for X ~ Binomial(n=fixed+broke, p=0.5)
    using math.lgamma and log-sum-exp so large discordant counts never overflow.
    """
    if isinstance(fixed, bool) or not isinstance(fixed, int) or fixed < 0:
        raise ValueError(f"fixed must be a non-negative int, got {fixed!r}")
    if isinstance(broke, bool) or not isinstance(broke, int) or broke < 0:
        raise ValueError(f"broke must be a non-negative int, got {broke!r}")

    n = fixed + broke
    if n == 0:
        return 1.0

    k = min(fixed, broke)
    if 2 * k == n:
        return 1.0

    log_denom = n * math.log(2.0)
    log_n_fact = math.lgamma(n + 1)
    log_terms = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) - log_denom
        for i in range(k + 1)
    ]
    max_lt = max(log_terms)
    one_sided = math.exp(max_lt) * sum(math.exp(lt - max_lt) for lt in log_terms)
    return min(1.0, max(0.0, 2.0 * one_sided))


def bootstrap_proportion_ci(
    outcomes: Sequence[int | bool],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute a nonparametric bootstrap confidence interval for a binary rate."""
    _validate_bootstrap_args(n_resamples, alpha)
    vals = _normalize_outcomes(outcomes)
    n = len(vals)
    if n == 0:
        return {
            "n": 0,
            "passed": 0,
            "rate": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "alpha": alpha,
            "n_resamples": n_resamples,
            "low_n_warning": True,
        }

    passed = sum(vals)
    rate = passed / n
    if passed == 0 or passed == n:
        ci_low = rate
        ci_high = rate
    else:
        rng = random.Random(seed)
        boot = [sum(rng.choices(vals, k=n)) / n for _ in range(n_resamples)]
        boot.sort()
        ci_low = _percentile(boot, alpha / 2.0)
        ci_high = _percentile(boot, 1.0 - alpha / 2.0)

    return {
        "n": n,
        "passed": passed,
        "rate": rate,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "alpha": alpha,
        "n_resamples": n_resamples,
        "low_n_warning": n < MIN_RECOMMENDED_N,
    }


def paired_bootstrap_diff_ci(
    baseline: Sequence[int | bool],
    candidate: Sequence[int | bool],
    n_resamples: int = 2000,
    alpha: float = 0.05,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired bootstrap CI and exact McNemar p-value for (candidate - baseline)."""
    _validate_bootstrap_args(n_resamples, alpha)
    base = _normalize_outcomes(baseline)
    cand = _normalize_outcomes(candidate)
    if len(base) != len(cand):
        raise ValueError(
            f"baseline and candidate must have equal length, got {len(base)} vs {len(cand)}"
        )

    n = len(base)
    if n == 0:
        return {
            "n": 0,
            "fixed": 0,
            "broke": 0,
            "diff": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "mcnemar_p": 1.0,
            "alpha": alpha,
            "n_resamples": n_resamples,
            "low_n_warning": True,
        }

    fixed = 0
    broke = 0
    diffs: list[int] = []
    for b, c in zip(base, cand):
        d = c - b
        diffs.append(d)
        if d == 1:
            fixed += 1
        elif d == -1:
            broke += 1

    diff = (fixed - broke) / n
    first = diffs[0]
    if all(d == first for d in diffs):
        ci_low = float(first)
        ci_high = float(first)
    else:
        rng = random.Random(seed)
        boot = [sum(rng.choices(diffs, k=n)) / n for _ in range(n_resamples)]
        boot.sort()
        ci_low = _percentile(boot, alpha / 2.0)
        ci_high = _percentile(boot, 1.0 - alpha / 2.0)

    return {
        "n": n,
        "fixed": fixed,
        "broke": broke,
        "diff": diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "mcnemar_p": exact_mcnemar_pvalue(fixed, broke),
        "alpha": alpha,
        "n_resamples": n_resamples,
        "low_n_warning": n < MIN_RECOMMENDED_N,
    }


def format_rate_with_ci(stats: dict[str, Any], pct: bool = True) -> str:
    """Format a proportion CI dict with explicit sample size N and low-N warning."""
    n = int(stats["n"])
    rate = float(stats["rate"])
    lo = float(stats["ci_low"])
    hi = float(stats["ci_high"])
    alpha = float(stats.get("alpha", 0.05))
    ci_label = int(round((1.0 - alpha) * 100.0))

    if pct:
        body = f"{rate * 100.0:.1f}% ({ci_label}% CI [{lo * 100.0:.1f}%, {hi * 100.0:.1f}%], N={n})"
    else:
        body = f"{rate:.4f} ({ci_label}% CI [{lo:.4f}, {hi:.4f}], N={n})"

    if n < MIN_RECOMMENDED_N:
        body += f" [WARN: N={n} < {MIN_RECOMMENDED_N}]"
    return body


def assert_eval_gate(name: str, observed: float, min_threshold: float, n: int) -> None:
    """Enforce a strict non-relaxing minimum evaluation threshold."""
    if isinstance(n, bool) or not isinstance(n, int) or n <= 0:
        raise AssertionError(
            f"Eval gate failed for {name}: invalid sample size N={n} "
            f"(observed={observed!r}, threshold>={min_threshold:.4f})"
        )
    if not math.isfinite(observed) or not math.isfinite(min_threshold):
        raise AssertionError(
            f"Eval gate failed for {name}: non-finite metric/threshold "
            f"(observed={observed!r}, threshold>={min_threshold!r}, N={n})"
        )
    if observed < min_threshold:
        raise AssertionError(
            f"Eval gate failed for {name}: observed={observed:.4f} < "
            f"threshold={min_threshold:.4f} (N={n})"
        )
