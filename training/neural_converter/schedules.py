#!/usr/bin/env python3
"""Pure-stdlib learning rate schedules, annealing, and optimizer group helpers.

Clean-room Apache-2.0 utilities shared across YAIME training backends.
Only stdlib modules are imported at module import time; NumPy is imported
lazily inside ``newton_schulz5_np``.
"""

from __future__ import annotations

import math

_NO_DECAY_SUBSTRINGS = ("norm", "embed", "lm_head", "bias")
_NS5_A = 3.4445
_NS5_B = -4.7750
_NS5_C = 2.0315


def cosine_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    min_ratio: float = 0.1,
) -> float:
    """Linear warmup followed by cosine decay to ``base_lr * min_ratio``."""
    base = float(base_lr)
    mr = float(min_ratio)
    if step < warmup_steps and warmup_steps > 0:
        return base * float(step + 1) / float(warmup_steps)
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base * (mr + (1.0 - mr) * cosine)


def wsd_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    decay_frac: float = 0.2,
    min_ratio: float = 0.0,
) -> float:
    """Warmup-Stable-Decay (WSD) schedule with linear cooldown.

    - Warmup (``step < warmup_steps`` and ``warmup_steps > 0``): linear ramp
      ``base_lr * (step + 1) / warmup_steps``.
    - Stable (``warmup_steps <= step < decay_start``): constant ``base_lr``.
    - Decay (``step >= decay_start``): linear decay from ``base_lr`` down to
      ``base_lr * min_ratio``, reaching ``base_lr * min_ratio`` at
      ``step == total_steps - 1`` (and for ``step >= total_steps``).
    """
    base = float(base_lr)
    mr = float(min_ratio)
    if step < warmup_steps and warmup_steps > 0:
        return base * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return base * mr
    if decay_frac <= 0.0:
        return base

    available = max(0, total_steps - warmup_steps)
    decay_steps = min(max(1, int(round(total_steps * decay_frac))), available)
    if decay_steps <= 0:
        return base * mr

    decay_start = max(warmup_steps, total_steps - decay_steps)
    if step < decay_start:
        return base

    if decay_steps <= 1:
        progress = 1.0
    else:
        progress = float(step - decay_start) / float(decay_steps - 1)
    progress = min(max(progress, 0.0), 1.0)
    return base * (1.0 - progress * (1.0 - mr))


def compute_lr(
    step: int,
    total_steps: int,
    warmup_steps: int,
    base_lr: float,
    schedule: str = "cosine",
    decay_frac: float = 0.2,
    min_ratio: float | None = None,
) -> float:
    """Dispatch LR computation for ``cosine`` (default min_ratio=0.1) or ``wsd`` (0.0)."""
    sched = str(schedule).lower()
    if sched == "cosine":
        eff_min = 0.1 if min_ratio is None else float(min_ratio)
        return cosine_lr(step, total_steps, warmup_steps, base_lr, min_ratio=eff_min)
    if sched == "wsd":
        eff_min = 0.0 if min_ratio is None else float(min_ratio)
        return wsd_lr(
            step,
            total_steps,
            warmup_steps,
            base_lr,
            decay_frac=decay_frac,
            min_ratio=eff_min,
        )
    raise ValueError(f"Unknown LR schedule: {schedule!r} (expected 'cosine' or 'wsd')")


def decay_phase_anneal(
    step: int,
    total_steps: int,
    decay_frac: float,
    start_val: float,
    end_val: float,
) -> float:
    """Linearly anneal a scalar from ``start_val`` to ``end_val`` over the WSD decay window.

    Returns ``start_val`` before ``decay_start = total_steps - int(round(total_steps * decay_frac))``,
    and reaches ``end_val`` at ``step >= total_steps - 1``.
    """
    s_val = float(start_val)
    e_val = float(end_val)
    if total_steps <= 0 or decay_frac <= 0.0:
        return s_val
    decay_steps = int(round(total_steps * decay_frac))
    if decay_steps <= 0:
        return s_val
    decay_start = max(0, total_steps - decay_steps)
    if step < decay_start:
        return s_val
    if decay_steps <= 1 or step >= total_steps - 1:
        return e_val
    denom = max(1, (total_steps - 1) - decay_start)
    progress = min(max(float(step - decay_start) / float(denom), 0.0), 1.0)
    return s_val + progress * (e_val - s_val)


def classify_param_group(name: str, shape: tuple[int, ...]) -> str:
    """Classify a parameter tensor into ``muon``, ``adamw_decay``, or ``adamw_no_decay``."""
    lowered = name.lower()
    if len(shape) < 2 or any(tok in lowered for tok in _NO_DECAY_SUBSTRINGS):
        return "adamw_no_decay"
    if len(shape) == 2:
        return "muon"
    return "adamw_decay"


def muon_rms_scale(rows: int, cols: int, consistent_rms: float = 0.2) -> float:
    """Scale factor matching Muon update RMS across matrix shapes."""
    return float(consistent_rms) * math.sqrt(float(max(1, rows, cols)))


def newton_schulz5_np(g, steps: int = 5, eps: float = 1e-7):
    """Pure-NumPy 5-step quintic Newton-Schulz orthogonalization.

    Transposes internally when ``rows > cols``, guards division by ``max(norm, eps)``,
    does not mutate ``g``, and returns a ``float32`` NumPy array of the original shape.
    """
    import numpy as np

    x = np.array(g, dtype=np.float32, copy=True)
    if x.ndim != 2:
        raise ValueError(f"newton_schulz5_np expects a 2D array, got shape {x.shape}")
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    norm = float(np.linalg.norm(x))
    x = x / max(norm, float(eps))
    for _ in range(int(steps)):
        gram = x @ x.T
        b_mat = _NS5_B * gram + _NS5_C * (gram @ gram)
        x = _NS5_A * x + b_mat @ x
    if transposed:
        x = x.T
    return np.asarray(x, dtype=np.float32)
