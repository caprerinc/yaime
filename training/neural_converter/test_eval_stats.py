#!/usr/bin/env python3
# Copyright 2026 YAIME Authors
# SPDX-License-Identifier: Apache-2.0
"""Pure-stdlib unit tests for eval_stats.py and eval_pool_rerank.py integration."""

from __future__ import annotations

import io
from contextlib import redirect_stdout
import sys
import unittest
from pathlib import Path

CONVERTER_DIR = Path(__file__).resolve().parent
if str(CONVERTER_DIR) not in sys.path:
    sys.path.insert(0, str(CONVERTER_DIR))

import eval_pool_rerank  # noqa: E402
import eval_stats  # noqa: E402


class TestEvalStats(unittest.TestCase):
    def test_bootstrap_proportion_ci_degenerate_and_empty(self) -> None:
        empty = eval_stats.bootstrap_proportion_ci([])
        self.assertEqual(empty["n"], 0)
        self.assertEqual(empty["passed"], 0)
        self.assertEqual(empty["rate"], 0.0)
        self.assertEqual(empty["ci_low"], 0.0)
        self.assertEqual(empty["ci_high"], 0.0)
        self.assertTrue(empty["low_n_warning"])

        zeros = eval_stats.bootstrap_proportion_ci([0] * 40)
        self.assertEqual(zeros["rate"], 0.0)
        self.assertEqual(zeros["ci_low"], 0.0)
        self.assertEqual(zeros["ci_high"], 0.0)
        self.assertFalse(zeros["low_n_warning"])

        ones = eval_stats.bootstrap_proportion_ci([True] * 10)
        self.assertEqual(ones["rate"], 1.0)
        self.assertEqual(ones["ci_low"], 1.0)
        self.assertEqual(ones["ci_high"], 1.0)
        self.assertTrue(ones["low_n_warning"])

    def test_bootstrap_proportion_ci_bounds_and_reproducibility(self) -> None:
        outcomes = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1] * 3
        a = eval_stats.bootstrap_proportion_ci(outcomes, n_resamples=500, seed=123)
        b = eval_stats.bootstrap_proportion_ci(outcomes, n_resamples=500, seed=123)
        self.assertEqual(a, b)
        self.assertLessEqual(0.0, a["ci_low"])
        self.assertLessEqual(a["ci_low"], a["rate"])
        self.assertLessEqual(a["rate"], a["ci_high"])
        self.assertLessEqual(a["ci_high"], 1.0)
        self.assertEqual(a["n"], 36)
        self.assertFalse(a["low_n_warning"])

    def test_bootstrap_rejects_invalid_outcomes(self) -> None:
        with self.assertRaises(ValueError):
            eval_stats.bootstrap_proportion_ci([0, 2, 1])
        with self.assertRaises(ValueError):
            eval_stats.bootstrap_proportion_ci([0.5])  # type: ignore[list-item]

    def test_paired_bootstrap_diff_ci_directions(self) -> None:
        base = [0, 0, 0, 0, 1, 1, 1, 1, 0, 1]
        better = [1, 1, 1, 1, 1, 1, 1, 1, 0, 1]
        worse = [0, 0, 0, 0, 0, 0, 0, 0, 0, 1]

        pos = eval_stats.paired_bootstrap_diff_ci(base, better, n_resamples=1000, seed=7)
        self.assertEqual(pos["fixed"], 4)
        self.assertEqual(pos["broke"], 0)
        self.assertAlmostEqual(pos["diff"], 0.4)
        self.assertGreater(pos["ci_low"], 0.0)
        self.assertLessEqual(pos["ci_low"], pos["diff"])
        self.assertLessEqual(pos["diff"], pos["ci_high"])
        self.assertTrue(pos["low_n_warning"])

        neg = eval_stats.paired_bootstrap_diff_ci(base, worse, n_resamples=1000, seed=7)
        self.assertEqual(neg["fixed"], 0)
        self.assertEqual(neg["broke"], 4)
        self.assertAlmostEqual(neg["diff"], -0.4)
        self.assertLess(neg["ci_high"], 0.0)
        self.assertLessEqual(neg["ci_low"], neg["diff"])
        self.assertLessEqual(neg["diff"], neg["ci_high"])

        zero = eval_stats.paired_bootstrap_diff_ci(base, base, n_resamples=500, seed=7)
        self.assertEqual(zero["fixed"], 0)
        self.assertEqual(zero["broke"], 0)
        self.assertEqual(zero["diff"], 0.0)
        self.assertEqual(zero["ci_low"], 0.0)
        self.assertEqual(zero["ci_high"], 0.0)
        self.assertEqual(zero["mcnemar_p"], 1.0)

        with self.assertRaises(ValueError):
            eval_stats.paired_bootstrap_diff_ci([0, 1], [0])

    def test_exact_mcnemar_pvalue(self) -> None:
        self.assertEqual(eval_stats.exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertAlmostEqual(eval_stats.exact_mcnemar_pvalue(10, 0), 2.0 / 1024.0, places=12)
        self.assertAlmostEqual(eval_stats.exact_mcnemar_pvalue(0, 10), 2.0 / 1024.0, places=12)
        self.assertEqual(eval_stats.exact_mcnemar_pvalue(5, 5), 1.0)
        large_p = eval_stats.exact_mcnemar_pvalue(800, 600)
        self.assertGreater(large_p, 0.0)
        self.assertLess(large_p, 1e-6)
        self.assertLessEqual(large_p, 1.0)
        with self.assertRaises(ValueError):
            eval_stats.exact_mcnemar_pvalue(-1, 2)

    def test_format_rate_with_ci_includes_n_and_warning(self) -> None:
        low = eval_stats.bootstrap_proportion_ci([1, 0, 1, 1], n_resamples=200, seed=1)
        txt_low = eval_stats.format_rate_with_ci(low, pct=True)
        self.assertIn("N=4", txt_low)
        self.assertIn("[WARN: N=4 < 32]", txt_low)

        high = eval_stats.bootstrap_proportion_ci([1, 0] * 20, n_resamples=200, seed=1)
        txt_high = eval_stats.format_rate_with_ci(high, pct=False)
        self.assertIn("N=40", txt_high)
        self.assertNotIn("WARN", txt_high)

    def test_assert_eval_gate(self) -> None:
        eval_stats.assert_eval_gate("ok_gate", 0.85, 0.80, 100)
        eval_stats.assert_eval_gate("exact_gate", 0.80, 0.80, 1)
        with self.assertRaises(AssertionError) as ctx_fail:
            eval_stats.assert_eval_gate("low_gate", 0.79, 0.80, 50)
        self.assertIn("N=50", str(ctx_fail.exception))
        with self.assertRaises(AssertionError) as ctx_zero:
            eval_stats.assert_eval_gate("zero_n", 1.0, 0.5, 0)
        self.assertIn("N=0", str(ctx_zero.exception))

    def test_eval_pool_rerank_integration(self) -> None:
        rows = []
        for idx in range(10):
            base_is_gold = idx < 4
            gold = "正"
            alt = "誤"
            rows.append(
                {
                    "ctx": "文脈",
                    "reading": "せい",
                    "gold": gold,
                    "base_surface": gold if base_is_gold else alt,
                    "base_cost": 1000,
                    "has_ctx": True,
                    "has_multi_reading": False,
                    "candidates": [
                        {
                            "surface": gold,
                            "reading": "せい",
                            "lattice_cost": 1000 if base_is_gold else 1200,
                            "source": "dict",
                            "s_k2k": 2.0 if idx < 8 else -1.0,
                            "s_lm": 1.0,
                            "delta_lat": 0.0 if base_is_gold else 0.125,
                        },
                        {
                            "surface": alt,
                            "reading": "せい",
                            "lattice_cost": 1200 if base_is_gold else 1000,
                            "source": "dict",
                            "s_k2k": 0.0,
                            "s_lm": 0.0,
                            "delta_lat": 0.125 if base_is_gold else 0.0,
                        },
                    ],
                }
            )

        report = eval_pool_rerank.evaluate_pools(rows, betas=(0.0, 1.0), gammas=(1.0,))
        for key in ("summary", "k2k_raw", "lm_raw", "sweep", "best_fused"):
            self.assertIn(key, report)
        for key in (
            "name",
            "passed",
            "total",
            "pct",
            "fixed",
            "broke",
            "net",
            "net_pt",
            "harm_rate",
            "ci_95",
            "paired_vs_base",
            "low_n_warning",
        ):
            self.assertIn(key, report["k2k_raw"])
        self.assertTrue(report["k2k_raw"]["low_n_warning"])
        self.assertIn("diff_pt", report["k2k_raw"]["paired_vs_base"])
        self.assertIn("ci_95_pt", report["k2k_raw"]["paired_vs_base"])
        self.assertIn("mcnemar_p", report["k2k_raw"]["paired_vs_base"])

        buf = io.StringIO()
        with redirect_stdout(buf):
            eval_pool_rerank._print_report(report, skipped=0)
        rendered = buf.getvalue()
        self.assertIn("N=10", rendered)
        self.assertIn("[WARN: N=10 < 32]", rendered)
        self.assertIn("95% CI", rendered)
        self.assertIn("McNemar p", rendered)


if __name__ == "__main__":
    unittest.main()
