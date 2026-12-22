#!/usr/bin/env python3
"""Unit tests for Tier 3 FineWeb2-HQ / Edu loaders, dedup, holdout exclusion, and long-span sampling."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_clean_corpus as pcc


class TestTier3Corpus(unittest.TestCase):
    def test_long_span_ratio_shifts_length_distribution(self) -> None:
        # Build a 40-morpheme Japanese sentence sequence
        base = [
            ("基幹", "きかん"), ("システム", "しすてむ"), ("の", "の"), ("移行", "いこう"),
            ("計画", "けいかく"), ("を", "を"), ("確認", "かくにん"), ("して", "して"),
            ("最新", "さいしん"), ("の", "の"), ("検証", "けんしょう"), ("結果", "けっか"),
            ("を", "を"), ("関係", "かんけい"), ("各所", "かくしょ"), ("へ", "へ"),
            ("共有", "きょうゆう"), ("いたし", "いたし"), ("ます", "ます"), ("。", "。"),
        ]
        tokens = [t for t in base if t[0] != "。"] * 3

        def avg_len(long_ratio: float) -> float:
            rng = random.Random(12345)
            lens: list[int] = []
            for _ in range(40):
                exs = pcc.extract_spans_from_tokens(
                    tokens,
                    rng=rng,
                    ctx_ratio=0.5,
                    min_span_chars=2,
                    max_span_chars=36,
                    short_span_ratio=0.25,
                    long_span_ratio=long_ratio,
                    contextual_word_ratio=0.0,
                    pure_hira_ratio=1.0,
                    homophone_boost=False,
                )
                lens.extend(len(ex["surface"]) for ex in exs)
            return sum(lens) / max(1, len(lens))

        low = avg_len(0.0)
        high = avg_len(0.55)
        self.assertGreater(high, low, f"expected long_span_ratio to raise mean length ({low} -> {high})")

    def test_filter_web_doc_row_wikimedia_score_and_exclude(self) -> None:
        body = "基幹システムの移行計画を関係各所と確認し、検証手順書を更新しました。" * 2
        self.assertIsNone(
            pcc.filter_web_doc_row({"url": "https://ja.wikipedia.org/wiki/Test", "text": body})
        )
        self.assertIsNone(
            pcc.filter_web_doc_row({"url": "https://commons.wikimedia.org/wiki/File:A", "text": body})
        )
        self.assertIsNone(
            pcc.filter_web_doc_row({"url": "https://example.jp/doc", "text": body, "score": 1.2}, min_score=2.5)
        )
        self.assertIsNone(
            pcc.filter_web_doc_row(
                {"url": "https://example.jp/holdout/", "text": body, "score": 4.0},
                min_score=2.0,
                blocked_urls={"https://example.jp/holdout"},
            )
        )
        kept = pcc.filter_web_doc_row(
            {"id": "d1", "url": "https://example.jp/biz/", "text": body, "score": 3.5},
            min_score=2.5,
            blocked_urls={"https://example.jp/holdout"},
        )
        self.assertIsNotNone(kept)
        self.assertEqual(kept[0], "d1")
        self.assertEqual(kept[1], "https://example.jp/biz")

    def test_doc_deduper_and_exclude_jsonl(self) -> None:
        dedup = pcc.DocDeduper(max_hashes=100)
        t1 = "これは非常に長いテスト文書であり、重複検出の動作確認に使用します。" * 3
        t2 = "これは非常に長いテスト文書であり、重複検出の動作確認に使用します。" * 3
        t3 = "まったく別の業務報告書の本文で、システム更新と保守点検について述べています。" * 3
        self.assertFalse(dedup.is_dup_and_record("https://a.example/1", t1))
        # Same URL
        self.assertTrue(dedup.is_dup_and_record("https://a.example/1", t3))
        # Different URL, identical prefix
        self.assertTrue(dedup.is_dup_and_record("https://b.example/2", t2))
        # Distinct URL and text
        self.assertFalse(dedup.is_dup_and_record("https://c.example/3", t3))

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "holdout.jsonl"
            fp.write_text(
                json.dumps({"surface": "検証用の表面文字列", "url": "https://holdout.example/page/"}, ensure_ascii=False)
                + "\n"
                + json.dumps({"surface": "短"}, ensure_ascii=False)
                + "\n",
                encoding="utf-8",
            )
            surfs, urls = pcc.load_exclude_jsonl([fp])
            self.assertIn("検証用の表面文字列", surfs)
            self.assertNotIn("短", surfs)
            self.assertIn("https://holdout.example/page", urls)


if __name__ == "__main__":
    unittest.main()
