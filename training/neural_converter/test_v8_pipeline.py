#!/usr/bin/env python3
"""Unit tests for YAIME v8 corpus hygiene, <Y_HIST>, 16L zero-init expansion, and export guard."""

from __future__ import annotations

import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

import export_gguf  # noqa: E402
import prepare_clean_corpus as pcc  # noqa: E402
import prepare_lm_memmap  # noqa: E402
import pretokenize_memmap  # noqa: E402
import train_converter  # noqa: E402


class _FakeSP:
    """Minimal SentencePiece stub supporting v8 special tokens for unit tests."""

    def __init__(self) -> None:
        self._pieces = [
            "<unk>", "<s>", "</s>",
            "<Y_CTX>", "<Y_READ>", "<Y_OUT>",
            "<Y_HIST>", "<Y_SEP>",
            "<Y_SPARE_0>", "<Y_SPARE_1>", "<Y_SPARE_2>", "<Y_SPARE_3>",
        ]
        self._map = {p: i for i, p in enumerate(self._pieces)}

    def _id(self, s: str) -> int:
        if s not in self._map:
            self._map[s] = len(self._pieces)
            self._pieces.append(s)
        return self._map[s]

    def get_piece_size(self) -> int:
        return len(self._pieces)

    def bos_id(self) -> int:
        return 1

    def eos_id(self) -> int:
        return 2

    def unk_id(self) -> int:
        return 0

    def piece_to_id(self, p: str) -> int:
        return self._map.get(p, 0)

    def encode(self, text: str, out_type=int):
        return [self._id(ch) for ch in text]


class TestV8Pipeline(unittest.TestCase):
    def test_dict_tables_mozc_dir_ignores_tmp_and_loads_overlay(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            (d / "dictionary00.txt").write_text(
                "きそん\t1\t1\t4246\t既存\n"
                "きぞん\t1\t1\t5060\t既存\n"
                "きそん\t1\t1\t9000\t毀損\n",
                encoding="utf-8",
            )
            # Must be ignored even though it matches dictionary*.txt
            (d / "dictionary08.txt.tmp").write_text(
                "ぽいずん\t1\t1\t100\t毒データ\n",
                encoding="utf-8",
            )
            overlay = d / "overlay_dict.json"
            overlay.write_text(
                json.dumps(
                    {"ja_entries": [{"reading": "やいめ", "surface": "YAIME", "cost": 1600}]},
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            tables = pcc.load_dict_tables(d, overlay_json=overlay)
            self.assertIsNotNone(tables)
            assert tables is not None
            self.assertEqual(tables.surface_to_readings["既存"], {"きそん", "きぞん"})
            self.assertIn("既存", tables.reading_to_surfaces["きそん"])
            self.assertEqual(tables.best_surface_by_reading["きそん"], "既存")
            self.assertEqual(tables.best_surface_by_reading["やいめ"], "YAIME")
            self.assertNotIn("毒データ", tables.surface_to_readings)

    def test_ambiguous_pure_hira_uses_reading_to_surfaces(self) -> None:
        class _FakeMorph:
            def __init__(self, surf: str, read: str) -> None:
                self._s, self._r = surf, read
            def surface(self): return self._s
            def reading_form(self): return self._r
            def part_of_speech(self): return ("副詞", "一般")
            def normalized_form(self): return self._s
            def dictionary_form(self): return self._s

        class _FakeTok:
            def tokenize(self, s, mode):
                return [_FakeMorph("とりあえず", "トリアエズ"), _FakeMorph("ずんぺろ", "ズンペロ")]

        tables = pcc.DictTables(
            surface_to_readings={"取敢えず": {"とりあえず"}},
            reading_to_surfaces={"とりあえず": {"取敢えず"}},
            reading_surface_cost={("とりあえず", "取敢えず"): 5000},
            best_surface_by_reading={"とりあえず": "取敢えず"},
            _best_cost_by_reading={"とりあえず": 5000},
        )
        toks, flags = pcc._sudachi_tokenize_sentence_with_flags(
            _FakeTok(), None, "dummy", rng=None, recipe="v8", dict_tables=tables
        )
        self.assertEqual(toks, [("とりあえず", "とりあえず"), ("ずんぺろ", "ずんぺろ")])
        self.assertEqual(flags, [True, False])

    def test_idiomatic_multi_readings_and_exclusions(self) -> None:
        for forbidden in ("人気", "生物", "最中", "分別", "色紙", "上手", "下手", "開く", "辛い"):
            self.assertNotIn(forbidden, pcc.IDIOMATIC_MULTI_READINGS)
        for required in ("既存", "早急", "重複", "世論", "依存", "施策", "出生", "貼付", "漏洩", "固執", "発足", "代替"):
            self.assertIn(required, pcc.IDIOMATIC_MULTI_READINGS)
        # 70% Sudachi default, 30% alternate idiomatic reading
        picks = [
            pcc.sample_reading_with_priors(
                "既存", "きそん", random.Random(i), idiomatic_readings=True
            )
            for i in range(1000)
        ]
        kison = picks.count("きそん")
        kizon = picks.count("きぞん")
        self.assertGreater(kison, 620)
        self.assertLess(kison, 780)
        self.assertGreater(kizon, 220)
        self.assertEqual(kison + kizon, 1000)
        # Deterministic None rng returns Sudachi default
        self.assertEqual(
            pcc.sample_reading_with_priors("既存", "きそん", None, idiomatic_readings=True),
            "きそん",
        )

    def test_reading_char_length_cap_and_unctx_short_words(self) -> None:
        # 10 kanji morphemes each with 6-kana reading => 60 kana total
        tokens = [("漢字", "かんじかなが"), ("確認", "かくにんする")] * 6
        exs = pcc.extract_spans_from_tokens(
            tokens,
            rng=random.Random(7),
            ctx_ratio=0.70,
            min_span_chars=2,
            max_span_chars=36,
            long_span_ratio=0.20,
            pure_hira_ratio=1.0,
            homophone_boost=False,
            contextual_word_ratio=0.0,
            length_unit="reading",
            max_reading_chars=48,
            unctx_short_word_ratio=1.0,
            short_word_candidates={"漢字", "確認"},
        )
        self.assertTrue(exs)
        for ex in exs:
            self.assertLessEqual(len(ex["reading"]), 48, ex)
        self.assertTrue(any(ex["ctx"] == "" and ex["surface"] in ("漢字", "確認") for ex in exs))

    def test_dp_reachability_check(self) -> None:
        r2s = {
            "きかん": {"基幹", "機関"},
            "の": {"の"},
            "でーたべーす": {"データベース"},
        }
        self.assertTrue(pcc.surface_matches_reading_dp("きかんのでーたべーす", "基幹のデータベース", r2s))
        self.assertTrue(pcc.surface_matches_reading_dp("でーたべーす", "データベース", r2s))
        self.assertFalse(pcc.surface_matches_reading_dp("きかん", "未知語", r2s))

    def test_egov_modern_filter_and_mdn_cleaner_and_exclude_full(self) -> None:
        meiji = "明治二十二年法律第三十四号\n決闘ヲ挑ミタル者ハ二年以上五年以下ノ拘禁刑ニ処ス"
        modern = "製造物責任法\n第一条 この法律は、製造物の欠陥により人の生命、身体又は財産に係る被害が生じた場合について定める。"
        self.assertTrue(pcc.is_archaic_law_text(meiji, {"Era": "Meiji", "Year": 22}))
        self.assertTrue(pcc.is_archaic_law_text(meiji, None))
        self.assertFalse(pcc.is_archaic_law_text(modern, {"Era": "Heisei", "Year": 6}))

        raw_md = (
            "---\ntitle: テスト\nslug: web/api\n---\n\n"
            "{{APIRef(\"Fetch\")}}\n\n"
            "# Fetch API\n\n"
            "[詳細](https://example.com)を確認して `fetch()` を呼びます。\n\n"
            "```js\nfetch('/api');\n```\n"
        )
        cleaned = pcc.clean_mdn_markdown(raw_md)
        self.assertNotIn("title:", cleaned)
        self.assertNotIn("APIRef", cleaned)
        self.assertNotIn("fetch('/api')", cleaned)
        self.assertIn("詳細を確認して fetch() を呼びます。", cleaned)

        with tempfile.TemporaryDirectory() as td:
            fp = Path(td) / "excl.jsonl"
            fp.write_text(
                "\n".join([
                    json.dumps({"source": "wikipedia", "id": "43", "title": "コケ植物"}, ensure_ascii=False),
                    json.dumps({"source": "fineweb2_hq", "url": "https://example.jp/a/", "surface": "テスト文字列"}, ensure_ascii=False),
                ]),
                encoding="utf-8",
            )
            surfs, urls = pcc.load_exclude_jsonl([fp])
            self.assertEqual(surfs, {"テスト文字列"})
            self.assertEqual(urls, {"https://example.jp/a"})
            _, _, ids, titles = pcc.load_exclude_jsonl_full([fp])
            self.assertEqual(ids, {"43"})
            self.assertEqual(titles, {"コケ植物"})

    def test_hist_encoding_and_lm_view_prompt_masking(self) -> None:
        sp = _FakeSP()
        hist_toks = train_converter.encode_hist_tokens(
            sp,
            hist=["既存仕様"],
            hist_corr=[["きそん", "既存"]],
            reading_mode="char_kana",
            max_hist_tokens=96,
        )
        self.assertEqual(hist_toks[0], sp.piece_to_id("<Y_HIST>"))
        self.assertIn(sp.piece_to_id("<Y_SEP>"), hist_toks)
        self.assertIn(sp.piece_to_id("<Y_SPARE_0>"), hist_toks)

        ids, p_len, ctx_s, ctx_e = train_converter.encode_example_packed(
            sp, "文脈", "きそん", "既存", 128, reading_mode="char_kana",
            ctx_lm_weight=0.3, hist=["既存仕様"], hist_corr=[["きそん", "既存"]],
        )
        self.assertEqual(ids[0], sp.bos_id())
        self.assertEqual(ids[1], sp.piece_to_id("<Y_HIST>"))
        self.assertGreater(ctx_s, 1 + len(hist_toks))
        self.assertEqual(ids[ctx_s - 1], sp.piece_to_id("<Y_CTX>"))
        self.assertLess(ctx_e, p_len)

        with tempfile.TemporaryDirectory() as td:
            j = Path(td) / "ex.jsonl"
            j.write_text(
                json.dumps(
                    {"ctx": "前の文", "reading": "きそん", "surface": "既存", "hist": ["先行"]},
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            mm = Path(td) / "mm_lv"
            meta = pretokenize_memmap.pack_jsonl_to_memmap(j, sp, mm, max_seq_len=128, lm_view=True)
            self.assertEqual(meta["count"], 1)
            import array as arr_mod
            plens = arr_mod.array("H")
            plens.frombytes((mm / "prompt_lens.bin").read_bytes())
            # <s> + <Y_HIST> + 先行 + <Y_CTX> => prompt_len > 2 so <Y_HIST> is masked
            self.assertGreater(plens[0], 2)

    def test_doukun_iji_groups_clean_and_unique(self) -> None:
        seen: set[frozenset[str]] = set()
        for grp in pcc.DOUKUN_IJI_GROUPS:
            self.assertGreaterEqual(len(set(grp)), 2, f"degenerate group: {grp}")
            self.assertEqual(len(grp), len(set(grp)), f"duplicate entry in group: {grp}")
            key = frozenset(grp)
            self.assertNotIn(key, seen, f"duplicate group: {grp}")
            seen.add(key)
        for non_homophone in ("連絡", "方式", "論理", "把握", "判明", "徹底"):
            self.assertNotIn(non_homophone, pcc.DOUKUN_IJI_SURFACES)

    def test_large16_preset_and_attribution_guard(self) -> None:
        self.assertIn("large16", train_converter.MODEL_PRESETS)
        self.assertEqual(train_converter.MODEL_PRESETS["large16"]["n_layers"], 16)
        self.assertEqual(train_converter.MODEL_PRESETS["large16"]["hidden_size"], 768)

        with tempfile.TemporaryDirectory() as td:
            attr = Path(td) / "ATTRIBUTION.md"
            attr.write_text(
                "`HuggingFaceFW/fineweb-2`, `wikimedia/wikipedia`, `hotchpotch/fineweb-2-edu-japanese`",
                encoding="utf-8",
            )
            export_gguf.verify_attribution_consistency(
                "HuggingFaceFW/fineweb-2,wikimedia/wikipedia", attr
            )
            with self.assertRaises(ValueError):
                export_gguf.verify_attribution_consistency(
                    "HuggingFaceFW/fineweb-2,epfml/FineWeb2-HQ", attr
                )
            # Removing HuggingFaceFW/fineweb-2 must fail even though fineweb-2-edu-japanese remains
            attr_no_fw2 = Path(td) / "ATTRIBUTION_NO_FW2.md"
            attr_no_fw2.write_text("`hotchpotch/fineweb-2-edu-japanese`", encoding="utf-8")
            with self.assertRaises(ValueError):
                export_gguf.verify_attribution_consistency("HuggingFaceFW/fineweb-2", attr_no_fw2)
            with self.assertRaises(ValueError):
                export_gguf.verify_attribution_consistency("fineweb-2", attr_no_fw2)
            with self.assertRaises(ValueError):
                export_gguf.verify_attribution_consistency("   ", attr)

            # Repo models/ATTRIBUTION.md must cover all 7 canonical GREEN datasets
            repo_attr = SCRIPT_DIR.parent.parent / "models" / "ATTRIBUTION.md"
            export_gguf.verify_attribution_consistency(
                ",".join([
                    "wikimedia/wikipedia",
                    "HuggingFaceFW/fineweb-2",
                    "epfml/FineWeb2-HQ",
                    "hotchpotch/fineweb-2-edu-japanese",
                    "nlp-waseda/e_gov",
                    "mdn/translated-content",
                    "globis-university/aozorabunko-clean",
                ]),
                repo_attr,
            )

            # --release-strict requires fusion metadata, license, datasets, and attribution-md
            with self.assertRaises(ValueError):
                export_gguf.export_hf_to_gguf(
                    Path(td), Path(td) / "out.gguf", release_strict=True
                )

    def test_merge_shard_slices_and_uniform_val_sampling(self) -> None:
        sp = _FakeSP()
        # Pre-register all test characters so both shards share identical vocab_size
        sp.encode("てすとテストうぃき記事")
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            j1 = d / "fw2.jsonl"
            j2 = d / "wiki.jsonl"
            j1.write_text(
                "\n".join(json.dumps({"ctx": "", "reading": "てすと", "surface": "テスト"}) for _ in range(4)) + "\n",
                encoding="utf-8",
            )
            j2.write_text(
                "\n".join(json.dumps({"ctx": "", "reading": "うぃき", "surface": "記事"}) for _ in range(6)) + "\n",
                encoding="utf-8",
            )
            s1, s2, out = d / "fw2_0", d / "wiki_0", d / "merged"
            pretokenize_memmap.pack_jsonl_to_memmap(j1, sp, s1, max_seq_len=64)
            pretokenize_memmap.pack_jsonl_to_memmap(j2, sp, s2, max_seq_len=64)
            meta = pretokenize_memmap.merge_memmap_dirs([s1, s2], out)
            self.assertEqual(meta["shard_slices"], [{"name": "fw2_0", "count": 4}, {"name": "wiki_0", "count": 6}])

        idxs = train_converter._val_sample_indices(1000, 100, seed=20261223)
        self.assertEqual(len(idxs), 100)
        self.assertEqual(idxs, sorted(set(idxs)))
        self.assertGreater(max(idxs), 800)  # spans beyond head prefix
        self.assertEqual(idxs, train_converter._val_sample_indices(1000, 100, seed=20261223))

    def test_exclude_hashes_file(self) -> None:
        import hashlib
        surf = "これは封印テスト用の十二文字以上の文章です"
        read = "これはふういんてすとようのじゅうろくもじいじょうのよみです"
        sh = hashlib.sha256(pcc._norm_text(surf).encode("utf-8")).hexdigest()
        rh = hashlib.sha256(pcc._norm_text(read).encode("utf-8")).hexdigest()
        with tempfile.TemporaryDirectory() as td:
            hf = Path(td) / "excl_hashes.txt"
            hf.write_text(f"# comment\ns:{sh}\nr:{rh}\n", encoding="utf-8")
            s_set, r_set = pcc.load_exclude_hashes([hf])
            self.assertTrue(
                pcc.is_eval_leak("べつのよみ", surf, set(), set(), s_set, r_set)
            )
            self.assertTrue(
                pcc.is_eval_leak(read, "別の短い表層", set(), set(), s_set, r_set)
            )
            self.assertFalse(
                pcc.is_eval_leak("ふつうのよみ", "普通の文章テストテストテスト", set(), set(), s_set, r_set)
            )

    def test_resolve_resume_checkpoints_accepts_prev_only(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ckpt, prev, has_any = train_converter._resolve_resume_checkpoints(d)
            self.assertFalse(has_any)
            prev.write_bytes(b"backup")
            ckpt2, prev2, has_any2 = train_converter._resolve_resume_checkpoints(d)
            self.assertTrue(has_any2)
            self.assertEqual(ckpt, ckpt2)
            self.assertEqual(prev, prev2)
            prev.unlink()
            ckpt.write_bytes(b"main")
            _, _, has_any3 = train_converter._resolve_resume_checkpoints(d)
            self.assertTrue(has_any3)

    def test_evaluate_by_source_and_checkpoint_prev_fallback(self) -> None:
        try:
            import torch
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError:
            self.skipTest("torch/transformers not installed in this Python env")

        class _FakeMemmap:
            def __init__(self, items, slices):
                self._items = items
                self.meta = {"shard_slices": slices}
            def __len__(self): return len(self._items)
            def __getitem__(self, i): return self._items[i]

        cfg = LlamaConfig(
            vocab_size=32, hidden_size=16, intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
            max_position_embeddings=16, tie_word_embeddings=True,
        )
        m = LlamaForCausalLM(cfg).eval()
        items = [([1, 3, 4, 5, 2], 3) for _ in range(4)] + [([1, 6, 7, 8, 2], 3) for _ in range(6)]
        vs = _FakeMemmap(items, [{"name": "fw2_0", "count": 4}, {"name": "wiki_0", "count": 6}])
        weighted, per_src = train_converter.evaluate_by_source(
            m, vs, pad_id=2, device=torch.device("cpu"), amp_dtype=None, batch_size=2, per_source_limit=4
        )
        self.assertIn("fw2", per_src)
        self.assertIn("wiki", per_src)
        expected = (per_src["fw2"] * 4 + per_src["wiki"] * 6) / 10.0
        self.assertAlmostEqual(weighted, expected, places=5)

        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            ckpt_p, prev_p, has_any = train_converter._resolve_resume_checkpoints(d)
            self.assertFalse(has_any)
            ckpt_p.write_bytes(b"corrupt")
            torch.save({"step": 123}, prev_p)
            ckpt_p, prev_p, has_any = train_converter._resolve_resume_checkpoints(d)
            self.assertTrue(has_any)
            loaded, used = train_converter._load_resume_checkpoint(ckpt_p, prev_p, torch.device("cpu"))
            self.assertEqual(loaded["step"], 123)
            self.assertEqual(used, prev_p)

    def test_expand_llama_layers_zero_init_if_torch_available(self) -> None:
        try:
            import torch
            from transformers import LlamaConfig, LlamaForCausalLM
        except ImportError:
            self.skipTest("torch/transformers not installed in this Python env")

        torch.manual_seed(0)
        src_cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=32, tie_word_embeddings=True,
        )
        dst_cfg = LlamaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=32, tie_word_embeddings=True,
        )
        src = LlamaForCausalLM(src_cfg).eval()
        dst = train_converter.expand_llama_layers_zero_init(src, dst_cfg).eval()
        inp = torch.randint(0, 64, (2, 10))
        with torch.no_grad():
            diff = (src(inp).logits - dst(inp).logits).abs().max().item()
        self.assertLess(diff, 1e-4, f"step-0 logit diff too large: {diff}")

        # Verify gradients flow after 2 steps
        dst.train()
        opt = torch.optim.AdamW(dst.parameters(), lr=1e-3)
        for _ in range(2):
            opt.zero_grad()
            loss = dst(inp, labels=inp).loss
            loss.backward()
            opt.step()
        self.assertGreater(dst.model.layers[1].self_attn.o_proj.weight.abs().sum().item(), 0.0)

    def test_stage3_and_eval_pool_runtime_alignment(self) -> None:
        import eval_pool_rerank
        import train_stage3_fused

        # S3-1: effective_fusion_beta matches runtime short-reading floor
        self.assertEqual(train_stage3_fused.effective_fusion_beta(0.5, "左文脈", "みる", 1.0), 1.0)
        self.assertEqual(train_stage3_fused.effective_fusion_beta(1.25, "左文脈", "みる", 1.0), 1.25)
        self.assertEqual(train_stage3_fused.effective_fusion_beta(0.5, "", "みる", 1.0), 0.5)
        self.assertEqual(train_stage3_fused.effective_fusion_beta(0.5, "左文脈", "かがくはんおう", 1.0), 0.5)
        self.assertEqual(train_stage3_fused.effective_fusion_beta(0.0, "左文脈", "みる", 1.0), 0.0)

        # S3-3: per-candidate reading encoding uses candidate reading when provided
        sp = _FakeSP()
        enc_base = train_stage3_fused._encode_k2k_candidate(sp, "文脈", "はんおう", "反応", 64, reading_mode="shared_spm")
        enc_alt = train_stage3_fused._encode_k2k_candidate(sp, "文脈", "はんのう", "反応", 64, reading_mode="shared_spm")
        self.assertIsNotNone(enc_base)
        self.assertIsNotNone(enc_alt)
        self.assertNotEqual(enc_base, enc_alt)

        # S3-1/S3-2: eval_pool_rerank applies short-reading beta floor & never skips LM on multi-reading pools
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "pools.jsonl"
            rows_raw = [
                {
                    "ctx": "脈を",
                    "reading": "みる",
                    "base_surface": "見る",
                    "base_cost": 1000,
                    "gold": "診る",
                    "candidates": [
                        {"surface": "見る", "lattice_cost": 1000, "source": "base_path", "s_k2k": -1.0, "s_lm": -5.0},
                        {"surface": "診る", "lattice_cost": 1000, "source": "single_swap", "s_k2k": -2.5, "s_lm": -3.0},
                    ],
                },
                {
                    "ctx": "化学",
                    "reading": "はんおう",
                    "base_surface": "半王",
                    "base_cost": 1000,
                    "gold": "反応",
                    "candidates": [
                        {"surface": "半王", "reading": "はんおう", "lattice_cost": 1000, "source": "base_path", "s_k2k": -1.0, "s_lm": -10.0},
                        {"surface": "反応", "reading": "はんのう", "lattice_cost": 1000, "source": "existing_path", "s_k2k": -5.0, "s_lm": -1.0},
                    ],
                },
            ]
            p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_raw) + "\n", encoding="utf-8")
            rows, skipped = eval_pool_rerank.load_scored_pools(p)
            self.assertEqual(skipped, 0)
            self.assertTrue(rows[1]["has_multi_reading"])
            self.assertFalse(rows[0]["has_multi_reading"])

            # With flat beta=0.5, row 0 picks 見る (-3.5 > -4.0) while row 1 picks 反応 (-5.5 > -6.0) -> passed=1.
            # With runtime short-reading floor 1.0, row 0 flips to 診る (-5.5 > -6.0) -> passed=2.
            rep_flat = eval_pool_rerank.evaluate_pools(
                rows, betas=(0.5,), gammas=(1.0,), lm_skip_thresholds=(2.5,), short_reading_beta_min=0.0
            )
            rep_rt = eval_pool_rerank.evaluate_pools(
                rows, betas=(0.5,), gammas=(1.0,), lm_skip_thresholds=(2.5,), short_reading_beta_min=1.0
            )
            self.assertEqual(rep_flat["sweep"][0]["passed"], 1)
            self.assertEqual(rep_rt["sweep"][0]["passed"], 2)
            # Multi-reading row has K2K margin 4.0 >= 2.5, yet must NOT be LM-skipped
            self.assertEqual(rep_rt["sweep"][0]["lm_skip_simulation"][0]["skip_count_all"], 0)

    def test_stage3_kl_drift_helpers(self) -> None:
        import math
        import train_stage3_fused

        # Identical distribution -> KL == 0
        scores = [1.5, 0.2, -0.7]
        m = max(scores)
        exps = [math.exp(s - m) for s in scores]
        z = sum(exps)
        probs = [e / z for e in exps]
        kl_same = train_stage3_fused.compute_dev_kl_drift([probs], [scores])
        self.assertAlmostEqual(kl_same, 0.0, places=10)

        # Shifted distribution -> KL > 0
        kl_shifted = train_stage3_fused.compute_dev_kl_drift([probs], [[-1.0, 2.0, 0.5]])
        self.assertGreater(kl_shifted, 0.1)

        # Skips len < 2 and mismatched lengths; returns NaN when no valid pools
        import math

        self.assertTrue(
            math.isnan(
                train_stage3_fused.compute_dev_kl_drift(
                    [[1.0], [0.5, 0.5]], [[1.0], [0.1, 0.2, 0.3]]
                )
            )
        )
        kl_mixed = train_stage3_fused.compute_dev_kl_drift(
            [[1.0], [0.5, 0.5], probs],
            [[1.0], [0.1, 0.2, 0.3], [-1.0, 2.0, 0.5]],
        )
        self.assertAlmostEqual(kl_mixed, kl_shifted, places=10)

        # Patience window, non-finite drift, disabled at <= 0, and unconditional firing
        self.assertFalse(train_stage3_fused.should_stop_on_kl_drift([0.3, 0.3], 0.0, 1))
        self.assertFalse(train_stage3_fused.should_stop_on_kl_drift([0.3, 0.3], -0.1, 1))
        self.assertFalse(train_stage3_fused.should_stop_on_kl_drift([0.3], 0.25, 2))
        self.assertFalse(train_stage3_fused.should_stop_on_kl_drift([0.3, 0.25], 0.25, 2))
        self.assertFalse(train_stage3_fused.should_stop_on_kl_drift([0.3, 0.1, 0.4], 0.25, 2))
        self.assertTrue(train_stage3_fused.should_stop_on_kl_drift([0.1, 0.3, 0.4], 0.25, 2))
        self.assertTrue(train_stage3_fused.should_stop_on_kl_drift([0.3, float("nan")], 0.25, 2))
        self.assertTrue(train_stage3_fused.should_stop_on_kl_drift([0.26], 0.25, 1))

    def test_export_gguf_runtime_compat(self) -> None:
        vanilla = {
            "model.embed_tokens.weight": None,
            "model.layers.0.self_attn.q_proj.weight": None,
            "model.layers.0.self_attn.k_proj.weight": None,
            "model.layers.0.input_layernorm.weight": None,
            "model.norm.weight": None,
        }
        export_gguf.verify_runtime_compatible_weights(vanilla)

        with self.assertRaises(ValueError) as ctx_q:
            export_gguf.verify_runtime_compatible_weights(
                {**vanilla, "model.layers.0.self_attn.q_norm.weight": None}
            )
        self.assertIn("q_norm.weight", str(ctx_q.exception))

        with self.assertRaises(ValueError) as ctx_k:
            export_gguf.verify_runtime_compatible_weights(
                {**vanilla, "model.layers.3.self_attn.k_norm.weight": None}
            )
        self.assertIn("k_norm.weight", str(ctx_k.exception))

    def test_export_gguf_bf16_to_f32_if_numpy_available(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("numpy not installed in this Python env")

        vals = np.array([1.0, -2.5, 0.0], dtype=np.float32)
        u16 = (vals.view(np.uint32) >> 16).astype(np.uint16)
        out = export_gguf._bf16_uint16_to_f32(u16)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.tolist(), [1.0, -2.5, 0.0])

    def test_cli_flags_track_c(self) -> None:
        import train_stage3_fused

        # export_gguf alias flags
        eg_parser = export_gguf.build_arg_parser()
        a1 = eg_parser.parse_args(["--model-dir", "m", "--out", "o.gguf", "--release-strict"])
        a2 = eg_parser.parse_args(["--model-dir", "m", "--out", "o.gguf", "--strict-release"])
        self.assertTrue(a1.release_strict)
        self.assertTrue(a2.release_strict)

        # train_converter flags
        tc_parser = train_converter.build_arg_parser()
        tc_args = tc_parser.parse_args([
            "--out-dir", "out",
            "--schedule", "wsd",
            "--optimizer", "muon",
            "--muon-wd", "0.08",
            "--lm-eval-max-batches", "12",
        ])
        self.assertEqual(tc_args.schedule, "wsd")
        self.assertEqual(tc_args.optimizer, "muon")
        self.assertAlmostEqual(tc_args.muon_wd, 0.08)
        self.assertEqual(tc_args.lm_eval_max_batches, 12)
        tc_defaults = tc_parser.parse_args(["--out-dir", "out"])
        self.assertEqual(tc_defaults.schedule, "cosine")
        self.assertEqual(tc_defaults.optimizer, "adamw")
        self.assertEqual(tc_defaults.lm_eval_max_batches, 0)

        # train_stage3_fused flags
        s3_parser = train_stage3_fused.build_arg_parser()
        s3_args = s3_parser.parse_args([
            "--pool-jsonl", "p.jsonl",
            "--init-from", "i",
            "--out-dir", "o",
            "--max-kl-drift", "0.3",
            "--kl-drift-patience", "3",
            "--schedule", "wsd",
            "--anneal-kl-floor", "0.02",
        ])
        self.assertAlmostEqual(s3_args.max_kl_drift, 0.3)
        self.assertEqual(s3_args.kl_drift_patience, 3)
        self.assertEqual(s3_args.schedule, "wsd")
        self.assertAlmostEqual(s3_args.anneal_kl_floor, 0.02)
        s3_defaults = s3_parser.parse_args([
            "--pool-jsonl", "p.jsonl",
            "--init-from", "i",
            "--out-dir", "o",
        ])
        self.assertAlmostEqual(s3_defaults.max_kl_drift, 0.25)
        self.assertEqual(s3_defaults.kl_drift_patience, 2)


if __name__ == "__main__":
    unittest.main()
