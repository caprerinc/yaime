#!/usr/bin/env python3
"""Unit tests for YAIME schedules and clean-room pure-JAX training stack.

Tests in ``TestSchedules`` use only stdlib (and optionally NumPy) so they
always run on macOS CI with no JAX installed. JAX/Optax/safetensors tests are
guarded cleanly via ``unittest.skipUnless(HAS_JAX, ...)``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import schedules  # noqa: E402

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_JAX = all(
    importlib.util.find_spec(mod) is not None
    for mod in ("jax", "optax", "safetensors", "numpy")
)
HAS_SPM = importlib.util.find_spec("sentencepiece") is not None

_REPO_ROOT = _THIS_DIR.parent.parent
_YAIME_CLI = _REPO_ROOT / "target" / "release" / "yaime-cli"


def _write_synthetic_memmap(
    target_dir: Path,
    samples: list[tuple[list[int], int, bool]],
    shard_slices: list[dict] | None = None,
    vocab_size: int = 128,
) -> Path:
    import numpy as np

    target_dir.mkdir(parents=True, exist_ok=True)
    tokens: list[int] = []
    offsets = [0]
    prompt_lens: list[int] = []
    pure_hira: list[int] = []
    for ids, plen, is_ph in samples:
        tokens.extend(ids)
        offsets.append(len(tokens))
        prompt_lens.append(plen)
        pure_hira.append(1 if is_ph else 0)
    np.asarray(tokens, dtype=np.uint16).tofile(target_dir / "tokens.bin")
    np.asarray(offsets, dtype=np.uint64).tofile(target_dir / "offsets.bin")
    np.asarray(prompt_lens, dtype=np.uint16).tofile(target_dir / "prompt_lens.bin")
    np.asarray(pure_hira, dtype=np.uint8).tofile(target_dir / "is_pure_hira.bin")
    meta = {
        "count": len(samples),
        "dtype": "uint16",
        "vocab_size": vocab_size,
    }
    if shard_slices is not None:
        meta["shard_slices"] = shard_slices
    (target_dir / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return target_dir


class TestSchedules(unittest.TestCase):
    def test_cosine_lr_and_dispatch(self) -> None:
        self.assertAlmostEqual(schedules.cosine_lr(0, 100, 10, 1e-3), 1e-4, places=12)
        self.assertAlmostEqual(schedules.cosine_lr(9, 100, 10, 1e-3), 1e-3, places=12)
        mid = schedules.cosine_lr(55, 100, 10, 1e-3, min_ratio=0.1)
        self.assertAlmostEqual(mid, 1e-3 * 0.55, places=12)
        end = schedules.cosine_lr(100, 100, 10, 1e-3, min_ratio=0.1)
        self.assertAlmostEqual(end, 1e-4, places=12)
        self.assertAlmostEqual(
            schedules.compute_lr(100, 100, 10, 1e-3, schedule="cosine"),
            1e-4,
            places=12,
        )
        with self.assertRaises(ValueError):
            schedules.compute_lr(0, 10, 2, 1e-3, schedule="linear_unknown")

    def test_wsd_lr_warmup_stable_decay_and_edge_cases(self) -> None:
        # Warmup -> stable plateau -> linear decay reaching min_ratio at total_steps - 1
        self.assertAlmostEqual(schedules.wsd_lr(0, 100, 10, 1e-3, 0.2, 0.0), 1e-4, places=12)
        self.assertAlmostEqual(schedules.wsd_lr(9, 100, 10, 1e-3, 0.2, 0.0), 1e-3, places=12)
        self.assertAlmostEqual(schedules.wsd_lr(10, 100, 10, 1e-3, 0.2, 0.0), 1e-3, places=12)
        self.assertAlmostEqual(schedules.wsd_lr(79, 100, 10, 1e-3, 0.2, 0.0), 1e-3, places=12)
        self.assertAlmostEqual(schedules.wsd_lr(80, 100, 10, 1e-3, 0.2, 0.0), 1e-3, places=12)
        self.assertAlmostEqual(schedules.wsd_lr(99, 100, 10, 1e-3, 0.2, 0.0), 0.0, places=12)
        self.assertAlmostEqual(schedules.wsd_lr(120, 100, 10, 1e-3, 0.2, 0.0), 0.0, places=12)
        self.assertAlmostEqual(
            schedules.compute_lr(99, 100, 10, 1e-3, schedule="wsd", decay_frac=0.2),
            0.0,
            places=12,
        )
        # Non-zero min_ratio
        self.assertAlmostEqual(schedules.wsd_lr(99, 100, 10, 1e-3, 0.2, 0.1), 1e-4, places=12)
        # Monotonic decrease across decay window
        vals = [schedules.wsd_lr(s, 100, 10, 1e-3, 0.2, 0.1) for s in range(80, 100)]
        for a, b in zip(vals, vals[1:]):
            self.assertGreater(a, b)
        # decay_frac <= 0 -> constant after warmup
        self.assertAlmostEqual(schedules.wsd_lr(50, 100, 10, 1e-3, 0.0, 0.0), 1e-3, places=12)
        # total_steps <= warmup_steps -> min_ratio after warmup
        self.assertAlmostEqual(schedules.wsd_lr(10, 10, 10, 1e-3, 0.2, 0.05), 5e-5, places=12)
        self.assertAlmostEqual(schedules.wsd_lr(5, 10, 10, 1e-3, 0.2, 0.05), 6e-4, places=12)
        # single decay step reaches min_ratio at last step
        self.assertAlmostEqual(schedules.wsd_lr(9, 10, 9, 1e-3, 0.2, 0.0), 0.0, places=12)

    def test_decay_phase_anneal(self) -> None:
        self.assertAlmostEqual(schedules.decay_phase_anneal(0, 100, 0.2, 0.2, 0.02), 0.2, places=12)
        self.assertAlmostEqual(schedules.decay_phase_anneal(79, 100, 0.2, 0.2, 0.02), 0.2, places=12)
        self.assertAlmostEqual(schedules.decay_phase_anneal(80, 100, 0.2, 0.2, 0.02), 0.2, places=12)
        mid = schedules.decay_phase_anneal(90, 100, 0.2, 0.2, 0.02)
        self.assertTrue(0.02 < mid < 0.2)
        self.assertAlmostEqual(schedules.decay_phase_anneal(99, 100, 0.2, 0.2, 0.02), 0.02, places=12)
        self.assertAlmostEqual(schedules.decay_phase_anneal(150, 100, 0.2, 0.2, 0.02), 0.02, places=12)
        self.assertAlmostEqual(schedules.decay_phase_anneal(99, 100, 0.0, 0.2, 0.02), 0.2, places=12)

    def test_classify_param_group_and_muon_rms_scale(self) -> None:
        self.assertEqual(schedules.classify_param_group("model.embed_tokens.weight", (100, 64)), "adamw_no_decay")
        self.assertEqual(schedules.classify_param_group("lm_head.weight", (100, 64)), "adamw_no_decay")
        self.assertEqual(schedules.classify_param_group("model.layers.0.input_layernorm.weight", (64,)), "adamw_no_decay")
        self.assertEqual(schedules.classify_param_group("model.layers.0.self_attn.q_norm.weight", (32,)), "adamw_no_decay")
        self.assertEqual(schedules.classify_param_group("model.layers.0.self_attn.q_proj.weight", (64, 64)), "muon")
        self.assertEqual(schedules.classify_param_group("model.layers.0.mlp.down_proj.weight", (64, 128)), "muon")
        self.assertEqual(schedules.classify_param_group("model.layers.0.proj.bias", (64, 64)), "adamw_no_decay")
        self.assertEqual(schedules.classify_param_group("model.layers.0.conv.weight", (64, 32, 3)), "adamw_decay")

        self.assertAlmostEqual(schedules.muon_rms_scale(64, 128, 0.2), 0.2 * math.sqrt(128.0), places=12)
        self.assertAlmostEqual(schedules.muon_rms_scale(128, 64, 0.2), 0.2 * math.sqrt(128.0), places=12)
        self.assertAlmostEqual(schedules.muon_rms_scale(0, 0, 0.2), 0.2, places=12)

    @unittest.skipUnless(HAS_NUMPY, "numpy not installed")
    def test_newton_schulz5_np(self) -> None:
        import numpy as np

        rng = np.random.default_rng(7)
        for shape in ((16, 8), (8, 16)):
            g = rng.standard_normal(shape).astype(np.float64)
            g_copy = g.copy()
            out = schedules.newton_schulz5_np(g, steps=5)
            self.assertEqual(out.shape, shape)
            self.assertEqual(out.dtype, np.float32)
            self.assertTrue(np.array_equal(g, g_copy))
            svals = np.linalg.svd(out, compute_uv=False)
            self.assertTrue(np.all(np.isfinite(svals)))
            self.assertTrue(np.all(svals > 0.5))
            self.assertTrue(np.all(svals < 1.35))

        zeros = np.zeros((8, 8), dtype=np.float32)
        z_out = schedules.newton_schulz5_np(zeros, steps=5)
        self.assertTrue(np.all(z_out == 0.0))


@unittest.skipUnless(HAS_JAX, "jax/optax/safetensors not installed")
class TestJaxStack(unittest.TestCase):
    def test_jax_model_forward_and_zero_init_expansion(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax_model import (
            LlamaJaxConfig,
            expand_jax_layers_zero_init,
            init_llama_params,
            llama_forward,
        )

        src_cfg = LlamaJaxConfig.from_preset(
            "tiny", vocab_size=128, max_position_embeddings=32, qk_norm=False, compute_dtype="float32"
        )
        dst_cfg = LlamaJaxConfig(
            vocab_size=128,
            hidden_size=src_cfg.hidden_size,
            intermediate_size=src_cfg.intermediate_size,
            num_hidden_layers=4,
            num_attention_heads=src_cfg.num_attention_heads,
            num_key_value_heads=src_cfg.num_key_value_heads,
            max_position_embeddings=32,
            qk_norm=False,
            compute_dtype="float32",
        )
        src_params = init_llama_params(jax.random.PRNGKey(0), src_cfg)
        self.assertFalse(any("q_norm" in k or "k_norm" in k for k in src_params))
        dst_params = expand_jax_layers_zero_init(src_params, src_cfg, dst_cfg)
        self.assertEqual(
            len([k for k in dst_params if k.endswith(".self_attn.q_proj.weight")]),
            4,
        )
        inp = jnp.asarray([[1, 5, 7, 2, 2, 2], [1, 8, 9, 10, 2, 2]], dtype=jnp.int32)
        mask = jnp.asarray([[1, 1, 1, 1, 0, 0], [1, 1, 1, 1, 1, 0]], dtype=jnp.int32)
        src_logits = llama_forward(src_params, src_cfg, inp, attention_mask=mask)
        dst_logits = llama_forward(dst_params, dst_cfg, inp, attention_mask=mask)
        max_diff = float(jnp.max(jnp.abs(src_logits - dst_logits)))
        self.assertLess(max_diff, 1e-5)

        qk_cfg = LlamaJaxConfig.from_preset(
            "tiny", vocab_size=128, max_position_embeddings=32, qk_norm=True, compute_dtype="float32"
        )
        qk_params = init_llama_params(jax.random.PRNGKey(1), qk_cfg)
        self.assertIn("model.layers.0.self_attn.q_norm.weight", qk_params)
        self.assertIn("model.layers.0.self_attn.k_norm.weight", qk_params)
        full_pad_mask = jnp.asarray([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=jnp.int32)
        qk_logits = llama_forward(qk_params, qk_cfg, inp[:, :4], attention_mask=full_pad_mask)
        self.assertTrue(bool(jnp.all(jnp.isfinite(qk_logits))))

    def test_jax_muon_adamw_stage1_stage2_and_prev_fallback_resume(self) -> None:
        import jax
        import jax.numpy as jnp
        import optax
        from jax_export import (
            load_jax_checkpoint,
            load_jax_hf_bundle,
            save_jax_checkpoint_atomic,
            save_jax_hf_bundle,
        )
        from jax_model import LlamaJaxConfig, init_llama_params, llama_forward
        from jax_train import (
            build_jax_optimizer,
            collate_numpy_batch,
            compute_token_ce_loss_jax,
            evaluate_by_source,
            evaluate_lm_position_buckets,
            make_jax_lr_schedule,
        )
        from train_converter import MemmapPackedSamples

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            samples = [
                ([1, 3, 10, 11, 4, 20, 21, 5, 30, 2], 8, False),
                ([1, 3, 12, 4, 22, 5, 31, 32, 2], 6, True),
                ([1, 3, 14, 15, 4, 24, 5, 33, 2], 7, False),
                ([1, 3, 16, 4, 25, 26, 5, 34, 35, 2], 7, False),
            ]
            val_dir = _write_synthetic_memmap(
                root / "val",
                samples,
                shard_slices=[{"name": "wiki_000", "count": 2}, {"name": "fw2_000", "count": 2}],
            )
            lm_val_dir = _write_synthetic_memmap(
                root / "lm_val",
                [([1, 3] + list(range(10, 50)), 2, False)],
            )
            sp_dummy = root / "sp.model"
            sp_dummy.write_bytes(b"dummy-sp-model")

            cfg = LlamaJaxConfig.from_preset(
                "tiny", vocab_size=128, max_position_embeddings=64, compute_dtype="float32"
            )
            params = init_llama_params(jax.random.PRNGKey(42), cfg)
            args = argparse.Namespace(
                optimizer="muon", weight_decay=0.05, muon_wd=0.0, muon_lr=0.0, lr=1e-3
            )
            lr_fn = make_jax_lr_schedule(total_steps=4, warmup_steps=1, base_lr=1e-3, schedule="wsd")
            opt = build_jax_optimizer(params, args, lr_fn)
            opt_state = opt.init(params)

            inp, lbl, mask, _ = collate_numpy_batch(
                [(s[0], s[1]) for s in samples[:2]], pad_id=2, bucket_multiple=16, max_seq_len=64
            )
            for _ in range(2):
                _, grads = jax.value_and_grad(
                    lambda p: compute_token_ce_loss_jax(
                        p, cfg, jnp.asarray(inp), jnp.asarray(lbl), jnp.asarray(mask),
                        ctx_id=3, read_id=4, ctx_lm_weight=0.2,
                    )
                )(params)
                updates, opt_state = opt.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)

            ckpt_dir = root / "ckpt"
            save_jax_checkpoint_atomic(params, opt_state, {"step": 2}, ckpt_dir)

            for _ in range(2):
                _, grads = jax.value_and_grad(
                    lambda p: compute_token_ce_loss_jax(
                        p, cfg, jnp.asarray(inp), jnp.asarray(lbl), jnp.asarray(mask)
                    )
                )(params)
                updates, opt_state = opt.update(grads, opt_state, params)
                params = optax.apply_updates(params, updates)
            save_jax_checkpoint_atomic(params, opt_state, {"step": 4}, ckpt_dir)

            # Corrupt primary checkpoint so loader must fall back to .prev (step 2).
            (ckpt_dir / "checkpoint.safetensors").write_bytes(b"corrupted-bytes")
            restored_p, _restored_o, restored_meta, loaded_path = load_jax_checkpoint(ckpt_dir)
            self.assertEqual(loaded_path.name, "checkpoint.prev.safetensors")
            self.assertEqual(int(restored_meta["step"]), 2)

            # Verify Stage-1 AdamW step works too.
            adam_args = argparse.Namespace(
                optimizer="adamw", weight_decay=0.05, muon_wd=0.0, muon_lr=0.0, lr=1e-3
            )
            adam_opt = build_jax_optimizer(restored_p, adam_args, lr_fn)
            adam_state = adam_opt.init(restored_p)
            _, g1 = jax.value_and_grad(
                lambda p: compute_token_ce_loss_jax(
                    p, cfg, jnp.asarray(inp), jnp.asarray(lbl), jnp.asarray(mask)
                )
            )(restored_p)
            u1, _ = adam_opt.update(g1, adam_state, restored_p)
            self.assertTrue(bool(jnp.all(jnp.isfinite(optax.apply_updates(restored_p, u1)["model.norm.weight"]))))

            # HF bundle roundtrip parity
            hf_dir = root / "hf"
            save_jax_hf_bundle(restored_p, cfg, sp_dummy, hf_dir, preset_name="tiny")
            reloaded_p, reloaded_cfg, ymeta = load_jax_hf_bundle(hf_dir, compute_dtype="float32")
            self.assertEqual(ymeta["framework"], "jax")
            self.assertFalse(ymeta["qk_norm"])
            diff = float(
                jnp.max(
                    jnp.abs(
                        llama_forward(restored_p, cfg, jnp.asarray(inp), jnp.asarray(mask))
                        - llama_forward(reloaded_p, reloaded_cfg, jnp.asarray(inp), jnp.asarray(mask))
                    )
                )
            )
            self.assertLess(diff, 1e-6)

            # Source-bucketed & LM position-bucketed evaluation
            val_ds = MemmapPackedSamples(val_dir)
            weighted, per_src = evaluate_by_source(
                reloaded_p, reloaded_cfg, val_ds, pad_id=2, batch_size=2,
                bucket_multiple=16, max_seq_len=64,
            )
            self.assertTrue(math.isfinite(weighted))
            self.assertIn("wiki", per_src)
            self.assertIn("fw2", per_src)

            lm_ds = MemmapPackedSamples(lm_val_dir)
            lm_b = evaluate_lm_position_buckets(
                reloaded_p, reloaded_cfg, lm_ds, pad_id=2, batch_size=1,
                bucket_multiple=16, max_seq_len=64,
            )
            self.assertTrue(math.isfinite(lm_b["overall"]))
            self.assertTrue(math.isfinite(lm_b["0-32"]))
            self.assertTrue(math.isfinite(lm_b["32-64"]))

    def test_jax_stage3_fused_loss_and_unconditional_kl_guard(self) -> None:
        import jax
        import jax.numpy as jnp
        from jax_stage3 import (
            compute_jax_stage3_disc_loss,
            mean_kl_divergence,
            should_stop_kl_drift,
        )

        sk = jnp.asarray([-1.0, -1.5, -3.0], dtype=jnp.float32)
        sl = jnp.asarray([-2.0, -1.0, -2.5], dtype=jnp.float32)
        lat = jnp.asarray([0.0, 0.2, 0.5], dtype=jnp.float32)
        neg = jnp.asarray([False, True, True], dtype=jnp.bool_)
        ref = jnp.asarray([-2.5, -2.4, -5.0], dtype=jnp.float32)

        for mode in ("fused_margin", "mwer", "k2k_only"):
            loss, stats = compute_jax_stage3_disc_loss(
                sk, sl, lat, gold_idx=0, neg_mask=neg,
                ref_scores=ref, is_easy=True, mode=mode,
            )
            self.assertTrue(bool(jnp.isfinite(loss)))
            self.assertGreaterEqual(float(loss), 0.0)
            g_k = jax.grad(
                lambda x: compute_jax_stage3_disc_loss(
                    x, sl, lat, gold_idx=0, neg_mask=neg,
                    ref_scores=ref, is_easy=True, mode=mode,
                )[0]
            )(sk)
            self.assertTrue(bool(jnp.all(jnp.isfinite(g_k))))
            if mode == "k2k_only":
                self.assertEqual(float(stats["l_kl"]), 0.0)

        # Saturated margin -> zero main loss when above margin_cap
        sk_sat = jnp.asarray([10.0, 0.0, 0.0], dtype=jnp.float32)
        l_sat, st_sat = compute_jax_stage3_disc_loss(
            sk_sat, jnp.zeros(3), jnp.zeros(3), gold_idx=0, neg_mask=neg,
            mode="fused_margin", margin_cap=4.0,
        )
        self.assertEqual(float(st_sat["active"]), 0.0)
        self.assertEqual(float(l_sat), 0.0)

        # Empty negative mask -> zero loss, no NaN
        l_empty, _ = compute_jax_stage3_disc_loss(
            sk, sl, lat, gold_idx=0, neg_mask=jnp.zeros(3, dtype=jnp.bool_)
        )
        self.assertEqual(float(l_empty), 0.0)

        # Unconditional KL-drift guard
        self.assertAlmostEqual(mean_kl_divergence([[0.5, 0.5]], [[0.5, 0.5]]), 0.0, places=9)
        self.assertFalse(should_stop_kl_drift([0.1, 0.3], 0.25, patience=2))
        self.assertTrue(should_stop_kl_drift([0.1, 0.3, 0.4], 0.25, patience=2))
        self.assertTrue(should_stop_kl_drift([0.3, float("nan")], 0.25, patience=2))
        self.assertFalse(should_stop_kl_drift([1.0, 2.0, 3.0], 0.0, patience=2))

    @unittest.skipUnless(HAS_JAX and HAS_SPM and _YAIME_CLI.exists(), "requires jax, sentencepiece, and yaime-cli")
    def test_jax_to_gguf_to_rust_reranker_parity(self) -> None:
        probe = subprocess.run(
            [str(_YAIME_CLI), "--help"], capture_output=True, text=True, check=False
        )
        if "score-reranker" not in (probe.stdout + probe.stderr):
            self.skipTest("yaime-cli score-reranker subcommand not built yet")

        import jax
        import jax.numpy as jnp
        import sentencepiece as spm
        from export_gguf import export_hf_to_gguf
        from jax_export import save_jax_hf_bundle
        from jax_model import LlamaJaxConfig, init_llama_params
        from jax_stage3 import score_encoded_batch_jax
        from train_converter import CHAR_KANA_SYMBOLS, USER_DEFINED_SYMBOLS
        from train_stage3_fused import _encode_k2k_candidate, _encode_lm_candidate

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corpus = root / "corpus.txt"
            corpus.write_text("今日はいい天気です\n漢字の変換テスト\nかんじのへんかん\n", encoding="utf-8")
            sp_prefix = root / "sp"
            spm.SentencePieceTrainer.train(
                input=str(corpus),
                model_prefix=str(sp_prefix),
                vocab_size=512,
                model_type="unigram",
                byte_fallback=True,
                add_dummy_prefix=False,
                normalization_rule_name="identity",
                unk_id=0,
                bos_id=1,
                eos_id=2,
                pad_id=-1,
                user_defined_symbols=",".join(USER_DEFINED_SYMBOLS + CHAR_KANA_SYMBOLS),
                hard_vocab_limit=False,
            )
            sp_path = root / "sp.model"
            sp = spm.SentencePieceProcessor(model_file=str(sp_path))
            cfg = LlamaJaxConfig.from_preset(
                "tiny", vocab_size=sp.get_piece_size(), max_position_embeddings=64,
                qk_norm=False, bos_token_id=sp.bos_id(), eos_token_id=sp.eos_id(),
                pad_token_id=sp.eos_id(), compute_dtype="float32",
            )
            params = init_llama_params(jax.random.PRNGKey(123), cfg)

            ctx = "今日は"
            reading = "かんじ"
            cands = ["漢字", "感じ"]
            k2k_enc = [_encode_k2k_candidate(sp, ctx, reading, c, 64, "char_kana") for c in cands]
            lm_enc = [_encode_lm_candidate(sp, ctx, c, 64) for c in cands]
            assert all(x is not None for x in k2k_enc) and all(x is not None for x in lm_enc)

            def _score(enc_list):
                ml = max(len(ids) for ids, _ in enc_list)
                inp = jnp.full((len(enc_list), ml), sp.eos_id(), dtype=jnp.int32)
                mask = jnp.zeros((len(enc_list), ml), dtype=jnp.int32)
                plens = []
                lens = []
                for i, (ids, pl) in enumerate(enc_list):
                    inp = inp.at[i, : len(ids)].set(jnp.asarray(ids, dtype=jnp.int32))
                    mask = mask.at[i, : len(ids)].set(1)
                    plens.append(pl)
                    lens.append(len(ids))
                return [
                    float(x)
                    for x in score_encoded_batch_jax(
                        params, cfg, inp, mask,
                        jnp.asarray(plens, dtype=jnp.int32),
                        jnp.asarray(lens, dtype=jnp.int32),
                    ).tolist()
                ]

            jax_k2k = _score(k2k_enc)
            jax_lm = _score(lm_enc)

            hf_dir = root / "hf"
            gguf_path = root / "model.gguf"
            save_jax_hf_bundle(params, cfg, sp_path, hf_dir, preset_name="tiny", reading_mode="char_kana")
            export_hf_to_gguf(hf_dir, gguf_path, quant="f32")

            cmd = [
                str(_YAIME_CLI),
                "score-reranker",
                "--reranker", str(gguf_path),
                "--reading", reading,
                "--ctx", ctx,
            ]
            for c in cands:
                cmd.extend(["--cand", c])
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            row = json.loads(proc.stdout.strip().splitlines()[-1])
            rust_k2k = [float(x) for x in row["s_k2k"]]
            rust_lm = [float(x) for x in row["s_lm"]]
            for jk, rk, jl, rl in zip(jax_k2k, rust_k2k, jax_lm, rust_lm):
                self.assertLess(abs(jk - rk), 1e-3, f"k2k mismatch: jax={jk} rust={rk}")
                self.assertLess(abs(jl - rl), 1e-3, f"lm mismatch: jax={jl} rust={rl}")


if __name__ == "__main__":
    unittest.main()
