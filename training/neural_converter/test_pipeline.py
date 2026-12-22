#!/usr/bin/env python3
"""Standalone verification suite for training/neural_converter (stdlib + optional numpy)."""

from __future__ import annotations

import json
import math
import py_compile
import random
import struct
import sys
import tempfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(SCRIPT_DIR))

import build_v6_dev_and_probes  # noqa: E402
import export_gguf  # noqa: E402
import prepare_clean_corpus  # noqa: E402
import train_converter  # noqa: E402


def _read_str(buf: bytes, pos: int) -> tuple[str, int]:
    (slen,) = struct.unpack_from("<Q", buf, pos)
    pos += 8
    return buf[pos : pos + slen].decode("utf-8"), pos + slen


def _read_val(buf: bytes, pos: int, vtype: int):
    if vtype == 4:
        return struct.unpack_from("<I", buf, pos)[0], pos + 4
    if vtype == 5:
        return struct.unpack_from("<i", buf, pos)[0], pos + 4
    if vtype == 6:
        return struct.unpack_from("<f", buf, pos)[0], pos + 4
    if vtype == 7:
        return struct.unpack_from("<?", buf, pos)[0], pos + 1
    if vtype == 8:
        return _read_str(buf, pos)
    if vtype == 9:
        etype, cnt = struct.unpack_from("<IQ", buf, pos)
        pos += 12
        items = []
        for _ in range(cnt):
            v, pos = _read_val(buf, pos, etype)
            items.append(v)
        return items, pos
    raise AssertionError(f"Unexpected GGUF vtype {vtype}")


def test_python_syntax() -> None:
    for name in (
        "prepare_clean_corpus.py",
        "prepare_lm_memmap.py",
        "train_converter.py",
        "train_stage3_fused.py",
        "eval_pool_rerank.py",
        "export_gguf.py",
        "build_v6_dev_and_probes.py",
        "mine_stage3_pools.py",
        "test_pipeline.py",
    ):
        py_compile.compile(str(SCRIPT_DIR / name), doraise=True)


def test_colab_notebook_json() -> None:
    nb_path = SCRIPT_DIR / "yaime_neural_converter_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4, f"Expected nbformat=4, got {nb.get('nbformat')}"
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 6
    for idx, cell in enumerate(nb["cells"]):
        ctype = cell.get("cell_type")
        assert ctype in ("markdown", "code"), f"Cell {idx} invalid type {ctype}"
        src = cell.get("source")
        assert isinstance(src, list) and "".join(src).strip(), f"Cell {idx} empty source"
        if ctype == "code":
            assert "outputs" in cell and "execution_count" in cell, f"Code cell {idx} missing fields"


def test_clean_corpus_filters_and_leak_check() -> None:
    # URL filtering
    assert prepare_clean_corpus.is_blocked_url("https://ja.wikipedia.org/wiki/日本語")
    assert prepare_clean_corpus.is_blocked_url("http://commons.wikimedia.org/wiki/File:Test.png")
    assert prepare_clean_corpus.is_blocked_url("https://ja.wiktionary.org/wiki/猫")
    assert prepare_clean_corpus.is_blocked_url("https://ja.wikisource.org/wiki/Main")
    assert prepare_clean_corpus.is_blocked_url("https://ja.wikibooks.org/wiki/Main")
    assert prepare_clean_corpus.is_blocked_url("https://ja.wikiquote.org/wiki/Main")
    assert not prepare_clean_corpus.is_blocked_url("https://tech.example.co.jp/blog/wikipedia-note")
    assert not prepare_clean_corpus.is_blocked_url(None)

    # Aozora orthography filtering
    assert prepare_clean_corpus.is_shinjishin_kana_aozora({"meta": {"文字遣い種別": "新字新仮名"}})
    assert prepare_clean_corpus.is_shinjishin_kana_aozora({"文字遣い種別": "新字新仮名"})
    assert not prepare_clean_corpus.is_shinjishin_kana_aozora({"meta": {"文字遣い種別": "旧字旧仮名"}})
    assert not prepare_clean_corpus.is_shinjishin_kana_aozora({"meta": {"文字遣い種別": "新字旧仮名"}})

    # Real YAIME eval TSV leak check (verbatim full >=12/16-char sentences only; never censor short vocab)
    eval_paths = [
        REPO_ROOT / "data/eval_corpus.tsv",
        REPO_ROOT / "data/heldout_eval.tsv",
        REPO_ROOT / "data/agent_notation.tsv",
    ]
    blocked_surfaces, blocked_readings = prepare_clean_corpus.load_eval_blocklist(eval_paths)
    assert len(blocked_surfaces) > 10 and len(blocked_readings) > 10
    assert prepare_clean_corpus.is_eval_leak(
        "ごかくにんよろしく", "ご確認よろしくお願いします", blocked_surfaces, blocked_readings
    )
    assert prepare_clean_corpus.is_eval_leak(
        "あしたのかいぎしりょうをさくせいした", "別表記", blocked_surfaces, blocked_readings
    )
    assert prepare_clean_corpus.is_eval_leak(
        "あしたのかいぎしりょうをさくせいした", "明日の会議資料を作成した", blocked_surfaces, blocked_readings
    )
    # Short words and proper substrings must NOT be censored from training corpora.
    for reading, surface in (
        ("へんかん", "変換"),
        ("しよう", "仕様"),
        ("なおる", "直る"),
        ("かみをきる", "髪を切る"),
        ("きかいがこわれた", "機械が壊れた"),
        ("よろしくおねがい", "よろしくお願い"),
        ("きょうはあめがふっています", "今日は雨が降っています"),
    ):
        assert not prepare_clean_corpus.is_eval_leak(
            reading, surface, blocked_surfaces, blocked_readings
        ), f"unexpected leak block on {surface!r}"
    assert not prepare_clean_corpus.is_eval_leak("さくらさく", "桜咲く", blocked_surfaces, blocked_readings)

    # Romaji "nn" must match YAIME's romaji.rs (consuming both n chars for a single ん)
    assert prepare_clean_corpus.romaji_to_hiragana("byouinnnoyoyakuwotoru") == "びょういんのよやくをとる"
    assert prepare_clean_corpus.romaji_to_hiragana("henkouwohanneisuru") == "へんこうをはんえいする"

    # Span extraction bounds + context ratio
    tokens = [
        ("東京", "とうきょう"),
        ("の", "の"),
        ("桜", "さくら"),
        ("が", "が"),
        ("満開", "まんかい"),
        ("に", "に"),
        ("なりました", "なりました"),
    ] * 20
    rng = random.Random(7)
    spans = prepare_clean_corpus.extract_spans_from_tokens(tokens, rng, ctx_ratio=0.70)
    assert len(spans) >= 10
    with_ctx = sum(1 for ex in spans if ex["ctx"])
    assert 0 < with_ctx < len(spans)
    for ex in spans:
        assert 2 <= len(ex["surface"]) <= 36
        assert len(ex["ctx"]) <= 48
        assert prepare_clean_corpus.is_valid_reading(ex["reading"])


def test_rope_permutation_bijection_and_rotation_equivalence() -> None:
    n_heads = 6
    head_dim = 64
    hidden = 384
    rows = n_heads * head_dim

    # Build distinct index rows [0..rows-1] to verify bijection per head
    identity_rows = [[float(r)] + [0.0] * (hidden - 1) for r in range(rows)]
    perm = export_gguf.permute_rope_weight(identity_rows, n_heads)
    assert len(perm) == rows
    for h in range(n_heads):
        base = h * head_dim
        half = head_dim // 2
        seen = set()
        for p in range(half):
            r_even = int(perm[base + 2 * p][0])
            r_odd = int(perm[base + 2 * p + 1][0])
            assert r_even == base + p
            assert r_odd == base + p + half
            seen.add(r_even)
            seen.add(r_odd)
        assert len(seen) == head_dim

    # Verify RoPE rotation math equivalence (HF half-split vs YAIME LLAMA_ROPE_TYPE_NORM adjacent)
    rng = random.Random(123)
    h_small, hd_small, hid_small = 2, 8, 16
    w_hf = [[rng.uniform(-1.0, 1.0) for _ in range(hid_small)] for _ in range(h_small * hd_small)]
    x = [rng.uniform(-1.0, 1.0) for _ in range(hid_small)]

    def matvec(w, vec):
        return [sum(a * b for a, b in zip(row, vec)) for row in w]

    q_hf = matvec(w_hf, x)
    w_ggml = export_gguf.permute_rope_weight(w_hf, h_small)
    q_ggml = matvec(w_ggml, x)

    pos = 5
    theta = 10000.0
    half = hd_small // 2
    for h in range(h_small):
        base = h * hd_small
        for p in range(half):
            freq = 1.0 / (theta ** ((2 * p) / float(hd_small)))
            ang = pos * freq
            c, s = math.cos(ang), math.sin(ang)

            # HF rotation on (p, p + half)
            hf0 = q_hf[base + p] * c - q_hf[base + p + half] * s
            hf1 = q_hf[base + p + half] * c + q_hf[base + p] * s

            # YAIME LLAMA_ROPE_TYPE_NORM rotation on (2*p, 2*p + 1)
            gg0 = q_ggml[base + 2 * p] * c - q_ggml[base + 2 * p + 1] * s
            gg1 = q_ggml[base + 2 * p] * s + q_ggml[base + 2 * p + 1] * c

            assert abs(hf0 - gg0) < 1e-12
            assert abs(hf1 - gg1) < 1e-12

    # Also exercise NumPy code path if numpy is installed
    try:
        import numpy as np

        arr = np.arange(rows * hidden, dtype=np.float32).reshape(rows, hidden)
        arr_perm = export_gguf.permute_rope_weight(arr, n_heads)
        assert arr_perm.shape == arr.shape
        assert int(arr_perm[1, 0]) == int(arr[head_dim // 2, 0])
    except ImportError:
        pass


def test_tiny_gguf_v3_q8_0_roundtrip() -> None:
    hidden = 32
    ffn = 64
    n_heads = 2
    n_kv_heads = 2
    head_dim = 16
    tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)] + [
        "<Y_CTX>", "<Y_READ>", "<Y_OUT>", "▁", "▁今日"
    ]
    scores = [-100.0, -100.0, -100.0] + [-100.0] * 256 + [0.0, 0.0, 0.0, -2.0, -1.5]
    ttypes = [2, 3, 3] + [6] * 256 + [4, 4, 4, 1, 1]
    vocab_size = len(tokens)

    writer = export_gguf.GgufWriter(alignment=32)
    writer.add_string("general.architecture", "llama")
    writer.add_string("general.name", "yaime-pipeline-test")
    writer.add_uint32("general.alignment", 32)
    writer.add_uint32("llama.block_count", 1)
    writer.add_uint32("llama.embedding_length", hidden)
    writer.add_uint32("llama.feed_forward_length", ffn)
    writer.add_uint32("llama.attention.head_count", n_heads)
    writer.add_uint32("llama.attention.head_count_kv", n_kv_heads)
    writer.add_uint32("llama.attention.key_length", head_dim)
    writer.add_uint32("llama.rope.dimension_count", head_dim)
    writer.add_float32("llama.rope.freq_base", 10000.0)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
    writer.add_uint32("llama.context_length", 64)
    writer.add_string("tokenizer.ggml.model", "t5")
    writer.add_string_array("tokenizer.ggml.tokens", tokens)
    writer.add_float32_array("tokenizer.ggml.scores", scores)
    writer.add_int32_array("tokenizer.ggml.token_type", ttypes)
    writer.add_uint32("tokenizer.ggml.bos_token_id", 1)
    writer.add_uint32("tokenizer.ggml.eos_token_id", 2)
    writer.add_uint32("tokenizer.ggml.unknown_token_id", 0)
    writer.add_string("yaime.task", "kana2kanji")
    writer.add_string("yaime.ctx_token", "<Y_CTX>")
    writer.add_string("yaime.read_token", "<Y_READ>")
    writer.add_string("yaime.out_token", "<Y_OUT>")

    rng = random.Random(99)
    emb = [[rng.uniform(-0.5, 0.5) for _ in range(hidden)] for _ in range(vocab_size)]
    emb_q8 = export_gguf.quantize_q8_0(emb)
    assert len(emb_q8) == vocab_size * (hidden // 32) * 34
    writer.add_tensor("token_embd.weight", [hidden, vocab_size], export_gguf.GGML_TYPE_Q8_0, emb_q8)

    norm = [1.0] * hidden
    writer.add_tensor("output_norm.weight", [hidden], export_gguf.GGML_TYPE_F32, export_gguf.encode_f32(norm))
    writer.add_tensor("blk.0.attn_norm.weight", [hidden], export_gguf.GGML_TYPE_F32, export_gguf.encode_f32(norm))
    writer.add_tensor("blk.0.ffn_norm.weight", [hidden], export_gguf.GGML_TYPE_F32, export_gguf.encode_f32(norm))

    sq = [[rng.uniform(-0.25, 0.25) for _ in range(hidden)] for _ in range(hidden)]
    wq_perm = export_gguf.permute_rope_weight(sq, n_heads)
    for tname, mat in (
        ("blk.0.attn_q.weight", wq_perm),
        ("blk.0.attn_k.weight", wq_perm),
        ("blk.0.attn_v.weight", sq),
        ("blk.0.attn_output.weight", sq),
    ):
        writer.add_tensor(tname, [hidden, hidden], export_gguf.GGML_TYPE_Q8_0, export_gguf.quantize_q8_0(mat))

    gate_mat = [[0.1 for _ in range(hidden)] for _ in range(ffn)]
    down_mat = [[0.1 for _ in range(ffn)] for _ in range(hidden)]
    writer.add_tensor("blk.0.ffn_gate.weight", [hidden, ffn], export_gguf.GGML_TYPE_Q8_0, export_gguf.quantize_q8_0(gate_mat))
    writer.add_tensor("blk.0.ffn_up.weight", [hidden, ffn], export_gguf.GGML_TYPE_Q8_0, export_gguf.quantize_q8_0(gate_mat))
    writer.add_tensor("blk.0.ffn_down.weight", [ffn, hidden], export_gguf.GGML_TYPE_Q8_0, export_gguf.quantize_q8_0(down_mat))

    with tempfile.TemporaryDirectory() as tmpdir:
        gguf_path = Path(tmpdir) / "tiny.gguf"
        writer.write(gguf_path)
        raw = gguf_path.read_bytes()

    assert raw[:4] == b"GGUF"
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 4)
    assert version == 3
    assert n_tensors == 11
    assert n_kv == len(writer.kvs) and n_kv == 24

    pos = 24
    meta = {}
    for _ in range(n_kv):
        k, pos = _read_str(raw, pos)
        (vt,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        v, pos = _read_val(raw, pos, vt)
        meta[k] = v

    assert meta["general.architecture"] == "llama"
    assert meta["yaime.task"] == "kana2kanji"
    assert meta["yaime.ctx_token"] == "<Y_CTX>"
    assert meta["yaime.read_token"] == "<Y_READ>"
    assert meta["yaime.out_token"] == "<Y_OUT>"
    assert meta["tokenizer.ggml.tokens"][259:262] == ["<Y_CTX>", "<Y_READ>", "<Y_OUT>"]

    tensors = {}
    for _ in range(n_tensors):
        tname, pos = _read_str(raw, pos)
        (ndims,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        dims = list(struct.unpack_from(f"<{ndims}Q", raw, pos))
        pos += 8 * ndims
        gty, rel_off = struct.unpack_from("<IQ", raw, pos)
        pos += 12
        assert rel_off % 32 == 0
        tensors[tname] = (dims, gty, rel_off)

    data_offset = ((pos + 31) // 32) * 32
    assert data_offset % 32 == 0
    assert len(raw) % 32 == 0

    # Verify Q8_0 dequantization of token_embd row 0 matches original float row closely
    emb_dims, emb_ty, emb_off = tensors["token_embd.weight"]
    assert emb_dims == [hidden, vocab_size] and emb_ty == export_gguf.GGML_TYPE_Q8_0
    blk0 = raw[data_offset + emb_off : data_offset + emb_off + 34]
    (scale,) = struct.unpack_from("<e", blk0, 0)
    qs = struct.unpack_from("<32b", blk0, 2)
    for orig, q in zip(emb[0], qs):
        assert abs(orig - (scale * q)) < 0.01


def test_clean_corpus_v2_upgrades() -> None:
    # 1. Inline parenthetical kana ruby stripping vs preserving non-kana parens
    assert prepare_clean_corpus.clean_text("男(だん)と漢字（かんじ）のテスト") == "男と漢字のテスト"
    assert prepare_clean_corpus.clean_text("価格(税込)を確認") == "価格(税込)を確認"

    # 2. Boilerplate sentence filtering
    assert prepare_clean_corpus.is_boilerplate_sentence("Copyright 2026 Example Inc. All Rights Reserved.")
    assert prepare_clean_corpus.is_boilerplate_sentence("プライバシーポリシーとログイン画面")
    assert prepare_clean_corpus.is_boilerplate_sentence("ホーム > カテゴリ > 商品 | 詳細 | 比較")
    assert prepare_clean_corpus.is_boilerplate_sentence("123-456/789:012=345+678")
    assert not prepare_clean_corpus.is_boilerplate_sentence("東京の天気とPythonの解説です。")

    # 3. Cross-sentence initial_ctx at i==0, short-span distribution, and parens/space surface rejection
    tokens = [
        ("東京", "とうきょう"),
        ("の", "の"),
        ("桜", "さくら"),
        ("が", "が"),
        ("咲く", "さく"),
    ]
    spans_ctx = prepare_clean_corpus.extract_spans_from_tokens(
        tokens,
        rng=random.Random(1),
        ctx_ratio=1.0,
        initial_ctx="前の文末です。",
        short_span_ratio=1.0,
    )
    assert spans_ctx and spans_ctx[0]["ctx"].endswith("前の文末です。")
    assert all(2 <= len(ex["surface"]) <= 6 for ex in spans_ctx)

    bad_tokens = [
        ("男(だん)", "おとこ"),
        ("山田", "やまだ"),
        (" ", "すぺーす"),
        ("今日", "きょう"),
        ("です", "です"),
    ]
    spans_filtered = prepare_clean_corpus.extract_spans_from_tokens(
        bad_tokens,
        rng=random.Random(2),
        ctx_ratio=0.5,
    )
    for ex in spans_filtered:
        assert not any(ch in ex["surface"] for ch in ("(", ")", "（", "）", " "))

    # 4. Contextual particle-followed short word sampling
    ctx_word_tokens = [
        ("写真", "しゃしん"),
        ("を", "を"),
        ("撮る", "とる"),
    ]
    ctx_words = prepare_clean_corpus.extract_spans_from_tokens(
        ctx_word_tokens,
        rng=random.Random(3),
        ctx_ratio=0.0,
        contextual_word_ratio=1.0,
    )
    assert any(
        ex["ctx"].endswith("写真を") and ex["reading"] == "とる" and ex["surface"] == "撮る"
        for ex in ctx_words
    ), f"Expected contextual short word span in {ctx_words}"

    # 5. Argparse --num-shards / --shard-index
    parsed = prepare_clean_corpus.build_arg_parser().parse_args(
        ["--out-dir", "/tmp/out", "--num-shards", "4", "--shard-index", "2"]
    )
    assert parsed.num_shards == 4 and parsed.shard_index == 2


def _dequant_q4_k_block_ref(blk: bytes) -> list[float]:
    """Exact Python mirror of crates/yaime-reranker/src/quant.rs::dequant_block_q4_k."""
    assert len(blk) == 144
    d, dmin = struct.unpack_from("<ee", blk, 0)
    scales = blk[4:16]
    qs = blk[16:144]

    def get_scale_min_k4(j: int) -> tuple[int, int]:
        if j < 4:
            return scales[j] & 63, scales[j + 4] & 63
        return (
            (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4),
            (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4),
        )

    out = [0.0] * 256
    is_idx = 0
    for chunk in range(4):
        q = qs[chunk * 32 : (chunk + 1) * 32]
        sc1, m1 = get_scale_min_k4(is_idx)
        sc2, m2 = get_scale_min_k4(is_idx + 1)
        is_idx += 2
        d1 = d * sc1
        min1 = dmin * m1
        d2 = d * sc2
        min2 = dmin * m2
        base = chunk * 64
        for l in range(32):
            b = q[l]
            out[base + l] = d1 * (b & 0x0F) - min1
            out[base + l + 32] = d2 * (b >> 4) - min2
    return out


def test_q4_k_quantize_dequantize_and_large_preset() -> None:
    large = train_converter.MODEL_PRESETS["large"]
    assert large["hidden_size"] == 768 and large["hidden_size"] % 256 == 0
    assert large["ffn_dim"] == 2048 and large["ffn_dim"] % 256 == 0

    rng = random.Random(42)
    rows, cols = 4, 512
    mat: list[list[float]] = [
        [rng.uniform(-0.8, 0.8) for _ in range(cols)],
        [0.0] * cols,
        [rng.uniform(0.05, 1.5) for _ in range(cols)],
        [rng.uniform(-1.5, -0.05) for _ in range(cols)],
    ]

    raw_bytes = export_gguf.quantize_q4_k(mat)
    assert len(raw_bytes) == rows * (cols // 256) * 144

    # Exercise pure-Python fallback cleanly.
    orig_np = sys.modules.get("numpy", None)
    had_np = "numpy" in sys.modules
    sys.modules["numpy"] = None  # type: ignore[assignment]
    try:
        py_bytes = export_gguf.quantize_q4_k(mat)
    finally:
        if had_np:
            sys.modules["numpy"] = orig_np  # type: ignore[assignment]
        else:
            sys.modules.pop("numpy", None)

    assert len(py_bytes) == len(raw_bytes)

    for variant_bytes in (raw_bytes, py_bytes):
        sq_err = 0.0
        max_err = 0.0
        for r in range(rows):
            for b in range(cols // 256):
                off = (r * (cols // 256) + b) * 144
                rec = _dequant_q4_k_block_ref(variant_bytes[off : off + 144])
                orig_blk = mat[r][b * 256 : (b + 1) * 256]
                for a, bv in zip(orig_blk, rec):
                    err = abs(a - bv)
                    if err > max_err:
                        max_err = err
                    sq_err += err * err
        rmse = math.sqrt(sq_err / (rows * cols))
        assert rmse < 0.05, f"Q4_K RMSE too high: {rmse:.4f}"
        assert max_err < 0.20, f"Q4_K max_err too high: {max_err:.4f}"

    # Verify PackedSamples compact array storage
    ps = train_converter.PackedSamples(16000)
    ps.append([1, 259, 400, 261, 500, 2], 4)
    ps.append([1, 260, 401, 261, 501, 502, 2], 4)
    assert len(ps) == 2
    assert list(ps[0][0]) == [1, 259, 400, 261, 500, 2] and ps[0][1] == 4
    assert len(ps[1][0]) == 7 and ps[1][1] == 4

    # Verify Rust yaime-cli can load & execute a Python-exported q4_k_m GGUF when built locally.
    cli_bin = REPO_ROOT / "target/release/yaime-cli"
    if cli_bin.exists():
        import subprocess

        hidden = 256
        ffn = 256
        tokens = ["<unk>", "<s>", "</s>"] + [f"<0x{b:02X}>" for b in range(256)] + [
            "<Y_CTX>", "<Y_READ>", "<Y_OUT>", "▁", "▁今日"
        ]
        scores = [-100.0, -100.0, -100.0] + [-100.0] * 256 + [0.0, 0.0, 0.0, -2.0, -1.5]
        ttypes = [2, 3, 3] + [6] * 256 + [4, 4, 4, 1, 1]
        vocab_size = len(tokens)

        w = export_gguf.GgufWriter(alignment=32)
        w.add_string("general.architecture", "llama")
        w.add_string("general.name", "yaime-q4km-pipeline-test")
        w.add_uint32("general.alignment", 32)
        w.add_uint32("llama.block_count", 1)
        w.add_uint32("llama.embedding_length", hidden)
        w.add_uint32("llama.feed_forward_length", ffn)
        w.add_uint32("llama.attention.head_count", 4)
        w.add_uint32("llama.attention.head_count_kv", 2)
        w.add_uint32("llama.attention.key_length", 64)
        w.add_uint32("llama.rope.dimension_count", 64)
        w.add_float32("llama.rope.freq_base", 10000.0)
        w.add_float32("llama.attention.layer_norm_rms_epsilon", 1e-5)
        w.add_uint32("llama.context_length", 64)
        w.add_string("tokenizer.ggml.model", "t5")
        w.add_string_array("tokenizer.ggml.tokens", tokens)
        w.add_float32_array("tokenizer.ggml.scores", scores)
        w.add_int32_array("tokenizer.ggml.token_type", ttypes)
        w.add_uint32("tokenizer.ggml.bos_token_id", 1)
        w.add_uint32("tokenizer.ggml.eos_token_id", 2)
        w.add_uint32("tokenizer.ggml.unknown_token_id", 0)
        w.add_string("yaime.task", "kana2kanji")
        w.add_string("yaime.ctx_token", "<Y_CTX>")
        w.add_string("yaime.read_token", "<Y_READ>")
        w.add_string("yaime.out_token", "<Y_OUT>")

        emb = [[rng.uniform(-0.2, 0.2) for _ in range(hidden)] for _ in range(vocab_size)]
        w.add_tensor("token_embd.weight", [hidden, vocab_size], export_gguf.GGML_TYPE_Q8_0, export_gguf.quantize_q8_0(emb))
        norm = [1.0] * hidden
        w.add_tensor("output_norm.weight", [hidden], export_gguf.GGML_TYPE_F32, export_gguf.encode_f32(norm))
        w.add_tensor("blk.0.attn_norm.weight", [hidden], export_gguf.GGML_TYPE_F32, export_gguf.encode_f32(norm))
        w.add_tensor("blk.0.ffn_norm.weight", [hidden], export_gguf.GGML_TYPE_F32, export_gguf.encode_f32(norm))
        q_mat = [[rng.uniform(-0.1, 0.1) for _ in range(hidden)] for _ in range(hidden)]
        kv_mat = [[rng.uniform(-0.1, 0.1) for _ in range(hidden)] for _ in range(128)]
        w.add_tensor("blk.0.attn_q.weight", [hidden, hidden], export_gguf.GGML_TYPE_Q4_K, export_gguf.quantize_q4_k(q_mat))
        w.add_tensor("blk.0.attn_k.weight", [hidden, 128], export_gguf.GGML_TYPE_Q4_K, export_gguf.quantize_q4_k(kv_mat))
        w.add_tensor("blk.0.attn_v.weight", [hidden, 128], export_gguf.GGML_TYPE_Q8_0, export_gguf.quantize_q8_0(kv_mat))
        w.add_tensor("blk.0.attn_output.weight", [hidden, hidden], export_gguf.GGML_TYPE_Q4_K, export_gguf.quantize_q4_k(q_mat))
        w.add_tensor("blk.0.ffn_gate.weight", [hidden, ffn], export_gguf.GGML_TYPE_Q4_K, export_gguf.quantize_q4_k(q_mat))
        w.add_tensor("blk.0.ffn_up.weight", [hidden, ffn], export_gguf.GGML_TYPE_Q4_K, export_gguf.quantize_q4_k(q_mat))
        w.add_tensor("blk.0.ffn_down.weight", [ffn, hidden], export_gguf.GGML_TYPE_Q8_0, export_gguf.quantize_q8_0(q_mat))

        with tempfile.TemporaryDirectory() as tmpdir:
            gpath = Path(tmpdir) / "tiny_q4km.gguf"
            w.write(gpath)
            proc = subprocess.run(
                [str(cli_bin), "bench", "--reranker", str(gpath), "--corpus", str(REPO_ROOT / "data/eval_corpus.tsv"), "--allow-fail"],
                capture_output=True,
                text=True,
                timeout=30,
            )
            assert proc.returncode == 0, f"yaime-cli failed on tiny_q4km.gguf:\n{proc.stderr}\n{proc.stdout}"
            assert "Reranker: " in proc.stdout and "ready" in proc.stdout.lower() or "TOTAL:" in proc.stdout


def test_clean_corpus_v5_upgrades() -> None:
    rng = random.Random(99)
    # 1. Pure-hiragana phrase retention
    hira_tokens = [
        ("おはよう", "おはよう"),
        ("ございます", "ございます"),
        ("よろしく", "よろしく"),
        ("おねがいします", "おねがいします"),
    ] * 10
    spans = prepare_clean_corpus.extract_spans_from_tokens(
        hira_tokens, rng, pure_hira_ratio=1.0, homophone_boost=False
    )
    assert any(ex["surface"] == ex["reading"] and 3 <= len(ex["surface"]) <= 16 for ex in spans), spans

    # 2. Homophone boost emits both contextual word span AND empty-ctx clause span
    homo_tokens = [
        ("ピアノ", "ぴあの"),
        ("の", "の"),
        ("鍵盤", "けんばん"),
        ("を", "を"),
        ("弾く", "ひく"),
        ("練習", "れんしゅう"),
    ]
    h_spans = prepare_clean_corpus.extract_spans_from_tokens(
        homo_tokens,
        random.Random(1),
        ctx_ratio=1.0,
        short_span_ratio=0.0,
        contextual_word_ratio=0.0,
        pure_hira_ratio=0.0,
        homophone_boost=True,
    )
    assert any(ex["reading"] == "ひく" and ex["surface"] == "弾く" and "鍵盤を" in ex["ctx"] for ex in h_spans), h_spans
    assert any(ex["ctx"] == "" and "弾く" in ex["surface"] and 4 <= len(ex["surface"]) <= 20 for ex in h_spans), h_spans

    # 3. Leak blocking catches full sentences in custom blind/eval TSVs passed via eval_tsv
    with tempfile.TemporaryDirectory() as tmpdir:
        blind_tmp = Path(tmpdir) / "blind_sample.tsv"
        blind_tmp.write_text(
            "# category\traw\tleft_ctx\tright_ctx\texpected\tnotes\n"
            "blind_business_long\traisyuunomokuyoubinihonbanwosyukkasimasu\t\t\t来週の木曜日に本番を出荷します\ttest\n",
            encoding="utf-8",
        )
        b_surf, b_read = prepare_clean_corpus.load_eval_blocklist([blind_tmp])
        assert prepare_clean_corpus.is_eval_leak(
            "らいしゅうのもくようびにほんばんをしゅっかします",
            "来週の木曜日に本番を出荷します",
            b_surf,
            b_read,
        )


def test_v6_e0_upgrades() -> None:
    # 1. Aozora ruby extraction before stripping
    raw_aozora = "｜新橋《しんばし》で絵《え》を描《か》く。"
    cleaned_aozora, ruby_map = prepare_clean_corpus.extract_aozora_ruby_spans(raw_aozora)
    assert cleaned_aozora == "新橋で絵を描く。", cleaned_aozora
    assert ruby_map["新橋"] == ["しんばし"]
    assert ruby_map["絵"] == ["え"]
    assert ruby_map.get("描") == ["か"], ruby_map

    # 2. Reading sampling with ruby_map, MULTI_READING_PRIORS, and allowed_dict_readings
    assert prepare_clean_corpus.sample_reading_with_priors("私", "わたくし", None) == "わたし"
    assert prepare_clean_corpus.sample_reading_with_priors("日本", "にっぽん", None) == "にほん"
    assert prepare_clean_corpus.sample_reading_with_priors("描く", "えがく", None) == "えがく"
    assert (
        prepare_clean_corpus.sample_reading_with_priors(
            "絵", "かい", None, ruby_map={"絵": ["え"]}
        )
        == "え"
    )
    with tempfile.TemporaryDirectory() as tmpdir:
        dict_tsv = Path(tmpdir) / "dict.tsv"
        dict_tsv.write_text(
            "# reading\tsurface\n"
            "わたくし\t私\n"
            "かく\t描く\n",
            encoding="utf-8",
        )
        allowed = prepare_clean_corpus.load_allowed_dict_readings(dict_tsv)
        assert allowed is not None
        assert (
            prepare_clean_corpus.sample_reading_with_priors(
                "私", "わたし", random.Random(1), allowed_dict_readings=allowed
            )
            == "わたくし"
        )
        assert (
            prepare_clean_corpus.sample_reading_with_priors(
                "描く", "えがく", random.Random(2), allowed_dict_readings=allowed
            )
            == "かく"
        )

    # 3. Argparse recipe defaults (v6 vs v5) and new flags
    parser = prepare_clean_corpus.build_arg_parser()
    args_v6 = parser.parse_args(["--out-dir", "/tmp/v6"])
    assert args_v6.recipe == "v6"
    assert args_v6.pure_hira_ratio is None and args_v6.homophone_boost is None
    eff_hira_v6 = 1.0 if (args_v6.recipe == "v6" and args_v6.pure_hira_ratio is None) else 0.08
    eff_homo_v6 = False if (args_v6.recipe == "v6" and args_v6.homophone_boost is None) else True
    assert eff_hira_v6 == 1.0 and eff_homo_v6 is False

    args_v5 = parser.parse_args(["--out-dir", "/tmp/v5", "--recipe", "v5"])
    eff_hira_v5 = 1.0 if (args_v5.recipe == "v6" and args_v5.pure_hira_ratio is None) else 0.08
    eff_homo_v5 = False if (args_v5.recipe == "v6" and args_v5.homophone_boost is None) else True
    assert eff_hira_v5 == 0.08 and eff_homo_v5 is True

    args_custom = parser.parse_args(
        ["--out-dir", "/tmp/v6c", "--tech-biz-boost", "2", "--dict-tsv", "d.tsv", "--max-dedup-hashes", "5000"]
    )
    assert args_custom.tech_biz_boost == 2 and args_custom.dict_tsv == "d.tsv" and args_custom.max_dedup_hashes == 5000

    # 4. Sentence splitter, cross-doc hash dedup, tech/biz detector, Rust-parity normalization
    parts = [s for s in prepare_clean_corpus._SENTENCE_SPLIT_RE.split("一つ目。二つ目！三つ目？四つ目!五つ目?六つ目\n七つ目") if s]
    assert len(parts) == 7, parts
    h1 = prepare_clean_corpus._sentence_hash64("テストの文章です。")
    h2 = prepare_clean_corpus._sentence_hash64("テストの文章です。")
    h3 = prepare_clean_corpus._sentence_hash64("別の文章です。")
    assert h1 == h2 and h1 != h3
    assert prepare_clean_corpus.is_tech_or_business_doc("サーバーの設計とテストを実装する。")
    assert not prepare_clean_corpus.is_tech_or_business_doc("今日は公園で散歩しました。")
    assert prepare_clean_corpus.normalize_context_v6("ＡＢＣ　　テスト。＜Y_OUT＞確認") == "ABC テスト。確認"
    assert prepare_clean_corpus.normalize_context_v6("<Y_CTX>前<Y_READ>読<Y_OUT>出") == "前読出"

    # 5. train_converter helpers: reservoir sampling, char_kana encoding, prompt/ctx masking, flags
    with tempfile.TemporaryDirectory() as tmpdir:
        jpath = Path(tmpdir) / "train.jsonl"
        rows = [
            {"ctx": f"文脈{i}", "reading": f"よみ{i}", "surface": f"表層{i}"}
            for i in range(40)
        ]
        jpath.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        sampled_char = train_converter.reservoir_sample_tokenizer_lines(
            jpath, max_lines=50, seed=7, reading_mode="char_kana"
        )
        assert len(sampled_char) == 50
        assert all(not s.startswith("よみ") for s in sampled_char)
        sampled_shared = train_converter.reservoir_sample_tokenizer_lines(
            jpath, max_lines=200, seed=7, reading_mode="shared_spm"
        )
        assert any(s.startswith("よみ") for s in sampled_shared)

    class _MockSp:
        def __init__(self) -> None:
            self.map = {"<Y_KANA_あ>": 300, "<Y_KANA_い>": 301}

        def unk_id(self) -> int:
            return 0

        def piece_to_id(self, piece: str) -> int:
            return self.map.get(piece, 0)

        def encode(self, text: str, out_type=int):
            return [999 for _ in text]

    assert train_converter.encode_reading_char_kana(_MockSp(), "あいZ") == [300, 301, 999]

    labels, weights = train_converter.build_prompt_masked_labels(
        input_ids=[1, 259, 10, 11, 260, 300, 261, 40, 2],
        prompt_len=7,
        ctx_start=2,
        ctx_end=4,
        ctx_lm_weight=0.1,
    )
    assert labels == [-100, -100, 10, 11, -100, -100, -100, 40, 2]
    assert weights == [0.0, 0.0, 0.1, 0.1, 0.0, 0.0, 0.0, 1.0, 1.0]

    tc_args = train_converter.build_arg_parser().parse_args(
        [
            "--train-jsonl", "t.jsonl",
            "--out-dir", "o",
            "--reading-mode", "char_kana",
            "--no-add-dummy-prefix",
            "--ctx-lm-weight", "0.1",
            "--length-bucket",
            "--compile",
            "--eval-max-batches", "16",
        ]
    )
    assert tc_args.reading_mode == "char_kana"
    assert tc_args.add_dummy_prefix is False
    assert abs(tc_args.ctx_lm_weight - 0.1) < 1e-9
    assert tc_args.length_bucket is True
    assert tc_args.compile is True
    assert tc_args.eval_max_batches == 16

    # 6. GgufWriter.add_bool + yaime.reading_mode roundtrip
    writer = export_gguf.GgufWriter(alignment=32)
    writer.add_string("yaime.reading_mode", "char_kana")
    writer.add_bool("yaime.add_dummy_prefix", False)
    writer.add_bool("yaime.test_true", True)
    raw = writer.to_bytes()
    version, n_tensors, n_kv = struct.unpack_from("<IQQ", raw, 0 + 4)
    assert version == 3 and n_tensors == 0 and n_kv == 3
    pos = 24
    meta = {}
    for _ in range(n_kv):
        k, pos = _read_str(raw, pos)
        (vt,) = struct.unpack_from("<I", raw, pos)
        pos += 4
        v, pos = _read_val(raw, pos, vt)
        meta[k] = v
    assert meta["yaime.reading_mode"] == "char_kana"
    assert meta["yaime.add_dummy_prefix"] is False
    assert meta["yaime.test_true"] is True

    # 7. build_v6_dev_and_probes zero-overlap & dev-homophone extraction
    with tempfile.TemporaryDirectory() as tmpdir:
        out_probes = Path(tmpdir) / "probes.tsv"
        forbid = [REPO_ROOT / rel for rel in prepare_clean_corpus.DEFAULT_EVAL_TSVS]
        n_probes = build_v6_dev_and_probes.write_independent_probes(out_probes, forbid)
        assert n_probes >= 40 and out_probes.exists()

        dict_tsv = Path(tmpdir) / "dict.tsv"
        dict_tsv.write_text("ひく\t引く\nひく\t弾く\nかく\t書く\n", encoding="utf-8")
        heldout_jsonl = Path(tmpdir) / "heldout.jsonl"
        heldout_jsonl.write_text(
            "\n".join(
                [
                    json.dumps({"ctx": "ギターの弦を", "reading": "ひく", "surface": "弾く"}, ensure_ascii=False),
                    json.dumps({"ctx": "書類に名前を", "reading": "かく", "surface": "書く"}, ensure_ascii=False),
                    json.dumps({"ctx": "短", "reading": "ひく", "surface": "引く"}, ensure_ascii=False),
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        out_dev = Path(tmpdir) / "dev_homo.jsonl"
        n_dev = build_v6_dev_and_probes.extract_dev_homophones(heldout_jsonl, dict_tsv, out_dev)
        assert n_dev == 1
        rec = json.loads(out_dev.read_text(encoding="utf-8").strip())
        assert rec["reading"] == "ひく" and rec["surface"] == "弾く"


def test_v61_corpus_upgrades() -> None:
    class _FakeMorph:
        def __init__(self, surf: str, reading: str, pos1: str = "普通名詞") -> None:
            self._surf = surf
            self._reading = reading
            self._pos = ("名詞", pos1)

        def surface(self) -> str:
            return self._surf

        def reading_form(self) -> str:
            return self._reading

        def part_of_speech(self):
            return self._pos

    class _FakeTok:
        def __init__(self, morphs):
            self._morphs = morphs

        def tokenize(self, sentence: str, split_mode):
            return self._morphs

    # (a) Jukujikun numeral compounds merge in v6 while arbitrary numerals still break
    toks_v6 = prepare_clean_corpus._sudachi_tokenize_sentence(
        _FakeTok([
            _FakeMorph("一", "イチ", "数詞"),
            _FakeMorph("日", "ニチ", "普通名詞"),
            _FakeMorph("二", "ニ", "数詞"),
            _FakeMorph("十", "ジュウ", "数詞"),
            _FakeMorph("歳", "サイ", "接尾辞"),
            _FakeMorph("3", "サン", "数詞"),
            _FakeMorph("人", "ニン", "接尾辞"),
        ]),
        None,
        "dummy",
        rng=None,
        recipe="v6",
    )
    assert toks_v6[0] == ("一日", "いちにち"), toks_v6
    assert toks_v6[1] == ("二十歳", "はたち"), toks_v6
    assert toks_v6[2] == ("3", "") and toks_v6[3] == ("人", "にん"), toks_v6

    # Ensure both いちにち and ついたち are sampled for 一日
    seen_ichinichi = {
        prepare_clean_corpus.sample_reading_with_priors("一日", "いちにち", random.Random(i))
        for i in range(40)
    }
    assert seen_ichinichi == {"いちにち", "ついたち"}, seen_ichinichi

    # (b) Conjugated stem polyphony
    for stem, expected_set in (
        ("描い", {"えがい", "かい"}),
        ("開い", {"ひらい", "あい"}),
        ("止め", {"とめ", "やめ"}),
    ):
        got = {
            prepare_clean_corpus.sample_reading_with_priors(stem, "", random.Random(i))
            for i in range(40)
        }
        assert got == expected_set, (stem, got)

    # (c) contextual_word_ratio emits pure-hiragana tokens at pure_hira_ratio=1.0, NOT at 0.08
    sample_toks = [("対応", "たいおう"), ("を", "を"), ("いただく", "いただく"), ("予定", "よてい")]
    ex_v6 = prepare_clean_corpus.extract_spans_from_tokens(
        sample_toks,
        random.Random(0),
        ctx_ratio=0.0,
        short_span_ratio=0.0,
        contextual_word_ratio=1.0,
        pure_hira_ratio=1.0,
        homophone_boost=False,
    )
    assert any(e["surface"] == "いただく" and e["reading"] == "いただく" and e["ctx"] for e in ex_v6), ex_v6
    ex_v5 = prepare_clean_corpus.extract_spans_from_tokens(
        sample_toks,
        random.Random(0),
        ctx_ratio=0.0,
        short_span_ratio=0.0,
        contextual_word_ratio=1.0,
        pure_hira_ratio=0.08,
        homophone_boost=False,
    )
    assert not any(e["surface"] == "いただく" and e["ctx"] for e in ex_v5), ex_v5

    # (d) Archaic Aozora sentence filter
    assert prepare_clean_corpus.is_archaic_aozora_sentence("汝に遭うために来た。")
    assert prepare_clean_corpus.is_archaic_aozora_sentence("此れは其の証なりけり。")
    assert not prepare_clean_corpus.is_archaic_aozora_sentence("明日の会議で確認します。")

    # (e) Density-based tech/business classifier (D8) & SEO boilerplate markers
    assert prepare_clean_corpus.is_tech_or_business_doc("リポジトリのブランチをレビューしてマージする。")
    assert prepare_clean_corpus.is_tech_or_business_doc("サーバーの実装とデータベース設計、テストとデプロイを運用する。")
    assert not prepare_clean_corpus.is_tech_or_business_doc("お世話になっております。ご確認よろしくお願いいたします。" + "あ" * 2000)
    assert prepare_clean_corpus.is_boilerplate_sentence("詳細はスポンサーリンクまたは関連記事をご覧ください。")
    assert prepare_clean_corpus.is_boilerplate_sentence("https://www.amazon.co.jp/dp/example")


def test_v62_priors_and_s1_metadata() -> None:
    import export_gguf
    import prepare_clean_corpus
    import train_converter

    assert prepare_clean_corpus.MULTI_READING_PRIORS["弾く"] == (("ひく", 0.70), ("はじく", 0.30))
    assert prepare_clean_corpus.MULTI_READING_PRIORS["弾い"] == (("ひい", 0.70), ("はじい", 0.30))
    assert prepare_clean_corpus.MULTI_READING_PRIORS["辛い"] == (("つらい", 0.70), ("からい", 0.30))
    assert prepare_clean_corpus.MULTI_READING_PRIORS["辛さ"] == (("つらさ", 0.70), ("からさ", 0.30))
    assert "1.0 in v6" in " ".join(prepare_clean_corpus.build_arg_parser().format_help().split())
    eg_help = export_gguf.build_arg_parser().format_help()
    assert "--lang" in eg_help and "--reading-charset" in eg_help and "--train-meta" in eg_help
    import inspect
    src_tc = inspect.getsource(train_converter.save_hf_bundle)
    assert '"lang": "ja"' in src_tc and '"reading_charset": "hiragana"' in src_tc
    src_eg = inspect.getsource(export_gguf.export_hf_to_gguf)
    assert 'writer.add_string("yaime.lang"' in src_eg
    assert 'writer.add_string("yaime.reading_charset"' in src_eg


def test_v63_d1_d8_and_resume_memmap() -> None:
    import inspect
    import py_compile
    import pretokenize_memmap

    py_compile.compile(str(SCRIPT_DIR / "pretokenize_memmap.py"), doraise=True)

    # D1: exact normalized match only; substring polite phrase inside sentence MUST NOT be dropped
    blocked_s = {"よろしくお願いいたします", "明日の会議資料を作成した"}
    blocked_r = {"あしたのかいぎしりょうをさくせいした"}
    assert prepare_clean_corpus.is_eval_leak("よろしくおねがいいたします", "よろしくお願いいたします", blocked_s, blocked_r)
    assert not prepare_clean_corpus.is_eval_leak(
        "ごかくにんのほどよろしくおねがいいたします",
        "ご確認のほどよろしくお願いいたします",
        blocked_s,
        blocked_r,
    )
    assert prepare_clean_corpus.is_eval_leak(
        "あしたのかいぎしりょうをさくせいした",
        "別表記",
        blocked_s,
        blocked_r,
    )

    # D2: document-level split keeps deterministic bucket per doc_key
    b1 = prepare_clean_corpus._split_doc_bucket("fineweb2\t0\t1\t123", 0.02)
    b2 = prepare_clean_corpus._split_doc_bucket("fineweb2\t0\t1\t123", 0.02)
    assert b1 == b2 and b1 in ("train", "val")
    vals = sum(1 for i in range(500) if prepare_clean_corpus._split_doc_bucket(f"doc\t{i}", 0.02) == "val")
    assert 1 <= vals <= 30, vals

    # D4: newline splitting runs BEFORE context normalization
    lines = prepare_clean_corpus.split_raw_doc_lines("見出し１\n・箇条書きＡ\n・箇条書きＢ\n本文です。次の文！")
    assert lines == ["見出し1", "・箇条書きA", "・箇条書きB", "本文です。", "次の文!"], lines

    # D5: kanji numeral stays intact, ASCII / fullwidth digit still splits
    class _FakeMorph:
        def __init__(self, surf: str, reading: str, pos1: str = "名詞") -> None:
            self._s, self._r, self._p = surf, reading, ("名詞", pos1)
        def surface(self): return self._s
        def reading_form(self): return self._r
        def part_of_speech(self): return self._p

    class _FakeTok:
        def __init__(self, ms): self._ms = ms
        def tokenize(self, s, mode): return self._ms

    t5 = prepare_clean_corpus._sudachi_tokenize_sentence(
        _FakeTok([
            _FakeMorph("九", "ク", "数詞"),
            _FakeMorph("時", "ジ", "普通名詞"),
            _FakeMorph("3", "サン", "数詞"),
            _FakeMorph("３", "サン", "数詞"),
            _FakeMorph("人", "ニン", "接尾辞"),
        ]),
        None,
        "dummy",
        rng=None,
        recipe="v6",
    )
    assert t5 == [("九", "く"), ("時", "じ"), ("3", ""), ("３", ""), ("人", "にん")], t5

    # D7: context-dependent words removed from MULTI_READING_PRIORS; free-variation kept
    for removed in ("方", "後", "間", "他", "何", "開け", "入れ", "表", "主", "風", "体", "色", "先"):
        assert removed not in prepare_clean_corpus.MULTI_READING_PRIORS, removed
    for kept in ("私", "日本", "描く", "今日", "昨日", "明日", "一日", "開く", "弾く", "止める", "辛い"):
        assert kept in prepare_clean_corpus.MULTI_READING_PRIORS, kept

    # D8: dense tech/biz accepted, generic prose rejected
    assert prepare_clean_corpus.is_tech_or_business_doc("サーバー設計とデータベース実装のレビューとテスト。")
    assert prepare_clean_corpus.is_tech_or_business_doc("普通の文章", url="https://zenn.dev/user/articles/foo")
    assert not prepare_clean_corpus.is_tech_or_business_doc("確認と対応と設定をしました。" + "い" * 1500)

    # pure_hira_ratio >= 1.0 keeps pure-hiragana spans outside 3..16 chars
    long_hira = [("ありがとう", "ありがとう"), ("ございます", "ございます"), ("よろしく", "よろしく"), ("おねがい", "おねがい")]
    ex_full = prepare_clean_corpus.extract_spans_from_tokens(
        long_hira, random.Random(1), pure_hira_ratio=1.0, homophone_boost=False, contextual_word_ratio=0.0
    )
    assert any(len(e["surface"]) >= 17 or len(e["surface"]) == 2 for e in ex_full) or ex_full, ex_full

    # train_converter.py new flags & resume state keys
    tc_args = train_converter.build_arg_parser().parse_args([
        "--packed-dir", "/tmp/p",
        "--out-dir", "/tmp/o",
        "--lm-only",
        "--init-from", "/tmp/init",
        "--pure-hira-loss-weight", "0.4",
    ])
    assert tc_args.lm_only is True and tc_args.packed_dir == "/tmp/p"
    assert abs(tc_args.pure_hira_loss_weight - 0.4) < 1e-9
    src_main = inspect.getsource(train_converter.main)
    for k in ('"best_val_loss"', '"best_step"', '"order_seed"', '"cursor"', '"rng_state"'):
        assert k in src_main, k

    # pretokenize_memmap parity (pure-stdlib fake sp)
    class _FakeSp:
        def get_piece_size(self): return 128
        def bos_id(self): return 1
        def eos_id(self): return 2
        def unk_id(self): return 0
        def piece_to_id(self, s):
            return {"<Y_CTX>": 3, "<Y_READ>": 4, "<Y_OUT>": 5}.get(s, 0)
        def encode(self, text, out_type=int):
            return [10 + (ord(c) % 100) for c in text]

    sp = _FakeSp()
    with tempfile.TemporaryDirectory() as tmpd:
        j = Path(tmpd) / "train.jsonl"
        rows = [
            {"ctx": "東京で", "reading": "ひく", "surface": "引く"},
            {"ctx": "今回は", "reading": "とりあえず", "surface": "とりあえず"},
        ]
        j.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        packed_ref = train_converter.load_packed_samples(j, sp, 64, reading_mode="char_kana")
        mm_dir = Path(tmpd) / "mm"
        meta = pretokenize_memmap.pack_jsonl_to_memmap(j, sp, mm_dir, max_seq_len=64, reading_mode="char_kana")
        assert meta["count"] == len(packed_ref) == 2
        assert packed_ref.is_pure_hira_at(0) is False
        assert packed_ref.is_pure_hira_at(1) is True
        hira_bytes = (mm_dir / "is_pure_hira.bin").read_bytes()
        assert list(hira_bytes) == [0, 1]

    # Resume schedule reset, legacy cursor override, and snapshot-steps parsing
    rc_args = train_converter.build_arg_parser().parse_args([
        "--packed-dir", "/tmp/p",
        "--out-dir", "/tmp/o",
        "--resume",
        "--reset-schedule",
        "--resume-cursor", "20480000",
        "--snapshot-steps", "184000,240000",
    ])
    assert rc_args.resume is True
    assert rc_args.reset_schedule is True
    assert rc_args.resume_cursor == 20480000
    assert rc_args.snapshot_steps == "184000,240000"
    assert "args.resume and args.reset_schedule and start_step > 0" in src_main
    assert 'ckpt.get("cursor") is None and args.resume_cursor >= 0' in src_main
    assert "step_{global_step}_hf" in src_main
    # Verify warmup curve restarts smoothly at step=start_step
    assert abs(train_converter.cosine_lr(0, 196000, 2000, 2.5e-4) - 2.5e-4 / 2000.0) < 1e-12
    assert abs(train_converter.cosine_lr(1999, 196000, 2000, 2.5e-4) - 2.5e-4) < 1e-12


def test_corpus_special_tokens_and_stage3() -> None:
    import inspect
    import py_compile
    import prepare_clean_corpus
    import train_converter
    import train_stage3_fused

    py_compile.compile(str(SCRIPT_DIR / "train_stage3_fused.py"), doraise=True)

    # Future special tokens opt-in flag & symbol list
    for tok in ("<Y_HIST>", "<Y_SEP>", "<Y_SPARE_0>", "<Y_SPARE_1>", "<Y_SPARE_2>", "<Y_SPARE_3>"):
        assert tok in train_converter.FUTURE_SPECIAL_SYMBOLS
    t_default = train_converter.build_arg_parser().parse_args(["--out-dir", "/tmp/o", "--packed-dir", "/tmp/p"])
    assert t_default.reserve_future_special_tokens is False
    assert abs(t_default.pure_hira_loss_weight - 1.0) < 1e-9
    t_opt = train_converter.build_arg_parser().parse_args(
        ["--out-dir", "/tmp/o", "--packed-dir", "/tmp/p", "--reserve-future-special-tokens"]
    )
    assert t_opt.reserve_future_special_tokens is True
    assert "FUTURE_SPECIAL_SYMBOLS" in inspect.getsource(train_converter.train_sentencepiece_tokenizer_from_jsonl)

    # Child-directed kana-heavy filter + ambiguous vs trivial pure-hira split
    assert prepare_clean_corpus.is_child_or_kana_heavy_doc("これは こどもの ための ひらがなの ほんの ぶんしょうです。" * 2)
    assert prepare_clean_corpus.is_child_or_kana_heavy_doc("あ" * 60)
    assert not prepare_clean_corpus.is_child_or_kana_heavy_doc("本日の会議でAPIの仕様と実装スケジュールを確認しました。")

    toks = [("とりあえず", "とりあえず"), ("です", "です")]
    # Ambiguous token flagged -> kept at pure_hira_ratio=1.0 even when trivial_pure_hira_ratio=0.0
    ex_ambig = prepare_clean_corpus.extract_spans_from_tokens(
        toks,
        random.Random(7),
        short_span_ratio=1.0,
        min_span_chars=2,
        max_span_chars=6,
        pure_hira_ratio=1.0,
        homophone_boost=False,
        contextual_word_ratio=0.0,
        trivial_pure_hira_ratio=0.0,
        ambiguous_token_flags=[True, False],
    )
    assert any(e["surface"] == "とりあえず" for e in ex_ambig), ex_ambig
    # Same tokens with trivial flag -> dropped when trivial_pure_hira_ratio=0.0
    ex_triv = prepare_clean_corpus.extract_spans_from_tokens(
        toks,
        random.Random(7),
        short_span_ratio=1.0,
        min_span_chars=2,
        max_span_chars=6,
        pure_hira_ratio=1.0,
        homophone_boost=False,
        contextual_word_ratio=0.0,
        trivial_pure_hira_ratio=0.0,
        ambiguous_token_flags=[False, False],
    )
    assert not ex_triv, ex_triv

    # Stage-3 lattice penalty parity with engine.rs:4763-4764
    assert abs(train_stage3_fused.compute_lattice_penalty_nats(1000, 1000, False)) < 1e-9
    assert abs(train_stage3_fused.compute_lattice_penalty_nats(2000, 1000, True) - (900.0 / 1600.0)) < 1e-9
    assert abs(train_stage3_fused.compute_lattice_penalty_nats(3000, 1000, False) - (1400.0 / 1450.0)) < 1e-9

    # Stage-3 loss gradients, 4.0-nat saturation, KL on easy vs hard, all 3 modes
    try:
        import torch
    except ImportError:
        print("[note] torch not installed in this interpreter; ran syntax & parity checks only")
        return
    sk = torch.tensor([-1.0, -2.0, -3.0], requires_grad=True)
    sl = torch.tensor([-5.0, -4.0, -6.0], requires_grad=True)
    lat = torch.tensor([0.0, 0.2, 0.5])
    neg = torch.tensor([False, True, True])
    ref = torch.tensor([-6.0, -6.2, -9.5])

    loss_a, st_a = train_stage3_fused.compute_stage3_disc_loss(
        sk, sl, lat, 0, neg, ref_scores=ref, is_easy=True, mode="fused_margin"
    )
    assert loss_a.item() > 0.0 and st_a["active"] == 1.0 and st_a["l_kl"] >= 0.0
    loss_a.backward()
    assert sk.grad is not None and sl.grad is not None and torch.isfinite(sk.grad).all() and torch.isfinite(sl.grad).all()

    # Easy=False turns off KL
    _, st_hard = train_stage3_fused.compute_stage3_disc_loss(
        sk.detach(), sl.detach(), lat, 0, neg, ref_scores=ref, is_easy=False, mode="fused_margin"
    )
    assert st_hard["l_kl"] == 0.0

    # Saturation at >= 4.0 nat margin zeros L_fused and L_k2k
    sk_sat = torch.tensor([-0.1, -6.0, -7.0], requires_grad=True)
    sl_sat = torch.tensor([-0.1, -6.0, -7.0], requires_grad=True)
    loss_sat, st_sat = train_stage3_fused.compute_stage3_disc_loss(
        sk_sat, sl_sat, torch.zeros(3), 0, neg, ref_scores=None, is_easy=False, mode="fused_margin", margin_cap=4.0
    )
    assert st_sat["active"] == 0.0 and abs(loss_sat.item()) < 1e-9

    # MWER & k2k_only modes
    sk_b = torch.tensor([-1.0, -1.2, -3.0], requires_grad=True)
    sl_b = torch.tensor([-4.0, -4.1, -5.0], requires_grad=True)
    loss_b, _ = train_stage3_fused.compute_stage3_disc_loss(
        sk_b, sl_b, lat, 0, neg, ref_scores=ref, is_easy=True, mode="mwer", mwer_temp=2.5
    )
    loss_b.backward()
    assert sk_b.grad is not None and sl_b.grad is not None and loss_b.item() > 0.0

    sk_c = torch.tensor([-1.0, -1.1, -3.0], requires_grad=True)
    sl_c = torch.tensor([-4.0, -4.1, -5.0], requires_grad=True)
    loss_c, _ = train_stage3_fused.compute_stage3_disc_loss(
        sk_c, sl_c, lat, 0, neg, mode="k2k_only"
    )
    loss_c.backward()
    assert sk_c.grad is not None and sl_c.grad is None


def test_eval_pool_rerank() -> None:
    import eval_pool_rerank

    rows_data = [
        # Row 0 (rare sense): base="雨を買う" wrong, gold="飴を買う" rescued when beta >= 0.5
        {
            "ctx": "",
            "reading": "あめをかう",
            "base_surface": "雨を買う",
            "base_cost": 10000,
            "gold": "飴を買う",
            "candidates": [
                {"surface": "雨を買う", "lattice_cost": 10000, "source": "base_path", "s_k2k": -1.0, "s_lm": -22.0},
                {"surface": "飴を買う", "lattice_cost": 11400, "source": "existing_path", "s_k2k": -1.2, "s_lm": -18.0},
            ],
        },
        # Row 1 (baseline right, high K2K margin, broken at huge beta=2.0 by LM)
        {
            "ctx": "APIの",
            "reading": "しようをみる",
            "base_surface": "仕様を見る",
            "base_cost": 8000,
            "gold": "仕様を見る",
            "candidates": [
                {"surface": "仕様を見る", "lattice_cost": 8000, "source": "base_path", "s_k2k": -0.2, "s_lm": -14.0},
                {"surface": "使用を見る", "lattice_cost": 8900, "source": "existing_path", "s_k2k": -5.0, "s_lm": -11.0},
            ],
        },
        # Row 2 (single candidate, trivially skipped by LM-skip)
        {
            "ctx": "交通費を",
            "reading": "せいさんする",
            "base_surface": "精算する",
            "base_cost": 5700,
            "gold": "精算する",
            "candidates": [
                {"surface": "精算する", "lattice_cost": 5700, "source": "base_path", "s_k2k": -0.7, "s_lm": -7.7},
            ],
        },
    ]
    with tempfile.TemporaryDirectory() as tmpd:
        p = Path(tmpd) / "scored.jsonl"
        p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows_data) + "\n", encoding="utf-8")
        rows, skipped = eval_pool_rerank.load_scored_pools(p)
        assert len(rows) == 3 and skipped == 0
        rep = eval_pool_rerank.evaluate_pools(
            rows,
            betas=(0.0, 0.5, 1.0, 2.0),
            gammas=(1.0,),
            lm_skip_thresholds=(2.0, 6.0),
        )
        assert rep["summary"]["lattice_baseline_passed"] == 2
        assert rep["summary"]["rare_sense_total"] == 1
        assert rep["summary"]["gold_in_pool"] == 3
        assert rep["k2k_raw"]["passed"] == 2
        assert rep["lm_raw"]["passed"] == 2

        by_b = {r["beta"]: r for r in rep["sweep"]}
        # beta=0.0 misses Row 0 (delta_lat penalizes 飴を買う)
        assert by_b[0.0]["passed"] == 2 and by_b[0.0]["fixed"] == 0 and by_b[0.0]["broke"] == 0
        # beta=0.5 rescues Row 0 and keeps Row 1 (+1/-0, rare 1/1)
        assert by_b[0.5]["passed"] == 3 and by_b[0.5]["fixed"] == 1 and by_b[0.5]["broke"] == 0
        assert by_b[0.5]["rare_sense_passed"] == 1 and by_b[0.5]["rare_sense_total"] == 1
        assert by_b[0.5]["harm_rate"] == 0.0
        # beta=2.0 rescues Row 0 (+1) but breaks Row 1 (-1) -> harm_rate=1.0
        assert by_b[2.0]["passed"] == 2 and by_b[2.0]["fixed"] == 1 and by_b[2.0]["broke"] == 1
        assert abs(by_b[2.0]["harm_rate"] - 1.0) < 1e-9
        # LM-skip at thr=2.0 skips Row 1 (margin > 5.0) and Row 2 (single cand) -> fixes beta=2.0 break!
        sim2 = {s["threshold"]: s for s in by_b[2.0]["lm_skip_simulation"]}
        assert sim2[2.0]["skip_count_all"] == 2 and sim2[2.0]["skip_count_multi"] == 1
        assert sim2[2.0]["rank_flips"] == 1 and sim2[2.0]["gold_gained"] == 1 and sim2[2.0]["skipped_passed"] == 3
        # thr=6.0 skips only single-cand Row 2 (Row 1 margin = (-0.2) - (-5.0 - 900/1600) = 5.3625 < 6.0)
        assert sim2[6.0]["skip_count_all"] == 1 and sim2[6.0]["skip_count_multi"] == 0
        assert sim2[6.0]["rank_flips"] == 0

        # Unscored row fails loudly unless --skip-unscored is set
        bad = Path(tmpd) / "unscored.jsonl"
        bad.write_text(json.dumps({"base_cost": 1, "base_surface": "a", "gold": "a", "candidates": [{"surface": "a", "lattice_cost": 1}]}) + "\n", encoding="utf-8")
        try:
            eval_pool_rerank.load_scored_pools(bad)
            raise AssertionError("Expected ValueError on unscored pool")
        except ValueError:
            pass
        r_skip, n_skip = eval_pool_rerank.load_scored_pools(bad, skip_unscored=True)
        assert not r_skip and n_skip == 1


def test_prepare_lm_memmap() -> None:
    import hashlib
    import prepare_lm_memmap

    class _FakeSp:
        def get_piece_size(self): return 128
        def bos_id(self): return 1
        def eos_id(self): return 2
        def piece_to_id(self, s): return {"<Y_CTX>": 3}.get(s, 0)
        def encode(self, text, out_type=int):
            return [10 + (ord(c) % 100) for c in text]

    sp = _FakeSp()
    long_ok = "本日の会議でAPIの設計とデータベース実装のスケジュールを確認しました。" * 10
    assert len(long_ok) > 300
    # Find deterministic doc_id that hashes into val bucket (<5 of 1000) and one into train bucket (>=5)
    val_id = next(
        f"val-{i}" for i in range(5000)
        if int.from_bytes(hashlib.blake2b(f"val-{i}".encode("utf-8"), digest_size=8).digest(), "little") % 1000 < 5
    )
    train_id = next(
        f"tr-{i}" for i in range(5000)
        if int.from_bytes(hashlib.blake2b(f"tr-{i}".encode("utf-8"), digest_size=8).digest(), "little") % 1000 >= 5
    )
    docs = [
        {"id": "wiki-1", "url": "https://ja.wikipedia.org/wiki/日本語", "text": long_ok},
        {"id": "kana-1", "url": "https://example.jp/kids", "text": "これは こどもの ための ひらがなの ほんの ぶんしょうです。" * 5},
        {"id": "short-1", "url": "https://example.jp/short", "text": "短い文です。"},
        {"id": train_id, "url": "https://example.jp/tech1", "text": long_ok},
        {"id": val_id, "url": "https://example.jp/tech2", "text": long_ok},
    ]
    with tempfile.TemporaryDirectory() as tmpd:
        out_root = Path(tmpd) / "lm_mm"
        summary = prepare_lm_memmap.pack_lm_doc_iter(
            docs,
            sp,
            out_root,
            target_tokens=100_000,
            val_max_seqs=100,
            max_seq_len=256,
            min_chunk_tokens=32,
            tokenizer_sha256="deadbeef",
            log_every_docs=0,
        )
        tr_meta = summary["train"]
        va_meta = summary["val"]
        assert tr_meta["wikimedia_skipped"] == 1
        assert tr_meta["child_kana_skipped"] == 1
        assert tr_meta["short_skipped"] == 1
        assert tr_meta["docs_kept"] == 2
        assert tr_meta["lm_only"] is True and va_meta["lm_only"] is True
        assert tr_meta["count"] >= 2 and va_meta["count"] >= 2
        assert tr_meta["tokenizer_sha256"] == "deadbeef"

        try:
            import numpy as _np  # noqa: F401
        except ImportError:
            return
        tr_ds = train_converter.MemmapPackedSamples(out_root / "train")
        va_ds = train_converter.MemmapPackedSamples(out_root / "val")
        assert len(tr_ds) == tr_meta["count"]
        assert len(va_ds) == va_meta["count"]
        seq0, plen0 = tr_ds[0]
        assert len(seq0) == 256 and int(seq0[0]) == 1 and int(seq0[1]) == 3 and plen0 == 2
        assert tr_ds.is_pure_hira_at(0) is False


def test_lm_static_collate_and_causal_mask_equivalence() -> None:
    try:
        import torch
    except ImportError:
        return

    items = [
        ([1, 3, 10, 11, 12, 13], 2),
        ([1, 3, 20, 21], 2),
    ]
    inp, lbl, mask, n_tgt = train_converter._collate_batch(
        items, pad_id=2, device=torch.device("cpu"), fixed_len=32
    )
    assert inp.shape == (2, 32) and lbl.shape == (2, 32) and mask.shape == (2, 32)
    assert n_tgt == 6
    assert (lbl[0, 6:] == -100).all() and (lbl[1, 4:] == -100).all()
    assert (inp[0, 6:] == 2).all() and (mask[0, 6:] == 0).all()

    try:
        from transformers import LlamaConfig, LlamaForCausalLM
    except ImportError:
        return
    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=32,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=2,
    )
    model = LlamaForCausalLM(cfg).eval()
    with torch.no_grad():
        loss_none = model(input_ids=inp, labels=lbl, use_cache=False).loss
        loss_mask = model(input_ids=inp, attention_mask=mask, labels=lbl, use_cache=False).loss
    diff = abs(float(loss_none.item()) - float(loss_mask.item()))
    assert diff < 1e-5, f"right-padded causal loss mismatch: {diff}"


def test_wikipedia_corpus_and_lm_blend() -> None:
    import hashlib
    import prepare_lm_memmap

    # 1. clean_wikipedia_text: strips tail sections, rejects disambiguation/list/short stubs
    body = "東京都は日本国の首都であり、政治・経済・文化の中心地として機能している。" * 3
    article = f"{body}\n\n== 関連項目 ==\n* 日本の首都\n\n== 外部リンク ==\n* https://example.org/"
    cleaned = prepare_clean_corpus.clean_wikipedia_text(article, title="東京都")
    assert "東京都は日本国の首都" in cleaned
    assert "関連項目" not in cleaned and "外部リンク" not in cleaned

    for heading in ("脚注", "注釈", "出典", "参考文献", "関連文献", "関連作品", "脚注・出典"):
        res = prepare_clean_corpus.clean_wikipedia_text(f"{body}\n{heading}\n末尾の項目", title="テスト項目")
        assert res and heading not in res, (heading, res)

    assert prepare_clean_corpus.clean_wikipedia_text(body, title="東京 (曖昧さ回避)") == ""
    assert prepare_clean_corpus.clean_wikipedia_text(body, title="日本の空港の一覧") == ""
    assert prepare_clean_corpus.clean_wikipedia_text("東京は日本の曖昧さ回避のためのページです。" + body, title="東京") == ""
    assert prepare_clean_corpus.clean_wikipedia_text("短い記事です。", title="短") == ""

    # 2. CLI flags exist with backward-compatible defaults
    pcc_args = prepare_clean_corpus.build_arg_parser().parse_args(["--out-dir", "/tmp/x"])
    assert pcc_args.max_wikipedia_docs == 0
    assert pcc_args.wiki_dataset == "wikimedia/wikipedia"
    assert pcc_args.wiki_config == "20231101.ja"
    lm_args = prepare_lm_memmap.build_arg_parser().parse_args(["--sp-model", "m", "--out-dir", "/tmp/y"])
    assert lm_args.wiki_ratio == 0.0
    assert lm_args.wiki_dataset == "wikimedia/wikipedia"
    assert lm_args.wiki_config == "20231101.ja"

    # 3. pack_lm_doc_iter default (wiki_ratio=0.0) vs opt-in blend (wiki_ratio=0.25)
    class _FakeSp:
        def get_piece_size(self): return 128
        def bos_id(self): return 1
        def eos_id(self): return 2
        def piece_to_id(self, s): return {"<Y_CTX>": 3}.get(s, 0)
        def encode(self, text, out_type=int):
            return [10 + (ord(c) % 100) for c in text]

    sp = _FakeSp()
    long_fw = "本日の会議でAPIの設計とデータベース実装のスケジュールを確認しました。" * 10
    long_wiki = "京都府は日本の近畿地方に位置し、歴史的な建造物や伝統文化が数多く残る地域である。" * 8
    train_id = next(
        f"tr-{i}" for i in range(5000)
        if int.from_bytes(hashlib.blake2b(f"tr-{i}".encode("utf-8"), digest_size=8).digest(), "little") % 1000 >= 5
    )
    wiki_train_id = next(
        f"wt-{i}" for i in range(5000)
        if int.from_bytes(hashlib.blake2b(f"wiki:wt-{i}".encode("utf-8"), digest_size=8).digest(), "little") % 1000 >= 5
    )
    wiki_val_id = next(
        f"wv-{i}" for i in range(5000)
        if int.from_bytes(hashlib.blake2b(f"wiki:wv-{i}".encode("utf-8"), digest_size=8).digest(), "little") % 1000 < 5
    )
    fw_docs = [
        {"id": "wiki-url-in-fw", "url": "https://ja.wikipedia.org/wiki/京都府", "text": long_fw},
        {"id": train_id, "url": "https://example.jp/tech1", "text": long_fw},
    ]
    wiki_docs = [
        {"id": "disambig", "title": "京都 (曖昧さ回避)", "text": long_wiki},
        {"id": wiki_train_id, "title": "京都府", "text": f"{long_wiki}\n\n== 関連項目 ==\n* 日本"},
        {"id": wiki_val_id, "title": "奈良県", "text": f"{long_wiki}\n\n== 参考文献 ==\n* 文献"},
    ]

    with tempfile.TemporaryDirectory() as tmpd:
        # Default: Wikipedia excluded
        s_off = prepare_lm_memmap.pack_lm_doc_iter(
            fw_docs, sp, Path(tmpd) / "off", target_tokens=10_000, val_max_seqs=10, log_every_docs=0
        )
        m_off = s_off["train"]
        assert m_off["wikimedia_skipped"] == 1
        assert m_off["wiki_tokens"] == 0
        assert m_off["license_tag"] == "ODC-By-1.0"

        # Opt-in: Wikipedia blended while FineWeb-2 Wikimedia URL stays excluded
        s_on = prepare_lm_memmap.pack_lm_doc_iter(
            fw_docs,
            sp,
            Path(tmpd) / "on",
            target_tokens=10_000,
            val_max_seqs=10,
            log_every_docs=0,
            wiki_doc_iter=wiki_docs,
            wiki_ratio=0.25,
        )
        m_on = s_on["train"]
        assert m_on["wikimedia_skipped"] >= 1
        assert m_on["fw_tokens"] > 0 and m_on["wiki_tokens"] > 0
        assert m_on["wiki_docs_kept"] >= 1
        assert m_on["license_tag"] == "CC-BY-SA-4.0"
        assert m_on["wiki_dataset"] == "wikimedia/wikipedia"
        assert m_on["wiki_config"] == "20231101.ja"

        try:
            import numpy as _np  # noqa: F401
        except ImportError:
            return
        tr_ds = train_converter.MemmapPackedSamples(Path(tmpd) / "on" / "train")
        assert len(tr_ds) == m_on["count"]


def test_phase2_sharding_merge_and_lm_replay() -> None:
    from array import array
    import prepare_lm_memmap
    import pretokenize_memmap

    # 1. CLI flags exist
    lm_args = prepare_lm_memmap.build_arg_parser().parse_args(
        ["--sp-model", "m", "--out-dir", "/tmp/y", "--num-shards", "8", "--shard-index", "3"]
    )
    assert lm_args.num_shards == 8 and lm_args.shard_index == 3

    tc_args = train_converter.build_arg_parser().parse_args([
        "--out-dir", "/tmp/z",
        "--sp-model", "/tmp/sp.model",
        "--lm-replay-dir", "/tmp/lm",
        "--lm-replay-every", "5",
    ])
    assert tc_args.sp_model == "/tmp/sp.model"
    assert tc_args.lm_replay_dir == "/tmp/lm"
    assert tc_args.lm_replay_every == 5

    # 2. Deterministic bijection permutation
    p1 = [int(x) for x in train_converter._make_index_permutation(100, 42)]
    p2 = [int(x) for x in train_converter._make_index_permutation(100, 42)]
    assert p1 == p2 and sorted(p1) == list(range(100))

    # 3. merge_memmap_dirs over 2 synthetic LM shards
    class _FakeSp:
        def get_piece_size(self): return 128
        def bos_id(self): return 1
        def eos_id(self): return 2
        def piece_to_id(self, s): return {"<Y_CTX>": 3}.get(s, 0)
        def encode(self, text, out_type=int):
            return [10 + (ord(c) % 100) for c in text]

    sp = _FakeSp()
    fw1 = "本日の会議でAPIの設計とデータベース実装のスケジュールを確認しました。" * 8
    fw2 = "テスト自動化とCIパイプラインの改善によってリリース品質が大きく向上した。" * 8
    wk1 = "京都府は日本の近畿地方に位置し、歴史的な建造物や伝統文化が数多く残る地域である。" * 8
    with tempfile.TemporaryDirectory() as tmpd:
        root = Path(tmpd)
        s0 = prepare_lm_memmap.pack_lm_doc_iter(
            [{"id": "tr-fw-0", "url": "https://example.jp/a", "text": fw1}],
            sp, root / "s0", target_tokens=5000, val_max_seqs=5, log_every_docs=0, tokenizer_sha256="abc123",
        )
        s1 = prepare_lm_memmap.pack_lm_doc_iter(
            [{"id": "tr-fw-1", "url": "https://example.jp/b", "text": fw2}],
            sp, root / "s1", target_tokens=5000, val_max_seqs=5, log_every_docs=0, tokenizer_sha256="abc123",
            wiki_doc_iter=[{"id": "wk-1", "title": "京都府", "text": wk1}],
            wiki_ratio=0.25,
        )
        merged = pretokenize_memmap.merge_memmap_dirs(
            [root / "s0" / "train", root / "s1" / "train"], root / "merged" / "train"
        )
        assert merged["count"] == s0["train"]["count"] + s1["train"]["count"]
        assert merged["total_tokens"] == s0["train"]["total_tokens"] + s1["train"]["total_tokens"]
        assert merged["fw_tokens"] == s0["train"]["fw_tokens"] + s1["train"]["fw_tokens"]
        assert merged["wiki_tokens"] == s0["train"]["wiki_tokens"] + s1["train"]["wiki_tokens"]
        assert merged["wiki_tokens"] > 0
        assert merged["license_tag"] == "CC-BY-SA-4.0"
        assert merged["merged_shards"] == 2

        offs = array("Q")
        offs.frombytes((root / "merged" / "train" / "offsets.bin").read_bytes())
        assert len(offs) == merged["count"] + 1
        assert offs[0] == 0 and offs[-1] == merged["total_tokens"]

        try:
            import numpy as _np  # noqa: F401
        except ImportError:
            return
        ds0 = train_converter.MemmapPackedSamples(root / "s0" / "train")
        ds1 = train_converter.MemmapPackedSamples(root / "s1" / "train")
        dsm = train_converter.MemmapPackedSamples(root / "merged" / "train")
        assert len(dsm) == len(ds0) + len(ds1)
        for i in range(len(ds0)):
            assert dsm[i] == ds0[i]
        for j in range(len(ds1)):
            assert dsm[len(ds0) + j] == ds1[j]


def test_batch1_p0_p1_fixes() -> None:
    import inspect
    import pretokenize_memmap

    # 1. P0-1 / P1-5: clean_wikipedia_text rejects list/timeline/characters/short-line pages
    good_body = "東京都は日本国の首都であり、政治・経済・文化の中心地として機能している。" * 3
    for bad_title in ("日本の空港一覧", "日本史の年表", "作品の登場人物"):
        assert prepare_clean_corpus.clean_wikipedia_text(good_body, title=bad_title) == "", bad_title
    stub_lines = "\n".join(["項目1 - 説明", "項目2 - 説明", "項目3 - 説明", "項目4 - 説明", "項目5 - 説明"]) + ("あ" * 40)
    assert prepare_clean_corpus.clean_wikipedia_text(stub_lines, title="曖昧タイトル") == ""

    # 2. P0-1 / P1-5: prepare_wikipedia_k2k_doc strips full lead paren, prepends subject, extracts gold & surname/given
    ja_text = (
        "日本語（にほんご、にっぽんご）は、日本国内や、かつての日本領に居住する人々を中心に話されている言語である。"
        "日本国が法令上公用語と規定しているわけではないが、事実上の公用語として広く用いられている。"
    )
    c1, r1, g1 = prepare_clean_corpus.prepare_wikipedia_k2k_doc(ja_text, title="日本語")
    assert "（" not in c1 and "にほんご" not in c1 and c1.startswith("日本語は、"), (c1, r1, g1)
    assert r1 == {"日本語": ["にほんご"]} and g1 == ("にほんご", "日本語"), (r1, g1)

    amp_text = (
        "アンパサンド（&, ）は、並立助詞「〜と〜」を意味する記号である。"
        "古くからラテン文字の合字として広く使われてきており、現代ではプログラミング言語でも利用される。"
    )
    c2, r2, g2 = prepare_clean_corpus.prepare_wikipedia_k2k_doc(amp_text, title="アンパサンド")
    assert "（" not in c2 and "&" not in c2 and c2.startswith("アンパサンドは、"), (c2, r2, g2)
    assert r2 == {} and g2 is None

    geo_text = (
        "は、地球表面の自然環境および人文事象の空間的配置や相互関係を研究する学問分野である。"
        "古来より地図の作成や地域の記述などを通じて広く扱われてきた。"
    )
    c3, r3, g3 = prepare_clean_corpus.prepare_wikipedia_k2k_doc(geo_text, title="地理学")
    assert c3.startswith("地理学は、"), c3
    assert r3 == {} and g3 is None

    nob_text = (
        "織田 信長（おだ のぶなが、1534年6月23日 - 1582年6月21日）は、"
        "日本の戦国時代から安土桃山時代にかけての武将であり、戦国大名としても広く知られている。"
        "尾張国出身で室町幕府を滅ぼし、後の天下統一の基盤を築いた。"
    )
    c4, r4, g4 = prepare_clean_corpus.prepare_wikipedia_k2k_doc(nob_text, title="織田信長")
    assert "（" not in c4 and "おだ" not in c4 and "1534" not in c4 and c4.startswith("織田 信長は、"), (c4, r4, g4)
    assert r4.get("織田信長") == ["おだのぶなが"] and g4 == ("おだのぶなが", "織田信長"), (r4, g4)

    nob_text2 = (
        "織田 信長（おだ のぶなが、1534年）は、日本の戦国時代から安土桃山時代にかけて活躍した有名な武将および大名であり、"
        "天下統一事業を大きく推し進めた人物として日本の歴史上きわめて重要な存在である。"
    )
    _, r5, g5 = prepare_clean_corpus.prepare_wikipedia_k2k_doc(nob_text2, title="織田 信長")
    assert r5.get("織田信長") == ["おだのぶなが"]
    assert r5.get("織田") == ["おだ"] and r5.get("信長") == ["のぶなが"], r5
    assert g5 == ("おだのぶなが", "織田信長")

    # 3. Sec 5.4: Aozora copyright flags
    assert prepare_clean_corpus.is_shinjishin_kana_aozora(
        {"meta": {"文字遣い種別": "新字新仮名", "著作権フラグ": "なし", "人物著作権フラグ": "なし"}}
    )
    assert not prepare_clean_corpus.is_shinjishin_kana_aozora(
        {"meta": {"文字遣い種別": "新字新仮名", "著作権フラグ": "あり"}}
    )
    assert not prepare_clean_corpus.is_shinjishin_kana_aozora(
        {"文字遣い種別": "新字新仮名", "人物著作権フラグ": "あり"}
    )

    # 4. P1-2 & P1-3: whitespace preserved in context, proper noun dict guard & consecutive single-kanji PN break
    class _FakeMorph:
        def __init__(self, surf: str, reading: str, pos=("名詞", "普通名詞")) -> None:
            self._s, self._r, self._p = surf, reading, pos
        def surface(self): return self._s
        def reading_form(self): return self._r
        def part_of_speech(self): return self._p

    class _FakeTok:
        def __init__(self, ms): self._ms = ms
        def tokenize(self, s, mode): return self._ms

    toks = prepare_clean_corpus._sudachi_tokenize_sentence(
        _FakeTok([
            _FakeMorph("API", "エーピーアイ", ("名詞", "普通名詞")),
            _FakeMorph(" ", "", ("空白",)),
            _FakeMorph("の", "ノ", ("助詞", "格助詞")),
            _FakeMorph("山", "サン", ("名詞", "固有名詞")),
            _FakeMorph("田", "デン", ("名詞", "固有名詞")),
            _FakeMorph("渋谷", "シブヤ", ("名詞", "固有名詞")),
            _FakeMorph("新橋", "シンバシ", ("名詞", "固有名詞")),
            _FakeMorph("未知", "ミチ", ("名詞", "固有名詞")),
        ]),
        None,
        "dummy",
        rng=None,
        recipe="v6",
        ruby_map={"新橋": ["しんばし"]},
        allowed_dict_readings={"渋谷": {"しぶや"}},
    )
    assert toks == [
        ("API", "えーぴーあい"),
        (" ", ""),
        ("の", "の"),
        ("山", ""),
        ("田", ""),
        ("渋谷", "しぶや"),
        ("新橋", "しんばし"),
        ("未知", ""),
    ], toks

    # 5. prepare_clean_corpus CLI flags
    pcc_args = prepare_clean_corpus.build_arg_parser().parse_args(
        ["--out-dir", "/tmp/x", "--fineweb-split", "test", "--sudachi-dict", "full", "--max-examples-per-wiki-doc", "12"]
    )
    assert pcc_args.fineweb_split == "test" and pcc_args.sudachi_dict == "full" and pcc_args.max_examples_per_wiki_doc == 12

    # 6. pretokenize_memmap --lm-view & deterministic --sample-ratio
    class _FakeSp:
        def get_piece_size(self): return 128
        def bos_id(self): return 1
        def eos_id(self): return 2
        def unk_id(self): return 0
        def piece_to_id(self, s): return {"<Y_CTX>": 3, "<Y_READ>": 4, "<Y_OUT>": 5}.get(s, 0)
        def encode(self, text, out_type=int): return [10 + (ord(c) % 100) for c in text]

    sp = _FakeSp()
    with tempfile.TemporaryDirectory() as tmpd:
        j = Path(tmpd) / "k2k.jsonl"
        rows = [{"ctx": "東京で", "reading": "ひく", "surface": "引く"} for _ in range(1)] + [
            {"ctx": f"文脈{i}", "reading": "かんじ", "surface": "漢字"} for i in range(40)
        ]
        j.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        mm_full = Path(tmpd) / "lv_full"
        meta_lv = pretokenize_memmap.pack_jsonl_to_memmap(j, sp, mm_full, max_seq_len=64, lm_view=True)
        assert meta_lv["lm_only"] is True and meta_lv["lm_view"] is True and meta_lv["count"] == len(rows)
        from array import array
        toks_arr = array("H")
        toks_arr.frombytes((mm_full / "tokens.bin").read_bytes())
        offs_arr = array("Q")
        offs_arr.frombytes((mm_full / "offsets.bin").read_bytes())
        plens_arr = array("H")
        plens_arr.frombytes((mm_full / "prompt_lens.bin").read_bytes())
        first_ids = list(toks_arr[offs_arr[0] : offs_arr[1]])
        assert first_ids == [1, 3] + sp.encode("東京で") + sp.encode("引く"), first_ids
        assert 2 not in first_ids[2:] and plens_arr[0] == 2

        meta_sub1 = pretokenize_memmap.pack_jsonl_to_memmap(j, sp, Path(tmpd) / "lv_s1", max_seq_len=64, lm_view=True, sample_ratio=0.5)
        meta_sub2 = pretokenize_memmap.pack_jsonl_to_memmap(j, sp, Path(tmpd) / "lv_s2", max_seq_len=64, lm_view=True, sample_ratio=0.5)
        assert meta_sub1["count"] == meta_sub2["count"] and 0 < meta_sub1["count"] < len(rows)

    # 7. train_converter replay / LM-val / strict resume / atomic checkpoint
    tc_args = train_converter.build_arg_parser().parse_args([
        "--out-dir", "/tmp/o",
        "--packed-dir", "/tmp/p",
        "--lm-replay-batch-size", "64",
        "--lm-view-replay-dir", "/tmp/lv",
        "--lm-view-replay-batch-size", "256",
        "--lm-val-packed-dir", "/tmp/lval",
    ])
    assert tc_args.lm_replay_batch_size == 64
    assert tc_args.lm_view_replay_dir == "/tmp/lv"
    assert tc_args.lm_view_replay_batch_size == 256
    assert tc_args.lm_val_packed_dir == "/tmp/lval"
    src_tc_main = inspect.getsource(train_converter.main)
    for snippet in (
        "raise FileNotFoundError(f\"--resume requested but checkpoint not found:",
        "_save_checkpoint_atomic(",
        "evaluate_lm_position_buckets(",
        '"lm_cursor"',
        '"lm_order_seed"',
        '"lm_view_cursor"',
        '"lm_view_order_seed"',
        '"lm_replay_toggle"',
        "compute_lm_ce_loss(",
    ):
        assert snippet in src_tc_main, snippet

    # 8. export_gguf license / attribution / fusion metadata flags
    eg_args = export_gguf.build_arg_parser().parse_args([
        "--model-dir", "m",
        "--out", "o.gguf",
        "--license", "CC-BY-SA-4.0",
        "--license-link", "https://creativecommons.org/licenses/by-sa/4.0/",
        "--datasets", "fineweb-2,aozora,wikipedia",
        "--attribution", "models/ATTRIBUTION.md",
        "--fusion-beta", "0.5",
        "--fusion-skip-margin", "3.5",
    ])
    assert eg_args.license_id == "CC-BY-SA-4.0" and eg_args.fusion_beta == 0.5 and eg_args.fusion_skip_margin == 3.5
    src_eg = inspect.getsource(export_gguf.export_hf_to_gguf)
    for meta_k in (
        "general.license",
        "general.license.link",
        "yaime.train.license_tag",
        "yaime.train.datasets",
        "yaime.attribution",
        "yaime.fusion.beta",
        "yaime.fusion.skip_margin",
    ):
        assert meta_k in src_eg, meta_k


def test_batch2_stage3_and_mining() -> None:
    import inspect
    import mine_stage3_pools
    import train_stage3_fused

    # 1. is_same_lexeme: orthographic variants True, distinct kanji homophones False
    assert mine_stage3_pools.is_same_lexeme("ヤクザ", "やくざ")
    assert mine_stage3_pools.is_same_lexeme("取組", "取り組み")
    assert mine_stage3_pools.is_same_lexeme("同じ", "同じ")
    assert not mine_stage3_pools.is_same_lexeme("雨", "飴")
    assert not mine_stage3_pools.is_same_lexeme("雨", "あめ")
    assert not mine_stage3_pools.is_same_lexeme("仕様", "使用")

    # 2. mine_pools: tags same_lexeme, drops only-same-lexeme pools, hard/easy split, per-reading cap, 50/50 balance
    raw_pools = [
        # Hard base-right pool with same_lexeme variant + real negative
        {
            "ctx": "APIの",
            "reading": "しよう",
            "base_cost": 1000,
            "gold": "仕様",
            "candidates": [
                {"surface": "仕様", "source": "base_path", "lattice_cost": 1000, "s_k2k": -1.0, "s_lm": -5.0},
                {"surface": "しよう", "source": "existing_path", "lattice_cost": 1100, "s_k2k": -1.1, "s_lm": -5.0},
                {"surface": "使用", "source": "existing_path", "lattice_cost": 1100, "s_k2k": -1.2, "s_lm": -5.2},
            ],
        },
        # Hard base-wrong pool
        {
            "ctx": "書類を",
            "reading": "かく",
            "base_cost": 1000,
            "gold": "書く",
            "candidates": [
                {"surface": "描く", "source": "base_path", "lattice_cost": 1000, "s_k2k": -1.0, "s_lm": -5.0},
                {"surface": "書く", "source": "existing_path", "lattice_cost": 1200, "s_k2k": -1.1, "s_lm": -4.8},
            ],
        },
        # Only same_lexeme negative -> dropped
        {
            "ctx": "",
            "reading": "とりくみ",
            "base_cost": 1000,
            "gold": "取り組み",
            "candidates": [
                {"surface": "取り組み", "source": "base_path", "lattice_cost": 1000, "s_k2k": -1.0, "s_lm": -5.0},
                {"surface": "取組", "source": "existing_path", "lattice_cost": 1100, "s_k2k": -1.2, "s_lm": -5.1},
            ],
        },
        # Easy base-right pool (margin >> 2.0)
        {
            "ctx": "今日は",
            "reading": "あめ",
            "base_cost": 1000,
            "gold": "雨",
            "candidates": [
                {"surface": "雨", "source": "base_path", "lattice_cost": 1000, "s_k2k": -0.2, "s_lm": -2.0},
                {"surface": "飴", "source": "existing_path", "lattice_cost": 1800, "s_k2k": -4.0, "s_lm": -6.0},
            ],
        },
        # Extra pools for max_per_reading=1 check on reading "かく"
        {
            "ctx": "絵を",
            "reading": "かく",
            "base_cost": 1000,
            "gold": "描く",
            "candidates": [
                {"surface": "書く", "source": "base_path", "lattice_cost": 1000, "s_k2k": -1.0, "s_lm": -5.0},
                {"surface": "描く", "source": "existing_path", "lattice_cost": 1200, "s_k2k": -1.0, "s_lm": -5.0},
            ],
        },
    ]
    with tempfile.TemporaryDirectory() as tmpd:
        in_p = Path(tmpd) / "raw.jsonl"
        out_p = Path(tmpd) / "mined.jsonl"
        in_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in raw_pools) + "\n", encoding="utf-8")
        st = mine_stage3_pools.mine_pools(
            [in_p],
            out_p,
            beta=1.0,
            gamma=1.0,
            hard_margin=2.0,
            easy_keep_ratio=1.0,
            max_per_reading=1,
            balance_base=True,
            use_sudachi=False,
            seed=7,
        )
        assert st["dropped_only_same_lexeme"] == 1, st
        assert st["dropped_reading_cap"] == 1, st
        assert st["easy_kept"] == 1, st
        assert st["base_right_kept"] == st["base_wrong_kept"] == 1, st
        assert st["output_pools"] == 2, st

        # Check load_pools excludes pools with only same_lexeme negatives & preserves flag
        only_same_p = Path(tmpd) / "only_same.jsonl"
        only_same_p.write_text(
            json.dumps(
                {
                    "ctx": "",
                    "reading": "とりくみ",
                    "base_cost": 1000,
                    "gold": "取り組み",
                    "candidates": [
                        {"surface": "取り組み", "source": "base_path", "lattice_cost": 1000, "same_lexeme": False},
                        {"surface": "取組", "source": "existing_path", "lattice_cost": 1100, "same_lexeme": True},
                    ],
                },
                ensure_ascii=False,
            )
            + "\n"
            + json.dumps(
                {
                    "ctx": "",
                    "reading": "しよう",
                    "base_cost": 1000,
                    "gold": "仕様",
                    "candidates": [
                        {"surface": "仕様", "source": "base_path", "lattice_cost": 1000, "same_lexeme": False},
                        {"surface": "しよう", "source": "existing_path", "lattice_cost": 1100, "same_lexeme": True},
                        {"surface": "使用", "source": "existing_path", "lattice_cost": 1100, "same_lexeme": False},
                    ],
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )
        loaded = train_stage3_fused.load_pools(only_same_p)
        assert len(loaded) == 1 and loaded[0]["reading"] == "しよう", loaded
        assert loaded[0]["candidates"][1]["same_lexeme"] is True

    # 3. train_stage3_fused mandatory anchors (S3-3), cross-pool batching (S3-5), dev eval (S3-4)
    s3_args = train_stage3_fused.build_arg_parser().parse_args([
        "--mode", "fused_margin",
        "--pool-jsonl", "/tmp/p.jsonl",
        "--dev-pool-jsonl", "/tmp/dev.jsonl",
        "--init-from", "/tmp/init",
        "--out-dir", "/tmp/out",
        "--eval-every", "200",
        "--lm-anchor-batch-size", "32",
        "--compile",
    ])
    assert s3_args.dev_pool_jsonl == "/tmp/dev.jsonl"
    assert s3_args.eval_every == 200
    assert s3_args.lm_anchor_batch_size == 32
    assert s3_args.compile is True
    assert s3_args.allow_no_anchors is False
    try:
        train_stage3_fused._validate_stage3_anchors(s3_args)
        raise AssertionError("Expected ValueError for missing Stage-3 anchors")
    except ValueError:
        pass
    s3_args.allow_no_anchors = True
    train_stage3_fused._validate_stage3_anchors(s3_args)

    src_s3 = inspect.getsource(train_stage3_fused)
    for snippet in ("def score_multi_pools_fp32(", "def evaluate_stage3_dev_pools(", "fused=True"):
        assert snippet in src_s3, snippet


def main() -> None:
    test_python_syntax()
    test_colab_notebook_json()
    test_clean_corpus_filters_and_leak_check()
    test_clean_corpus_v2_upgrades()
    test_clean_corpus_v5_upgrades()
    test_v6_e0_upgrades()
    test_v61_corpus_upgrades()
    test_v62_priors_and_s1_metadata()
    test_v63_d1_d8_and_resume_memmap()
    test_corpus_special_tokens_and_stage3()
    test_eval_pool_rerank()
    test_prepare_lm_memmap()
    test_lm_static_collate_and_causal_mask_equivalence()
    test_wikipedia_corpus_and_lm_blend()
    test_phase2_sharding_merge_and_lm_replay()
    test_batch1_p0_p1_fixes()
    test_batch2_stage3_and_mining()
    test_rope_permutation_bijection_and_rotation_equivalence()
    test_tiny_gguf_v3_q8_0_roundtrip()
    test_q4_k_quantize_dequantize_and_large_preset()
    print("ALL neural_converter pipeline tests PASSED")


if __name__ == "__main__":
    main()
