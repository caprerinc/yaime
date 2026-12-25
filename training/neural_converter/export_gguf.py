#!/usr/bin/env python3
"""Pure-Python + NumPy GGUF v3 exporter for YAIME Kana-to-Kanji Llama models.

Supports F32, F16, and Q8_0 (block_size=32, f16 scale + 32 int8 weights), performs
the exact HF -> GGML LLAMA_ROPE_TYPE_NORM adjacent-pair row permutation on
blk.L.attn_q.weight and blk.L.attn_k.weight, and writes all metadata required by
crates/yaime-reranker/src/{gguf.rs,model.rs,tokenizer.rs,lib.rs}.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
from typing import Any

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_ALIGNMENT = 32

GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q4_K = 12


def _align_up(n: int, align: int = GGUF_ALIGNMENT) -> int:
    return ((n + align - 1) // align) * align


def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def permute_rope_weight(weight: Any, n_heads: int) -> Any:
    """Permute HuggingFace half-split RoPE rows into GGML adjacent-pair rows.

    HF pairs (d, d + head_dim // 2) within each head; YAIME's LLAMA_ROPE_TYPE_NORM
    pairs adjacent (2*p, 2*p + 1). Accepts either a 2D NumPy array or nested Python list.
    """
    if hasattr(weight, "shape") and hasattr(weight, "reshape"):
        rows, hidden = weight.shape
        if n_heads <= 0 or rows % n_heads != 0:
            raise ValueError(f"rows={rows} not divisible by n_heads={n_heads}")
        head_dim = rows // n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim={head_dim} must be even")
        return (
            weight.reshape(n_heads, 2, head_dim // 2, hidden)
            .transpose(0, 2, 1, 3)
            .reshape(rows, hidden)
        )

    rows = len(weight)
    if n_heads <= 0 or rows % n_heads != 0:
        raise ValueError(f"rows={rows} not divisible by n_heads={n_heads}")
    head_dim = rows // n_heads
    if head_dim % 2 != 0:
        raise ValueError(f"head_dim={head_dim} must be even")
    half = head_dim // 2
    out = []
    for h in range(n_heads):
        base = h * head_dim
        for p in range(half):
            out.append(list(weight[base + p]))
            out.append(list(weight[base + p + half]))
    return out


def _float_to_f16_bytes(val: float) -> bytes:
    try:
        return struct.pack("<e", val)
    except OverflowError:
        return struct.pack("<e", math.copysign(65504.0, val))


def quantize_q8_0(weight: Any) -> bytes:
    """Quantize a 2D row-major float matrix into GGML Q8_0 (34 bytes per 32 weights)."""
    try:
        import numpy as np

        arr = np.asarray(weight, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D weight for Q8_0, got shape {arr.shape}")
        rows, cols = arr.shape
        if cols % 32 != 0:
            raise ValueError(f"cols={cols} must be divisible by 32 for Q8_0")
        blocks = arr.reshape(rows, cols // 32, 32)
        amax = np.abs(blocks).max(axis=-1)
        scale_f16 = (amax / 127.0).astype(np.float16)
        scale_f32 = scale_f16.astype(np.float32)
        inv = np.where(scale_f32 > 0.0, 1.0 / np.where(scale_f32 > 0.0, scale_f32, 1.0), 0.0)
        qs = np.clip(np.rint(blocks * inv[..., None]), -127, 127).astype(np.int8)

        n_blocks = rows * (cols // 32)
        dt = np.dtype([("d", "<f2"), ("qs", "i1", (32,))])
        packed = np.empty(n_blocks, dtype=dt)
        packed["d"] = scale_f16.reshape(n_blocks)
        packed["qs"] = qs.reshape(n_blocks, 32)
        return packed.tobytes()
    except ImportError:
        rows = len(weight)
        cols = len(weight[0]) if rows > 0 else 0
        if cols % 32 != 0:
            raise ValueError(f"cols={cols} must be divisible by 32 for Q8_0")
        buf = bytearray()
        for r in range(rows):
            row = weight[r]
            for b in range(0, cols, 32):
                blk = row[b : b + 32]
                amax = max(abs(float(x)) for x in blk)
                scale = amax / 127.0
                scale_bytes = _float_to_f16_bytes(scale)
                d = struct.unpack("<e", scale_bytes)[0]
                inv = (1.0 / d) if d > 0.0 else 0.0
                buf.extend(scale_bytes)
                for x in blk:
                    q = int(round(float(x) * inv))
                    if q < -127:
                        q = -127
                    elif q > 127:
                        q = 127
                    buf.extend(struct.pack("<b", q))
        return bytes(buf)


def quantize_q4_k(weight: Any) -> bytes:
    """Quantize a 2D row-major float matrix into GGML Q4_K (144 bytes per 256 weights).

    Bit packing strictly matches `crates/yaime-reranker/src/quant.rs::{get_scale_min_k4, dequant_block_q4_k}`.
    """
    try:
        import numpy as np

        arr = np.asarray(weight, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D weight for Q4_K, got shape {arr.shape}")
        rows, cols = arr.shape
        if cols % 256 != 0:
            raise ValueError(f"cols={cols} must be divisible by 256 for Q4_K")
        if rows == 0 or cols == 0:
            return b""

        n_blocks = rows * (cols // 256)
        sub = arr.reshape(n_blocks, 8, 32)
        w_min = np.minimum(sub.min(axis=-1), 0.0)
        min_pos = -w_min
        raw_sc = np.maximum(sub.max(axis=-1) + min_pos, 0.0) / 15.0

        d_f16 = (raw_sc.max(axis=-1) / 63.0).astype(np.float16)
        dmin_f16 = (min_pos.max(axis=-1) / 63.0).astype(np.float16)
        d_f32 = d_f16.astype(np.float32)
        dmin_f32 = dmin_f16.astype(np.float32)

        inv_d = np.where(d_f32 > 0.0, 1.0 / np.where(d_f32 > 0.0, d_f32, 1.0), 0.0)
        inv_dm = np.where(dmin_f32 > 0.0, 1.0 / np.where(dmin_f32 > 0.0, dmin_f32, 1.0), 0.0)

        sc = np.clip(np.rint(raw_sc * inv_d[:, None]), 0, 63).astype(np.uint8)
        m = np.clip(np.rint(min_pos * inv_dm[:, None]), 0, 63).astype(np.uint8)

        eff_d = d_f32[:, None] * sc.astype(np.float32)
        eff_min = dmin_f32[:, None] * m.astype(np.float32)
        safe_eff_d = np.where(eff_d > 0.0, eff_d, 1.0)
        q = np.where(
            eff_d[..., None] > 0.0,
            np.clip(np.rint((sub + eff_min[..., None]) / safe_eff_d[..., None]), 0, 15),
            0,
        ).astype(np.uint8)

        scales = np.zeros((n_blocks, 12), dtype=np.uint8)
        for j in range(4):
            scales[:, j] = (sc[:, j] & 63) | ((sc[:, j + 4] >> 4) << 6)
            scales[:, j + 4] = (m[:, j] & 63) | ((m[:, j + 4] >> 4) << 6)
        for j in range(4, 8):
            scales[:, j + 4] = (sc[:, j] & 0x0F) | ((m[:, j] & 0x0F) << 4)

        q_pairs = q.reshape(n_blocks, 4, 2, 32)
        qs = ((q_pairs[:, :, 0, :] & 0x0F) | ((q_pairs[:, :, 1, :] & 0x0F) << 4)).reshape(
            n_blocks, 128
        )

        dt = np.dtype(
            [("d", "<f2"), ("dmin", "<f2"), ("scales", "u1", (12,)), ("qs", "u1", (128,))]
        )
        packed = np.empty(n_blocks, dtype=dt)
        packed["d"] = d_f16
        packed["dmin"] = dmin_f16
        packed["scales"] = scales
        packed["qs"] = qs
        return packed.tobytes()
    except ImportError:
        rows = len(weight)
        cols = len(weight[0]) if rows > 0 else 0
        if cols % 256 != 0:
            raise ValueError(f"cols={cols} must be divisible by 256 for Q4_K")
        buf = bytearray()
        for r in range(rows):
            row = weight[r]
            for b in range(0, cols, 256):
                blk = row[b : b + 256]
                min_pos = [0.0] * 8
                raw_sc = [0.0] * 8
                for sb in range(8):
                    sub = [float(x) for x in blk[sb * 32 : (sb + 1) * 32]]
                    wmin = min(0.0, min(sub))
                    mp = -wmin
                    min_pos[sb] = mp
                    raw_sc[sb] = max(max(sub) + mp, 0.0) / 15.0

                d_bytes = _float_to_f16_bytes(max(raw_sc) / 63.0)
                dm_bytes = _float_to_f16_bytes(max(min_pos) / 63.0)
                d = struct.unpack("<e", d_bytes)[0]
                dm = struct.unpack("<e", dm_bytes)[0]
                inv_d = (1.0 / d) if d > 0.0 else 0.0
                inv_dm = (1.0 / dm) if dm > 0.0 else 0.0

                sc = [min(63, max(0, int(round(raw_sc[sb] * inv_d)))) for sb in range(8)]
                m = [min(63, max(0, int(round(min_pos[sb] * inv_dm)))) for sb in range(8)]

                q_sub: list[list[int]] = []
                for sb in range(8):
                    eff_d = d * sc[sb]
                    eff_min = dm * m[sb]
                    sub = blk[sb * 32 : (sb + 1) * 32]
                    if eff_d > 0.0:
                        q_sub.append(
                            [min(15, max(0, int(round((float(x) + eff_min) / eff_d)))) for x in sub]
                        )
                    else:
                        q_sub.append([0] * 32)

                scales = [0] * 12
                for j in range(4):
                    scales[j] = (sc[j] & 63) | ((sc[j + 4] >> 4) << 6)
                    scales[j + 4] = (m[j] & 63) | ((m[j + 4] >> 4) << 6)
                for j in range(4, 8):
                    scales[j + 4] = (sc[j] & 0x0F) | ((m[j] & 0x0F) << 4)

                buf.extend(d_bytes)
                buf.extend(dm_bytes)
                buf.extend(bytes(scales))
                for chunk in range(4):
                    lo = q_sub[chunk * 2]
                    hi = q_sub[chunk * 2 + 1]
                    buf.extend(bytes((lo[l] & 0x0F) | ((hi[l] & 0x0F) << 4) for l in range(32)))
        return bytes(buf)


def encode_f32(arr: Any) -> bytes:
    try:
        import numpy as np

        return np.asarray(arr, dtype="<f4").tobytes()
    except ImportError:
        flat = arr if not (arr and isinstance(arr[0], (list, tuple))) else [x for r in arr for x in r]
        return b"".join(struct.pack("<f", float(x)) for x in flat)


def encode_f16(arr: Any) -> bytes:
    try:
        import numpy as np

        return np.asarray(arr, dtype="<f2").tobytes()
    except ImportError:
        flat = arr if not (arr and isinstance(arr[0], (list, tuple))) else [x for r in arr for x in r]
        return b"".join(_float_to_f16_bytes(float(x)) for x in flat)


class GgufWriter:
    """Minimal deterministic GGUF v3 binary writer."""

    def __init__(self, alignment: int = GGUF_ALIGNMENT) -> None:
        self.alignment = alignment
        self.kvs: list[tuple[str, int, Any]] = []
        self.tensors: list[tuple[str, list[int], int, bytes]] = []

    def add_uint32(self, key: str, val: int) -> None:
        self.kvs.append((key, GGUF_TYPE_UINT32, int(val)))

    def add_int32(self, key: str, val: int) -> None:
        self.kvs.append((key, GGUF_TYPE_INT32, int(val)))

    def add_float32(self, key: str, val: float) -> None:
        self.kvs.append((key, GGUF_TYPE_FLOAT32, float(val)))

    def add_bool(self, key: str, val: bool) -> None:
        self.kvs.append((key, GGUF_TYPE_BOOL, bool(val)))

    def add_string(self, key: str, val: str) -> None:
        self.kvs.append((key, GGUF_TYPE_STRING, str(val)))

    def add_string_array(self, key: str, vals: list[str]) -> None:
        self.kvs.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [str(v) for v in vals])))

    def add_float32_array(self, key: str, vals: list[float]) -> None:
        self.kvs.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_FLOAT32, [float(v) for v in vals])))

    def add_int32_array(self, key: str, vals: list[int]) -> None:
        self.kvs.append((key, GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [int(v) for v in vals])))

    def add_tensor(self, name: str, ggml_dims: list[int], ggml_type: int, raw_bytes: bytes) -> None:
        self.tensors.append((name, list(ggml_dims), int(ggml_type), raw_bytes))

    def to_bytes(self) -> bytes:
        buf = bytearray()
        buf.extend(GGUF_MAGIC)
        buf.extend(struct.pack("<I", GGUF_VERSION))
        buf.extend(struct.pack("<Q", len(self.tensors)))
        buf.extend(struct.pack("<Q", len(self.kvs)))

        for key, vtype, val in self.kvs:
            buf.extend(_pack_gguf_str(key))
            buf.extend(struct.pack("<I", vtype))
            if vtype == GGUF_TYPE_UINT32:
                buf.extend(struct.pack("<I", val))
            elif vtype == GGUF_TYPE_INT32:
                buf.extend(struct.pack("<i", val))
            elif vtype == GGUF_TYPE_FLOAT32:
                buf.extend(struct.pack("<f", val))
            elif vtype == GGUF_TYPE_BOOL:
                buf.extend(struct.pack("<?", bool(val)))
            elif vtype == GGUF_TYPE_STRING:
                buf.extend(_pack_gguf_str(val))
            elif vtype == GGUF_TYPE_ARRAY:
                etype, items = val
                buf.extend(struct.pack("<IQ", etype, len(items)))
                if etype == GGUF_TYPE_STRING:
                    for item in items:
                        buf.extend(_pack_gguf_str(item))
                elif etype == GGUF_TYPE_FLOAT32:
                    for item in items:
                        buf.extend(struct.pack("<f", item))
                elif etype == GGUF_TYPE_INT32:
                    for item in items:
                        buf.extend(struct.pack("<i", item))
                else:
                    raise ValueError(f"Unsupported array element type: {etype}")
            else:
                raise ValueError(f"Unsupported KV type: {vtype}")

        rel_offset = 0
        for name, dims, ggml_type, raw_bytes in self.tensors:
            buf.extend(_pack_gguf_str(name))
            buf.extend(struct.pack("<I", len(dims)))
            for d in dims:
                buf.extend(struct.pack("<Q", d))
            buf.extend(struct.pack("<I", ggml_type))
            buf.extend(struct.pack("<Q", rel_offset))
            rel_offset += _align_up(len(raw_bytes), self.alignment)

        pad_header = _align_up(len(buf), self.alignment) - len(buf)
        if pad_header:
            buf.extend(b"\x00" * pad_header)

        for _, _, _, raw_bytes in self.tensors:
            buf.extend(raw_bytes)
            pad_t = _align_up(len(raw_bytes), self.alignment) - len(raw_bytes)
            if pad_t:
                buf.extend(b"\x00" * pad_t)

        return bytes(buf)

    def write(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_bytes())


def _load_sentencepiece_vocab(sp_path: Path) -> tuple[list[str], list[float], list[int], int, int, int]:
    import sentencepiece as spm

    sp = spm.SentencePieceProcessor(model_file=str(sp_path))
    vocab_size = sp.get_piece_size()
    tokens: list[str] = []
    scores: list[float] = []
    ttypes: list[int] = []

    proto_types: list[int] | None = None
    try:
        from sentencepiece import sentencepiece_model_pb2

        proto = sentencepiece_model_pb2.ModelProto()
        proto.ParseFromString(sp.serialized_model_proto())
        if len(proto.pieces) == vocab_size:
            proto_types = [int(p.type) for p in proto.pieces]
    except Exception:
        proto_types = None

    user_syms = {
        "<Y_CTX>", "<Y_READ>", "<Y_OUT>",
        "<Y_HIST>", "<Y_SEP>",
        "<Y_SPARE_0>", "<Y_SPARE_1>", "<Y_SPARE_2>", "<Y_SPARE_3>",
    }
    for i in range(vocab_size):
        piece = sp.id_to_piece(i)
        tokens.append(piece)
        scores.append(float(sp.get_score(i)))
        if proto_types is not None:
            ttypes.append(proto_types[i])
        elif sp.is_unknown(i):
            ttypes.append(2)
        elif sp.is_control(i):
            ttypes.append(3)
        elif sp.is_byte(i):
            ttypes.append(6)
        elif sp.is_unused(i):
            ttypes.append(5)
        elif piece in user_syms:
            ttypes.append(4)
        else:
            ttypes.append(1)

    return tokens, scores, ttypes, int(sp.bos_id()), int(sp.eos_id()), int(sp.unk_id())


def _bf16_uint16_to_f32(u16_arr: Any) -> Any:
    """Convert uint16 IEEE bfloat16 bit patterns to float32 using pure NumPy."""
    import numpy as np

    u16 = np.asarray(u16_arr, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32)


def _load_safetensors_numpy(st_file: Path) -> dict[str, Any]:
    """Load F32/F16/BF16 safetensors purely with stdlib struct+json and NumPy (no torch required)."""
    import math
    import numpy as np

    dtype_map = {
        "F32": np.dtype("<f4"),
        "F16": np.dtype("<f2"),
        "F64": np.dtype("<f8"),
        "I32": np.dtype("<i4"),
        "I64": np.dtype("<i8"),
        "U16": np.dtype("<u2"),
        "U8": np.dtype("u1"),
    }
    weights: dict[str, Any] = {}
    file_size = st_file.stat().st_size
    if file_size < 8:
        raise ValueError(f"Invalid safetensors file (too short): {st_file}")
    with st_file.open("rb") as f:
        hdr_len_raw = f.read(8)
        if len(hdr_len_raw) != 8:
            raise ValueError(f"Invalid safetensors file (truncated header length): {st_file}")
        (hdr_len,) = struct.unpack("<Q", hdr_len_raw)
        if hdr_len == 0 or 8 + hdr_len > file_size:
            raise ValueError(f"Invalid safetensors header length ({hdr_len}) in {st_file}")
        hdr_raw = f.read(hdr_len)
        if len(hdr_raw) != hdr_len:
            raise ValueError(f"Invalid safetensors file (truncated header): {st_file}")
        header = json.loads(hdr_raw.decode("utf-8"))
        if not isinstance(header, dict):
            raise ValueError(f"Invalid safetensors header type in {st_file}")
        data_base = 8 + hdr_len
        payload_size = file_size - data_base
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            if not isinstance(meta, dict):
                raise ValueError(f"Invalid tensor entry '{name}' in {st_file}")
            dt_str = str(meta["dtype"])
            shape = tuple(int(d) for d in meta["shape"])
            if any(d < 0 for d in shape):
                raise ValueError(f"Negative dimension in tensor '{name}': {shape}")
            offsets = meta["data_offsets"]
            if not isinstance(offsets, list) or len(offsets) != 2:
                raise ValueError(f"Invalid data_offsets for tensor '{name}' in {st_file}")
            start, end = int(offsets[0]), int(offsets[1])
            if start < 0 or end < start or end > payload_size:
                raise ValueError(
                    f"Out-of-bounds offsets [{start}, {end}] for tensor '{name}' in {st_file}"
                )
            elem_count = math.prod(shape) if shape else 1
            nbytes = end - start
            f.seek(data_base + start)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise ValueError(f"Truncated tensor '{name}' in {st_file}")
            if dt_str == "BF16":
                expected = elem_count * 2
                if nbytes != expected:
                    raise ValueError(
                        f"Byte size mismatch for BF16 tensor '{name}': {nbytes} != {expected}"
                    )
                u16 = np.frombuffer(raw, dtype=np.dtype("<u2")).reshape(shape)
                weights[name] = _bf16_uint16_to_f32(u16)
            elif dt_str in dtype_map:
                np_dt = dtype_map[dt_str]
                expected = elem_count * np_dt.itemsize
                if nbytes != expected:
                    raise ValueError(
                        f"Byte size mismatch for {dt_str} tensor '{name}': {nbytes} != {expected}"
                    )
                arr = np.frombuffer(raw, dtype=np_dt).reshape(shape)
                weights[name] = arr.astype(np.float32, copy=False)
            else:
                raise ValueError(f"Unsupported safetensors dtype '{dt_str}' for tensor '{name}'")
    return weights


def _load_hf_tensors(model_dir: Path) -> dict[str, Any]:
    import numpy as np

    st_file = model_dir / "model.safetensors"
    if st_file.exists():
        try:
            from safetensors import safe_open

            weights: dict[str, Any] = {}
            with safe_open(str(st_file), framework="numpy") as f:
                for k in f.keys():
                    weights[k] = f.get_tensor(k).astype(np.float32, copy=False)
            return weights
        except (TypeError, ImportError):
            return _load_safetensors_numpy(st_file)

    pt_file = model_dir / "pytorch_model.bin"
    if pt_file.exists():
        import torch

        sd = torch.load(pt_file, map_location="cpu", weights_only=True)
        return {k: v.detach().cpu().float().numpy() for k, v in sd.items()}

    raise FileNotFoundError(f"Neither model.safetensors nor pytorch_model.bin found in {model_dir}")


def verify_runtime_compatible_weights(weights: dict[str, Any]) -> None:
    """Reject weights containing QK-Norm tensors not supported by shipped yaime-reranker."""
    unsupported = sorted(
        name
        for name in weights.keys()
        if name.endswith("q_norm.weight") or name.endswith("k_norm.weight")
    )
    if unsupported:
        raise ValueError(
            "Model contains unsupported QK-Norm tensors not handled by the shipped "
            f"yaime-reranker GGUF loader: {', '.join(unsupported)}"
        )


import re


def verify_attribution_consistency(datasets: str, attribution_md_path: Path) -> None:
    """Fail export when canonical training dataset IDs are missing from ATTRIBUTION.md."""
    tokens = [raw_tok.strip() for raw_tok in datasets.split(",") if raw_tok.strip()]
    if not tokens:
        raise ValueError("verify_attribution_consistency requires at least one canonical dataset ID")
    if not attribution_md_path.is_file():
        raise FileNotFoundError(f"Attribution markdown not found: {attribution_md_path}")
    text = attribution_md_path.read_text(encoding="utf-8")
    missing: list[str] = []
    for tok in tokens:
        # Exact canonical ID token match so e.g. HuggingFaceFW/fineweb-2 never matches fineweb-2-edu-japanese.
        pat = re.compile(r"(?<![A-Za-z0-9_./-])" + re.escape(tok) + r"(?![A-Za-z0-9_./-])")
        if not pat.search(text):
            missing.append(tok)
    if missing:
        raise ValueError(
            f"ATTRIBUTION.md ({attribution_md_path}) is missing dataset entries: {', '.join(missing)}"
        )


def export_hf_to_gguf(
    model_dir: Path,
    out_path: Path,
    quant: str = "q8_0",
    model_name: str = "yaime-kana2kanji",
    lang: str = "",
    reading_charset: str = "",
    train_meta_path: Path | None = None,
    license_id: str = "",
    license_link: str = "",
    datasets: str = "",
    attribution: str = "",
    attribution_md_path: Path | None = None,
    fusion_beta: float | None = None,
    fusion_skip_margin: float | None = None,
    hist_trained: bool = False,
    hist_max_tokens: int = 96,
    release_strict: bool = False,
) -> None:
    if release_strict:
        missing_flags: list[str] = []
        if fusion_beta is None:
            missing_flags.append("--fusion-beta")
        if fusion_skip_margin is None:
            missing_flags.append("--fusion-skip-margin")
        if not license_id.strip():
            missing_flags.append("--license")
        if not datasets.strip():
            missing_flags.append("--datasets")
        if attribution_md_path is None:
            missing_flags.append("--attribution-md")
        if missing_flags:
            raise ValueError(f"--release-strict requires: {', '.join(missing_flags)}")

    if attribution_md_path is not None:
        verify_attribution_consistency(datasets, attribution_md_path)

    import numpy as np

    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    sp_path = model_dir / "sp.model"
    if not sp_path.exists():
        sp_path = model_dir / "tokenizer.model"
    if not sp_path.exists():
        raise FileNotFoundError(f"Missing sp.model / tokenizer.model in {model_dir}")

    tokens, scores, ttypes, bos_id, eos_id, unk_id = _load_sentencepiece_vocab(sp_path)
    weights = _load_hf_tensors(model_dir)
    verify_runtime_compatible_weights(weights)

    n_layers = int(cfg["num_hidden_layers"])
    hidden_size = int(cfg["hidden_size"])
    ffn_dim = int(cfg["intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", hidden_size // n_heads))
    rope_theta = float(cfg.get("rope_theta", 10000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    max_seq_len = int(cfg.get("max_position_embeddings", 256))
    tie_emb = bool(cfg.get("tie_word_embeddings", True))

    q_mode = quant.lower()
    if q_mode not in ("f32", "f16", "q8_0", "q4_k_m"):
        raise ValueError(f"Unsupported quant '{quant}' (expected f32, f16, q8_0, q4_k_m)")

    q8_keep_names = {"token_embd.weight", "output.weight"}
    if n_layers > 0:
        q8_keep_names.add("blk.0.ffn_down.weight")
        q8_keep_names.add(f"blk.{n_layers - 1}.ffn_down.weight")
        for i in range(n_layers):
            q8_keep_names.add(f"blk.{i}.attn_v.weight")

    def pack_2d(name: str, arr: np.ndarray) -> tuple[list[int], int, bytes]:
        rows, cols = arr.shape
        ggml_dims = [cols, rows]
        if q_mode == "q4_k_m":
            if name in q8_keep_names:
                return ggml_dims, GGML_TYPE_Q8_0, quantize_q8_0(arr)
            return ggml_dims, GGML_TYPE_Q4_K, quantize_q4_k(arr)
        if q_mode == "q8_0":
            return ggml_dims, GGML_TYPE_Q8_0, quantize_q8_0(arr)
        if q_mode == "f16":
            return ggml_dims, GGML_TYPE_F16, encode_f16(arr)
        return ggml_dims, GGML_TYPE_F32, encode_f32(arr)

    writer = GgufWriter(alignment=GGUF_ALIGNMENT)
    writer.add_string("general.architecture", "llama")
    writer.add_string("general.name", model_name)
    writer.add_uint32("general.alignment", GGUF_ALIGNMENT)

    writer.add_uint32("llama.block_count", n_layers)
    writer.add_uint32("llama.embedding_length", hidden_size)
    writer.add_uint32("llama.feed_forward_length", ffn_dim)
    writer.add_uint32("llama.attention.head_count", n_heads)
    writer.add_uint32("llama.attention.head_count_kv", n_kv_heads)
    writer.add_uint32("llama.attention.key_length", head_dim)
    writer.add_uint32("llama.rope.dimension_count", head_dim)
    writer.add_float32("llama.rope.freq_base", rope_theta)
    writer.add_float32("llama.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_uint32("llama.context_length", max_seq_len)

    writer.add_string("tokenizer.ggml.model", "t5")
    writer.add_string_array("tokenizer.ggml.tokens", tokens)
    writer.add_float32_array("tokenizer.ggml.scores", scores)
    writer.add_int32_array("tokenizer.ggml.token_type", ttypes)
    writer.add_uint32("tokenizer.ggml.bos_token_id", bos_id)
    writer.add_uint32("tokenizer.ggml.eos_token_id", eos_id)
    writer.add_uint32("tokenizer.ggml.unknown_token_id", unk_id)

    writer.add_string("yaime.task", "kana2kanji")
    writer.add_string("yaime.ctx_token", "<Y_CTX>")
    writer.add_string("yaime.read_token", "<Y_READ>")
    writer.add_string("yaime.out_token", "<Y_OUT>")
    tok_set = set(tokens)
    if "<Y_HIST>" in tok_set:
        writer.add_string("yaime.hist_token", "<Y_HIST>")
    if "<Y_SEP>" in tok_set:
        writer.add_string("yaime.sep_token", "<Y_SEP>")
    if "<Y_SPARE_0>" in tok_set:
        writer.add_string("yaime.corr_sep_token", "<Y_SPARE_0>")
    yaime_meta_path = model_dir / "yaime_meta.json"
    ymeta = json.loads(yaime_meta_path.read_text(encoding="utf-8")) if yaime_meta_path.exists() else {}
    if ymeta:
        reading_mode = str(ymeta.get("reading_mode", "shared_spm"))
        add_dummy_prefix = bool(ymeta.get("add_dummy_prefix", True))
        writer.add_string("yaime.reading_mode", reading_mode)
        writer.add_bool("yaime.add_dummy_prefix", add_dummy_prefix)
        fw = ymeta.get("framework")
        if isinstance(fw, str) and fw.strip():
            writer.add_string("yaime.train.framework", fw.strip())
    eff_lang = lang or str(ymeta.get("lang", "") or "ja")
    eff_charset = reading_charset or str(ymeta.get("reading_charset", "") or "hiragana")
    writer.add_string("yaime.lang", eff_lang)
    writer.add_string("yaime.reading_charset", eff_charset)
    if train_meta_path is not None and train_meta_path.exists():
        tmeta = json.loads(train_meta_path.read_text(encoding="utf-8"))
        if isinstance(tmeta.get("steps"), int):
            writer.add_uint32("yaime.train.steps", int(tmeta["steps"]))
        elif isinstance(tmeta.get("args"), dict) and isinstance(tmeta["args"].get("steps"), int):
            writer.add_uint32("yaime.train.steps", int(tmeta["args"]["steps"]))
        if isinstance(tmeta.get("best_step"), int):
            writer.add_uint32("yaime.train.best_step", int(tmeta["best_step"]))
        for src_k, dst_k in (
            ("corpus_sha256", "yaime.train.corpus_sha256"),
            ("tokenizer_sha256", "yaime.train.tokenizer_sha256"),
            ("license_tag", "yaime.train.license_tag"),
        ):
            if tmeta.get(src_k):
                writer.add_string(dst_k, str(tmeta[src_k]))
    if license_id:
        writer.add_string("general.license", license_id)
    if license_link:
        writer.add_string("general.license.link", license_link)
    if datasets:
        writer.add_string("yaime.train.datasets", datasets)
    if attribution:
        writer.add_string("yaime.attribution", attribution)
    if fusion_beta is not None:
        writer.add_float32("yaime.fusion.beta", float(fusion_beta))
    if fusion_skip_margin is not None:
        writer.add_float32("yaime.fusion.skip_margin", float(fusion_skip_margin))
    if hist_trained:
        writer.add_bool("yaime.hist.trained", True)
        writer.add_uint32("yaime.hist.max_tokens", int(hist_max_tokens))
        writer.add_uint32("yaime.hist.format_version", 1)

    emb = weights["model.embed_tokens.weight"]
    dims, gty, raw = pack_2d("token_embd.weight", emb)
    writer.add_tensor("token_embd.weight", dims, gty, raw)

    if not tie_emb and "lm_head.weight" in weights:
        dims, gty, raw = pack_2d("output.weight", weights["lm_head.weight"])
        writer.add_tensor("output.weight", dims, gty, raw)

    norm_w = weights["model.norm.weight"]
    writer.add_tensor("output_norm.weight", [norm_w.shape[0]], GGML_TYPE_F32, encode_f32(norm_w))

    for i in range(n_layers):
        attn_norm = weights[f"model.layers.{i}.input_layernorm.weight"]
        writer.add_tensor(
            f"blk.{i}.attn_norm.weight",
            [attn_norm.shape[0]],
            GGML_TYPE_F32,
            encode_f32(attn_norm),
        )

        wq = permute_rope_weight(weights[f"model.layers.{i}.self_attn.q_proj.weight"], n_heads)
        wk = permute_rope_weight(weights[f"model.layers.{i}.self_attn.k_proj.weight"], n_kv_heads)
        wv = weights[f"model.layers.{i}.self_attn.v_proj.weight"]
        wo = weights[f"model.layers.{i}.self_attn.o_proj.weight"]

        for gguf_name, mat in (
            (f"blk.{i}.attn_q.weight", wq),
            (f"blk.{i}.attn_k.weight", wk),
            (f"blk.{i}.attn_v.weight", wv),
            (f"blk.{i}.attn_output.weight", wo),
        ):
            dims, gty, raw = pack_2d(gguf_name, mat)
            writer.add_tensor(gguf_name, dims, gty, raw)

        ffn_norm = weights[f"model.layers.{i}.post_attention_layernorm.weight"]
        writer.add_tensor(
            f"blk.{i}.ffn_norm.weight",
            [ffn_norm.shape[0]],
            GGML_TYPE_F32,
            encode_f32(ffn_norm),
        )

        w_gate = weights[f"model.layers.{i}.mlp.gate_proj.weight"]
        w_up = weights[f"model.layers.{i}.mlp.up_proj.weight"]
        w_down = weights[f"model.layers.{i}.mlp.down_proj.weight"]
        for gguf_name, mat in (
            (f"blk.{i}.ffn_gate.weight", w_gate),
            (f"blk.{i}.ffn_up.weight", w_up),
            (f"blk.{i}.ffn_down.weight", w_down),
        ):
            dims, gty, raw = pack_2d(gguf_name, mat)
            writer.add_tensor(gguf_name, dims, gty, raw)

    writer.write(out_path)
    size_mb = out_path.stat().st_size / (1024.0 * 1024.0)
    print(f"[export] wrote {out_path} ({size_mb:.2f} MB, quant={q_mode}, tensors={len(writer.tensors)})")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export trained YAIME LlamaForCausalLM to GGUF v3.")
    p.add_argument("--model-dir", type=str, required=True, help="HF bundle dir containing config.json, model.safetensors, sp.model")
    p.add_argument("--out", type=str, required=True, help="Output .gguf file path")
    p.add_argument("--quant", choices=("f32", "f16", "q8_0", "q4_k_m"), default="q8_0")
    p.add_argument("--name", type=str, default="yaime-kana2kanji")
    p.add_argument("--lang", type=str, default="", help="Language tag written to yaime.lang (defaults to yaime_meta.json or 'ja')")
    p.add_argument("--reading-charset", type=str, default="", help="Reading charset written to yaime.reading_charset (defaults to yaime_meta.json or 'hiragana')")
    p.add_argument("--train-meta", type=str, default="", help="Optional run_metadata.json path to embed yaime.train.* provenance tags")
    p.add_argument("--license", dest="license_id", type=str, default="", help="SPDX/license identifier written to general.license (e.g., CC-BY-SA-4.0)")
    p.add_argument("--license-link", type=str, default="", help="License URI written to general.license.link")
    p.add_argument("--datasets", type=str, default="", help="Comma-separated dataset summary written to yaime.train.datasets")
    p.add_argument("--attribution", type=str, default="", help="Attribution text/URI written to yaime.attribution")
    p.add_argument("--attribution-md", type=str, default="", help="Optional path to ATTRIBUTION.md to verify every token in --datasets is documented before exporting")
    p.add_argument("--fusion-beta", type=float, default=None, help="Optional calibrated LM fusion beta written to yaime.fusion.beta")
    p.add_argument("--fusion-skip-margin", type=float, default=None, help="Optional calibrated LM skip margin written to yaime.fusion.skip_margin")
    p.add_argument("--hist-trained", action="store_true", help="Mark model as trained with <Y_HIST> (writes yaime.hist.trained/max_tokens/format_version)")
    p.add_argument("--hist-max-tokens", type=int, default=96, help="Max <Y_HIST> token budget written when --hist-trained is set")
    p.add_argument(
        "--release-strict",
        "--strict-release",
        dest="release_strict",
        action="store_true",
        help="Require fusion metadata, license, datasets, and attribution-md verification",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    export_hf_to_gguf(
        model_dir=Path(args.model_dir),
        out_path=Path(args.out),
        quant=args.quant,
        model_name=args.name,
        lang=args.lang,
        reading_charset=args.reading_charset,
        train_meta_path=Path(args.train_meta) if args.train_meta else None,
        license_id=args.license_id,
        license_link=args.license_link,
        datasets=args.datasets,
        attribution=args.attribution,
        attribution_md_path=Path(args.attribution_md) if args.attribution_md else None,
        fusion_beta=args.fusion_beta,
        fusion_skip_margin=args.fusion_skip_margin,
        hist_trained=args.hist_trained,
        hist_max_tokens=args.hist_max_tokens,
        release_strict=args.release_strict,
    )


if __name__ == "__main__":
    main()
