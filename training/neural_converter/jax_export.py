#!/usr/bin/env python3
"""HuggingFace bundle export/import and pickle-free atomic checkpoints for JAX.

Clean-room Apache-2.0 utilities. Zero pickle usage; safetensors reader includes
a pure-Python + NumPy fallback that handles BF16 tensors without PyTorch.
"""

from __future__ import annotations

import importlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np

try:
    from .jax_model import LlamaJaxConfig
except ImportError:
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from jax_model import LlamaJaxConfig

_ALLOWED_NAMEDTUPLE_EXACT = frozenset({"optax", "jax_train"})
_ALLOWED_NAMEDTUPLE_PREFIXES = ("optax.", "jax.", "training.neural_converter.")
_ST_DTYPE_MAP = {
    "F32": np.dtype("<f4"),
    "F64": np.dtype("<f8"),
    "F16": np.dtype("<f2"),
    "I8": np.dtype("i1"),
    "U8": np.dtype("u1"),
    "I16": np.dtype("<i2"),
    "U16": np.dtype("<u2"),
    "I32": np.dtype("<i4"),
    "U32": np.dtype("<u4"),
    "I64": np.dtype("<i8"),
    "U64": np.dtype("<u8"),
    "BOOL": np.dtype("?"),
}


def _fsync_file(path: Path) -> None:
    with path.open("rb") as f:
        os.fsync(f.fileno())


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_name(path.name + ".tmp")
    encoded = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
    with tmp_path.open("wb") as f:
        f.write(encoded)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


def _read_safetensors_raw_fallback(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Pure-Python + NumPy safetensors reader supporting BF16 -> FP32 conversion."""
    raw = path.read_bytes()
    file_size = len(raw)
    if file_size < 8:
        raise ValueError(f"Corrupted safetensors file (too short): {path}")
    (header_len,) = struct.unpack("<Q", raw[:8])
    if header_len == 0 or 8 + header_len > file_size:
        raise ValueError(f"Corrupted safetensors header length ({header_len}) in {path}")
    header_end = 8 + header_len
    try:
        header = json.loads(raw[8:header_end].decode("utf-8"))
    except Exception as exc:
        raise ValueError(f"Corrupted safetensors JSON header in {path}: {exc}") from exc
    if not isinstance(header, dict):
        raise ValueError(f"Invalid safetensors header type in {path}")

    payload_size = file_size - header_end
    metadata = dict(header.get("__metadata__", {}))
    tensors: dict[str, np.ndarray] = {}
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid tensor entry {name!r} in {path}")
        dtype_tag = str(entry["dtype"])
        shape = [int(dim) for dim in entry["shape"]]
        if any(dim < 0 for dim in shape):
            raise ValueError(f"Negative dimension in tensor {name!r}: {shape}")
        offsets = entry["data_offsets"]
        if not isinstance(offsets, list) or len(offsets) != 2:
            raise ValueError(f"Invalid offsets for tensor {name!r} in {path}")
        start, end = int(offsets[0]), int(offsets[1])
        if start < 0 or end < start or end > payload_size:
            raise ValueError(f"Out-of-bounds offsets [{start}, {end}] for {name!r} in {path}")
        elem_count = math.prod(shape) if shape else 1
        blob = raw[header_end + start : header_end + end]

        if dtype_tag == "BF16":
            expected_bytes = elem_count * 2
            if len(blob) != expected_bytes:
                raise ValueError(
                    f"Byte size mismatch for BF16 tensor {name!r}: {len(blob)} != {expected_bytes}"
                )
            u16 = np.frombuffer(blob, dtype="<u2").copy()
            f32 = (u16.astype(np.uint32) << 16).view(np.float32)
            tensors[name] = f32.reshape(tuple(shape))
        elif dtype_tag in _ST_DTYPE_MAP:
            np_dt = _ST_DTYPE_MAP[dtype_tag]
            expected_bytes = elem_count * np_dt.itemsize
            if len(blob) != expected_bytes:
                raise ValueError(
                    f"Byte size mismatch for {dtype_tag} tensor {name!r}: "
                    f"{len(blob)} != {expected_bytes}"
                )
            tensors[name] = np.frombuffer(blob, dtype=np_dt).copy().reshape(tuple(shape))
        else:
            raise ValueError(f"Unsupported safetensors dtype {dtype_tag!r} for {name!r}")
    return tensors, metadata


def _read_safetensors_numpy(path: Path) -> tuple[dict[str, np.ndarray], dict[str, str]]:
    """Read a safetensors file to NumPy arrays, handling BF16 without PyTorch."""
    try:
        from safetensors import safe_open

        tensors: dict[str, np.ndarray] = {}
        with safe_open(str(path), framework="numpy") as f:
            metadata = dict(f.metadata() or {})
            for key in f.keys():
                tensors[key] = f.get_tensor(key)
        return tensors, metadata
    except Exception:
        return _read_safetensors_raw_fallback(path)


def save_jax_hf_bundle(
    params: dict[str, jax.Array],
    cfg: LlamaJaxConfig,
    sp_model_path: Path | str,
    target_dir: Path | str,
    preset_name: str,
    reading_mode: str = "char_kana",
    add_dummy_prefix: bool = False,
    extra_meta: dict[str, Any] | None = None,
) -> None:
    """Atomically write a HuggingFace ``LlamaForCausalLM`` bundle from JAX params."""
    from safetensors.numpy import save_file

    target = Path(target_dir)
    target.mkdir(parents=True, exist_ok=True)
    sp_src = Path(sp_model_path)

    np_tensors = {
        key: np.ascontiguousarray(np.asarray(val, dtype=np.float32))
        for key, val in params.items()
    }
    st_path = target / "model.safetensors"
    st_tmp = target / "model.safetensors.tmp"
    save_file(np_tensors, str(st_tmp), metadata={"format": "pt"})
    _fsync_file(st_tmp)
    os.replace(st_tmp, st_path)

    _write_json_atomic(target / "config.json", cfg.to_hf_config_dict())

    sp_dst = target / "sp.model"
    if sp_src.resolve() != sp_dst.resolve():
        sp_tmp = target / "sp.model.tmp"
        shutil.copy2(sp_src, sp_tmp)
        _fsync_file(sp_tmp)
        os.replace(sp_tmp, sp_dst)

    meta: dict[str, Any] = {
        "yaime_task": "kana2kanji",
        "preset": str(preset_name),
        "ctx_token": "<Y_CTX>",
        "read_token": "<Y_READ>",
        "out_token": "<Y_OUT>",
        "reading_mode": str(reading_mode),
        "add_dummy_prefix": bool(add_dummy_prefix),
        "lang": "ja",
        "reading_charset": "hiragana",
        "framework": "jax",
        "qk_norm": bool(cfg.qk_norm),
    }
    if extra_meta:
        meta.update(extra_meta)
    _write_json_atomic(target / "yaime_meta.json", meta)


def load_jax_hf_bundle(
    model_dir: Path | str,
    compute_dtype: str = "float32",
) -> tuple[dict[str, jax.Array], LlamaJaxConfig, dict[str, Any]]:
    """Load HF ``config.json``, ``model.safetensors``, and ``yaime_meta.json`` into JAX."""
    src = Path(model_dir)
    cfg_dict = json.loads((src / "config.json").read_text(encoding="utf-8"))
    cfg = LlamaJaxConfig.from_hf_config_dict(cfg_dict, compute_dtype=compute_dtype)

    st_path = src / "model.safetensors"
    np_tensors, _ = _read_safetensors_numpy(st_path)
    params = {k: jnp.asarray(v, dtype=jnp.float32) for k, v in np_tensors.items()}

    meta_path = src / "yaime_meta.json"
    ymeta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return params, cfg, ymeta


def _encode_float_scalar(val: float) -> dict[str, Any]:
    if math.isnan(val):
        return {"type": "scalar", "dtype": "float_special", "value": "nan"}
    if math.isinf(val):
        return {"type": "scalar", "dtype": "float_special", "value": "inf" if val > 0 else "-inf"}
    return {"type": "scalar", "dtype": "float", "value": float(val)}


def _encode_leaf(
    leaf: Any,
    prefix: str,
    counter: list[int],
    tensors: dict[str, np.ndarray],
) -> dict[str, Any]:
    if leaf is None:
        return {"type": "scalar", "dtype": "none", "value": None}
    if isinstance(leaf, bool):
        return {"type": "scalar", "dtype": "bool", "value": leaf}
    if isinstance(leaf, int):
        return {"type": "scalar", "dtype": "int", "value": leaf}
    if isinstance(leaf, float):
        return _encode_float_scalar(leaf)
    if isinstance(leaf, str):
        return {"type": "scalar", "dtype": "str", "value": leaf}
    if isinstance(leaf, (jax.Array, np.ndarray)):
        key = f"{prefix}/{counter[0]}"
        counter[0] += 1
        dtype_name = str(leaf.dtype)
        if dtype_name == "bfloat16":
            u16 = np.ascontiguousarray(
                np.asarray(jax.lax.bitcast_convert_type(jnp.asarray(leaf), jnp.uint16), dtype=np.uint16)
            )
            tensors[key] = u16
            return {"type": "array", "key": key, "orig_dtype": "bfloat16", "shape": list(u16.shape)}
        arr = np.ascontiguousarray(np.asarray(leaf))
        tensors[key] = arr
        return {"type": "array", "key": key, "orig_dtype": str(arr.dtype), "shape": list(arr.shape)}
    raise TypeError(f"Unsupported non-JSON checkpoint leaf type: {type(leaf)!r}")


def _encode_pytree(
    obj: Any,
    prefix: str,
    counter: list[int],
    tensors: dict[str, np.ndarray],
) -> dict[str, Any]:
    if isinstance(obj, dict):
        items = [[str(k), _encode_pytree(v, prefix, counter, tensors)] for k, v in obj.items()]
        return {"type": "dict", "items": items}
    if isinstance(obj, list):
        return {"type": "list", "items": [_encode_pytree(v, prefix, counter, tensors) for v in obj]}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):
        cls = type(obj)
        return {
            "type": "namedtuple",
            "module": cls.__module__,
            "qualname": cls.__qualname__,
            "items": [_encode_pytree(v, prefix, counter, tensors) for v in obj],
        }
    if isinstance(obj, tuple):
        return {"type": "tuple", "items": [_encode_pytree(v, prefix, counter, tensors) for v in obj]}
    return _encode_leaf(obj, prefix, counter, tensors)


def _decode_leaf(spec: dict[str, Any], tensors: dict[str, np.ndarray]) -> Any:
    kind = spec["type"]
    if kind == "scalar":
        dt = spec["dtype"]
        val = spec["value"]
        if dt == "none":
            return None
        if dt == "bool":
            return bool(val)
        if dt == "int":
            return int(val)
        if dt == "float":
            return float(val)
        if dt == "float_special":
            return float(val)
        if dt == "str":
            return str(val)
        raise ValueError(f"Unknown scalar dtype tag: {dt!r}")
    if kind == "array":
        key = str(spec["key"])
        if key not in tensors:
            raise KeyError(f"Missing tensor {key!r} in checkpoint safetensors")
        arr = tensors[key]
        expected_shape = tuple(int(d) for d in spec["shape"])
        if tuple(arr.shape) != expected_shape:
            raise ValueError(
                f"Shape mismatch for tensor {key!r}: {arr.shape} != {expected_shape}"
            )
        if spec.get("orig_dtype") == "bfloat16":
            return jax.lax.bitcast_convert_type(jnp.asarray(arr, dtype=jnp.uint16), jnp.bfloat16)
        return jnp.asarray(arr)
    raise ValueError(f"Unknown leaf spec type: {kind!r}")


def _resolve_namedtuple_class(module_name: str, qualname: str):
    if not (
        module_name in _ALLOWED_NAMEDTUPLE_EXACT
        or module_name.startswith(_ALLOWED_NAMEDTUPLE_PREFIXES)
    ):
        raise ValueError(f"Disallowed NamedTuple module in checkpoint: {module_name}.{qualname}")
    obj: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        obj = getattr(obj, part)
    if not (isinstance(obj, type) and issubclass(obj, tuple) and hasattr(obj, "_fields")):
        raise ValueError(f"Resolved object is not a NamedTuple: {module_name}.{qualname}")
    return obj


def _decode_pytree(spec: dict[str, Any], tensors: dict[str, np.ndarray]) -> Any:
    kind = spec["type"]
    if kind == "dict":
        return {k: _decode_pytree(v, tensors) for k, v in spec["items"]}
    if kind == "list":
        return [_decode_pytree(v, tensors) for v in spec["items"]]
    if kind == "tuple":
        return tuple(_decode_pytree(v, tensors) for v in spec["items"])
    if kind == "namedtuple":
        cls = _resolve_namedtuple_class(str(spec["module"]), str(spec["qualname"]))
        vals = [_decode_pytree(v, tensors) for v in spec["items"]]
        return cls(*vals)
    return _decode_leaf(spec, tensors)


def _flatten_spec_leaves(spec: dict[str, Any], out: list[dict[str, Any]]) -> None:
    kind = spec["type"]
    if kind == "dict":
        # Match jax.tree_util dict flattening order (sorted keys).
        for _, v in sorted(spec["items"], key=lambda kv: kv[0]):
            _flatten_spec_leaves(v, out)
    elif kind in ("list", "tuple", "namedtuple"):
        for v in spec["items"]:
            _flatten_spec_leaves(v, out)
    elif kind == "scalar" and spec.get("dtype") == "none":
        # jax.tree_util treats None as an empty node (0 leaves).
        return
    else:
        out.append(spec)


def _decode_with_template(
    spec: dict[str, Any],
    tensors: dict[str, np.ndarray],
    template: Any,
) -> Any:
    _, treedef = jax.tree_util.tree_flatten(template)
    leaf_specs: list[dict[str, Any]] = []
    _flatten_spec_leaves(spec, leaf_specs)
    leaves = [_decode_leaf(ls, tensors) for ls in leaf_specs]
    if len(leaves) != treedef.num_leaves:
        raise ValueError(
            f"Optimizer state leaf count mismatch: {len(leaves)} != {treedef.num_leaves}"
        )
    return jax.tree_util.tree_unflatten(treedef, leaves)


def save_jax_checkpoint_atomic(
    params: dict[str, jax.Array],
    opt_state: Any,
    meta: dict[str, Any],
    ckpt_dir: Path | str,
) -> Path:
    """Atomically save pickle-free checkpoint with ``.prev`` rotation backup."""
    from safetensors.numpy import save_file

    cdir = Path(ckpt_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, np.ndarray] = {}
    p_counter = [0]
    o_counter = [0]
    params_spec = _encode_pytree(params, "p", p_counter, tensors)
    opt_spec = _encode_pytree(opt_state, "o", o_counter, tensors)

    meta_payload = {
        "format": "yaime_jax_ckpt_v1",
        "meta": meta,
        "params_spec": params_spec,
        "opt_state_spec": opt_spec,
    }

    st_path = cdir / "checkpoint.safetensors"
    st_tmp = cdir / "checkpoint.safetensors.tmp"
    st_prev = cdir / "checkpoint.prev.safetensors"
    meta_path = cdir / "checkpoint_meta.json"
    meta_tmp = cdir / "checkpoint_meta.json.tmp"
    meta_prev = cdir / "checkpoint_meta.prev.json"

    save_file(tensors, str(st_tmp), metadata={"format": "yaime_jax_ckpt_v1"})
    _fsync_file(st_tmp)

    encoded_meta = json.dumps(meta_payload, ensure_ascii=False, indent=2).encode("utf-8")
    with meta_tmp.open("wb") as f:
        f.write(encoded_meta)
        f.flush()
        os.fsync(f.fileno())

    if st_path.exists() and meta_path.exists():
        for src_p, prev_p in ((st_path, st_prev), (meta_path, meta_prev)):
            prev_tmp = prev_p.with_name(prev_p.name + ".tmp")
            prev_tmp.unlink(missing_ok=True)
            try:
                os.link(src_p, prev_tmp)
            except OSError:
                shutil.copy2(src_p, prev_tmp)
                _fsync_file(prev_tmp)
            os.replace(prev_tmp, prev_p)
    os.replace(st_tmp, st_path)
    os.replace(meta_tmp, meta_path)
    dir_fd = os.open(str(cdir), os.O_RDONLY)
    try:
        os.fsync(dir_fd)
    finally:
        os.close(dir_fd)
    return st_path


def load_jax_checkpoint(
    ckpt_dir: Path | str,
    opt_state_template: Any = None,
) -> tuple[dict[str, jax.Array], Any, dict[str, Any], Path]:
    """Load primary checkpoint or fall back automatically to ``.prev`` backup."""
    cdir = Path(ckpt_dir)
    candidates = [
        (cdir / "checkpoint.safetensors", cdir / "checkpoint_meta.json"),
        (cdir / "checkpoint.prev.safetensors", cdir / "checkpoint_meta.prev.json"),
    ]
    existing = [(sp, mp) for sp, mp in candidates if sp.exists() and mp.exists()]
    if not existing:
        raise FileNotFoundError(f"No checkpoint found in {cdir}")

    last_exc: Exception | None = None
    primary_st = candidates[0][0]
    for st_path, meta_path in existing:
        try:
            payload = json.loads(meta_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("format") != "yaime_jax_ckpt_v1":
                raise ValueError(f"Unexpected checkpoint metadata format in {meta_path}")
            tensors, _ = _read_safetensors_numpy(st_path)
            params = _decode_pytree(payload["params_spec"], tensors)
            if opt_state_template is not None:
                opt_state = _decode_with_template(payload["opt_state_spec"], tensors, opt_state_template)
            else:
                opt_state = _decode_pytree(payload["opt_state_spec"], tensors)
            meta = dict(payload.get("meta") or {})
            if st_path != primary_st:
                print(f"[resume] WARNING: fell back to backup checkpoint {st_path}", flush=True)
            return params, opt_state, meta, st_path
        except Exception as exc:
            last_exc = exc
            print(f"[resume] WARNING: failed to load {st_path}: {exc}", flush=True)
    raise RuntimeError(f"Failed to load checkpoint from {cdir}: {last_exc}") from last_exc
