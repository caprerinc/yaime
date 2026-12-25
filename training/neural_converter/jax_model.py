#!/usr/bin/env python3
"""Clean-room pure-JAX LlamaForCausalLM implementation (Apache-2.0).

Uses only ``jax`` and ``jax.numpy`` with flat HuggingFace-compatible parameter
dicts so bundles export losslessly to ``export_gguf.py`` and ``yaime-reranker``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import sys
from typing import Any

import jax
import jax.numpy as jnp

try:
    from .train_converter import MODEL_PRESETS
except ImportError:
    _THIS_DIR = str(Path(__file__).resolve().parent)
    if _THIS_DIR not in sys.path:
        sys.path.insert(0, _THIS_DIR)
    from train_converter import MODEL_PRESETS

_DTYPE_MAP = {
    "bfloat16": jnp.bfloat16,
    "float32": jnp.float32,
    "float16": jnp.float16,
}


@dataclass(frozen=True)
class LlamaJaxConfig:
    """Immutable configuration for pure-JAX ``LlamaForCausalLM``."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    max_position_embeddings: int = 256
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = True
    qk_norm: bool = False
    bos_token_id: int = 1
    eos_token_id: int = 2
    pad_token_id: int = 2
    compute_dtype: str = "bfloat16"
    head_dim: int | None = None

    def __post_init__(self) -> None:
        hd = self.head_dim
        if hd is None:
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must be divisible by "
                    f"num_attention_heads ({self.num_attention_heads})"
                )
            hd = self.hidden_size // self.num_attention_heads
            object.__setattr__(self, "head_dim", int(hd))
        if hd <= 0 or hd % 2 != 0:
            raise ValueError(f"head_dim must be a positive even integer, got {hd}")
        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0:
            raise ValueError("num_attention_heads and num_key_value_heads must be positive")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                f"num_attention_heads ({self.num_attention_heads}) must be divisible by "
                f"num_key_value_heads ({self.num_key_value_heads})"
            )
        if self.compute_dtype not in _DTYPE_MAP:
            raise ValueError(
                f"Unsupported compute_dtype={self.compute_dtype!r}; "
                f"expected one of {sorted(_DTYPE_MAP)}"
            )

    @classmethod
    def from_preset(
        cls,
        preset_name: str,
        vocab_size: int,
        max_position_embeddings: int = 256,
        tie_word_embeddings: bool = True,
        qk_norm: bool = False,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        pad_token_id: int = 2,
        compute_dtype: str = "bfloat16",
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 10000.0,
    ) -> LlamaJaxConfig:
        """Construct a ``LlamaJaxConfig`` from ``train_converter.MODEL_PRESETS``."""
        if preset_name not in MODEL_PRESETS:
            raise ValueError(
                f"Unknown preset {preset_name!r}; expected one of {sorted(MODEL_PRESETS)}"
            )
        spec = MODEL_PRESETS[preset_name]
        return cls(
            vocab_size=int(vocab_size),
            hidden_size=int(spec["hidden_size"]),
            intermediate_size=int(spec["ffn_dim"]),
            num_hidden_layers=int(spec["n_layers"]),
            num_attention_heads=int(spec["n_heads"]),
            num_key_value_heads=int(spec["n_kv_heads"]),
            max_position_embeddings=int(max_position_embeddings),
            rms_norm_eps=float(rms_norm_eps),
            rope_theta=float(rope_theta),
            tie_word_embeddings=bool(tie_word_embeddings),
            qk_norm=bool(qk_norm),
            bos_token_id=int(bos_token_id),
            eos_token_id=int(eos_token_id),
            pad_token_id=int(pad_token_id),
            compute_dtype=str(compute_dtype),
        )

    def to_hf_config_dict(self) -> dict[str, Any]:
        """Serialize to a HuggingFace ``LlamaForCausalLM`` ``config.json`` dict."""
        assert self.head_dim is not None
        out: dict[str, Any] = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": int(self.vocab_size),
            "hidden_size": int(self.hidden_size),
            "intermediate_size": int(self.intermediate_size),
            "num_hidden_layers": int(self.num_hidden_layers),
            "num_attention_heads": int(self.num_attention_heads),
            "num_key_value_heads": int(self.num_key_value_heads),
            "head_dim": int(self.head_dim),
            "max_position_embeddings": int(self.max_position_embeddings),
            "rms_norm_eps": float(self.rms_norm_eps),
            "rope_theta": float(self.rope_theta),
            "hidden_act": "silu",
            "tie_word_embeddings": bool(self.tie_word_embeddings),
            "attention_bias": False,
            "mlp_bias": False,
            "bos_token_id": int(self.bos_token_id),
            "eos_token_id": int(self.eos_token_id),
            "pad_token_id": int(self.pad_token_id),
            "torch_dtype": "float32",
        }
        if self.qk_norm:
            out["qk_norm"] = True
        return out

    @classmethod
    def from_hf_config_dict(
        cls,
        d: dict[str, Any],
        compute_dtype: str = "float32",
    ) -> LlamaJaxConfig:
        """Load a ``LlamaJaxConfig`` from a HuggingFace ``config.json`` dict."""
        hidden_size = int(d["hidden_size"])
        n_heads = int(d["num_attention_heads"])
        n_kv_heads = int(d.get("num_key_value_heads", n_heads))
        head_dim = int(d.get("head_dim", hidden_size // n_heads))
        eos_id = int(d.get("eos_token_id", 2))
        return cls(
            vocab_size=int(d["vocab_size"]),
            hidden_size=hidden_size,
            intermediate_size=int(d["intermediate_size"]),
            num_hidden_layers=int(d["num_hidden_layers"]),
            num_attention_heads=n_heads,
            num_key_value_heads=n_kv_heads,
            max_position_embeddings=int(d.get("max_position_embeddings", 256)),
            rms_norm_eps=float(d.get("rms_norm_eps", 1e-5)),
            rope_theta=float(d.get("rope_theta", 10000.0)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", True)),
            qk_norm=bool(d.get("qk_norm", False)),
            bos_token_id=int(d.get("bos_token_id", 1)),
            eos_token_id=eos_id,
            pad_token_id=int(d.get("pad_token_id", eos_id)),
            compute_dtype=str(compute_dtype),
            head_dim=head_dim,
        )


def init_llama_params(key: jax.Array, cfg: LlamaJaxConfig) -> dict[str, jax.Array]:
    """Initialize FP32 master weights using exact HuggingFace parameter names."""
    assert cfg.head_dim is not None
    hd = cfg.head_dim
    d_model = cfg.hidden_size
    ffn = cfg.intermediate_size
    q_dim = cfg.num_attention_heads * hd
    kv_dim = cfg.num_key_value_heads * hd
    n_layers = cfg.num_hidden_layers
    out_std = 0.02 / math.sqrt(2.0 * max(1, n_layers))

    keys = iter(jax.random.split(key, 2 + n_layers * 7))
    params: dict[str, jax.Array] = {}
    params["model.embed_tokens.weight"] = (
        jax.random.normal(next(keys), (cfg.vocab_size, d_model), dtype=jnp.float32) * 0.02
    )

    for i in range(n_layers):
        lp = f"model.layers.{i}"
        params[f"{lp}.input_layernorm.weight"] = jnp.ones((d_model,), dtype=jnp.float32)
        params[f"{lp}.self_attn.q_proj.weight"] = (
            jax.random.normal(next(keys), (q_dim, d_model), dtype=jnp.float32) * 0.02
        )
        params[f"{lp}.self_attn.k_proj.weight"] = (
            jax.random.normal(next(keys), (kv_dim, d_model), dtype=jnp.float32) * 0.02
        )
        params[f"{lp}.self_attn.v_proj.weight"] = (
            jax.random.normal(next(keys), (kv_dim, d_model), dtype=jnp.float32) * 0.02
        )
        params[f"{lp}.self_attn.o_proj.weight"] = (
            jax.random.normal(next(keys), (d_model, q_dim), dtype=jnp.float32) * out_std
        )
        if cfg.qk_norm:
            params[f"{lp}.self_attn.q_norm.weight"] = jnp.ones((hd,), dtype=jnp.float32)
            params[f"{lp}.self_attn.k_norm.weight"] = jnp.ones((hd,), dtype=jnp.float32)
        params[f"{lp}.post_attention_layernorm.weight"] = jnp.ones((d_model,), dtype=jnp.float32)
        params[f"{lp}.mlp.gate_proj.weight"] = (
            jax.random.normal(next(keys), (ffn, d_model), dtype=jnp.float32) * 0.02
        )
        params[f"{lp}.mlp.up_proj.weight"] = (
            jax.random.normal(next(keys), (ffn, d_model), dtype=jnp.float32) * 0.02
        )
        params[f"{lp}.mlp.down_proj.weight"] = (
            jax.random.normal(next(keys), (d_model, ffn), dtype=jnp.float32) * out_std
        )

    params["model.norm.weight"] = jnp.ones((d_model,), dtype=jnp.float32)
    if not cfg.tie_word_embeddings:
        params["lm_head.weight"] = (
            jax.random.normal(next(keys), (cfg.vocab_size, d_model), dtype=jnp.float32) * 0.02
        )
    return params


def count_llama_params(params: dict[str, jax.Array]) -> int:
    """Count total scalar parameters across a flat parameter dict."""
    return int(sum(int(arr.size) for arr in params.values()))


def _rms_norm(x: jax.Array, weight: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    var = jnp.mean(jnp.square(xf), axis=-1, keepdims=True)
    return xf * jax.lax.rsqrt(var + jnp.float32(eps)) * weight.astype(jnp.float32)


def _linear(x: jax.Array, w: jax.Array, dtype: jnp.dtype) -> jax.Array:
    return jnp.matmul(x.astype(dtype), w.astype(dtype).T)


def _build_rope_cos_sin(seq_len: int, head_dim: int, rope_theta: float) -> tuple[jax.Array, jax.Array]:
    inv_freq = 1.0 / (
        jnp.float32(rope_theta) ** (jnp.arange(0, head_dim, 2, dtype=jnp.float32) / float(head_dim))
    )
    positions = jnp.arange(seq_len, dtype=jnp.float32)
    freqs = jnp.einsum("t,d->td", positions, inv_freq)
    emb = jnp.concatenate([freqs, freqs], axis=-1)
    cos = jnp.cos(emb)[None, None, :, :]
    sin = jnp.sin(emb)[None, None, :, :]
    return cos, sin


def _apply_rope_half_split(x: jax.Array, cos: jax.Array, sin: jax.Array) -> jax.Array:
    xf = x.astype(jnp.float32)
    half = xf.shape[-1] // 2
    x1 = xf[..., :half]
    x2 = xf[..., half:]
    rotated = jnp.concatenate([-x2, x1], axis=-1)
    return xf * cos + rotated * sin


def llama_forward(
    params: dict[str, jax.Array],
    cfg: LlamaJaxConfig,
    input_ids: jax.Array,
    attention_mask: jax.Array | None = None,
) -> jax.Array:
    """Run forward pass returning FP32 logits of shape ``(B, T, V)``.

    RMSNorm, RoPE (HF half-split), attention logits, softmax, and output logits
    are computed in ``float32``; linear projections use ``cfg.compute_dtype``.
    """
    assert cfg.head_dim is not None
    hd = cfg.head_dim
    n_heads = cfg.num_attention_heads
    n_kv_heads = cfg.num_key_value_heads
    kv_repeat = n_heads // n_kv_heads
    compute_dtype = _DTYPE_MAP[cfg.compute_dtype]
    scale = jnp.float32(1.0 / math.sqrt(float(hd)))

    bsz, seq_len = input_ids.shape
    h = params["model.embed_tokens.weight"][input_ids].astype(jnp.float32)
    cos, sin = _build_rope_cos_sin(seq_len, hd, cfg.rope_theta)

    causal = jnp.tril(jnp.ones((seq_len, seq_len), dtype=jnp.bool_))[None, None, :, :]
    if attention_mask is not None:
        key_mask = attention_mask[:, None, None, :] > 0
        diag = jnp.eye(seq_len, dtype=jnp.bool_)[None, None, :, :]
        allow_mask = (causal & key_mask) | diag
    else:
        allow_mask = causal

    for i in range(cfg.num_hidden_layers):
        lp = f"model.layers.{i}"
        ap = f"{lp}.self_attn"
        mp = f"{lp}.mlp"

        normed = _rms_norm(h, params[f"{lp}.input_layernorm.weight"], cfg.rms_norm_eps)
        q = _linear(normed, params[f"{ap}.q_proj.weight"], compute_dtype).reshape(
            bsz, seq_len, n_heads, hd
        ).transpose(0, 2, 1, 3)
        k = _linear(normed, params[f"{ap}.k_proj.weight"], compute_dtype).reshape(
            bsz, seq_len, n_kv_heads, hd
        ).transpose(0, 2, 1, 3)
        v = _linear(normed, params[f"{ap}.v_proj.weight"], compute_dtype).reshape(
            bsz, seq_len, n_kv_heads, hd
        ).transpose(0, 2, 1, 3)

        if cfg.qk_norm:
            q = _rms_norm(q, params[f"{ap}.q_norm.weight"], cfg.rms_norm_eps)
            k = _rms_norm(k, params[f"{ap}.k_norm.weight"], cfg.rms_norm_eps)

        q = _apply_rope_half_split(q, cos, sin)
        k = _apply_rope_half_split(k, cos, sin)

        if kv_repeat > 1:
            k = jnp.repeat(k, kv_repeat, axis=1)
            v = jnp.repeat(v, kv_repeat, axis=1)

        attn_logits = jnp.matmul(q, jnp.swapaxes(k, -1, -2)) * scale
        attn_logits = jnp.where(allow_mask, attn_logits, jnp.float32(-1e9))
        attn_weights = jax.nn.softmax(attn_logits, axis=-1)
        attn_out = jnp.matmul(attn_weights, v.astype(jnp.float32))
        attn_out = attn_out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, n_heads * hd)
        h = h + _linear(attn_out, params[f"{ap}.o_proj.weight"], compute_dtype).astype(jnp.float32)

        mlp_norm = _rms_norm(h, params[f"{lp}.post_attention_layernorm.weight"], cfg.rms_norm_eps)
        gate = jax.nn.silu(
            _linear(mlp_norm, params[f"{mp}.gate_proj.weight"], compute_dtype).astype(jnp.float32)
        )
        up = _linear(mlp_norm, params[f"{mp}.up_proj.weight"], compute_dtype).astype(jnp.float32)
        down = _linear(gate * up, params[f"{mp}.down_proj.weight"], compute_dtype).astype(jnp.float32)
        h = h + down

    h = _rms_norm(h, params["model.norm.weight"], cfg.rms_norm_eps)
    head_w = (
        params["model.embed_tokens.weight"]
        if cfg.tie_word_embeddings
        else params["lm_head.weight"]
    )
    return _linear(h, head_w, compute_dtype).astype(jnp.float32)


def expand_jax_layers_zero_init(
    params: dict[str, jax.Array],
    src_cfg: LlamaJaxConfig,
    dst_cfg: LlamaJaxConfig,
) -> dict[str, jax.Array]:
    """Expand a model to ``dst_cfg.num_hidden_layers`` preserving step-0 logits exactly.

    Matches ``train_converter.expand_llama_layers_zero_init`` layer placement indices
    and zeroes ``self_attn.o_proj.weight`` and ``mlp.down_proj.weight`` on inserted layers.
    """
    for field in (
        "vocab_size",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "head_dim",
        "qk_norm",
        "tie_word_embeddings",
    ):
        if getattr(src_cfg, field) != getattr(dst_cfg, field):
            raise RuntimeError(
                f"expand_jax_layers_zero_init mismatch on {field}: "
                f"{getattr(src_cfg, field)} != {getattr(dst_cfg, field)}"
            )
    src_n = int(src_cfg.num_hidden_layers)
    dst_n = int(dst_cfg.num_hidden_layers)
    if dst_n <= src_n:
        raise RuntimeError(f"Target layers ({dst_n}) must exceed source layers ({src_n})")

    extra = dst_n - src_n
    insert_after = {int((k + 1) * src_n // extra) - 1 for k in range(extra)}
    inserts_per_src = [0] * src_n
    if len(insert_after) == extra:
        for s_idx in insert_after:
            inserts_per_src[max(0, min(src_n - 1, s_idx))] += 1
    else:
        for k in range(extra):
            s_idx = min(src_n - 1, int((k + 1) * src_n // extra) - 1)
            inserts_per_src[max(0, s_idx)] += 1

    out: dict[str, jax.Array] = {
        "model.embed_tokens.weight": jnp.array(params["model.embed_tokens.weight"]),
        "model.norm.weight": jnp.array(params["model.norm.weight"]),
    }
    if not dst_cfg.tie_word_embeddings:
        out["lm_head.weight"] = jnp.array(params["lm_head.weight"])

    dst_idx = 0
    for s_idx in range(src_n):
        src_prefix = f"model.layers.{s_idx}."
        layer_items = {
            k[len(src_prefix) :]: v for k, v in params.items() if k.startswith(src_prefix)
        }
        if not layer_items:
            raise KeyError(f"Missing layer parameters for prefix {src_prefix!r}")
        for suffix, tensor in layer_items.items():
            out[f"model.layers.{dst_idx}.{suffix}"] = jnp.array(tensor)
        dst_idx += 1
        for _ in range(inserts_per_src[s_idx]):
            for suffix, tensor in layer_items.items():
                if suffix in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
                    out[f"model.layers.{dst_idx}.{suffix}"] = jnp.zeros_like(tensor)
                else:
                    out[f"model.layers.{dst_idx}.{suffix}"] = jnp.array(tensor)
            dst_idx += 1
    assert dst_idx == dst_n
    return out
