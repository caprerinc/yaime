use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::gguf::{GgmlType, GgufFile};
use crate::quant::{dequant_row, matvec, matvec_batch, quantize_row_q8_0, QuantizedVec};

const DEFAULT_KV_TRIE_SLOTS: usize = 512;

fn configured_kv_trie_slots(max_seq_len: usize) -> usize {
    let default_slots = max_seq_len.max(DEFAULT_KV_TRIE_SLOTS);
    if let Ok(raw) = std::env::var("YAIME_KV_TRIE_SLOTS") {
        if let Ok(parsed) = raw.trim().parse::<usize>() {
            return parsed.clamp(max_seq_len, 1024);
        }
    }
    default_slots.clamp(max_seq_len, 1024)
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct TrieTelemetry {
    pub trie_calls: u64,
    pub trie_batched: u64,
    pub trie_fallback_single_node: u64,
    pub trie_fallback_kv_cap: u64,
    pub trie_max_kv_needed: u64,
}

pub struct TensorWeight {
    pub dims: [usize; 2], // [in_cols, out_rows]
    pub ty: GgmlType,
    pub offset: usize,
    pub len: usize,
}

pub struct VectorWeight {
    pub len: usize,
    pub vals: Vec<f32>,
}

pub struct LayerWeights {
    pub attn_norm: VectorWeight,
    pub wq: TensorWeight,
    pub wk: TensorWeight,
    pub wv: TensorWeight,
    pub wo: TensorWeight,
    pub ffn_norm: VectorWeight,
    pub w_gate: TensorWeight,
    pub w_up: TensorWeight,
    pub w_down: TensorWeight,
}

#[derive(Debug, Clone)]
pub struct ModelConfig {
    pub model_name: String,
    pub quant_name: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub ffn_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub max_seq_len: usize,
}

pub struct LlamaModel {
    pub gguf: GgufFile,
    pub cfg: ModelConfig,
    pub token_embd: TensorWeight,
    pub output_weight: Option<TensorWeight>,
    pub output_norm: VectorWeight,
    pub layers: Vec<LayerWeights>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    trie_calls: AtomicU64,
    trie_batched: AtomicU64,
    trie_fallback_single_node: AtomicU64,
    trie_fallback_kv_cap: AtomicU64,
    trie_max_kv_needed: AtomicU64,
}

pub struct ScratchAndKv {
    kv_cache_slots: usize,
    k_cache: Vec<Vec<f32>>, // [layer][pos * kv_dim + d]
    v_cache: Vec<Vec<f32>>,
    x: Vec<f32>,
    xb: Vec<f32>,
    xb2: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    att: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    xq: QuantizedVec,
    logits: Vec<f32>,
    prefix_logits: Vec<f32>,
    cached_prefix_tokens: Vec<u32>,
    cached_logits_len: usize,
    // Reusable batch scratch buffers for batched prompt prefill (up to 16 tokens).
    bx: Vec<Vec<f32>>,
    bxb: Vec<Vec<f32>>,
    bxb2: Vec<Vec<f32>>,
    bq: Vec<Vec<f32>>,
    bk: Vec<Vec<f32>>,
    bv: Vec<Vec<f32>>,
    bgate: Vec<Vec<f32>>,
    bup: Vec<Vec<f32>>,
    bxq: Vec<QuantizedVec>,
    blogits: Vec<Vec<f32>>,
}

const PREFILL_BATCH_CHUNK: usize = 16;

impl Clone for ScratchAndKv {
    fn clone(&self) -> Self {
        Self {
            kv_cache_slots: self.kv_cache_slots,
            k_cache: self.k_cache.clone(),
            v_cache: self.v_cache.clone(),
            x: self.x.clone(),
            xb: self.xb.clone(),
            xb2: self.xb2.clone(),
            q: self.q.clone(),
            k: self.k.clone(),
            v: self.v.clone(),
            att: self.att.clone(),
            gate: self.gate.clone(),
            up: self.up.clone(),
            xq: QuantizedVec::new(),
            logits: self.logits.clone(),
            prefix_logits: self.prefix_logits.clone(),
            cached_prefix_tokens: self.cached_prefix_tokens.clone(),
            cached_logits_len: self.cached_logits_len,
            bx: Vec::new(),
            bxb: Vec::new(),
            bxb2: Vec::new(),
            bq: Vec::new(),
            bk: Vec::new(),
            bv: Vec::new(),
            bgate: Vec::new(),
            bup: Vec::new(),
            bxq: Vec::new(),
            blogits: Vec::new(),
        }
    }
}

impl ScratchAndKv {
    pub fn new(cfg: &ModelConfig) -> Self {
        Self::new_with_kv_slots(cfg, configured_kv_trie_slots(cfg.max_seq_len))
    }

    pub fn new_with_kv_slots(cfg: &ModelConfig, kv_cache_slots: usize) -> Self {
        let slots = kv_cache_slots.max(cfg.max_seq_len);
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let kv_layer_elems = slots * kv_dim;
        Self {
            kv_cache_slots: slots,
            k_cache: vec![vec![0.0; kv_layer_elems]; cfg.n_layers],
            v_cache: vec![vec![0.0; kv_layer_elems]; cfg.n_layers],
            x: vec![0.0; cfg.hidden_size],
            xb: vec![0.0; cfg.hidden_size],
            xb2: vec![0.0; cfg.hidden_size],
            q: vec![0.0; cfg.n_heads * cfg.head_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            att: vec![0.0; cfg.max_seq_len],
            gate: vec![0.0; cfg.ffn_dim],
            up: vec![0.0; cfg.ffn_dim],
            xq: QuantizedVec::new(),
            logits: vec![0.0; cfg.vocab_size],
            prefix_logits: vec![0.0; cfg.vocab_size],
            cached_prefix_tokens: Vec::with_capacity(cfg.max_seq_len),
            cached_logits_len: 0,
            bx: Vec::new(),
            bxb: Vec::new(),
            bxb2: Vec::new(),
            bq: Vec::new(),
            bk: Vec::new(),
            bv: Vec::new(),
            bgate: Vec::new(),
            bup: Vec::new(),
            bxq: Vec::new(),
            blogits: Vec::new(),
        }
    }

    pub fn invalidate_prefix_cache(&mut self) {
        self.cached_prefix_tokens.clear();
        self.cached_logits_len = 0;
    }

    /// Copies cached K/V rows for `0..lcp_len` from another `ScratchAndKv` (e.g., K2K -> LM shared
    /// `<s>[<Y_HIST>...]<Y_CTX><left_ctx>` prefix). Always clears `cached_logits_len` so the caller
    /// recomputes exact logits for its own final prefix token.
    pub fn copy_prefix_kv_from(&mut self, src: &ScratchAndKv, lcp_len: usize, kv_dim: usize) {
        let copy_elems = lcp_len.saturating_mul(kv_dim);
        let n_layers = self.k_cache.len().min(src.k_cache.len());
        for layer in 0..n_layers {
            let n = copy_elems
                .min(self.k_cache[layer].len())
                .min(src.k_cache[layer].len());
            self.k_cache[layer][..n].copy_from_slice(&src.k_cache[layer][..n]);
            self.v_cache[layer][..n].copy_from_slice(&src.v_cache[layer][..n]);
        }
        self.cached_prefix_tokens.clear();
        self.cached_prefix_tokens
            .extend_from_slice(&src.cached_prefix_tokens[..lcp_len.min(src.cached_prefix_tokens.len())]);
        self.cached_logits_len = 0;
    }

    pub fn cached_prefix_tokens(&self) -> &[u32] {
        &self.cached_prefix_tokens
    }

    #[cfg(test)]
    pub(crate) fn logits_for_test(&self) -> &[f32] {
        &self.logits
    }

    #[cfg(test)]
    pub(crate) fn fill_logits_for_test(&mut self, val: f32) {
        self.logits.fill(val);
    }

    /// Clones KV cache ONLY for populated prefix `0..valid_len` and skips batch scratch buffers,
    /// avoiding full 6 MiB copies during beam branching.
    pub fn clone_up_to(&self, valid_len: usize, kv_dim: usize) -> Self {
        let copy_elems = valid_len.saturating_mul(kv_dim);
        let mut k_cache = Vec::with_capacity(self.k_cache.len());
        let mut v_cache = Vec::with_capacity(self.v_cache.len());
        for layer in 0..self.k_cache.len() {
            let full = self.k_cache[layer].len();
            let n = copy_elems.min(full);
            let mut kc = vec![0.0f32; full];
            kc[..n].copy_from_slice(&self.k_cache[layer][..n]);
            k_cache.push(kc);

            let mut vc = vec![0.0f32; full];
            vc[..n].copy_from_slice(&self.v_cache[layer][..n]);
            v_cache.push(vc);
        }
        Self {
            kv_cache_slots: self.kv_cache_slots,
            k_cache,
            v_cache,
            x: vec![0.0; self.x.len()],
            xb: vec![0.0; self.xb.len()],
            xb2: vec![0.0; self.xb2.len()],
            q: vec![0.0; self.q.len()],
            k: vec![0.0; self.k.len()],
            v: vec![0.0; self.v.len()],
            att: vec![0.0; self.att.len()],
            gate: vec![0.0; self.gate.len()],
            up: vec![0.0; self.up.len()],
            xq: QuantizedVec::new(),
            logits: self.logits.clone(),
            prefix_logits: Vec::new(),
            cached_prefix_tokens: Vec::new(),
            cached_logits_len: 0,
            bx: Vec::new(),
            bxb: Vec::new(),
            bxb2: Vec::new(),
            bq: Vec::new(),
            bk: Vec::new(),
            bv: Vec::new(),
            bgate: Vec::new(),
            bup: Vec::new(),
            bxq: Vec::new(),
            blogits: Vec::new(),
        }
    }

    fn ensure_batch_buffers(&mut self, cfg: &ModelConfig, count: usize) {
        let dim = cfg.hidden_size;
        let q_dim = cfg.n_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let ffn = cfg.ffn_dim;
        while self.bx.len() < count {
            self.bx.push(vec![0.0; dim]);
            self.bxb.push(vec![0.0; dim]);
            self.bxb2.push(vec![0.0; dim]);
            self.bq.push(vec![0.0; q_dim]);
            self.bk.push(vec![0.0; kv_dim]);
            self.bv.push(vec![0.0; kv_dim]);
            self.bgate.push(vec![0.0; ffn]);
            self.bup.push(vec![0.0; ffn]);
            self.bxq.push(QuantizedVec::new());
        }
    }

    fn ensure_blogits(&mut self, cfg: &ModelConfig, count: usize) {
        while self.blogits.len() < count {
            self.blogits.push(vec![0.0; cfg.vocab_size]);
        }
    }
}

#[inline]
pub fn dot_f32_scalar(a: &[f32], b: &[f32]) -> f32 {
    let mut sum = 0.0f32;
    for i in 0..a.len().min(b.len()) {
        sum += a[i] * b[i];
    }
    sum
}

#[inline]
pub fn axpy_f32_scalar(out: &mut [f32], w: f32, v: &[f32]) {
    let n = out.len().min(v.len());
    for i in 0..n {
        out[i] += w * v[i];
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    dot_f32_scalar(a, b)
}

#[cfg(target_arch = "aarch64")]
#[inline]
pub fn axpy_f32(out: &mut [f32], w: f32, v: &[f32]) {
    let n = out.len().min(v.len());
    if n < 8 {
        axpy_f32_scalar(out, w, v);
        return;
    }
    unsafe {
        use std::arch::aarch64::*;
        let wv = vdupq_n_f32(w);
        let mut i = 0usize;
        let op = out.as_mut_ptr();
        let vp = v.as_ptr();
        while i + 8 <= n {
            let o0 = vld1q_f32(op.add(i));
            let v0 = vld1q_f32(vp.add(i));
            vst1q_f32(op.add(i), vaddq_f32(o0, vmulq_f32(wv, v0)));
            let o1 = vld1q_f32(op.add(i + 4));
            let v1 = vld1q_f32(vp.add(i + 4));
            vst1q_f32(op.add(i + 4), vaddq_f32(o1, vmulq_f32(wv, v1)));
            i += 8;
        }
        while i < n {
            *op.add(i) += w * *vp.add(i);
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn axpy_f32_avx2(out: &mut [f32], w: f32, v: &[f32]) {
    use std::arch::x86_64::*;
    let n = out.len().min(v.len());
    let wv = _mm256_set1_ps(w);
    let mut i = 0usize;
    let op = out.as_mut_ptr();
    let vp = v.as_ptr();
    while i + 8 <= n {
        let ov = _mm256_loadu_ps(op.add(i));
        let vv = _mm256_loadu_ps(vp.add(i));
        _mm256_storeu_ps(op.add(i), _mm256_add_ps(ov, _mm256_mul_ps(wv, vv)));
        i += 8;
    }
    while i < n {
        *op.add(i) += w * *vp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    dot_f32_scalar(a, b)
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub fn axpy_f32(out: &mut [f32], w: f32, v: &[f32]) {
    if out.len().min(v.len()) >= 8 && is_x86_feature_detected!("avx2") {
        unsafe { axpy_f32_avx2(out, w, v) }
    } else {
        axpy_f32_scalar(out, w, v)
    }
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
pub fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    dot_f32_scalar(a, b)
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline]
pub fn axpy_f32(out: &mut [f32], w: f32, v: &[f32]) {
    axpy_f32_scalar(out, w, v)
}

fn load_tensor_2d(gguf: &GgufFile, name: &str) -> Result<TensorWeight, String> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| format!("Missing tensor '{}' in GGUF", name))?;
    if info.dims.len() != 2 {
        return Err(format!("Expected 2D tensor '{}', got {:?}", name, info.dims));
    }
    Ok(TensorWeight {
        dims: [info.dims[0], info.dims[1]],
        ty: info.ggml_type,
        offset: info.byte_offset,
        len: info.byte_len,
    })
}

fn load_vector_1d(gguf: &GgufFile, name: &str) -> Result<VectorWeight, String> {
    let info = gguf
        .tensors
        .get(name)
        .ok_or_else(|| format!("Missing tensor '{}' in GGUF", name))?;
    if info.dims.len() != 1 {
        return Err(format!("Expected 1D tensor '{}', got {:?}", name, info.dims));
    }
    let cols = info.dims[0];
    let mut vals = vec![0.0f32; cols];
    let bytes = gguf.tensor_bytes(info);
    dequant_row(bytes, 0, cols, info.ggml_type, &mut vals);
    Ok(VectorWeight { len: cols, vals })
}

impl LlamaModel {
    pub fn from_gguf(gguf: GgufFile) -> Result<Arc<Self>, String> {
        let meta = &gguf.metadata;
        let arch = meta
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");
        if arch != "llama" {
            return Err(format!("Unsupported GGUF architecture: {}", arch));
        }

        let model_name = meta
            .get("general.name")
            .and_then(|v| v.as_str())
            .unwrap_or("Nazuna")
            .to_string();

        let n_layers = meta
            .get("llama.block_count")
            .and_then(|v| v.as_usize())
            .ok_or_else(|| "Missing llama.block_count".to_string())?;
        let hidden_size = meta
            .get("llama.embedding_length")
            .and_then(|v| v.as_usize())
            .ok_or_else(|| "Missing llama.embedding_length".to_string())?;
        let ffn_dim = meta
            .get("llama.feed_forward_length")
            .and_then(|v| v.as_usize())
            .ok_or_else(|| "Missing llama.feed_forward_length".to_string())?;
        let n_heads = meta
            .get("llama.attention.head_count")
            .and_then(|v| v.as_usize())
            .ok_or_else(|| "Missing llama.attention.head_count".to_string())?;
        let n_kv_heads = meta
            .get("llama.attention.head_count_kv")
            .and_then(|v| v.as_usize())
            .unwrap_or(n_heads);
        if n_layers == 0 || n_layers > 128 {
            return Err(format!("Invalid llama.block_count {}", n_layers));
        }
        if hidden_size == 0 || ffn_dim == 0 || n_heads == 0 || n_kv_heads == 0 {
            return Err("Invalid zero dimension in GGUF hyperparameters".to_string());
        }
        if hidden_size % n_heads != 0 {
            return Err(format!(
                "hidden_size {} is not divisible by n_heads {}",
                hidden_size, n_heads
            ));
        }
        if n_heads % n_kv_heads != 0 {
            return Err(format!(
                "n_heads {} is not divisible by n_kv_heads {}",
                n_heads, n_kv_heads
            ));
        }
        let head_dim = meta
            .get("llama.attention.key_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(hidden_size / n_heads);
        if head_dim == 0 || n_heads.checked_mul(head_dim) != Some(hidden_size) {
            return Err(format!(
                "Invalid head_dim {} for n_heads {} and hidden_size {}",
                head_dim, n_heads, hidden_size
            ));
        }
        let rope_dim = meta
            .get("llama.rope.dimension_count")
            .and_then(|v| v.as_usize())
            .unwrap_or(head_dim)
            .min(head_dim);
        let rope_theta = meta
            .get("llama.rope.freq_base")
            .and_then(|v| v.as_f32())
            .unwrap_or(10000.0);
        let rms_eps = meta
            .get("llama.attention.layer_norm_rms_epsilon")
            .and_then(|v| v.as_f32())
            .unwrap_or(1e-5);
        let raw_ctx = meta
            .get("llama.context_length")
            .and_then(|v| v.as_usize())
            .unwrap_or(2048);
        let max_seq_len = raw_ctx.min(256);

        let token_embd = load_tensor_2d(&gguf, "token_embd.weight")?;
        if token_embd.dims[0] != hidden_size {
            return Err(format!(
                "token_embd hidden dim {} != {}",
                token_embd.dims[0], hidden_size
            ));
        }
        let vocab_size = token_embd.dims[1];
        if vocab_size == 0 {
            return Err("Invalid zero vocab_size in token_embd".to_string());
        }
        let output_weight = if gguf.tensors.contains_key("output.weight") {
            let ow = load_tensor_2d(&gguf, "output.weight")?;
            if ow.dims != [hidden_size, vocab_size] {
                return Err(format!(
                    "output.weight dims {:?} != [{}, {}]",
                    ow.dims, hidden_size, vocab_size
                ));
            }
            Some(ow)
        } else {
            None
        };
        let output_norm = load_vector_1d(&gguf, "output_norm.weight")?;
        if output_norm.len != hidden_size {
            return Err(format!(
                "output_norm len {} != hidden_size {}",
                output_norm.len, hidden_size
            ));
        }

        let kv_dim = n_kv_heads * head_dim;
        let q_dim = n_heads * head_dim;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let attn_norm = load_vector_1d(&gguf, &format!("blk.{}.attn_norm.weight", i))?;
            if attn_norm.len != hidden_size {
                return Err(format!(
                    "blk.{}.attn_norm.weight len {} != {}",
                    i, attn_norm.len, hidden_size
                ));
            }
            let wq = load_tensor_2d(&gguf, &format!("blk.{}.attn_q.weight", i))?;
            if wq.dims != [hidden_size, q_dim] {
                return Err(format!(
                    "blk.{}.attn_q.weight dims {:?} != [{}, {}]",
                    i, wq.dims, hidden_size, q_dim
                ));
            }
            let wk = load_tensor_2d(&gguf, &format!("blk.{}.attn_k.weight", i))?;
            if wk.dims != [hidden_size, kv_dim] {
                return Err(format!(
                    "blk.{}.attn_k.weight dims {:?} != [{}, {}]",
                    i, wk.dims, hidden_size, kv_dim
                ));
            }
            let wv = load_tensor_2d(&gguf, &format!("blk.{}.attn_v.weight", i))?;
            if wv.dims != [hidden_size, kv_dim] {
                return Err(format!(
                    "blk.{}.attn_v.weight dims {:?} != [{}, {}]",
                    i, wv.dims, hidden_size, kv_dim
                ));
            }
            let wo = load_tensor_2d(&gguf, &format!("blk.{}.attn_output.weight", i))?;
            if wo.dims != [q_dim, hidden_size] {
                return Err(format!(
                    "blk.{}.attn_output.weight dims {:?} != [{}, {}]",
                    i, wo.dims, q_dim, hidden_size
                ));
            }
            let ffn_norm = load_vector_1d(&gguf, &format!("blk.{}.ffn_norm.weight", i))?;
            if ffn_norm.len != hidden_size {
                return Err(format!(
                    "blk.{}.ffn_norm.weight len {} != {}",
                    i, ffn_norm.len, hidden_size
                ));
            }
            let w_gate = load_tensor_2d(&gguf, &format!("blk.{}.ffn_gate.weight", i))?;
            if w_gate.dims != [hidden_size, ffn_dim] {
                return Err(format!(
                    "blk.{}.ffn_gate.weight dims {:?} != [{}, {}]",
                    i, w_gate.dims, hidden_size, ffn_dim
                ));
            }
            let w_up = load_tensor_2d(&gguf, &format!("blk.{}.ffn_up.weight", i))?;
            if w_up.dims != [hidden_size, ffn_dim] {
                return Err(format!(
                    "blk.{}.ffn_up.weight dims {:?} != [{}, {}]",
                    i, w_up.dims, hidden_size, ffn_dim
                ));
            }
            let w_down = load_tensor_2d(&gguf, &format!("blk.{}.ffn_down.weight", i))?;
            if w_down.dims != [ffn_dim, hidden_size] {
                return Err(format!(
                    "blk.{}.ffn_down.weight dims {:?} != [{}, {}]",
                    i, w_down.dims, ffn_dim, hidden_size
                ));
            }
            layers.push(LayerWeights {
                attn_norm,
                wq,
                wk,
                wv,
                wo,
                ffn_norm,
                w_gate,
                w_up,
                w_down,
            });
        }

        let quant_name = layers
            .first()
            .map(|l| l.wq.ty.name().to_string())
            .unwrap_or_else(|| token_embd.ty.name().to_string());

        let half_rope = rope_dim / 2;
        let mut rope_cos = vec![0.0f32; max_seq_len * half_rope];
        let mut rope_sin = vec![0.0f32; max_seq_len * half_rope];
        for pos in 0..max_seq_len {
            for p in 0..half_rope {
                let freq = 1.0f32 / rope_theta.powf((2 * p) as f32 / (rope_dim as f32));
                let angle = (pos as f32) * freq;
                rope_cos[pos * half_rope + p] = angle.cos();
                rope_sin[pos * half_rope + p] = angle.sin();
            }
        }

        let cfg = ModelConfig {
            model_name,
            quant_name,
            vocab_size,
            hidden_size,
            ffn_dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_dim,
            rope_theta,
            rms_eps,
            max_seq_len,
        };

        Ok(Arc::new(Self {
            gguf,
            cfg,
            token_embd,
            output_weight,
            output_norm,
            layers,
            rope_cos,
            rope_sin,
            trie_calls: AtomicU64::new(0),
            trie_batched: AtomicU64::new(0),
            trie_fallback_single_node: AtomicU64::new(0),
            trie_fallback_kv_cap: AtomicU64::new(0),
            trie_max_kv_needed: AtomicU64::new(0),
        }))
    }

    pub fn trie_telemetry(&self) -> TrieTelemetry {
        TrieTelemetry {
            trie_calls: self.trie_calls.load(Ordering::Relaxed),
            trie_batched: self.trie_batched.load(Ordering::Relaxed),
            trie_fallback_single_node: self.trie_fallback_single_node.load(Ordering::Relaxed),
            trie_fallback_kv_cap: self.trie_fallback_kv_cap.load(Ordering::Relaxed),
            trie_max_kv_needed: self.trie_max_kv_needed.load(Ordering::Relaxed),
        }
    }

    pub fn reset_trie_telemetry(&self) {
        self.trie_calls.store(0, Ordering::Relaxed);
        self.trie_batched.store(0, Ordering::Relaxed);
        self.trie_fallback_single_node.store(0, Ordering::Relaxed);
        self.trie_fallback_kv_cap.store(0, Ordering::Relaxed);
        self.trie_max_kv_needed.store(0, Ordering::Relaxed);
    }

    #[inline]
    fn record_trie_max_kv_needed(&self, val: u64) {
        self.trie_max_kv_needed.fetch_max(val, Ordering::Relaxed);
    }

    #[inline]
    fn tensor_slice(&self, w: &TensorWeight) -> &[u8] {
        // Compute directly from memory map via GgufInfo lookup
        let dummy = crate::gguf::TensorInfo {
            dims: vec![w.dims[0], w.dims[1]],
            ggml_type: w.ty,
            byte_offset: w.offset,
            byte_len: w.len,
        };
        self.gguf.tensor_bytes(&dummy)
    }

    #[inline]
    fn rms_norm(&self, out: &mut [f32], x: &[f32], w: &VectorWeight) {
        let mut ss = 0.0f32;
        for &v in x {
            ss += v * v;
        }
        let inv_rms = 1.0 / (ss / (x.len() as f32) + self.cfg.rms_eps).sqrt();
        for i in 0..x.len() {
            out[i] = x[i] * inv_rms * w.vals[i];
        }
    }

    /// Runs a single token at `pos` through the Transformer layers using KV cache `0..=pos`.
    /// When `need_logits` is true, populates `st.logits`.
    pub fn forward_token(&self, token_id: u32, pos: usize, need_logits: bool, st: &mut ScratchAndKv) {
        if pos >= self.cfg.max_seq_len || (token_id as usize) >= self.cfg.vocab_size {
            return;
        }
        let dim = self.cfg.hidden_size;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let head_dim = self.cfg.head_dim;
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let kv_mul = n_heads / n_kv_heads;
        let half_rope = self.cfg.rope_dim / 2;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();

        // 1. Token embedding lookup
        let emb_bytes = self.tensor_slice(&self.token_embd);
        dequant_row(emb_bytes, token_id as usize, dim, self.token_embd.ty, &mut st.x);

        let cos_row = &self.rope_cos[pos * half_rope..(pos + 1) * half_rope];
        let sin_row = &self.rope_sin[pos * half_rope..(pos + 1) * half_rope];

        for l in 0..self.cfg.n_layers {
            let layer = &self.layers[l];

            // Attention pre-norm
            self.rms_norm(&mut st.xb, &st.x, &layer.attn_norm);
            quantize_row_q8_0(&st.xb, &mut st.xq);

            matvec(
                self.tensor_slice(&layer.wq),
                n_heads * head_dim,
                dim,
                layer.wq.ty,
                &st.xb,
                &st.xq,
                &mut st.q,
            );
            matvec(
                self.tensor_slice(&layer.wk),
                kv_dim,
                dim,
                layer.wk.ty,
                &st.xb,
                &st.xq,
                &mut st.k,
            );
            matvec(
                self.tensor_slice(&layer.wv),
                kv_dim,
                dim,
                layer.wv.ty,
                &st.xb,
                &st.xq,
                &mut st.v,
            );

            // Adjacent-pair RoPE (`LLAMA_ROPE_TYPE_NORM`: pairs (2i, 2i+1))
            for h in 0..n_heads {
                let qh = &mut st.q[h * head_dim..(h + 1) * head_dim];
                for p in 0..half_rope {
                    let i0 = 2 * p;
                    let i1 = i0 + 1;
                    let q0 = qh[i0];
                    let q1 = qh[i1];
                    let fc = cos_row[p];
                    let fs = sin_row[p];
                    qh[i0] = q0 * fc - q1 * fs;
                    qh[i1] = q0 * fs + q1 * fc;
                }
            }
            for h in 0..n_kv_heads {
                let kh = &mut st.k[h * head_dim..(h + 1) * head_dim];
                for p in 0..half_rope {
                    let i0 = 2 * p;
                    let i1 = i0 + 1;
                    let k0 = kh[i0];
                    let k1 = kh[i1];
                    let fc = cos_row[p];
                    let fs = sin_row[p];
                    kh[i0] = k0 * fc - k1 * fs;
                    kh[i1] = k0 * fs + k1 * fc;
                }
            }

            // Store K, V in layer KV cache at `pos`
            let cache_off = pos * kv_dim;
            st.k_cache[l][cache_off..cache_off + kv_dim].copy_from_slice(&st.k);
            st.v_cache[l][cache_off..cache_off + kv_dim].copy_from_slice(&st.v);

            // Multi-head causal attention
            let kc_layer = &st.k_cache[l];
            let vc_layer = &st.v_cache[l];
            for h in 0..n_heads {
                let qh = &st.q[h * head_dim..(h + 1) * head_dim];
                let kvh = h / kv_mul;
                let att = &mut st.att[..=pos];

                let mut max_score = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let k_t = &kc_layer[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    let sc = dot_f32(qh, k_t) * inv_sqrt_hd;
                    att[t] = sc;
                    if sc > max_score {
                        max_score = sc;
                    }
                }
                let mut sum_exp = 0.0f32;
                for v in att.iter_mut() {
                    let e = (*v - max_score).exp();
                    *v = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;
                let out_h = &mut st.xb[h * head_dim..(h + 1) * head_dim];
                out_h.fill(0.0);
                for t in 0..=pos {
                    let w = att[t] * inv_sum;
                    let v_t = &vc_layer[t * kv_dim + kvh * head_dim..t * kv_dim + (kvh + 1) * head_dim];
                    axpy_f32(out_h, w, v_t);
                }
            }

            // Output projection + residual
            quantize_row_q8_0(&st.xb, &mut st.xq);
            matvec(
                self.tensor_slice(&layer.wo),
                dim,
                n_heads * head_dim,
                layer.wo.ty,
                &st.xb,
                &st.xq,
                &mut st.xb2,
            );
            for i in 0..dim {
                st.x[i] += st.xb2[i];
            }

            // FFN pre-norm
            self.rms_norm(&mut st.xb, &st.x, &layer.ffn_norm);
            quantize_row_q8_0(&st.xb, &mut st.xq);
            matvec(
                self.tensor_slice(&layer.w_gate),
                self.cfg.ffn_dim,
                dim,
                layer.w_gate.ty,
                &st.xb,
                &st.xq,
                &mut st.gate,
            );
            matvec(
                self.tensor_slice(&layer.w_up),
                self.cfg.ffn_dim,
                dim,
                layer.w_up.ty,
                &st.xb,
                &st.xq,
                &mut st.up,
            );

            // SwiGLU: silu(gate) * up
            for i in 0..self.cfg.ffn_dim {
                let g = st.gate[i];
                let silu = g / (1.0 + (-g).exp());
                st.gate[i] = silu * st.up[i];
            }

            quantize_row_q8_0(&st.gate, &mut st.xq);
            matvec(
                self.tensor_slice(&layer.w_down),
                dim,
                self.cfg.ffn_dim,
                layer.w_down.ty,
                &st.gate,
                &st.xq,
                &mut st.xb2,
            );
            for i in 0..dim {
                st.x[i] += st.xb2[i];
            }
        }

        if need_logits {
            self.rms_norm(&mut st.xb, &st.x, &self.output_norm);
            quantize_row_q8_0(&st.xb, &mut st.xq);
            let head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
            matvec(
                self.tensor_slice(head),
                self.cfg.vocab_size,
                dim,
                head.ty,
                &st.xb,
                &st.xq,
                &mut st.logits,
            );
        }
    }

    /// Processes a contiguous slice of prompt tokens starting at `start_pos` using
    /// batched int8 matmuls so weight rows are streamed once per chunk of tokens.
    pub fn forward_tokens_batch(
        &self,
        tokens: &[u32],
        start_pos: usize,
        need_last_logits: bool,
        st: &mut ScratchAndKv,
    ) {
        if tokens.is_empty() {
            return;
        }
        let dim = self.cfg.hidden_size;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let head_dim = self.cfg.head_dim;
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let kv_mul = n_heads / n_kv_heads;
        let half_rope = self.cfg.rope_dim / 2;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
        let ffn_dim = self.cfg.ffn_dim;

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_BATCH_CHUNK);
            let chunk_pos = start_pos + offset;
            if chunk_pos + chunk_len > self.cfg.max_seq_len {
                break;
            }
            let is_last_chunk = offset + chunk_len == tokens.len();
            if chunk_len == 1 {
                self.forward_token(
                    tokens[offset],
                    chunk_pos,
                    need_last_logits && is_last_chunk,
                    st,
                );
                offset += 1;
                continue;
            }
            if tokens[offset..offset + chunk_len]
                .iter()
                .any(|&t| (t as usize) >= self.cfg.vocab_size)
            {
                for (i, &t) in tokens[offset..offset + chunk_len].iter().enumerate() {
                    let last = is_last_chunk && i + 1 == chunk_len;
                    self.forward_token(t, chunk_pos + i, need_last_logits && last, st);
                }
                offset += chunk_len;
                continue;
            }

            st.ensure_batch_buffers(&self.cfg, chunk_len);
            let emb_bytes = self.tensor_slice(&self.token_embd);
            for t in 0..chunk_len {
                dequant_row(
                    emb_bytes,
                    tokens[offset + t] as usize,
                    dim,
                    self.token_embd.ty,
                    &mut st.bx[t],
                );
            }

            for l in 0..self.cfg.n_layers {
                let layer = &self.layers[l];
                for t in 0..chunk_len {
                    self.rms_norm(&mut st.bxb[t], &st.bx[t], &layer.attn_norm);
                    quantize_row_q8_0(&st.bxb[t], &mut st.bxq[t]);
                }

                {
                    let xs_f: Vec<&[f32]> = st.bxb[..chunk_len].iter().map(|v| v.as_slice()).collect();
                    let mut outs_q: Vec<&mut [f32]> = st.bq[..chunk_len].iter_mut().map(|v| v.as_mut_slice()).collect();
                    matvec_batch(
                        self.tensor_slice(&layer.wq),
                        q_dim,
                        dim,
                        layer.wq.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_q,
                    );
                    let mut outs_k: Vec<&mut [f32]> = st.bk[..chunk_len].iter_mut().map(|v| v.as_mut_slice()).collect();
                    matvec_batch(
                        self.tensor_slice(&layer.wk),
                        kv_dim,
                        dim,
                        layer.wk.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_k,
                    );
                    let mut outs_v: Vec<&mut [f32]> = st.bv[..chunk_len].iter_mut().map(|v| v.as_mut_slice()).collect();
                    matvec_batch(
                        self.tensor_slice(&layer.wv),
                        kv_dim,
                        dim,
                        layer.wv.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_v,
                    );
                }

                for t in 0..chunk_len {
                    let pos = chunk_pos + t;
                    let cos_row = &self.rope_cos[pos * half_rope..(pos + 1) * half_rope];
                    let sin_row = &self.rope_sin[pos * half_rope..(pos + 1) * half_rope];
                    for h in 0..n_heads {
                        let qh = &mut st.bq[t][h * head_dim..(h + 1) * head_dim];
                        for p in 0..half_rope {
                            let i0 = 2 * p;
                            let i1 = i0 + 1;
                            let q0 = qh[i0];
                            let q1 = qh[i1];
                            let fc = cos_row[p];
                            let fs = sin_row[p];
                            qh[i0] = q0 * fc - q1 * fs;
                            qh[i1] = q0 * fs + q1 * fc;
                        }
                    }
                    for h in 0..n_kv_heads {
                        let kh = &mut st.bk[t][h * head_dim..(h + 1) * head_dim];
                        for p in 0..half_rope {
                            let i0 = 2 * p;
                            let i1 = i0 + 1;
                            let k0 = kh[i0];
                            let k1 = kh[i1];
                            let fc = cos_row[p];
                            let fs = sin_row[p];
                            kh[i0] = k0 * fc - k1 * fs;
                            kh[i1] = k0 * fs + k1 * fc;
                        }
                    }
                    let cache_off = pos * kv_dim;
                    st.k_cache[l][cache_off..cache_off + kv_dim].copy_from_slice(&st.bk[t]);
                    st.v_cache[l][cache_off..cache_off + kv_dim].copy_from_slice(&st.bv[t]);
                }

                let kc_layer = &st.k_cache[l];
                let vc_layer = &st.v_cache[l];
                for t in 0..chunk_len {
                    let pos = chunk_pos + t;
                    for h in 0..n_heads {
                        let qh = &st.bq[t][h * head_dim..(h + 1) * head_dim];
                        let kvh = h / kv_mul;
                        let att = &mut st.att[..=pos];
                        let mut max_score = f32::NEG_INFINITY;
                        for tt in 0..=pos {
                            let k_t = &kc_layer[tt * kv_dim + kvh * head_dim..tt * kv_dim + (kvh + 1) * head_dim];
                            let sc = dot_f32(qh, k_t) * inv_sqrt_hd;
                            att[tt] = sc;
                            if sc > max_score {
                                max_score = sc;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for v in att.iter_mut() {
                            let e = (*v - max_score).exp();
                            *v = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let out_h = &mut st.bxb[t][h * head_dim..(h + 1) * head_dim];
                        out_h.fill(0.0);
                        for tt in 0..=pos {
                            let w = att[tt] * inv_sum;
                            let v_t = &vc_layer[tt * kv_dim + kvh * head_dim..tt * kv_dim + (kvh + 1) * head_dim];
                            axpy_f32(out_h, w, v_t);
                        }
                    }
                    quantize_row_q8_0(&st.bxb[t], &mut st.bxq[t]);
                }

                {
                    let xs_f: Vec<&[f32]> = st.bxb[..chunk_len].iter().map(|v| v.as_slice()).collect();
                    let mut outs_o: Vec<&mut [f32]> = st.bxb2[..chunk_len].iter_mut().map(|v| v.as_mut_slice()).collect();
                    matvec_batch(
                        self.tensor_slice(&layer.wo),
                        dim,
                        q_dim,
                        layer.wo.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_o,
                    );
                }

                for t in 0..chunk_len {
                    for i in 0..dim {
                        st.bx[t][i] += st.bxb2[t][i];
                    }
                    self.rms_norm(&mut st.bxb[t], &st.bx[t], &layer.ffn_norm);
                    quantize_row_q8_0(&st.bxb[t], &mut st.bxq[t]);
                }

                {
                    let xs_f: Vec<&[f32]> = st.bxb[..chunk_len].iter().map(|v| v.as_slice()).collect();
                    let mut outs_g: Vec<&mut [f32]> = st.bgate[..chunk_len].iter_mut().map(|v| v.as_mut_slice()).collect();
                    matvec_batch(
                        self.tensor_slice(&layer.w_gate),
                        ffn_dim,
                        dim,
                        layer.w_gate.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_g,
                    );
                    let mut outs_u: Vec<&mut [f32]> = st.bup[..chunk_len].iter_mut().map(|v| v.as_mut_slice()).collect();
                    matvec_batch(
                        self.tensor_slice(&layer.w_up),
                        ffn_dim,
                        dim,
                        layer.w_up.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_u,
                    );
                }

                for t in 0..chunk_len {
                    for i in 0..ffn_dim {
                        let g = st.bgate[t][i];
                        let silu = g / (1.0 + (-g).exp());
                        st.bgate[t][i] = silu * st.bup[t][i];
                    }
                    quantize_row_q8_0(&st.bgate[t], &mut st.bxq[t]);
                }

                {
                    let xs_f: Vec<&[f32]> = st.bgate[..chunk_len].iter().map(|v| v.as_slice()).collect();
                    let mut outs_d: Vec<&mut [f32]> = st.bxb2[..chunk_len].iter_mut().map(|v| v.as_mut_slice()).collect();
                    matvec_batch(
                        self.tensor_slice(&layer.w_down),
                        dim,
                        ffn_dim,
                        layer.w_down.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_d,
                    );
                }

                for t in 0..chunk_len {
                    for i in 0..dim {
                        st.bx[t][i] += st.bxb2[t][i];
                    }
                }
            }

            if need_last_logits && is_last_chunk {
                let last = chunk_len - 1;
                self.rms_norm(&mut st.xb, &st.bx[last], &self.output_norm);
                quantize_row_q8_0(&st.xb, &mut st.xq);
                let head = self.output_weight.as_ref().unwrap_or(&self.token_embd);
                matvec(
                    self.tensor_slice(head),
                    self.cfg.vocab_size,
                    dim,
                    head.ty,
                    &st.xb,
                    &st.xq,
                    &mut st.logits,
                );
            }
            offset += chunk_len;
        }
    }

    /// Incrementally prefills `prefix_tokens`, reusing cached KV entries for any matching
    /// prefix and skipping all forward compute on an exact hit (e.g. `convert_kana` followed
    /// by `score_kana_candidates` with the identical prompt).
    pub fn prefill_prefix(
        &self,
        prefix_tokens: &[u32],
        need_last_logits: bool,
        st: &mut ScratchAndKv,
    ) {
        let p_len = prefix_tokens.len();
        if p_len == 0 || p_len >= self.cfg.max_seq_len {
            return;
        }
        let lcp = st
            .cached_prefix_tokens
            .iter()
            .zip(prefix_tokens.iter())
            .take_while(|(a, b)| a == b)
            .count();

        if lcp == p_len && (!need_last_logits || st.cached_logits_len == p_len) {
            if need_last_logits {
                st.logits.copy_from_slice(&st.prefix_logits);
            }
            return;
        }

        let start = if lcp == p_len { lcp - 1 } else { lcp };
        self.forward_tokens_batch(&prefix_tokens[start..], start, need_last_logits, st);
        st.cached_prefix_tokens.clear();
        st.cached_prefix_tokens.extend_from_slice(prefix_tokens);
        if need_last_logits {
            st.prefix_logits.copy_from_slice(&st.logits);
            st.cached_logits_len = p_len;
        } else {
            st.cached_logits_len = 0;
        }
    }

    #[inline]
    pub fn log_sum_exp(logits: &[f32]) -> f32 {
        let mut max_l = f32::NEG_INFINITY;
        for &l in logits {
            if l > max_l {
                max_l = l;
            }
        }
        let mut sum_exp = 0.0f64;
        for &l in logits {
            sum_exp += ((l - max_l) as f64).exp();
        }
        max_l + (sum_exp.ln() as f32)
    }

    #[inline]
    pub fn log_prob_of_token(logits: &[f32], target: u32) -> f32 {
        let idx = target as usize;
        if idx >= logits.len() {
            return -20.0;
        }
        logits[idx] - Self::log_sum_exp(logits)
    }

    #[inline]
    pub fn log_prob_from_lse(logits: &[f32], lse: f32, target: u32) -> f32 {
        let idx = target as usize;
        if idx >= logits.len() {
            return -20.0;
        }
        logits[idx] - lse
    }

    fn score_batch_shared_prefix_seq(
        &self,
        prefix_tokens: &[u32],
        candidates_tokens: &[Vec<u32>],
        st: &mut ScratchAndKv,
        normalize_len: bool,
    ) -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; candidates_tokens.len()];
        if prefix_tokens.is_empty() || prefix_tokens.len() >= self.cfg.max_seq_len {
            return out;
        }
        let p_len = prefix_tokens.len();
        self.prefill_prefix(prefix_tokens, true, st);

        // Sort lexicographically by token IDs to maximize longest-common-prefix (LCP) KV reuse
        // while keeping exact bit-for-bit identical output scores at original candidate indices.
        let mut order: Vec<usize> = (0..candidates_tokens.len()).collect();
        order.sort_by(|&a, &b| candidates_tokens[a].cmp(&candidates_tokens[b]));

        let mut prev_forwarded: Vec<u32> = Vec::new();
        let mut prev_cum_lp: Vec<f32> = Vec::new();

        for c_idx in order {
            let c_toks = &candidates_tokens[c_idx];
            if c_toks.is_empty() {
                continue;
            }
            let max_steps = (self.cfg.max_seq_len - p_len).min(c_toks.len());
            if max_steps == 0 {
                continue;
            }

            let lcp = (0..max_steps.min(prev_forwarded.len()))
                .take_while(|&i| c_toks[i] == prev_forwarded[i])
                .count();

            let mut log_prob = if lcp == max_steps {
                // Prefix of or equal to previously forwarded states; score is already accumulated.
                prev_cum_lp[max_steps - 1]
            } else if lcp == 0 {
                let mut lp = Self::log_prob_of_token(&st.prefix_logits, c_toks[0]);
                if max_steps > 1 {
                    prev_forwarded.clear();
                    prev_cum_lp.clear();
                    for step in 0..(max_steps - 1) {
                        prev_forwarded.push(c_toks[step]);
                        prev_cum_lp.push(lp);
                        self.forward_token(c_toks[step], p_len + step, true, st);
                        lp += Self::log_prob_of_token(&st.logits, c_toks[step + 1]);
                    }
                }
                lp
            } else if lcp == prev_forwarded.len() {
                // `st.logits` currently holds logits right after `prev_forwarded[lcp - 1]`.
                let mut lp = prev_cum_lp[lcp - 1] + Self::log_prob_of_token(&st.logits, c_toks[lcp]);
                for step in lcp..(max_steps - 1) {
                    prev_forwarded.push(c_toks[step]);
                    prev_cum_lp.push(lp);
                    self.forward_token(c_toks[step], p_len + step, true, st);
                    lp += Self::log_prob_of_token(&st.logits, c_toks[step + 1]);
                }
                lp
            } else {
                // Reuse KV cache `0..(p_len + lcp - 1)`, re-evaluate `c_toks[lcp - 1]` to refresh
                // `st.logits`, then continue through `max_steps - 1`.
                let mut lp = prev_cum_lp[lcp - 1];
                prev_forwarded.truncate(lcp - 1);
                prev_cum_lp.truncate(lcp - 1);
                for step in (lcp - 1)..(max_steps - 1) {
                    prev_forwarded.push(c_toks[step]);
                    prev_cum_lp.push(lp);
                    self.forward_token(c_toks[step], p_len + step, true, st);
                    lp += Self::log_prob_of_token(&st.logits, c_toks[step + 1]);
                }
                lp
            };

            out[c_idx] = if normalize_len {
                let len_norm = ((5.0 + max_steps as f32) / 6.0).powf(0.6);
                log_prob /= len_norm;
                log_prob
            } else {
                log_prob
            };
        }
        out
    }

    /// Evaluates multiple candidates sharing `prefix_tokens` via a BFS-ordered prefix trie
    /// with Tree Attention so layer weights and `lm_head` are streamed once per chunk of up to
    /// `PREFILL_BATCH_CHUNK` unique trie nodes, while preserving `0..p_len` prefix KV cache.
    fn score_batch_shared_prefix_impl(
        &self,
        prefix_tokens: &[u32],
        candidates_tokens: &[Vec<u32>],
        st: &mut ScratchAndKv,
        normalize_len: bool,
    ) -> Vec<f32> {
        self.score_batch_shared_prefix_impl_ext(
            prefix_tokens,
            candidates_tokens,
            None,
            st,
            normalize_len,
        )
        .0
    }

    fn score_batch_shared_prefix_impl_ext(
        &self,
        prefix_tokens: &[u32],
        candidates_tokens: &[Vec<u32>],
        extras_tokens: Option<&[Vec<u32>]>,
        st: &mut ScratchAndKv,
        normalize_len: bool,
    ) -> (Vec<f32>, Vec<Option<(usize, f32)>>) {
        let mut out = vec![f32::NEG_INFINITY; candidates_tokens.len()];
        let mut extra_deltas: Vec<Option<(usize, f32)>> =
            vec![None; extras_tokens.map_or(0, |e| e.len())];
        if prefix_tokens.is_empty() || prefix_tokens.len() >= self.cfg.max_seq_len {
            return (out, extra_deltas);
        }
        let p_len = prefix_tokens.len();
        self.prefill_prefix(prefix_tokens, true, st);

        struct RawTrieNode {
            parent: usize,
            token_id: u32,
            depth: usize,
            children: Vec<(u32, usize)>,
        }

        let mut raw_nodes: Vec<RawTrieNode> = vec![RawTrieNode {
            parent: 0,
            token_id: 0,
            depth: 0,
            children: Vec::new(),
        }];
        let mut init_lp = vec![f32::NEG_INFINITY; candidates_tokens.len()];
        let mut cand_steps = vec![0usize; candidates_tokens.len()];
        let mut cand_raw_edges: Vec<Vec<(usize, u32)>> = vec![Vec::new(); candidates_tokens.len()];

        let prefix_lse = Self::log_sum_exp(&st.prefix_logits);
        for (c_idx, c_toks) in candidates_tokens.iter().enumerate() {
            if c_toks.is_empty() {
                continue;
            }
            let max_steps = (self.cfg.max_seq_len - p_len).min(c_toks.len());
            if max_steps == 0 {
                continue;
            }
            cand_steps[c_idx] = max_steps;
            init_lp[c_idx] = Self::log_prob_from_lse(&st.prefix_logits, prefix_lse, c_toks[0]);
            if max_steps >= 2 {
                let mut cur = 0usize;
                let mut edges = Vec::with_capacity(max_steps - 1);
                for (step, &tok) in c_toks.iter().enumerate().take(max_steps - 1) {
                    let next_node = if let Some(&(_, child_id)) =
                        raw_nodes[cur].children.iter().find(|&&(t, _)| t == tok)
                    {
                        child_id
                    } else {
                        let new_id = raw_nodes.len();
                        raw_nodes.push(RawTrieNode {
                            parent: cur,
                            token_id: tok,
                            depth: step,
                            children: Vec::new(),
                        });
                        raw_nodes[cur].children.push((tok, new_id));
                        new_id
                    };
                    cur = next_node;
                    edges.push((cur, c_toks[step + 1]));
                }
                cand_raw_edges[c_idx] = edges;
            }
        }

        // Build first-divergence prefilter queries against candidates_tokens[0] (base path).
        let mut extra_node_queries: Vec<(usize, usize, usize, u32, u32)> = Vec::new();
        if let Some(extras) = extras_tokens {
            if !candidates_tokens.is_empty() && cand_steps[0] > 0 {
                let base_toks = &candidates_tokens[0];
                let base_steps = cand_steps[0];
                for (e_idx, e_toks) in extras.iter().enumerate() {
                    if e_toks.is_empty() {
                        continue;
                    }
                    let e_steps = (self.cfg.max_seq_len - p_len).min(e_toks.len());
                    let lim = e_steps.min(base_steps);
                    let mut div_pos = None;
                    for pos in 0..lim {
                        if e_toks[pos] != base_toks[pos] {
                            div_pos = Some(pos);
                            break;
                        }
                    }
                    let Some(pos) = div_pos else {
                        continue;
                    };
                    if pos == 0 {
                        let d = Self::log_prob_from_lse(&st.prefix_logits, prefix_lse, e_toks[0])
                            - init_lp[0];
                        extra_deltas[e_idx] = Some((0, d));
                    } else if let Some(&(raw_id, base_next_tok)) = cand_raw_edges[0].get(pos - 1) {
                        extra_node_queries.push((e_idx, pos, raw_id, e_toks[pos], base_next_tok));
                    }
                }
            }
        }

        let n_nodes = raw_nodes.len() - 1;
        if n_nodes == 0 {
            for (c_idx, &steps) in cand_steps.iter().enumerate() {
                if steps == 0 {
                    continue;
                }
                let mut lp = init_lp[c_idx];
                if normalize_len {
                    let len_norm = ((5.0 + steps as f32) / 6.0).powf(0.6);
                    lp /= len_norm;
                }
                out[c_idx] = lp;
            }
            return (out, extra_deltas);
        }
        let kv_needed = p_len + n_nodes;
        self.trie_calls.fetch_add(1, Ordering::Relaxed);
        self.record_trie_max_kv_needed(kv_needed as u64);
        if n_nodes == 1 {
            self.trie_fallback_single_node
                .fetch_add(1, Ordering::Relaxed);
            return (
                self.score_batch_shared_prefix_seq(
                    prefix_tokens,
                    candidates_tokens,
                    st,
                    normalize_len,
                ),
                extra_deltas,
            );
        }
        if kv_needed > st.kv_cache_slots {
            self.trie_fallback_kv_cap.fetch_add(1, Ordering::Relaxed);
            return (
                self.score_batch_shared_prefix_seq(
                    prefix_tokens,
                    candidates_tokens,
                    st,
                    normalize_len,
                ),
                extra_deltas,
            );
        }
        if raw_nodes[1..]
            .iter()
            .any(|node| (node.token_id as usize) >= self.cfg.vocab_size)
        {
            return (
                self.score_batch_shared_prefix_seq(
                    prefix_tokens,
                    candidates_tokens,
                    st,
                    normalize_len,
                ),
                extra_deltas,
            );
        }
        self.trie_batched.fetch_add(1, Ordering::Relaxed);

        // BFS topological ordering guarantees `parent < child` for every node.
        let mut queue = std::collections::VecDeque::with_capacity(n_nodes);
        for &(_, child_id) in &raw_nodes[0].children {
            queue.push_back(child_id);
        }
        let mut raw_to_bfs = vec![0usize; raw_nodes.len()];
        let mut bfs_token_ids = Vec::with_capacity(n_nodes);
        let mut bfs_rope_pos = Vec::with_capacity(n_nodes);
        let mut bfs_ancestors: Vec<Vec<usize>> = Vec::with_capacity(n_nodes);

        while let Some(raw_id) = queue.pop_front() {
            let bfs_idx = bfs_token_ids.len();
            raw_to_bfs[raw_id] = bfs_idx;
            let node = &raw_nodes[raw_id];
            let kv_slot = p_len + bfs_idx;
            bfs_token_ids.push(node.token_id);
            bfs_rope_pos.push(p_len + node.depth);
            let mut anc = if node.parent == 0 {
                Vec::with_capacity(1)
            } else {
                let p_bfs = raw_to_bfs[node.parent];
                let mut v = Vec::with_capacity(bfs_ancestors[p_bfs].len() + 1);
                v.extend_from_slice(&bfs_ancestors[p_bfs]);
                v
            };
            anc.push(kv_slot);
            bfs_ancestors.push(anc);
            for &(_, child_id) in &node.children {
                queue.push_back(child_id);
            }
        }

        // Deduplicate outgoing edge token IDs per BFS node so each node's log-softmax
        // computes each needed transition probability once.
        let mut unique_next_tokens: Vec<Vec<u32>> = vec![Vec::new(); n_nodes];
        let mut cand_edge_refs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); candidates_tokens.len()];
        for (c_idx, edges) in cand_raw_edges.iter().enumerate() {
            if edges.is_empty() {
                continue;
            }
            let mut refs = Vec::with_capacity(edges.len());
            for &(raw_id, next_tok) in edges {
                let bfs_idx = raw_to_bfs[raw_id];
                let list = &mut unique_next_tokens[bfs_idx];
                let e_idx = if let Some(pos) = list.iter().position(|&t| t == next_tok) {
                    pos
                } else {
                    let pos = list.len();
                    list.push(next_tok);
                    pos
                };
                refs.push((bfs_idx, e_idx));
            }
            cand_edge_refs[c_idx] = refs;
        }
        // Register extra first-divergence tokens onto already-scheduled base-path BFS nodes
        // so Pass 1 computes their exact conditional deltas with zero extra forward passes.
        let mut extra_bfs_refs: Vec<(usize, usize, usize, usize, usize)> =
            Vec::with_capacity(extra_node_queries.len());
        for (e_idx, div_pos, raw_id, extra_tok, base_tok) in extra_node_queries {
            let bfs_idx = raw_to_bfs[raw_id];
            let list = &mut unique_next_tokens[bfs_idx];
            let base_e_idx = if let Some(p) = list.iter().position(|&t| t == base_tok) {
                p
            } else {
                let p = list.len();
                list.push(base_tok);
                p
            };
            let ext_e_idx = if let Some(p) = list.iter().position(|&t| t == extra_tok) {
                p
            } else {
                let p = list.len();
                list.push(extra_tok);
                p
            };
            extra_bfs_refs.push((e_idx, div_pos, bfs_idx, ext_e_idx, base_e_idx));
        }

        let mut edge_lps: Vec<Vec<f32>> = unique_next_tokens
            .iter()
            .map(|v| vec![0.0f32; v.len()])
            .collect();

        let dim = self.cfg.hidden_size;
        let q_dim = self.cfg.n_heads * self.cfg.head_dim;
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        let head_dim = self.cfg.head_dim;
        let n_heads = self.cfg.n_heads;
        let n_kv_heads = self.cfg.n_kv_heads;
        let kv_mul = n_heads / n_kv_heads;
        let half_rope = self.cfg.rope_dim / 2;
        let inv_sqrt_hd = 1.0f32 / (head_dim as f32).sqrt();
        let ffn_dim = self.cfg.ffn_dim;
        let head_weight = self.output_weight.as_ref().unwrap_or(&self.token_embd);

        let mut offset = 0usize;
        while offset < n_nodes {
            let chunk_len = (n_nodes - offset).min(PREFILL_BATCH_CHUNK);
            st.ensure_batch_buffers(&self.cfg, chunk_len);
            st.ensure_blogits(&self.cfg, chunk_len);

            let emb_bytes = self.tensor_slice(&self.token_embd);
            for t in 0..chunk_len {
                dequant_row(
                    emb_bytes,
                    bfs_token_ids[offset + t] as usize,
                    dim,
                    self.token_embd.ty,
                    &mut st.bx[t],
                );
            }

            for l in 0..self.cfg.n_layers {
                let layer = &self.layers[l];
                for t in 0..chunk_len {
                    self.rms_norm(&mut st.bxb[t], &st.bx[t], &layer.attn_norm);
                    quantize_row_q8_0(&st.bxb[t], &mut st.bxq[t]);
                }

                {
                    let xs_f: Vec<&[f32]> =
                        st.bxb[..chunk_len].iter().map(|v| v.as_slice()).collect();
                    let mut outs_q: Vec<&mut [f32]> = st.bq[..chunk_len]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    matvec_batch(
                        self.tensor_slice(&layer.wq),
                        q_dim,
                        dim,
                        layer.wq.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_q,
                    );
                    let mut outs_k: Vec<&mut [f32]> = st.bk[..chunk_len]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    matvec_batch(
                        self.tensor_slice(&layer.wk),
                        kv_dim,
                        dim,
                        layer.wk.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_k,
                    );
                    let mut outs_v: Vec<&mut [f32]> = st.bv[..chunk_len]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    matvec_batch(
                        self.tensor_slice(&layer.wv),
                        kv_dim,
                        dim,
                        layer.wv.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_v,
                    );
                }

                for t in 0..chunk_len {
                    let rope_pos = bfs_rope_pos[offset + t];
                    let kv_slot = p_len + offset + t;
                    let cos_row = &self.rope_cos[rope_pos * half_rope..(rope_pos + 1) * half_rope];
                    let sin_row = &self.rope_sin[rope_pos * half_rope..(rope_pos + 1) * half_rope];
                    for h in 0..n_heads {
                        let qh = &mut st.bq[t][h * head_dim..(h + 1) * head_dim];
                        for p in 0..half_rope {
                            let i0 = 2 * p;
                            let i1 = i0 + 1;
                            let q0 = qh[i0];
                            let q1 = qh[i1];
                            let fc = cos_row[p];
                            let fs = sin_row[p];
                            qh[i0] = q0 * fc - q1 * fs;
                            qh[i1] = q0 * fs + q1 * fc;
                        }
                    }
                    for h in 0..n_kv_heads {
                        let kh = &mut st.bk[t][h * head_dim..(h + 1) * head_dim];
                        for p in 0..half_rope {
                            let i0 = 2 * p;
                            let i1 = i0 + 1;
                            let k0 = kh[i0];
                            let k1 = kh[i1];
                            let fc = cos_row[p];
                            let fs = sin_row[p];
                            kh[i0] = k0 * fc - k1 * fs;
                            kh[i1] = k0 * fs + k1 * fc;
                        }
                    }
                    let cache_off = kv_slot * kv_dim;
                    st.k_cache[l][cache_off..cache_off + kv_dim].copy_from_slice(&st.bk[t]);
                    st.v_cache[l][cache_off..cache_off + kv_dim].copy_from_slice(&st.bv[t]);
                }

                // Tree Attention: each node attends strictly to shared prefix `0..p_len`
                // plus its own trie ancestor chain (including itself).
                let kc_layer = &st.k_cache[l];
                let vc_layer = &st.v_cache[l];
                for t in 0..chunk_len {
                    let anc = &bfs_ancestors[offset + t];
                    let total_keys = p_len + anc.len();
                    for h in 0..n_heads {
                        let qh = &st.bq[t][h * head_dim..(h + 1) * head_dim];
                        let kvh = h / kv_mul;
                        let att = &mut st.att[..total_keys];
                        let mut max_score = f32::NEG_INFINITY;
                        for (tt, att_slot) in att.iter_mut().enumerate().take(p_len) {
                            let k_off = tt * kv_dim + kvh * head_dim;
                            let k_t = &kc_layer[k_off..k_off + head_dim];
                            let sc = dot_f32(qh, k_t) * inv_sqrt_hd;
                            *att_slot = sc;
                            if sc > max_score {
                                max_score = sc;
                            }
                        }
                        for (a_i, &kv_slot) in anc.iter().enumerate() {
                            let k_off = kv_slot * kv_dim + kvh * head_dim;
                            let k_t = &kc_layer[k_off..k_off + head_dim];
                            let sc = dot_f32(qh, k_t) * inv_sqrt_hd;
                            att[p_len + a_i] = sc;
                            if sc > max_score {
                                max_score = sc;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for v in att.iter_mut() {
                            let e = (*v - max_score).exp();
                            *v = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        let out_h = &mut st.bxb[t][h * head_dim..(h + 1) * head_dim];
                        out_h.fill(0.0);
                        for (tt, &att_w) in att.iter().enumerate().take(p_len) {
                            let w = att_w * inv_sum;
                            let v_off = tt * kv_dim + kvh * head_dim;
                            let v_t = &vc_layer[v_off..v_off + head_dim];
                            axpy_f32(out_h, w, v_t);
                        }
                        for (a_i, &kv_slot) in anc.iter().enumerate() {
                            let w = att[p_len + a_i] * inv_sum;
                            let v_off = kv_slot * kv_dim + kvh * head_dim;
                            let v_t = &vc_layer[v_off..v_off + head_dim];
                            axpy_f32(out_h, w, v_t);
                        }
                    }
                    quantize_row_q8_0(&st.bxb[t], &mut st.bxq[t]);
                }

                {
                    let xs_f: Vec<&[f32]> =
                        st.bxb[..chunk_len].iter().map(|v| v.as_slice()).collect();
                    let mut outs_o: Vec<&mut [f32]> = st.bxb2[..chunk_len]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    matvec_batch(
                        self.tensor_slice(&layer.wo),
                        dim,
                        q_dim,
                        layer.wo.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_o,
                    );
                }

                for t in 0..chunk_len {
                    for i in 0..dim {
                        st.bx[t][i] += st.bxb2[t][i];
                    }
                    self.rms_norm(&mut st.bxb[t], &st.bx[t], &layer.ffn_norm);
                    quantize_row_q8_0(&st.bxb[t], &mut st.bxq[t]);
                }

                {
                    let xs_f: Vec<&[f32]> =
                        st.bxb[..chunk_len].iter().map(|v| v.as_slice()).collect();
                    let mut outs_g: Vec<&mut [f32]> = st.bgate[..chunk_len]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    matvec_batch(
                        self.tensor_slice(&layer.w_gate),
                        ffn_dim,
                        dim,
                        layer.w_gate.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_g,
                    );
                    let mut outs_u: Vec<&mut [f32]> = st.bup[..chunk_len]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    matvec_batch(
                        self.tensor_slice(&layer.w_up),
                        ffn_dim,
                        dim,
                        layer.w_up.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_u,
                    );
                }

                for t in 0..chunk_len {
                    for i in 0..ffn_dim {
                        let g = st.bgate[t][i];
                        let silu = g / (1.0 + (-g).exp());
                        st.bgate[t][i] = silu * st.bup[t][i];
                    }
                    quantize_row_q8_0(&st.bgate[t], &mut st.bxq[t]);
                }

                {
                    let xs_f: Vec<&[f32]> =
                        st.bgate[..chunk_len].iter().map(|v| v.as_slice()).collect();
                    let mut outs_d: Vec<&mut [f32]> = st.bxb2[..chunk_len]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    matvec_batch(
                        self.tensor_slice(&layer.w_down),
                        dim,
                        ffn_dim,
                        layer.w_down.ty,
                        &xs_f,
                        &st.bxq[..chunk_len],
                        &mut outs_d,
                    );
                }

                for t in 0..chunk_len {
                    for i in 0..dim {
                        st.bx[t][i] += st.bxb2[t][i];
                    }
                }
            }

            for t in 0..chunk_len {
                self.rms_norm(&mut st.bxb[t], &st.bx[t], &self.output_norm);
                quantize_row_q8_0(&st.bxb[t], &mut st.bxq[t]);
            }
            {
                let xs_f: Vec<&[f32]> =
                    st.bxb[..chunk_len].iter().map(|v| v.as_slice()).collect();
                let mut outs_l: Vec<&mut [f32]> = st.blogits[..chunk_len]
                    .iter_mut()
                    .map(|v| v.as_mut_slice())
                    .collect();
                matvec_batch(
                    self.tensor_slice(head_weight),
                    self.cfg.vocab_size,
                    dim,
                    head_weight.ty,
                    &xs_f,
                    &st.bxq[..chunk_len],
                    &mut outs_l,
                );
            }
            for (t, logits) in st.blogits.iter().enumerate().take(chunk_len) {
                let u = offset + t;
                if unique_next_tokens[u].is_empty() {
                    continue;
                }
                let lse = Self::log_sum_exp(logits);
                for (e_idx, &next_tok) in unique_next_tokens[u].iter().enumerate() {
                    edge_lps[u][e_idx] = Self::log_prob_from_lse(logits, lse, next_tok);
                }
            }
            offset += chunk_len;
        }

        for (c_idx, &steps) in cand_steps.iter().enumerate() {
            if steps == 0 {
                continue;
            }
            let mut log_prob = init_lp[c_idx];
            for &(bfs_idx, e_idx) in &cand_edge_refs[c_idx] {
                log_prob += edge_lps[bfs_idx][e_idx];
            }
            out[c_idx] = if normalize_len {
                let len_norm = ((5.0 + steps as f32) / 6.0).powf(0.6);
                log_prob / len_norm
            } else {
                log_prob
            };
        }
        for (e_idx, div_pos, bfs_idx, ext_e_idx, base_e_idx) in extra_bfs_refs {
            let d = edge_lps[bfs_idx][ext_e_idx] - edge_lps[bfs_idx][base_e_idx];
            extra_deltas[e_idx] = Some((div_pos, d));
        }
        (out, extra_deltas)
    }

    #[cfg(test)]
    pub(crate) fn score_batch_shared_prefix_naive_for_test(
        &self,
        prefix_tokens: &[u32],
        candidates_tokens: &[Vec<u32>],
        st: &mut ScratchAndKv,
        normalize_len: bool,
    ) -> Vec<f32> {
        let mut out = vec![f32::NEG_INFINITY; candidates_tokens.len()];
        if prefix_tokens.is_empty() || prefix_tokens.len() >= self.cfg.max_seq_len {
            return out;
        }
        let p_len = prefix_tokens.len();
        self.prefill_prefix(prefix_tokens, true, st);

        for (c_idx, c_toks) in candidates_tokens.iter().enumerate() {
            if c_toks.is_empty() {
                continue;
            }
            let max_steps = (self.cfg.max_seq_len - p_len).min(c_toks.len());
            if max_steps == 0 {
                continue;
            }
            let mut log_prob = Self::log_prob_of_token(&st.prefix_logits, c_toks[0]);
            for step in 0..max_steps.saturating_sub(1) {
                let pos = p_len + step;
                self.forward_token(c_toks[step], pos, true, st);
                log_prob += Self::log_prob_of_token(&st.logits, c_toks[step + 1]);
            }
            out[c_idx] = if normalize_len {
                let len_norm = ((5.0 + max_steps as f32) / 6.0).powf(0.6);
                log_prob / len_norm
            } else {
                log_prob
            };
        }
        out
    }

    pub fn score_batch_shared_prefix(
        &self,
        prefix_tokens: &[u32],
        candidates_tokens: &[Vec<u32>],
        st: &mut ScratchAndKv,
    ) -> Vec<f32> {
        self.score_batch_shared_prefix_impl(prefix_tokens, candidates_tokens, st, true)
    }

    pub fn score_batch_shared_prefix_raw(
        &self,
        prefix_tokens: &[u32],
        candidates_tokens: &[Vec<u32>],
        st: &mut ScratchAndKv,
    ) -> Vec<f32> {
        self.score_batch_shared_prefix_impl(prefix_tokens, candidates_tokens, st, false)
    }

    pub fn score_batch_shared_prefix_raw_with_prefilter(
        &self,
        prefix_tokens: &[u32],
        candidates_tokens: &[Vec<u32>],
        extras_tokens: &[Vec<u32>],
        st: &mut ScratchAndKv,
    ) -> (Vec<f32>, Vec<Option<(usize, f32)>>) {
        self.score_batch_shared_prefix_impl_ext(
            prefix_tokens,
            candidates_tokens,
            Some(extras_tokens),
            st,
            false,
        )
    }

    fn special_token_ids(&self) -> (u32, u32) {
        let bos_id = self
            .gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize())
            .map(|v| v as u32)
            .unwrap_or(1);
        let unk_id = self
            .gguf
            .metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(|v| v.as_usize())
            .map(|v| v as u32)
            .unwrap_or(0);
        (bos_id, unk_id)
    }

    fn top_k_log_probs(
        logits: &[f32],
        vocab_size: usize,
        bos_id: u32,
        unk_id: u32,
        eos_id: u32,
        k: usize,
    ) -> Vec<(u32, f32)> {
        if k == 0 || vocab_size == 0 || logits.is_empty() {
            return Vec::new();
        }
        let n = vocab_size.min(logits.len());
        let mut max_l = f32::NEG_INFINITY;
        for &l in &logits[..n] {
            if l.is_finite() && l > max_l {
                max_l = l;
            }
        }
        if !max_l.is_finite() {
            return Vec::new();
        }

        let mut sum_exp = 0.0f64;
        let mut top: Vec<(u32, f32)> = Vec::with_capacity(k + 1);
        for (idx, &l) in logits[..n].iter().enumerate() {
            if !l.is_finite() {
                continue;
            }
            sum_exp += ((l - max_l) as f64).exp();
            let id = idx as u32;
            if id != eos_id && (id == bos_id || id == unk_id) {
                continue;
            }
            if top.len() < k || l > top.last().map(|x| x.1).unwrap_or(f32::NEG_INFINITY) {
                let pos = top
                    .binary_search_by(|probe| l.total_cmp(&probe.1))
                    .unwrap_or_else(|e| e);
                top.insert(pos, (id, l));
                if top.len() > k {
                    top.pop();
                }
            }
        }
        let log_norm = max_l + (sum_exp.ln() as f32);
        if !log_norm.is_finite() {
            return Vec::new();
        }
        top.into_iter()
            .filter_map(|(id, l)| {
                let lp = l - log_norm;
                if lp.is_finite() {
                    Some((id, lp))
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn generate_greedy(
        &self,
        prompt_tokens: &[u32],
        eos_id: u32,
        max_new_tokens: usize,
        st: &mut ScratchAndKv,
    ) -> Vec<u32> {
        let p_len = prompt_tokens.len();
        if p_len == 0 || p_len >= self.cfg.max_seq_len || max_new_tokens == 0 {
            return Vec::new();
        }
        let (bos_id, unk_id) = self.special_token_ids();
        self.prefill_prefix(prompt_tokens, true, st);

        let n = self.cfg.vocab_size.min(st.logits.len());
        let mut out = Vec::with_capacity(max_new_tokens.min(self.cfg.max_seq_len - p_len));
        for step in 0..max_new_tokens {
            let pos = p_len + step;
            if pos >= self.cfg.max_seq_len {
                break;
            }
            let mut best_id = None;
            let mut best_logit = f32::NEG_INFINITY;
            for (idx, &logit) in st.logits[..n].iter().enumerate() {
                let id = idx as u32;
                if id != eos_id && (id == bos_id || id == unk_id) {
                    continue;
                }
                if logit.is_finite() && logit > best_logit {
                    best_logit = logit;
                    best_id = Some(id);
                }
            }
            let Some(next_tok) = best_id else {
                break;
            };
            if next_tok == eos_id {
                break;
            }
            out.push(next_tok);
            if step + 1 < max_new_tokens && pos + 1 < self.cfg.max_seq_len {
                self.forward_token(next_tok, pos, true, st);
            }
        }
        out
    }

    pub fn generate_beam(
        &self,
        prompt_tokens: &[u32],
        eos_id: u32,
        max_new_tokens: usize,
        beam_width: usize,
        st: &mut ScratchAndKv,
    ) -> Vec<(Vec<u32>, f32)> {
        let p_len = prompt_tokens.len();
        if p_len == 0 || p_len >= self.cfg.max_seq_len || max_new_tokens == 0 {
            return Vec::new();
        }
        let width = beam_width.clamp(1, 4);
        let (bos_id, unk_id) = self.special_token_ids();
        let kv_dim = self.cfg.n_kv_heads * self.cfg.head_dim;
        self.prefill_prefix(prompt_tokens, true, st);

        struct BeamState {
            tokens: Vec<u32>,
            raw_score: f32,
            scratch: ScratchAndKv,
        }

        let mut finished: Vec<(Vec<u32>, f32)> = Vec::new(); // (tokens, raw_score)
        let mut beams: Vec<BeamState> = Vec::new();

        // Step 0 expands directly from the shared prefilled prefix state.
        let top0 = Self::top_k_log_probs(
            &st.logits,
            self.cfg.vocab_size,
            bos_id,
            unk_id,
            eos_id,
            width * 2,
        );
        for (tok, lp) in top0 {
            if tok == eos_id {
                continue;
            }
            if beams.len() < width {
                let mut sc = st.clone_up_to(p_len, kv_dim);
                if max_new_tokens > 1 && p_len + 1 < self.cfg.max_seq_len {
                    self.forward_token(tok, p_len, true, &mut sc);
                }
                beams.push(BeamState {
                    tokens: vec![tok],
                    raw_score: lp,
                    scratch: sc,
                });
            }
        }

        for step in 1..max_new_tokens {
            let pos = p_len + step;
            if pos >= self.cfg.max_seq_len || beams.is_empty() {
                break;
            }

            let mut cands: Vec<(usize, u32, f32)> = Vec::with_capacity(beams.len() * width * 2);
            for (b_idx, beam) in beams.iter().enumerate() {
                let top = Self::top_k_log_probs(
                    &beam.scratch.logits,
                    self.cfg.vocab_size,
                    bos_id,
                    unk_id,
                    eos_id,
                    width * 2,
                );
                for (tok, lp) in top {
                    cands.push((b_idx, tok, beam.raw_score + lp));
                }
            }
            if cands.is_empty() {
                break;
            }
            cands.sort_by(|a, b| b.2.total_cmp(&a.2));

            let mut survivors: Vec<(usize, u32, f32)> = Vec::with_capacity(width);
            for &(b_idx, tok, total_raw) in cands.iter().take(width * 2) {
                if tok == eos_id {
                    let seq = beams[b_idx].tokens.clone();
                    finished.push((seq, total_raw));
                } else if survivors.len() < width {
                    survivors.push((b_idx, tok, total_raw));
                }
            }

            if survivors.is_empty() {
                beams.clear();
                break;
            }

            let mut ref_counts = vec![0usize; beams.len()];
            for &(b_idx, _, _) in &survivors {
                ref_counts[b_idx] += 1;
            }
            let mut old_beams: Vec<Option<BeamState>> = beams.into_iter().map(Some).collect();
            let mut next_beams: Vec<BeamState> = Vec::with_capacity(survivors.len());
            let need_forward = step + 1 < max_new_tokens && pos + 1 < self.cfg.max_seq_len;

            for (b_idx, tok, total_raw) in survivors {
                ref_counts[b_idx] -= 1;
                let (mut next_tokens, mut next_scratch) = if ref_counts[b_idx] == 0 {
                    let ob = old_beams[b_idx].take().unwrap();
                    (ob.tokens, ob.scratch)
                } else {
                    let ob = old_beams[b_idx].as_ref().unwrap();
                    (ob.tokens.clone(), ob.scratch.clone_up_to(pos, kv_dim))
                };
                next_tokens.push(tok);
                if need_forward {
                    self.forward_token(tok, pos, true, &mut next_scratch);
                }
                next_beams.push(BeamState {
                    tokens: next_tokens,
                    raw_score: total_raw,
                    scratch: next_scratch,
                });
            }
            beams = next_beams;

            if finished.len() >= width * 2 {
                break;
            }
            if finished.len() >= width {
                let mut best_finished_raw = f32::NEG_INFINITY;
                for &(_, raw) in &finished {
                    if raw > best_finished_raw {
                        best_finished_raw = raw;
                    }
                }
                if beams[0].raw_score < best_finished_raw - 3.0 {
                    break;
                }
            }
        }

        if finished.is_empty() {
            for beam in beams {
                if !beam.tokens.is_empty() {
                    finished.push((beam.tokens, beam.raw_score));
                }
            }
        }

        finished.sort_by(|a, b| b.1.total_cmp(&a.1));
        finished.truncate(width);
        finished
    }
}
