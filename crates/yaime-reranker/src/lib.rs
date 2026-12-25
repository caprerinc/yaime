#![allow(unknown_lints)]
#![allow(clippy::manual_is_multiple_of, clippy::chunks_exact_to_as_chunks)]

pub mod gguf;
pub mod model;
pub mod quant;
pub mod tokenizer;

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex};

use crate::gguf::GgufFile;
use crate::model::{LlamaModel, ScratchAndKv};
use crate::tokenizer::UnigramTokenizer;

pub use crate::model::TrieTelemetry;
pub use crate::tokenizer::RerankStyle;

const MAX_CACHE_ENTRIES: usize = 512;
const MAX_LEFT_CONTEXT_CHARS: usize = 64;
const MAX_CONVERT_LEFT_CONTEXT_CHARS: usize = 48;
const MAX_RIGHT_CONTEXT_CHARS: usize = 24;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelTask {
    CausalReranker,
    KanaToKanji,
}

#[derive(Debug, Clone)]
pub struct RerankerInfo {
    pub model_name: String,
    pub model_path: String,
    pub quant_type: String,
    pub vocab_size: usize,
    pub layers: usize,
    pub ready: bool,
    pub task: ModelTask,
    pub lang: String,
    pub reading_charset: Option<String>,
    pub fusion_beta: Option<f32>,
    pub fusion_skip_margin: Option<f32>,
    pub hist_trained: bool,
    pub hist_max_tokens: usize,
    pub hist_format_version: u32,
}

#[derive(Hash, Eq, PartialEq, Clone)]
struct CacheKey {
    style: RerankStyle,
    left: String,
    right: String,
    candidates: Vec<String>,
}

#[derive(Hash, Eq, PartialEq, Clone)]
struct ConvertCacheKey {
    left: String,
    reading: String,
    beam_width: usize,
    hist_hash: u64,
}

#[derive(Hash, Eq, PartialEq, Clone)]
struct ConvertScoreCacheKey {
    left: String,
    reading: String,
    candidates: Vec<String>,
    hist_hash: u64,
}

#[derive(Hash, Eq, PartialEq, Clone)]
struct LmScoreCacheKey {
    left: String,
    candidates: Vec<String>,
    hist_hash: u64,
}

struct RerankerState {
    scratch: ScratchAndKv,
    lm_scratch: ScratchAndKv,
    prefix_buf: Vec<u32>,
    cand_bufs: Vec<Vec<u32>>,
    extra_bufs: Vec<Vec<u32>>,
    cache_order: VecDeque<CacheKey>,
    cache: HashMap<CacheKey, Vec<f32>>,
    convert_cache_order: VecDeque<ConvertCacheKey>,
    convert_cache: HashMap<ConvertCacheKey, Vec<String>>,
    convert_score_cache_order: VecDeque<ConvertScoreCacheKey>,
    convert_score_cache: HashMap<ConvertScoreCacheKey, Vec<f32>>,
    lm_score_cache_order: VecDeque<LmScoreCacheKey>,
    lm_score_cache: HashMap<LmScoreCacheKey, Vec<f32>>,
}

pub struct NeuralReranker {
    model: Arc<LlamaModel>,
    tokenizer: UnigramTokenizer,
    info: RerankerInfo,
    ctx_token_id: Option<u32>,
    read_token_id: Option<u32>,
    out_token_id: Option<u32>,
    hist_token_id: Option<u32>,
    sep_token_id: Option<u32>,
    corr_sep_token_id: Option<u32>,
    state: Mutex<RerankerState>,
}

fn hash_history(frags: &[&str]) -> u64 {
    if frags.is_empty() {
        return 0;
    }
    let mut h: u64 = 0xcbf29ce484222325;
    for f in frags {
        let bytes = f.as_bytes();
        for &b in &(bytes.len() as u32).to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x100000001b3);
        }
    }
    if h == 0 { 1 } else { h }
}

fn tail_chars(s: &str, max_chars: usize) -> &str {
    let count = s.chars().count();
    if count <= max_chars {
        return s;
    }
    let skip = count - max_chars;
    let idx = s
        .char_indices()
        .nth(skip)
        .map(|(i, _)| i)
        .unwrap_or(0);
    &s[idx..]
}

fn head_chars(s: &str, max_chars: usize) -> &str {
    if let Some((idx, _)) = s.char_indices().nth(max_chars) {
        &s[..idx]
    } else {
        s
    }
}

fn strip_control_strings(raw: &str) -> String {
    let mut s = raw
        .replace("<s>", "")
        .replace("</s>", "")
        .replace("<unk>", "");
    // Strip <Y_...> and <|...|> control markers cleanly.
    loop {
        let mut removed = false;
        if let Some(start) = s.find("<Y_") {
            if let Some(rel_end) = s[start..].find('>') {
                let inner = &s[start + 3..start + rel_end];
                if !inner.is_empty()
                    && inner
                        .chars()
                        .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit() || c == '_')
                {
                    s.replace_range(start..=start + rel_end, "");
                    removed = true;
                }
            }
        }
        if !removed {
            if let Some(start) = s.find("<|") {
                if let Some(rel_end) = s[start..].find("|>") {
                    if rel_end <= 64 {
                        s.replace_range(start..=start + rel_end + 1, "");
                        removed = true;
                    }
                }
            }
        }
        if !removed {
            break;
        }
    }
    s.trim().to_string()
}

fn is_safe_conversion_output(reading: &str, output: &str) -> bool {
    if output.is_empty() {
        return false;
    }
    for c in output.chars() {
        if c.is_control()
            || ('\u{200B}'..='\u{200F}').contains(&c)
            || ('\u{202A}'..='\u{202E}').contains(&c)
            || ('\u{2066}'..='\u{2069}').contains(&c)
            || c == '\u{FEFF}'
        {
            return false;
        }
    }
    let lower = output.to_ascii_lowercase();
    if ["http://", "https://", "file://", "javascript:", "data:"]
        .iter()
        .any(|scheme| lower.contains(scheme))
    {
        return false;
    }

    let r_len = reading.chars().count();
    let out_len = output.chars().count();
    let min_len = (r_len / 4).max(1);
    let max_len = r_len * 5 / 2 + 4;
    if out_len < min_len || out_len > max_len {
        return false;
    }

    let reading_has_parens = reading
        .chars()
        .any(|c| matches!(c, '(' | ')' | '（' | '）'));
    if !reading_has_parens
        && output
            .chars()
            .any(|c| matches!(c, '(' | ')' | '（' | '）'))
    {
        return false;
    }

    let reading_has_ascii_alnum = reading.chars().any(|c| c.is_ascii_alphanumeric());
    if !reading_has_ascii_alnum {
        if !reading.contains(' ') && output.contains(' ') {
            return false;
        }
        if output.is_ascii() && output.chars().any(|c| c.is_ascii_alphanumeric()) {
            return false;
        }
        let mut ascii_run = 0usize;
        for c in output.chars() {
            if c.is_ascii_alphanumeric() {
                ascii_run += 1;
                if ascii_run > 6 {
                    return false;
                }
            } else {
                ascii_run = 0;
            }
        }
    }

    true
}

impl NeuralReranker {
    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        let gguf = GgufFile::open(path)?;
        let tokenizer = UnigramTokenizer::from_gguf(&gguf)?;
        let task = match gguf
            .metadata
            .get("yaime.task")
            .and_then(|v| v.as_str())
        {
            Some("kana2kanji") => ModelTask::KanaToKanji,
            _ => ModelTask::CausalReranker,
        };
        let ctx_tok_name = gguf
            .metadata
            .get("yaime.ctx_token")
            .and_then(|v| v.as_str())
            .unwrap_or("<Y_CTX>");
        let read_tok_name = gguf
            .metadata
            .get("yaime.read_token")
            .and_then(|v| v.as_str())
            .unwrap_or("<Y_READ>");
        let out_tok_name = gguf
            .metadata
            .get("yaime.out_token")
            .and_then(|v| v.as_str())
            .unwrap_or("<Y_OUT>");

        let ctx_token_id = (!ctx_tok_name.is_empty())
            .then(|| tokenizer.token_id(ctx_tok_name))
            .flatten();
        let read_token_id = (!read_tok_name.is_empty())
            .then(|| tokenizer.token_id(read_tok_name))
            .flatten();
        let out_token_id = (!out_tok_name.is_empty())
            .then(|| tokenizer.token_id(out_tok_name))
            .flatten();
        let hist_tok_name = gguf
            .metadata
            .get("yaime.hist_token")
            .and_then(|v| v.as_str())
            .unwrap_or("<Y_HIST>");
        let sep_tok_name = gguf
            .metadata
            .get("yaime.sep_token")
            .and_then(|v| v.as_str())
            .unwrap_or("<Y_SEP>");
        let corr_sep_tok_name = gguf
            .metadata
            .get("yaime.corr_sep_token")
            .and_then(|v| v.as_str())
            .unwrap_or("<Y_SPARE_0>");
        let hist_token_id = (!hist_tok_name.is_empty())
            .then(|| tokenizer.token_id(hist_tok_name))
            .flatten();
        let sep_token_id = (!sep_tok_name.is_empty())
            .then(|| tokenizer.token_id(sep_tok_name))
            .flatten();
        let corr_sep_token_id = (!corr_sep_tok_name.is_empty())
            .then(|| tokenizer.token_id(corr_sep_tok_name))
            .flatten();
        let hist_trained = gguf
            .metadata
            .get("yaime.hist.trained")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let hist_max_tokens = gguf
            .metadata
            .get("yaime.hist.max_tokens")
            .and_then(|v| v.as_usize())
            .unwrap_or(96)
            .clamp(0, 128);
        let hist_format_version = gguf
            .metadata
            .get("yaime.hist.format_version")
            .and_then(|v| v.as_usize())
            .unwrap_or(0) as u32;

        let lang = match gguf.metadata.get("yaime.lang").and_then(|v| v.as_str()) {
            Some(l) if l != "ja" => {
                return Err(format!("unsupported yaime.lang '{}' (expected 'ja')", l));
            }
            Some(l) => l.to_string(),
            None => "ja".to_string(),
        };
        let reading_charset = match gguf
            .metadata
            .get("yaime.reading_charset")
            .and_then(|v| v.as_str())
        {
            Some(c) if c != "hiragana" => {
                return Err(format!(
                    "unsupported yaime.reading_charset '{}' (expected 'hiragana')",
                    c
                ));
            }
            Some(c) => Some(c.to_string()),
            None => None,
        };
        if task == ModelTask::KanaToKanji
            && tokenizer.is_char_kana_mode()
            && !tokenizer.has_char_kana_tokens()
        {
            return Err(
                "char_kana model is missing <Y_KANA_*> tokens in tokenizer vocabulary".to_string(),
            );
        }

        let fusion_beta = gguf
            .metadata
            .get("yaime.fusion.beta")
            .and_then(|v| v.as_f32())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 2.0));
        let fusion_skip_margin = gguf
            .metadata
            .get("yaime.fusion.skip_margin")
            .and_then(|v| v.as_f32())
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(0.0, 20.0));

        let model = LlamaModel::from_gguf(gguf)?;
        let scratch = ScratchAndKv::new(&model.cfg);
        let lm_scratch = ScratchAndKv::new(&model.cfg);
        let info = RerankerInfo {
            model_name: model.cfg.model_name.clone(),
            model_path: path.to_string_lossy().into_owned(),
            quant_type: model.cfg.quant_name.clone(),
            vocab_size: model.cfg.vocab_size,
            layers: model.cfg.n_layers,
            ready: true,
            task,
            lang,
            reading_charset,
            fusion_beta,
            fusion_skip_margin,
            hist_trained,
            hist_max_tokens,
            hist_format_version,
        };
        Ok(Self {
            model,
            tokenizer,
            info,
            ctx_token_id,
            read_token_id,
            out_token_id,
            hist_token_id,
            sep_token_id,
            corr_sep_token_id,
            state: Mutex::new(RerankerState {
                scratch,
                lm_scratch,
                prefix_buf: Vec::new(),
                cand_bufs: Vec::new(),
                extra_bufs: Vec::new(),
                cache_order: VecDeque::with_capacity(MAX_CACHE_ENTRIES),
                cache: HashMap::with_capacity(MAX_CACHE_ENTRIES),
                convert_cache_order: VecDeque::with_capacity(MAX_CACHE_ENTRIES),
                convert_cache: HashMap::with_capacity(MAX_CACHE_ENTRIES),
                convert_score_cache_order: VecDeque::with_capacity(MAX_CACHE_ENTRIES),
                convert_score_cache: HashMap::with_capacity(MAX_CACHE_ENTRIES),
                lm_score_cache_order: VecDeque::with_capacity(MAX_CACHE_ENTRIES),
                lm_score_cache: HashMap::with_capacity(MAX_CACHE_ENTRIES),
            }),
        })
    }

    pub fn info(&self) -> RerankerInfo {
        self.info.clone()
    }

    pub fn trie_telemetry(&self) -> TrieTelemetry {
        self.model.trie_telemetry()
    }

    pub fn reset_trie_telemetry(&self) {
        self.model.reset_trie_telemetry();
    }

    pub fn is_kana_to_kanji(&self) -> bool {
        self.info.task == ModelTask::KanaToKanji
    }

    pub fn tokenizer(&self) -> &UnigramTokenizer {
        &self.tokenizer
    }

    pub fn supports_history(&self) -> bool {
        self.info.hist_trained && self.hist_token_id.is_some() && self.info.hist_max_tokens >= 2
    }

    /// Encodes `<Y_HIST>item1<Y_SEP>item2...` matching Python `train_converter.encode_hist_tokens`
    /// exactly: corrections (`reading<Y_SPARE_0>surface`) are prioritized newest-first, then the
    /// remaining budget is filled with document fragments newest-first.
    pub fn encode_hist_tokens(
        &self,
        frags: &[&str],
        corrs: &[(&str, &str)],
        max_hist_tokens: usize,
    ) -> Vec<u32> {
        if (frags.is_empty() && corrs.is_empty()) || max_hist_tokens <= 1 {
            return Vec::new();
        }
        let Some(hist_id) = self.hist_token_id else {
            return Vec::new();
        };
        if hist_id == self.tokenizer.unk_id {
            return Vec::new();
        }
        let lead_sp = !self.tokenizer.is_dummy_prefix_disabled();

        let mut frag_items: Vec<Vec<u32>> = Vec::with_capacity(frags.len());
        for frag in frags {
            let s = frag.trim();
            if s.is_empty() {
                continue;
            }
            let ids = self.tokenizer.encode(s, lead_sp);
            if !ids.is_empty() {
                frag_items.push(ids);
            }
        }

        let mut corr_items: Vec<Vec<u32>> = Vec::with_capacity(corrs.len());
        if let Some(corr_id) = self.corr_sep_token_id {
            if corr_id != self.tokenizer.unk_id {
                for &(r_raw, s_raw) in corrs {
                    let r = r_raw.trim();
                    let s = s_raw.trim();
                    if r.is_empty() || s.is_empty() {
                        continue;
                    }
                    let r_ids = if let Some(k_ids) = self.tokenizer.encode_char_kana(r) {
                        k_ids
                    } else {
                        self.tokenizer.encode(r, lead_sp)
                    };
                    let s_ids = self.tokenizer.encode(s, lead_sp);
                    if !r_ids.is_empty() && !s_ids.is_empty() {
                        let mut item = Vec::with_capacity(r_ids.len() + 1 + s_ids.len());
                        item.extend(r_ids);
                        item.push(corr_id);
                        item.extend(s_ids);
                        corr_items.push(item);
                    }
                }
            }
        }

        if frag_items.is_empty() && corr_items.is_empty() {
            return Vec::new();
        }

        let budget = max_hist_tokens - 1;
        let mut kept_corr: Vec<Vec<u32>> = Vec::new();
        let mut used = 0usize;
        for item in corr_items.into_iter().rev() {
            let cost = item.len() + usize::from(!kept_corr.is_empty());
            if used + cost <= budget {
                used += cost;
                kept_corr.push(item);
            }
        }
        kept_corr.reverse();

        let mut kept_frags: Vec<Vec<u32>> = Vec::new();
        for item in frag_items.into_iter().rev() {
            let sep_cost = usize::from(!kept_frags.is_empty() || !kept_corr.is_empty());
            let cost = item.len() + sep_cost;
            if used + cost <= budget {
                used += cost;
                kept_frags.push(item);
            }
        }
        kept_frags.reverse();

        let mut ordered = kept_frags;
        ordered.extend(kept_corr);
        if ordered.is_empty() {
            return Vec::new();
        }
        let sep_opt = self.sep_token_id.filter(|&id| id != self.tokenizer.unk_id);
        let mut out = Vec::with_capacity(used + 1);
        out.push(hist_id);
        for (i, item) in ordered.into_iter().enumerate() {
            if i > 0 {
                if let Some(sep_id) = sep_opt {
                    out.push(sep_id);
                }
            }
            out.extend(item);
        }
        if out.len() <= max_hist_tokens {
            out
        } else {
            Vec::new()
        }
    }

    fn build_kana_prompt_tokens(&self, left: &str, reading: &str) -> Vec<u32> {
        self.build_kana_prompt_tokens_fitted_with_hist(left, reading, 32, &[])
    }

    #[allow(dead_code)]
    fn build_kana_prompt_tokens_fitted(
        &self,
        left: &str,
        reading: &str,
        reserve_tail: usize,
    ) -> Vec<u32> {
        self.build_kana_prompt_tokens_fitted_with_hist(left, reading, reserve_tail, &[])
    }

    fn fill_kana_prompt_tokens_fitted_with_hist(
        &self,
        left: &str,
        reading: &str,
        reserve_tail: usize,
        hist_frags: &[&str],
        out: &mut Vec<u32>,
    ) {
        out.clear();
        let norm_left = crate::tokenizer::normalize_context_text(left);
        let lead_sp = !self.tokenizer.is_dummy_prefix_disabled();
        let mut read_part = Vec::with_capacity(reading.chars().count() + 2);
        if let Some(read_id) = self.read_token_id {
            read_part.push(read_id);
        }
        if let Some(kana_ids) = self.tokenizer.encode_char_kana(reading) {
            read_part.extend(kana_ids);
        } else {
            read_part.extend(
                self.tokenizer
                    .encode(reading, lead_sp && (norm_left.is_empty() || !reading.is_empty())),
            );
        }
        if let Some(out_id) = self.out_token_id {
            read_part.push(out_id);
        }

        let mut ctx_part = Vec::new();
        if !norm_left.is_empty() {
            if let Some(ctx_id) = self.ctx_token_id {
                let ctx_ids = self.tokenizer.encode(&norm_left, lead_sp);
                let non_ctx_len = 2 + read_part.len(); // bos + ctx_id + read_part
                let budget = self
                    .model
                    .cfg
                    .max_seq_len
                    .saturating_sub(non_ctx_len.saturating_add(reserve_tail));
                if budget > 0 {
                    let start = ctx_ids.len().saturating_sub(budget);
                    ctx_part.push(ctx_id);
                    ctx_part.extend_from_slice(&ctx_ids[start..]);
                }
            }
        }
        let mut hist_part = Vec::new();
        if self.supports_history() && !hist_frags.is_empty() {
            let rem = self.model.cfg.max_seq_len.saturating_sub(
                1usize
                    .saturating_add(ctx_part.len())
                    .saturating_add(read_part.len())
                    .saturating_add(reserve_tail),
            );
            let eff_max_hist = self.info.hist_max_tokens.min(rem);
            if eff_max_hist >= 2 {
                hist_part = self.encode_hist_tokens(hist_frags, &[], eff_max_hist);
            }
        }
        out.reserve(1 + hist_part.len() + ctx_part.len() + read_part.len());
        out.push(self.tokenizer.bos_id);
        out.extend(hist_part);
        out.extend(ctx_part);
        out.extend(read_part);
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn build_kana_prompt_tokens_fitted_with_hist(
        &self,
        left: &str,
        reading: &str,
        reserve_tail: usize,
        hist_frags: &[&str],
    ) -> Vec<u32> {
        let mut out = Vec::new();
        self.fill_kana_prompt_tokens_fitted_with_hist(left, reading, reserve_tail, hist_frags, &mut out);
        out
    }

    #[allow(dead_code)]
    fn build_lm_prompt_tokens_fitted(&self, left: &str, reserve_tail: usize) -> Option<Vec<u32>> {
        self.build_lm_prompt_tokens_fitted_with_hist(left, reserve_tail, &[])
    }

    fn fill_lm_prompt_tokens_fitted_with_hist(
        &self,
        left: &str,
        reserve_tail: usize,
        hist_frags: &[&str],
        out: &mut Vec<u32>,
    ) -> bool {
        let Some(ctx_id) = self.ctx_token_id else {
            return false;
        };
        out.clear();
        let norm_left = crate::tokenizer::normalize_context_text(left);
        let lead_sp = !self.tokenizer.is_dummy_prefix_disabled();
        let mut ctx_part = Vec::with_capacity(32);
        ctx_part.push(ctx_id);
        if !norm_left.is_empty() {
            let ctx_ids = self.tokenizer.encode(&norm_left, lead_sp);
            let budget = self
                .model
                .cfg
                .max_seq_len
                .saturating_sub(2usize.saturating_add(reserve_tail));
            if budget > 0 {
                let start = ctx_ids.len().saturating_sub(budget);
                ctx_part.extend_from_slice(&ctx_ids[start..]);
            }
        }
        let mut hist_part = Vec::new();
        if self.supports_history() && !hist_frags.is_empty() {
            let rem = self.model.cfg.max_seq_len.saturating_sub(
                1usize
                    .saturating_add(ctx_part.len())
                    .saturating_add(reserve_tail),
            );
            let eff_max_hist = self.info.hist_max_tokens.min(rem);
            if eff_max_hist >= 2 {
                hist_part = self.encode_hist_tokens(hist_frags, &[], eff_max_hist);
            }
        }
        out.reserve(1 + hist_part.len() + ctx_part.len());
        out.push(self.tokenizer.bos_id);
        out.extend(hist_part);
        out.extend(ctx_part);
        true
    }

    #[cfg_attr(not(test), allow(dead_code))]
    fn build_lm_prompt_tokens_fitted_with_hist(
        &self,
        left: &str,
        reserve_tail: usize,
        hist_frags: &[&str],
    ) -> Option<Vec<u32>> {
        let mut out = Vec::new();
        self.fill_lm_prompt_tokens_fitted_with_hist(left, reserve_tail, hist_frags, &mut out)
            .then_some(out)
    }

    pub fn convert_kana(&self, left_ctx: &str, reading: &str, beam_width: usize) -> Vec<String> {
        if !self.is_kana_to_kanji() || reading.trim().is_empty() {
            return Vec::new();
        }
        let left_norm = crate::tokenizer::normalize_context_text(tail_chars(left_ctx, MAX_CONVERT_LEFT_CONTEXT_CHARS));
        let width = beam_width.clamp(1, 4);
        let key = ConvertCacheKey {
            left: left_norm.clone(),
            reading: reading.to_string(),
            beam_width: width,
            hist_hash: 0,
        };

        let Ok(mut guard) = self.state.lock() else {
            return Vec::new();
        };
        if let Some(cached) = guard.convert_cache.get(&key).cloned() {
            if let Some(pos) = guard.convert_cache_order.iter().position(|k| k == &key) {
                guard.convert_cache_order.remove(pos);
                guard.convert_cache_order.push_back(key);
            }
            return cached;
        }

        let prompt_tokens = self.build_kana_prompt_tokens(&left_norm, reading);
        if prompt_tokens.len() + 2 >= self.model.cfg.max_seq_len {
            return Vec::new();
        }

        let max_new_tokens = (reading.chars().count() * 2 + 8).min(64);
        let raw_seqs: Vec<Vec<u32>> = if width <= 1 {
            let seq = self.model.generate_greedy(
                &prompt_tokens,
                self.tokenizer.eos_id,
                max_new_tokens,
                &mut guard.scratch,
            );
            if seq.is_empty() {
                Vec::new()
            } else {
                vec![seq]
            }
        } else {
            self.model
                .generate_beam(
                    &prompt_tokens,
                    self.tokenizer.eos_id,
                    max_new_tokens,
                    width,
                    &mut guard.scratch,
                )
                .into_iter()
                .map(|(seq, _)| seq)
                .collect()
        };

        let mut out: Vec<String> = Vec::with_capacity(width);
        for seq in raw_seqs {
            let decoded = self.tokenizer.decode(&seq);
            let cleaned = strip_control_strings(&decoded);
            if is_safe_conversion_output(reading, &cleaned) && !out.contains(&cleaned) {
                out.push(cleaned);
            }
        }

        if guard.convert_cache_order.len() >= MAX_CACHE_ENTRIES {
            if let Some(old) = guard.convert_cache_order.pop_front() {
                guard.convert_cache.remove(&old);
            }
        }
        guard.convert_cache_order.push_back(key.clone());
        guard.convert_cache.insert(key, out.clone());

        out
    }

    pub fn score_candidates(
        &self,
        left_ctx: &str,
        right_ctx: &str,
        style: RerankStyle,
        candidates: &[&str],
    ) -> Option<Vec<f32>> {
        if candidates.len() < 2 {
            return None;
        }
        let left = crate::tokenizer::normalize_context_text(tail_chars(left_ctx, MAX_LEFT_CONTEXT_CHARS));
        let right = head_chars(right_ctx, MAX_RIGHT_CONTEXT_CHARS);

        let key = CacheKey {
            style,
            left: left.clone(),
            right: right.to_string(),
            candidates: candidates.iter().map(|s| (*s).to_string()).collect(),
        };

        let mut guard = self.state.lock().ok()?;
        if let Some(cached) = guard.cache.get(&key) {
            return Some(cached.clone());
        }

        let lead_sp = !self.tokenizer.is_dummy_prefix_disabled();
        let mut prefix_tokens = Vec::with_capacity(64);
        prefix_tokens.push(self.tokenizer.bos_id);
        let tag = style.prefix_tag();
        if !tag.is_empty() {
            prefix_tokens.extend(self.tokenizer.encode(tag, lead_sp));
        }
        if !left.is_empty() {
            prefix_tokens.extend(self.tokenizer.encode(&left, lead_sp));
        }

        let cand_leading_sp = lead_sp && left.trim().is_empty();
        let right_tokens = if right.is_empty() {
            Vec::new()
        } else {
            self.tokenizer.encode(right, false)
        };

        let cand_tokens: Vec<Vec<u32>> = candidates
            .iter()
            .map(|c| {
                let mut t = self.tokenizer.encode(c, cand_leading_sp);
                if !right_tokens.is_empty() {
                    t.extend_from_slice(&right_tokens);
                }
                t
            })
            .collect();

        let scores = self.model.score_batch_shared_prefix_raw(
            &prefix_tokens,
            &cand_tokens,
            &mut guard.scratch,
        );

        if guard.cache_order.len() >= MAX_CACHE_ENTRIES {
            if let Some(old) = guard.cache_order.pop_front() {
                guard.cache.remove(&old);
            }
        }
        guard.cache_order.push_back(key.clone());
        guard.cache.insert(key, scores.clone());

        Some(scores)
    }

    pub fn score_kana_candidates(
        &self,
        left_ctx: &str,
        reading: &str,
        candidates: &[&str],
    ) -> Option<Vec<f32>> {
        self.score_kana_candidates_with_history(left_ctx, reading, candidates, &[])
    }

    pub fn score_kana_candidates_with_history(
        &self,
        left_ctx: &str,
        reading: &str,
        candidates: &[&str],
        hist_frags: &[&str],
    ) -> Option<Vec<f32>> {
        if !self.is_kana_to_kanji() || reading.trim().is_empty() || candidates.is_empty() {
            return None;
        }
        let left_norm =
            crate::tokenizer::normalize_context_text(tail_chars(left_ctx, MAX_CONVERT_LEFT_CONTEXT_CHARS));
        let eff_hist: &[&str] = if self.supports_history() {
            hist_frags
        } else {
            &[]
        };
        let key = ConvertScoreCacheKey {
            left: left_norm.clone(),
            reading: reading.to_string(),
            candidates: candidates.iter().map(|s| (*s).to_string()).collect(),
            hist_hash: hash_history(eff_hist),
        };

        let mut guard = self.state.lock().ok()?;
        if let Some(cached) = guard.convert_score_cache.get(&key).cloned() {
            if let Some(pos) = guard
                .convert_score_cache_order
                .iter()
                .position(|k| k == &key)
            {
                guard.convert_score_cache_order.remove(pos);
                guard.convert_score_cache_order.push_back(key);
            }
            return Some(cached);
        }

        let lead_sp = !self.tokenizer.is_dummy_prefix_disabled();
        let st = &mut *guard;
        if st.cand_bufs.len() < candidates.len() {
            st.cand_bufs.resize_with(candidates.len(), Vec::new);
        }
        for (i, c) in candidates.iter().enumerate() {
            let buf = &mut st.cand_bufs[i];
            buf.clear();
            buf.extend(self.tokenizer.encode(c, lead_sp));
            buf.push(self.tokenizer.eos_id);
        }
        let cand_tokens = &st.cand_bufs[..candidates.len()];
        let max_cand_len = cand_tokens.iter().map(|t| t.len()).max().unwrap_or(2);
        self.fill_kana_prompt_tokens_fitted_with_hist(
            &left_norm,
            reading,
            max_cand_len.max(2),
            eff_hist,
            &mut st.prefix_buf,
        );
        if st.prefix_buf.len() + 2 >= self.model.cfg.max_seq_len {
            return None;
        }

        let scores = self.model.score_batch_shared_prefix_raw(
            &st.prefix_buf,
            cand_tokens,
            &mut st.scratch,
        );
        if scores.iter().all(|s| !s.is_finite()) {
            return None;
        }

        if guard.convert_score_cache_order.len() >= MAX_CACHE_ENTRIES {
            if let Some(old) = guard.convert_score_cache_order.pop_front() {
                guard.convert_score_cache.remove(&old);
            }
        }
        guard.convert_score_cache_order.push_back(key.clone());
        guard.convert_score_cache.insert(key, scores.clone());

        Some(scores)
    }

    /// Scores `candidates` under the K2K slot (without mutating `convert_score_cache`) and,
    /// in the same Pass-1 trie forward pass, computes each extra candidate's exact first-divergence
    /// log-prob delta `logP(extra[pos]) - logP(base[pos])` relative to `candidates[0]`.
    #[allow(clippy::type_complexity)]
    pub fn score_kana_candidates_and_prefilter(
        &self,
        left_ctx: &str,
        reading: &str,
        candidates: &[&str],
        extras: &[&str],
    ) -> Option<(Vec<f32>, Vec<Option<(usize, f32)>>)> {
        self.score_kana_candidates_and_prefilter_with_history(
            left_ctx,
            reading,
            candidates,
            extras,
            &[],
        )
    }

    #[allow(clippy::type_complexity)]
    pub fn score_kana_candidates_and_prefilter_with_history(
        &self,
        left_ctx: &str,
        reading: &str,
        candidates: &[&str],
        extras: &[&str],
        hist_frags: &[&str],
    ) -> Option<(Vec<f32>, Vec<Option<(usize, f32)>>)> {
        if !self.is_kana_to_kanji() || reading.trim().is_empty() || candidates.is_empty() {
            return None;
        }
        let left_norm =
            crate::tokenizer::normalize_context_text(tail_chars(left_ctx, MAX_CONVERT_LEFT_CONTEXT_CHARS));
        let eff_hist: &[&str] = if self.supports_history() {
            hist_frags
        } else {
            &[]
        };
        let mut guard = self.state.lock().ok()?;
        let lead_sp = !self.tokenizer.is_dummy_prefix_disabled();
        let st = &mut *guard;
        if st.cand_bufs.len() < candidates.len() {
            st.cand_bufs.resize_with(candidates.len(), Vec::new);
        }
        for (i, c) in candidates.iter().enumerate() {
            let buf = &mut st.cand_bufs[i];
            buf.clear();
            buf.extend(self.tokenizer.encode(c, lead_sp));
            buf.push(self.tokenizer.eos_id);
        }
        if st.extra_bufs.len() < extras.len() {
            st.extra_bufs.resize_with(extras.len(), Vec::new);
        }
        for (i, c) in extras.iter().enumerate() {
            let buf = &mut st.extra_bufs[i];
            buf.clear();
            buf.extend(self.tokenizer.encode(c, lead_sp));
            buf.push(self.tokenizer.eos_id);
        }
        let cand_tokens = &st.cand_bufs[..candidates.len()];
        let extra_tokens = &st.extra_bufs[..extras.len()];
        let max_cand_len = cand_tokens.iter().map(|t| t.len()).max().unwrap_or(2);
        self.fill_kana_prompt_tokens_fitted_with_hist(
            &left_norm,
            reading,
            max_cand_len.max(2),
            eff_hist,
            &mut st.prefix_buf,
        );
        if st.prefix_buf.len() + 2 >= self.model.cfg.max_seq_len {
            return None;
        }
        let (scores, deltas) = self.model.score_batch_shared_prefix_raw_with_prefilter(
            &st.prefix_buf,
            cand_tokens,
            extra_tokens,
            &mut st.scratch,
        );
        if scores.iter().all(|s| !s.is_finite()) {
            return None;
        }
        Some((scores, deltas))
    }

    /// Scores candidates under the model's auxiliary LM slot (`<s>[<Y_HIST>...]<Y_CTX><left_ctx><candidate>`,
    /// no `<Y_READ>` and no `<EOS>`), reusing a dedicated KV cache so K2K and LM prefills never
    /// evict each other.
    pub fn score_lm_candidates(&self, left_ctx: &str, candidates: &[&str]) -> Option<Vec<f32>> {
        self.score_lm_candidates_with_history(left_ctx, candidates, &[])
    }

    pub fn score_lm_candidates_with_history(
        &self,
        left_ctx: &str,
        candidates: &[&str],
        hist_frags: &[&str],
    ) -> Option<Vec<f32>> {
        if !self.is_kana_to_kanji() || candidates.is_empty() {
            return None;
        }
        self.ctx_token_id?;
        let left_norm = crate::tokenizer::normalize_context_text(tail_chars(
            left_ctx,
            MAX_CONVERT_LEFT_CONTEXT_CHARS,
        ));
        let eff_hist: &[&str] = if self.supports_history() {
            hist_frags
        } else {
            &[]
        };
        let key = LmScoreCacheKey {
            left: left_norm.clone(),
            candidates: candidates.iter().map(|s| (*s).to_string()).collect(),
            hist_hash: hash_history(eff_hist),
        };

        let mut guard = self.state.lock().ok()?;
        if let Some(cached) = guard.lm_score_cache.get(&key).cloned() {
            if let Some(pos) = guard.lm_score_cache_order.iter().position(|k| k == &key) {
                guard.lm_score_cache_order.remove(pos);
                guard.lm_score_cache_order.push_back(key);
            }
            return Some(cached);
        }

        let lead_sp = !self.tokenizer.is_dummy_prefix_disabled();
        let st = &mut *guard;
        if st.cand_bufs.len() < candidates.len() {
            st.cand_bufs.resize_with(candidates.len(), Vec::new);
        }
        for (i, c) in candidates.iter().enumerate() {
            let buf = &mut st.cand_bufs[i];
            buf.clear();
            buf.extend(self.tokenizer.encode(c, lead_sp));
        }
        let cand_tokens = &st.cand_bufs[..candidates.len()];
        let max_cand_len = cand_tokens.iter().map(|t| t.len()).max().unwrap_or(2);
        if !self.fill_lm_prompt_tokens_fitted_with_hist(
            &left_norm,
            max_cand_len.max(2),
            eff_hist,
            &mut st.prefix_buf,
        ) {
            return None;
        }
        if st.prefix_buf.len() + 1 >= self.model.cfg.max_seq_len {
            return None;
        }

        // Reuse already-prefilled K2K KV rows for the shared `<s>[<Y_HIST>...]<Y_CTX><left_ctx>`
        // prefix (capped strictly below `prefix_buf.len()` so `prefill_prefix` still computes
        // exact logits for the final LM prefix token).
        let lm_cached = st.lm_scratch.cached_prefix_tokens();
        let lm_lcp = lm_cached
            .iter()
            .zip(st.prefix_buf.iter())
            .take_while(|(a, b)| a == b)
            .count();
        let k2k_cached = st.scratch.cached_prefix_tokens();
        let k2k_lcp = k2k_cached
            .iter()
            .zip(st.prefix_buf.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(st.prefix_buf.len().saturating_sub(1));
        if k2k_lcp > lm_lcp && k2k_lcp >= 2 {
            let kv_dim = self.model.cfg.n_kv_heads * self.model.cfg.head_dim;
            st.lm_scratch.copy_prefix_kv_from(&st.scratch, k2k_lcp, kv_dim);
        }

        let scores = self.model.score_batch_shared_prefix_raw(
            &st.prefix_buf,
            cand_tokens,
            &mut st.lm_scratch,
        );
        if scores.iter().all(|s| !s.is_finite()) {
            return None;
        }

        if guard.lm_score_cache_order.len() >= MAX_CACHE_ENTRIES {
            if let Some(old) = guard.lm_score_cache_order.pop_front() {
                guard.lm_score_cache.remove(&old);
            }
        }
        guard.lm_score_cache_order.push_back(key.clone());
        guard.lm_score_cache.insert(key, scores.clone());

        Some(scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{
        dot_q4_k_chunk_i32, dot_q4_k_chunk_i32_scalar, dot_q8_0_block_i32, f16_to_f32, matvec,
        quantize_row_q8_0, QuantizedVec,
    };

    fn f32_to_f16_approx(val: f32) -> u16 {
        let bits = val.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        let mant = (bits >> 13) & 0x03FF;
        if val == 0.0 {
            return sign;
        }
        if exp <= 0 {
            return sign;
        }
        if exp >= 31 {
            return sign | 0x7C00;
        }
        sign | ((exp as u16) << 10) | (mant as u16)
    }

    #[test]
    fn test_quant_q8_0_and_q4_k_q6_k_dequant_and_dot() {
        let mut x = vec![0.0f32; 256];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) - 128.0) * 0.01;
        }
        let mut xq = QuantizedVec::new();
        quantize_row_q8_0(&x, &mut xq);

        // Q8_0: 8 blocks of 32
        let mut q8_bytes = Vec::new();
        for b in 0..8 {
            q8_bytes.extend_from_slice(&f32_to_f16_approx(0.05).to_le_bytes());
            for j in 0..32 {
                q8_bytes.push((((b * 7 + j) % 15) as i8 - 7) as u8);
            }
        }
        let mut row_f32 = vec![0.0f32; 256];
        crate::quant::dequant_row(&q8_bytes, 0, 256, crate::gguf::GgmlType::Q8_0, &mut row_f32);
        let exact_dot: f32 = row_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        let mut q_out = vec![0.0f32; 1];
        matvec(&q8_bytes, 1, 256, crate::gguf::GgmlType::Q8_0, &x, &xq, &mut q_out);
        assert!((q_out[0] - exact_dot).abs() < 0.05, "q8 dot {} vs {}", q_out[0], exact_dot);

        // Q4_K block
        let mut q4k = vec![0u8; 144];
        q4k[0..2].copy_from_slice(&f32_to_f16_approx(0.25).to_le_bytes());
        q4k[2..4].copy_from_slice(&f32_to_f16_approx(0.1).to_le_bytes());
        for s in 0..12 {
            q4k[4 + s] = ((s * 3 + 5) & 0x3F) as u8;
        }
        for (i, slot) in q4k[16..144].iter_mut().enumerate() {
            *slot = ((i % 16) as u8) | (((15 - (i % 16)) as u8) << 4);
        }
        crate::quant::dequant_row(&q4k, 0, 256, crate::gguf::GgmlType::Q4K, &mut row_f32);
        let exact_q4k: f32 = row_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        matvec(&q4k, 1, 256, crate::gguf::GgmlType::Q4K, &x, &xq, &mut q_out);
        assert!(
            (q_out[0] - exact_q4k).abs() < exact_q4k.abs() * 0.01 + 0.1,
            "q4k dot {} vs {}",
            q_out[0],
            exact_q4k
        );

        // Q6_K block
        let mut q6k = vec![0u8; 210];
        for (i, slot) in q6k[0..128].iter_mut().enumerate() {
            *slot = ((i * 5 + 3) & 0xFF) as u8;
        }
        for i in 0..64 {
            q6k[128 + i] = ((i * 7 + 1) & 0xFF) as u8;
        }
        for i in 0..16 {
            q6k[192 + i] = ((i as i8) - 8) as u8;
        }
        q6k[208..210].copy_from_slice(&f32_to_f16_approx(0.125).to_le_bytes());
        crate::quant::dequant_row(&q6k, 0, 256, crate::gguf::GgmlType::Q6K, &mut row_f32);
        let exact_q6k: f32 = row_f32.iter().zip(x.iter()).map(|(a, b)| a * b).sum();
        matvec(&q6k, 1, 256, crate::gguf::GgmlType::Q6K, &x, &xq, &mut q_out);
        assert!(
            (q_out[0] - exact_q6k).abs() < exact_q6k.abs() * 0.01 + 0.1,
            "q6k dot {} vs {}",
            q_out[0],
            exact_q6k
        );

        assert!((f16_to_f32(f32_to_f16_approx(1.5)) - 1.5).abs() < 1e-3);

        // Overflow guard: 32 products of (-128 * -128 = 16384) sum to 524288 (> i16::MAX).
        let extrema_w = [0x80u8; 32];
        let extrema_x = [-128i8; 32];
        assert_eq!(dot_q8_0_block_i32(&extrema_w, &extrema_x), 32 * 16384);
        let mut extrema_q8 = Vec::with_capacity(34);
        extrema_q8.extend_from_slice(&f32_to_f16_approx(0.5).to_le_bytes());
        extrema_q8.extend_from_slice(&extrema_w);
        let extrema_f32 = [-128.0f32; 32];
        let extrema_xq = QuantizedVec {
            blocks_scale: vec![0.25],
            qs: extrema_x.to_vec(),
            blocks_sum: vec![-128 * 32],
        };
        let mut extrema_out = [0.0f32; 1];
        matvec(
            &extrema_q8,
            1,
            32,
            crate::gguf::GgmlType::Q8_0,
            &extrema_f32,
            &extrema_xq,
            &mut extrema_out,
        );
        let expected_extrema = 0.5f32 * 0.25f32 * ((32 * 16384) as f32);
        assert!(
            (extrema_out[0] - expected_extrema).abs() < 1e-2,
            "extrema q8 dot {} vs {}",
            extrema_out[0],
            expected_extrema
        );
    }

    #[test]
    #[ignore = "Requires downloaded GGUF models in build/models/"]
    fn test_real_nazuna_gguf_smoke_and_speed() {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let models = [
            "build/models/nazuna-xsmall-q4_k_m.gguf",
            "build/models/nazuna-xsmall-q8_0.gguf",
        ];
        let cases = [
            ("森の奥で大きな", "", &["蜘蛛", "雲"][..], "蜘蛛"),
            ("森の奥で大きな", "を見た", &["蜘蛛", "雲"][..], "蜘蛛"),
            ("空を見上げたら白い", "", &["雲", "蜘蛛"][..], "雲"),
            ("LLM の", "", &["精度", "制度"][..], "精度"),
            ("API の", "", &["仕様", "使用"][..], "仕様"),
            ("", "", &["飴を舐める", "雨を舐める"][..], "飴を舐める"),
            ("", "", &["箸で食べる", "橋で食べる"][..], "箸で食べる"),
            ("", "", &["着物を着る", "着物を切る"][..], "着物を着る"),
            ("交通費を", "", &["精算", "清算"][..], "精算"),
            ("記事の", "", &["校正", "構成"][..], "校正"),
            ("人事", "", &["異動", "移動"][..], "異動"),
            ("古代の", "", &["史料", "資料"][..], "史料"),
            ("", "", &["サーバーの設定", "サーバー乗せてい"][..], "サーバーの設定"),
            ("田中さんに", "", &["相談", "横断"][..], "相談"),
            ("", "", &["コーディングを続ける", "こー金具を続ける"][..], "コーディングを続ける"),
            ("", "", &["コンフィグレーション", "小ンフィーグレション"][..], "コンフィグレーション"),
            ("", "", &["朝ご飯を食べた", "朝ごはんを食べた"][..], "朝ご飯を食べた"),
            ("", "", &["ご確認よろしくお願いします", "互角にニョロ市区お願いします"][..], "ご確認よろしくお願いします"),
        ];

        for rel in models {
            let p = root.join(rel);
            let reranker = NeuralReranker::load_from_path(&p).expect("load model");
            let mut latencies_ms = Vec::new();
            let mut passed = 0usize;
            for (left, right, cands, expected) in cases {
                let t0 = std::time::Instant::now();
                let scores = reranker
                    .score_candidates(left, right, RerankStyle::Standard, cands)
                    .unwrap();
                latencies_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
                let best_idx = scores
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                let winner = cands[best_idx];
                if winner == expected {
                    passed += 1;
                }
                println!(
                    "[{}] left={:?} expected={} winner={} scores={:?} ({:.1} ms)",
                    rel,
                    left,
                    expected,
                    winner,
                    scores,
                    latencies_ms.last().unwrap()
                );
            }
            latencies_ms.sort_by(|a, b| a.total_cmp(b));
            let p50 = latencies_ms[latencies_ms.len() / 2];
            println!(
                "SUMMARY [{}]: {}/{} correct, p50={:.2} ms",
                rel,
                passed,
                cases.len(),
                p50
            );
        }
    }

    #[test]
    fn test_unigram_tokenizer_viterbi_and_byte_fallback() {
        let mut tokens = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
        ];
        let mut scores = vec![-100.0, -100.0, -100.0];
        let mut ttypes = vec![2, 3, 3];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{:02X}>", b));
            scores.push(-100.0);
            ttypes.push(6);
        }
        let normal = [
            ("▁", -2.0),
            ("森", -4.0),
            ("▁森", -3.0),
            ("の", -1.5),
            ("奥", -5.0),
            ("雲", -6.0),
        ];
        for (p, s) in normal {
            tokens.push(p.to_string());
            scores.push(s);
            ttypes.push(1);
        }

        let tok = UnigramTokenizer::build(&tokens, Some(&scores), Some(&ttypes), 1, 2, 0).unwrap();
        let ids_leading = tok.encode("森の奥", true);
        // Should pick ▁森, の, 奥 (3 tokens)
        assert_eq!(ids_leading.len(), 3);

        // Unknown kanji `蜘蛛` falls back to 6 UTF-8 byte tokens (<0xE8><0x9C><0x98><0xE8><0x9B><0x9B>)
        let ids_spider = tok.encode("蜘蛛", false);
        assert_eq!(ids_spider.len(), 6);
        assert_eq!(tokens[ids_spider[0] as usize], "<0xE8>");
    }

    #[test]
    fn test_gguf_rejects_bad_magic() {
        let tmp = std::env::temp_dir().join("yaime-bad-test.gguf");
        std::fs::write(&tmp, b"NOT_GGUF_DATA").unwrap();
        let err = NeuralReranker::load_from_path(&tmp).err().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(err.contains("GGUF"));
    }

    #[test]
    fn test_gguf_rejects_oversized_counts() {
        let tmp = std::env::temp_dir().join(format!("yaime-oversized-{}.gguf", std::process::id()));
        let mut bytes = Vec::with_capacity(24);
        bytes.extend_from_slice(b"GGUF");
        bytes.extend_from_slice(&3u32.to_le_bytes());
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        bytes.extend_from_slice(&1_000_000u64.to_le_bytes());
        std::fs::write(&tmp, &bytes).unwrap();
        let err = NeuralReranker::load_from_path(&tmp).err().unwrap();
        let _ = std::fs::remove_file(&tmp);
        assert!(err.contains("exceeds limit"), "unexpected err: {}", err);
    }

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn push_kv_str(buf: &mut Vec<u8>, key: &str, val: &str) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(buf, val);
    }

    fn push_kv_u32(buf: &mut Vec<u8>, key: &str, val: u32) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn push_kv_f32(buf: &mut Vec<u8>, key: &str, val: f32) {
        push_gguf_str(buf, key);
        buf.extend_from_slice(&6u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    }

    fn quantize_matrix_q8_0(rows: usize, cols: usize, data: &[f32]) -> Vec<u8> {
        assert_eq!(cols % 32, 0);
        assert_eq!(data.len(), rows * cols);
        let mut out = Vec::with_capacity(rows * (cols / 32) * 34);
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let slice = &data[r * cols + b * 32..r * cols + (b + 1) * 32];
                let amax = slice.iter().fold(0.0f32, |acc, &v| acc.max(v.abs()));
                let scale = amax / 127.0;
                let inv = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                out.extend_from_slice(&f32_to_f16_approx(scale).to_le_bytes());
                for &v in slice {
                    let q = (v * inv).round().clamp(-127.0, 127.0) as i8;
                    out.push(q as u8);
                }
            }
        }
        out
    }

    fn build_synthetic_gguf(task: Option<&str>) -> Vec<u8> {
        build_synthetic_gguf_with_lang(task, None, None)
    }

    fn build_synthetic_gguf_with_lang(
        task: Option<&str>,
        lang: Option<&str>,
        reading_charset: Option<&str>,
    ) -> Vec<u8> {
        build_synthetic_gguf_with_meta(task, lang, reading_charset, None)
    }

    fn build_synthetic_gguf_with_meta(
        task: Option<&str>,
        lang: Option<&str>,
        reading_charset: Option<&str>,
        fusion: Option<(f32, f32)>,
    ) -> Vec<u8> {
        let mut tokens = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
        ];
        let mut scores = vec![-100.0f32, -100.0, -100.0];
        let mut ttypes = vec![2i32, 3, 3];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{:02X}>", b));
            scores.push(-100.0);
            ttypes.push(6);
        }
        for sym in ["<Y_CTX>", "<Y_READ>", "<Y_OUT>"] {
            tokens.push(sym.to_string());
            scores.push(0.0);
            ttypes.push(4);
        }
        let normal = [
            ("▁", -2.0f32),
            ("▁きょう", -1.0),
            ("▁今", -2.0),
            ("日", -2.0),
            ("▁京", -2.5),
            ("都", -2.5),
            ("▁東京", -2.0),
            ("に", -1.5),
        ];
        for (p, s) in normal {
            tokens.push(p.to_string());
            scores.push(s);
            ttypes.push(1);
        }
        let vocab_size = tokens.len();
        let dim = 32usize;

        let mut emb = vec![0.0f32; vocab_size * dim];
        let set_block = |mat: &mut [f32], row: usize, blk_idx: usize, val: f32| {
            let base = row * dim + blk_idx * 8;
            for v in &mut mat[base..base + 8] {
                *v = val;
            }
        };
        set_block(&mut emb, 261, 0, 1.0); // <Y_OUT>
        set_block(&mut emb, 264, 1, 1.0); // ▁今
        set_block(&mut emb, 265, 2, 1.0); // 日
        set_block(&mut emb, 266, 3, 1.0); // ▁京
        set_block(&mut emb, 267, 2, 1.0); // 都

        let mut out_w = vec![0.0f32; vocab_size * dim];
        set_block(&mut out_w, 264, 0, 2.0); // <Y_OUT> -> ▁今
        set_block(&mut out_w, 266, 0, 1.6); // <Y_OUT> -> ▁京
        set_block(&mut out_w, 265, 1, 2.0); // ▁今 -> 日
        set_block(&mut out_w, 267, 3, 2.0); // ▁京 -> 都
        set_block(&mut out_w, 2, 2, 2.0); // 日 / 都 -> </s>

        let ones_f32: Vec<u8> = [1.0f32; 32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let zeros_q8 = quantize_matrix_q8_0(dim, dim, &vec![0.0f32; dim * dim]);

        let tensors: Vec<(&str, Vec<usize>, u32, Vec<u8>)> = vec![
            (
                "token_embd.weight",
                vec![dim, vocab_size],
                8,
                quantize_matrix_q8_0(vocab_size, dim, &emb),
            ),
            (
                "output.weight",
                vec![dim, vocab_size],
                8,
                quantize_matrix_q8_0(vocab_size, dim, &out_w),
            ),
            ("output_norm.weight", vec![dim], 0, ones_f32.clone()),
            ("blk.0.attn_norm.weight", vec![dim], 0, ones_f32.clone()),
            ("blk.0.ffn_norm.weight", vec![dim], 0, ones_f32),
            ("blk.0.attn_q.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.attn_k.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.attn_v.weight", vec![dim, dim], 8, zeros_q8.clone()),
            (
                "blk.0.attn_output.weight",
                vec![dim, dim],
                8,
                zeros_q8.clone(),
            ),
            ("blk.0.ffn_gate.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.ffn_up.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.ffn_down.weight", vec![dim, dim], 8, zeros_q8),
        ];

        let mut kv_buf = Vec::new();
        let mut n_kv = 0u64;
        push_kv_str(&mut kv_buf, "general.architecture", "llama");
        n_kv += 1;
        push_kv_str(&mut kv_buf, "general.name", "YaimeSyntheticTest");
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "general.alignment", 32);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.block_count", 1);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.embedding_length", dim as u32);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.feed_forward_length", dim as u32);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.attention.head_count", 2);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.attention.head_count_kv", 2);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.attention.key_length", 16);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.rope.dimension_count", 16);
        n_kv += 1;
        push_kv_f32(&mut kv_buf, "llama.rope.freq_base", 10000.0);
        n_kv += 1;
        push_kv_f32(&mut kv_buf, "llama.attention.layer_norm_rms_epsilon", 1e-5);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.context_length", 64);
        n_kv += 1;
        push_kv_str(&mut kv_buf, "tokenizer.ggml.model", "t5");
        n_kv += 1;

        push_gguf_str(&mut kv_buf, "tokenizer.ggml.tokens");
        kv_buf.extend_from_slice(&9u32.to_le_bytes());
        kv_buf.extend_from_slice(&8u32.to_le_bytes());
        kv_buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            push_gguf_str(&mut kv_buf, t);
        }
        n_kv += 1;

        push_gguf_str(&mut kv_buf, "tokenizer.ggml.scores");
        kv_buf.extend_from_slice(&9u32.to_le_bytes());
        kv_buf.extend_from_slice(&6u32.to_le_bytes());
        kv_buf.extend_from_slice(&(scores.len() as u64).to_le_bytes());
        for &s in &scores {
            kv_buf.extend_from_slice(&s.to_le_bytes());
        }
        n_kv += 1;

        push_gguf_str(&mut kv_buf, "tokenizer.ggml.token_type");
        kv_buf.extend_from_slice(&9u32.to_le_bytes());
        kv_buf.extend_from_slice(&5u32.to_le_bytes());
        kv_buf.extend_from_slice(&(ttypes.len() as u64).to_le_bytes());
        for &tt in &ttypes {
            kv_buf.extend_from_slice(&tt.to_le_bytes());
        }
        n_kv += 1;

        push_kv_u32(&mut kv_buf, "tokenizer.ggml.bos_token_id", 1);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", 2);
        n_kv += 1;
        push_kv_u32(&mut kv_buf, "tokenizer.ggml.unknown_token_id", 0);
        n_kv += 1;

        if let Some(task_val) = task {
            push_kv_str(&mut kv_buf, "yaime.task", task_val);
            n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.ctx_token", "<Y_CTX>");
            n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.read_token", "<Y_READ>");
            n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.out_token", "<Y_OUT>");
            n_kv += 1;
        }
        if let Some((beta, skip_margin)) = fusion {
            push_kv_f32(&mut kv_buf, "yaime.fusion.beta", beta);
            n_kv += 1;
            push_kv_f32(&mut kv_buf, "yaime.fusion.skip_margin", skip_margin);
            n_kv += 1;
        }
        if let Some(lang_val) = lang {
            push_kv_str(&mut kv_buf, "yaime.lang", lang_val);
            n_kv += 1;
        }
        if let Some(cs_val) = reading_charset {
            push_kv_str(&mut kv_buf, "yaime.reading_charset", cs_val);
            n_kv += 1;
        }

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        out.extend_from_slice(&kv_buf);

        let mut rel_off = 0usize;
        for (name, dims, ggml_ty, data) in &tensors {
            push_gguf_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&ggml_ty.to_le_bytes());
            out.extend_from_slice(&(rel_off as u64).to_le_bytes());
            let padded = data.len().div_ceil(32) * 32;
            rel_off += padded;
        }

        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, _, data) in &tensors {
            out.extend_from_slice(data);
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        out
    }

    #[test]
    fn test_tokenizer_decode_and_special_tokens() {
        let mut tokens = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
        ];
        let mut scores = vec![-100.0, -100.0, -100.0];
        let mut ttypes = vec![2, 3, 3];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{:02X}>", b));
            scores.push(-100.0);
            ttypes.push(6);
        }
        for sym in ["<Y_CTX>", "<Y_READ>", "<Y_OUT>"] {
            tokens.push(sym.to_string());
            scores.push(0.0);
            ttypes.push(4);
        }
        tokens.push("▁森".to_string());
        scores.push(-3.0);
        ttypes.push(1);
        tokens.push("の".to_string());
        scores.push(-1.5);
        ttypes.push(1);

        let tok = UnigramTokenizer::build(&tokens, Some(&scores), Some(&ttypes), 1, 2, 0).unwrap();
        let ctx_id = tok.token_id("<Y_CTX>").unwrap();
        let read_id = tok.token_id("<Y_READ>").unwrap();
        let out_id = tok.token_id("<Y_OUT>").unwrap();
        assert!(tok.is_control_or_special(0));
        assert!(tok.is_control_or_special(1));
        assert!(tok.is_control_or_special(2));
        assert!(tok.is_control_or_special(ctx_id));
        assert!(tok.is_control_or_special(read_id));
        assert!(tok.is_control_or_special(out_id));
        assert!(!tok.is_control_or_special(tok.token_id("▁森").unwrap()));

        // Multi-byte UTF-8 sequence split across <0xXX> byte tokens ("蜘蛛" = E8 9C 98 E8 9B 9B)
        let spider_bytes = tok.encode("蜘蛛", false);
        let mut ids = vec![tok.bos_id, tok.token_id("▁森").unwrap(), tok.token_id("の").unwrap()];
        ids.extend_from_slice(&spider_bytes);
        ids.push(tok.eos_id);
        assert_eq!(tok.decode(&ids), "森の蜘蛛");
        assert_eq!(tok.encode("<Y_READ>", false), vec![read_id]);
    }

    #[test]
    fn test_synthetic_kana2kanji_gguf_load_and_convert() {
        let tmp = std::env::temp_dir().join(format!("yaime-k2k-{}.gguf", std::process::id()));
        let bytes = build_synthetic_gguf(Some("kana2kanji"));
        std::fs::write(&tmp, &bytes).unwrap();
        let reranker = NeuralReranker::load_from_path(&tmp).expect("load synthetic kana2kanji");
        let _ = std::fs::remove_file(&tmp);

        assert!(reranker.is_kana_to_kanji());
        assert_eq!(reranker.info().task, ModelTask::KanaToKanji);
        assert_eq!(reranker.info().lang, "ja");
        assert!(reranker.info().reading_charset.is_none());
        assert!(reranker.convert_kana("", "   ", 2).is_empty());

        let greedy = reranker.convert_kana("東京に", "きょう", 1);
        assert_eq!(greedy, vec!["今日".to_string()]);

        let beams = reranker.convert_kana("東京に", "きょう", 2);
        assert_eq!(beams, vec!["今日".to_string(), "京都".to_string()]);

        // Repeated call hits LRU cache cleanly
        let cached = reranker.convert_kana("東京に", "きょう", 2);
        assert_eq!(cached, beams);

        let scored = reranker
            .score_kana_candidates("東京に", "きょう", &["今日", "京都"])
            .expect("score kana candidates");
        assert_eq!(scored.len(), 2);
        assert!(
            scored[0] > scored[1],
            "expected 今日 ({}) > 京都 ({})",
            scored[0],
            scored[1]
        );
    }

    #[test]
    fn test_gguf_fusion_metadata_parsing_and_clamping() {
        let pid = std::process::id();
        let p_ok = std::env::temp_dir().join(format!("yaime-fusion-ok-{}.gguf", pid));
        std::fs::write(
            &p_ok,
            build_synthetic_gguf_with_meta(Some("kana2kanji"), Some("ja"), Some("hiragana"), Some((0.75, 4.25))),
        )
        .unwrap();
        let r_ok = NeuralReranker::load_from_path(&p_ok).expect("fusion model should load");
        let _ = std::fs::remove_file(&p_ok);
        assert_eq!(r_ok.info().fusion_beta, Some(0.75));
        assert_eq!(r_ok.info().fusion_skip_margin, Some(4.25));

        let p_clamp = std::env::temp_dir().join(format!("yaime-fusion-clamp-{}.gguf", pid));
        std::fs::write(
            &p_clamp,
            build_synthetic_gguf_with_meta(Some("kana2kanji"), Some("ja"), Some("hiragana"), Some((5.0, 50.0))),
        )
        .unwrap();
        let r_clamp = NeuralReranker::load_from_path(&p_clamp).expect("clamped fusion model should load");
        let _ = std::fs::remove_file(&p_clamp);
        assert_eq!(r_clamp.info().fusion_beta, Some(2.0));
        assert_eq!(r_clamp.info().fusion_skip_margin, Some(20.0));

        let p_nan = std::env::temp_dir().join(format!("yaime-fusion-nan-{}.gguf", pid));
        std::fs::write(
            &p_nan,
            build_synthetic_gguf_with_meta(Some("kana2kanji"), Some("ja"), Some("hiragana"), Some((f32::NAN, -1.0))),
        )
        .unwrap();
        let r_nan = NeuralReranker::load_from_path(&p_nan).expect("nan fusion model should load");
        let _ = std::fs::remove_file(&p_nan);
        assert_eq!(r_nan.info().fusion_beta, None);
        assert_eq!(r_nan.info().fusion_skip_margin, Some(0.0));
    }

    #[test]
    fn test_gguf_s1_lang_metadata_validation() {
        let pid = std::process::id();
        let ja_path = std::env::temp_dir().join(format!("yaime-s1-ja-{}.gguf", pid));
        std::fs::write(
            &ja_path,
            build_synthetic_gguf_with_lang(Some("kana2kanji"), Some("ja"), Some("hiragana")),
        )
        .unwrap();
        let r = NeuralReranker::load_from_path(&ja_path).expect("ja model should load");
        let _ = std::fs::remove_file(&ja_path);
        assert_eq!(r.info().lang, "ja");
        assert_eq!(r.info().reading_charset.as_deref(), Some("hiragana"));

        // Reject unsupported reading_charset even when lang == "ja"
        let cs_bad_path = std::env::temp_dir().join(format!("yaime-s1-cs-{}.gguf", pid));
        std::fs::write(
            &cs_bad_path,
            build_synthetic_gguf_with_lang(Some("kana2kanji"), Some("ja"), Some("katakana")),
        )
        .unwrap();
        let cs_err = match NeuralReranker::load_from_path(&cs_bad_path) {
            Ok(_) => panic!("expected katakana reading_charset to be rejected"),
            Err(e) => e,
        };
        let _ = std::fs::remove_file(&cs_bad_path);
        assert!(
            cs_err.contains("unsupported yaime.reading_charset") && cs_err.contains("katakana"),
            "unexpected charset error: {}",
            cs_err
        );

        for bad in ["zh", "ko"] {
            let bad_path = std::env::temp_dir().join(format!("yaime-s1-{}-{}.gguf", bad, pid));
            std::fs::write(
                &bad_path,
                build_synthetic_gguf_with_lang(Some("kana2kanji"), Some(bad), Some("latin")),
            )
            .unwrap();
            let err = match NeuralReranker::load_from_path(&bad_path) {
                Ok(_) => panic!("expected {} model to be rejected", bad),
                Err(e) => e,
            };
            let _ = std::fs::remove_file(&bad_path);
            assert!(
                err.contains("unsupported yaime.lang") && err.contains(bad),
                "unexpected error for {}: {}",
                bad,
                err
            );
        }
    }

    #[test]
    fn test_score_lm_candidates_and_context_left_trim() {
        let tmp = std::env::temp_dir().join(format!("yaime-lm-score-{}.gguf", std::process::id()));
        std::fs::write(&tmp, build_synthetic_gguf(Some("kana2kanji"))).unwrap();
        let rr = NeuralReranker::load_from_path(&tmp).expect("load synthetic kana2kanji");
        let _ = std::fs::remove_file(&tmp);

        let left = "東京に";
        let cands = ["今日", "京都"];
        let got = rr
            .score_lm_candidates(left, &cands)
            .expect("lm scores");
        assert_eq!(got.len(), 2);
        assert!(got.iter().all(|s| s.is_finite()));

        // Verify parity against direct prefix scoring WITHOUT EOS
        let lead_sp = !rr.tokenizer.is_dummy_prefix_disabled();
        let mut prefix = vec![rr.tokenizer.bos_id, rr.ctx_token_id.unwrap()];
        prefix.extend(rr.tokenizer.encode(left, lead_sp));
        let tok_cands: Vec<Vec<u32>> = cands
            .iter()
            .map(|c| rr.tokenizer.encode(c, lead_sp))
            .collect();
        let mut st = ScratchAndKv::new(&rr.model.cfg);
        let expected = rr
            .model
            .score_batch_shared_prefix_raw(&prefix, &tok_cands, &mut st);
        for (a, b) in got.iter().zip(expected.iter()) {
            assert!((a - b).abs() < 1e-4, "lm parity mismatch: {} vs {}", a, b);
        }

        // Empty left context still uses [bos, <Y_CTX>]
        let empty_got = rr.score_lm_candidates("", &cands).expect("empty ctx lm");
        assert_eq!(empty_got.len(), 2);
        assert!(empty_got.iter().all(|s| s.is_finite()));

        // Long left context trims leftmost tokens instead of wiping the whole context
        let long_left = "東京に".repeat(40);
        let fitted = rr.build_kana_prompt_tokens_fitted(&long_left, "きょう", 8);
        assert!(fitted.contains(&rr.ctx_token_id.unwrap()));
        assert!(fitted.len() + 8 <= rr.model.cfg.max_seq_len);
    }

    #[test]
    fn test_causal_reranker_rejects_convert_kana_and_safety_filters() {
        let tmp = std::env::temp_dir().join(format!("yaime-causal-{}.gguf", std::process::id()));
        let bytes = build_synthetic_gguf(None);
        std::fs::write(&tmp, &bytes).unwrap();
        let reranker = NeuralReranker::load_from_path(&tmp).expect("load synthetic causal");
        let _ = std::fs::remove_file(&tmp);

        assert!(!reranker.is_kana_to_kanji());
        assert_eq!(reranker.info().task, ModelTask::CausalReranker);
        assert!(reranker.convert_kana("", "きょう", 2).is_empty());
        assert!(reranker
            .score_kana_candidates("", "きょう", &["今日", "京都"])
            .is_none());

        assert_eq!(strip_control_strings("<Y_OUT>今日</s>"), "今日");
        assert!(is_safe_conversion_output("きょう", "今日"));
        assert!(!is_safe_conversion_output("きょう", "https://example.com"));
        assert!(!is_safe_conversion_output("きょう", "sudo rm -rf"));
        assert!(!is_safe_conversion_output("きょう", "今日\u{202E}テスト"));
        assert!(!is_safe_conversion_output("おとこ", "男(だん)"));
        assert!(!is_safe_conversion_output("おとこ", "男（だん）"));
        assert!(!is_safe_conversion_output("やまださんい", "山田 3 位"));
        assert!(is_safe_conversion_output("APIのしよう", "API の仕様"));
    }

    #[test]
    fn test_dot_q4_k_chunk_matches_scalar() {
        let mut q = [0u8; 32];
        let mut x1 = [0i8; 32];
        let mut x2 = [0i8; 32];
        for i in 0..32 {
            q[i] = ((i * 7 + 3) % 16) as u8 | ((((i * 11 + 5) % 16) as u8) << 4);
            x1[i] = (((i * 29 + 17) % 255) as i16 - 128) as i8;
            x2[i] = (((i * 43 + 9) % 255) as i16 - 128) as i8;
        }
        assert_eq!(
            dot_q4_k_chunk_i32(&q, &x1, &x2),
            dot_q4_k_chunk_i32_scalar(&q, &x1, &x2)
        );

        // Worst-case extrema: nibbles = 15, x = -128 and +127
        let max_q = [0xFFu8; 32];
        let min_x = [-128i8; 32];
        let max_x = [127i8; 32];
        assert_eq!(
            dot_q4_k_chunk_i32(&max_q, &min_x, &max_x),
            dot_q4_k_chunk_i32_scalar(&max_q, &min_x, &max_x)
        );
        assert_eq!(
            dot_q4_k_chunk_i32(&max_q, &min_x, &max_x),
            (15 * -128 * 32, -128 * 32, 15 * 127 * 32, 127 * 32)
        );
    }

    #[test]
    fn test_matvec_parallel_matches_single_thread() {
        let rows = 513usize; // odd row count exercises uneven chunk splits across workers
        let cols = 512usize;
        let mut x = vec![0.0f32; cols];
        for (i, v) in x.iter_mut().enumerate() {
            *v = ((i as f32) * 0.137).sin() * 1.5;
        }
        let mut xq = QuantizedVec::new();
        quantize_row_q8_0(&x, &mut xq);

        // 1. Q8_0 parallel vs single-row scalar reference
        let mut q8_data = vec![0u8; rows * (cols / 32) * 34];
        for r in 0..rows {
            for b in 0..(cols / 32) {
                let off = (r * (cols / 32) + b) * 34;
                let scale = 0.02 + ((r + b) % 7) as f32 * 0.01;
                q8_data[off..off + 2].copy_from_slice(&f32_to_f16_approx(scale).to_le_bytes());
                for j in 0..32 {
                    q8_data[off + 2 + j] = ((((r * 13 + b * 7 + j * 5) % 251) as i16) - 125) as i8 as u8;
                }
            }
        }
        let mut out_q8 = vec![0.0f32; rows];
        matvec(&q8_data, rows, cols, crate::gguf::GgmlType::Q8_0, &x, &xq, &mut out_q8);
        let q8_row_bytes = (cols / 32) * 34;
        for r in 0..rows {
            let mut single = [0.0f32; 1];
            matvec(
                &q8_data[r * q8_row_bytes..(r + 1) * q8_row_bytes],
                1,
                cols,
                crate::gguf::GgmlType::Q8_0,
                &x,
                &xq,
                &mut single,
            );
            assert!(
                (out_q8[r] - single[0]).abs() < 1e-6,
                "Q8_0 parallel mismatch at row {}: {} vs {}",
                r,
                out_q8[r],
                single[0]
            );
        }

        // 2. Q4_K parallel vs single-row reference
        let mut q4k_data = vec![0u8; rows * (cols / 256) * 144];
        for r in 0..rows {
            for b in 0..(cols / 256) {
                let off = (r * (cols / 256) + b) * 144;
                q4k_data[off..off + 2].copy_from_slice(&f32_to_f16_approx(0.08).to_le_bytes());
                q4k_data[off + 2..off + 4].copy_from_slice(&f32_to_f16_approx(0.03).to_le_bytes());
                for s in 0..12 {
                    q4k_data[off + 4 + s] = ((r + b + s * 5) & 0x3F) as u8;
                }
                for i in 0..128 {
                    let lo = ((r * 3 + i * 7) % 16) as u8;
                    let hi = ((r * 5 + i * 11) % 16) as u8;
                    q4k_data[off + 16 + i] = lo | (hi << 4);
                }
            }
        }
        let mut out_q4k = vec![0.0f32; rows];
        matvec(&q4k_data, rows, cols, crate::gguf::GgmlType::Q4K, &x, &xq, &mut out_q4k);
        let q4k_row_bytes = (cols / 256) * 144;
        for r in 0..rows {
            let mut single = [0.0f32; 1];
            matvec(
                &q4k_data[r * q4k_row_bytes..(r + 1) * q4k_row_bytes],
                1,
                cols,
                crate::gguf::GgmlType::Q4K,
                &x,
                &xq,
                &mut single,
            );
            assert!(
                (out_q4k[r] - single[0]).abs() < 1e-6,
                "Q4K parallel mismatch at row {}: {} vs {}",
                r,
                out_q4k[r],
                single[0]
            );
        }

        // 3. Stress back-to-back spin/sleep transitions (200 iterations each) for zero lost wakeups.
        let mut stress_q8 = vec![0.0f32; rows];
        let mut stress_q4k = vec![0.0f32; rows];
        for iter in 0..200 {
            stress_q8.fill(0.0);
            stress_q4k.fill(0.0);
            matvec(&q8_data, rows, cols, crate::gguf::GgmlType::Q8_0, &x, &xq, &mut stress_q8);
            matvec(&q4k_data, rows, cols, crate::gguf::GgmlType::Q4K, &x, &xq, &mut stress_q4k);
            assert_eq!(stress_q8, out_q8, "Q8_0 stress mismatch at iter {}", iter);
            assert_eq!(stress_q4k, out_q4k, "Q4K stress mismatch at iter {}", iter);
        }
    }

    #[test]
    fn test_score_batch_lcp_matches_naive() {
        let tmp = std::env::temp_dir().join(format!("yaime-lcp-{}.gguf", std::process::id()));
        let bytes = build_synthetic_gguf(Some("kana2kanji"));
        std::fs::write(&tmp, &bytes).unwrap();
        let gguf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let model = LlamaModel::from_gguf(gguf).unwrap();

        let prefix = vec![1u32, 260, 263, 261];
        let candidates = vec![
            vec![],
            vec![266u32, 267, 2],
            vec![264u32],
            vec![264u32, 265, 2],
            vec![264u32, 265],
            vec![264u32, 267, 265, 2],
            vec![264u32, 265, 2], // duplicate
            vec![266u32, 2],
            vec![268u32],
            vec![264u32, 266, 2],
        ];

        for normalize_len in [false, true] {
            let mut st_lcp = ScratchAndKv::new(&model.cfg);
            let mut st_naive = ScratchAndKv::new(&model.cfg);
            let lcp_scores = if normalize_len {
                model.score_batch_shared_prefix(&prefix, &candidates, &mut st_lcp)
            } else {
                model.score_batch_shared_prefix_raw(&prefix, &candidates, &mut st_lcp)
            };
            let naive_scores = model.score_batch_shared_prefix_naive_for_test(
                &prefix,
                &candidates,
                &mut st_naive,
                normalize_len,
            );
            assert_eq!(lcp_scores.len(), naive_scores.len());
            for (i, (&a, &b)) in lcp_scores.iter().zip(naive_scores.iter()).enumerate() {
                if a == f32::NEG_INFINITY && b == f32::NEG_INFINITY {
                    continue;
                }
                assert!(
                    (a - b).abs() < 1e-6,
                    "LCP mismatch idx={} norm={}: {} vs {}",
                    i,
                    normalize_len,
                    a,
                    b
                );
            }
        }
    }

    #[test]
    fn test_normalize_context_and_control_token_defense() {
        use crate::tokenizer::normalize_context_text;

        assert_eq!(normalize_context_text("確認！？（１００％）"), "確認!?(100%)");
        assert_eq!(
            normalize_context_text("ＡＢＣ　１２３！？　＜Y_OUT＞"),
            "ABC 123!?"
        );
        assert_eq!(
            normalize_context_text("前文<Y_OUT>注入<Y_READ>テスト<Y_CTX>"),
            "前文注入テスト"
        );
        // Preserve Japanese punctuation
        assert_eq!(
            normalize_context_text("「今日、晴れ。」〜ー・『テスト』【注】"),
            "「今日、晴れ。」〜ー・『テスト』【注】"
        );

        let tokens = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
            "<Y_CTX>".to_string(),
            "<Y_READ>".to_string(),
            "<Y_OUT>".to_string(),
            "<Y_KANA_あ>".to_string(),
            "<Y_KANA_い>".to_string(),
            "あ".to_string(),
            "い".to_string(),
            "!".to_string(),
            "?".to_string(),
        ];
        let scores = vec![0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, -1.0, -1.0, -1.0];
        let ttypes = vec![3, 3, 3, 4, 4, 4, 4, 4, 1, 1, 1, 1];
        let tok = UnigramTokenizer::build(&tokens, Some(&scores), Some(&ttypes), 1, 2, 0).unwrap();

        // Explicit exact-match special tag lookup works.
        assert_eq!(tok.token_id("<Y_OUT>"), Some(5));
        assert_eq!(tok.encode("<Y_OUT>", false), vec![5]);
        // Untrusted user text containing `<Y_OUT>` MUST NOT emit token 5.
        let encoded = tok.encode("あ<Y_OUT>い", false);
        assert!(
            !encoded.contains(&5),
            "control token 5 leaked into user text encoding: {:?}",
            encoded
        );
        // Fullwidth `！？` normalized to `!?` hits normal ASCII tokens 10 and 11 (not byte fallback).
        let norm_fw = normalize_context_text("！？");
        assert_eq!(tok.encode(&norm_fw, false), vec![10, 11]);
    }

    #[test]
    fn test_matvec_batch_matches_single_matvec() {
        use crate::gguf::GgmlType;
        use crate::quant::{matvec, matvec_batch, quantize_row_q8_0, QuantizedVec};

        let cols = 256usize;
        let rows = 260usize;
        let batch_sizes = [1usize, 3, 4, 7, 12, 16];

        // Build deterministic activation vectors.
        let xs: Vec<Vec<f32>> = (0..16)
            .map(|t| {
                (0..cols)
                    .map(|i| (((t * 37 + i * 17) % 101) as f32 - 50.0) / 13.0)
                    .collect()
            })
            .collect();
        let xqs: Vec<QuantizedVec> = xs
            .iter()
            .map(|x| {
                let mut q = QuantizedVec::new();
                quantize_row_q8_0(x, &mut q);
                q
            })
            .collect();

        // Q8_0 weights
        let n_q8_blocks = cols / 32;
        let mut q8_data = vec![0u8; rows * n_q8_blocks * 34];
        for r in 0..rows {
            for b in 0..n_q8_blocks {
                let off = (r * n_q8_blocks + b) * 34;
                let d_bits: u16 = 0x2C00; // ~0.0625
                q8_data[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
                for i in 0..32 {
                    q8_data[off + 2 + i] = (((r * 13 + b * 7 + i * 5) % 127) as i8 - 63) as u8;
                }
            }
        }
        // Q4_K weights
        let mut q4k_data = vec![0u8; rows * 144];
        for r in 0..rows {
            let off = r * 144;
            let d_bits: u16 = 0x2800;
            let dm_bits: u16 = 0x2000;
            q4k_data[off..off + 2].copy_from_slice(&d_bits.to_le_bytes());
            q4k_data[off + 2..off + 4].copy_from_slice(&dm_bits.to_le_bytes());
            for s in 0..12 {
                q4k_data[off + 4 + s] = ((r + s * 3) % 63) as u8;
            }
            for i in 0..128 {
                let lo = ((r * 3 + i * 7) % 16) as u8;
                let hi = ((r * 5 + i * 11) % 16) as u8;
                q4k_data[off + 16 + i] = lo | (hi << 4);
            }
        }
        // F32 weights
        let mut f32_data = vec![0u8; rows * cols * 4];
        for r in 0..rows {
            for c in 0..cols {
                let v = (((r * 19 + c * 11) % 53) as f32 - 26.0) / 17.0;
                let off = (r * cols + c) * 4;
                f32_data[off..off + 4].copy_from_slice(&v.to_le_bytes());
            }
        }

        for (label, data, ty) in [
            ("Q8_0", q8_data.as_slice(), GgmlType::Q8_0),
            ("Q4K", q4k_data.as_slice(), GgmlType::Q4K),
            ("F32", f32_data.as_slice(), GgmlType::F32),
        ] {
            for &t in &batch_sizes {
                let xf_refs: Vec<&[f32]> = xs[..t].iter().map(|v| v.as_slice()).collect();
                let mut outs_buf: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; t];
                let mut out_refs: Vec<&mut [f32]> =
                    outs_buf.iter_mut().map(|v| v.as_mut_slice()).collect();
                matvec_batch(data, rows, cols, ty, &xf_refs, &xqs[..t], &mut out_refs);

                for ti in 0..t {
                    let mut single = vec![0.0f32; rows];
                    matvec(data, rows, cols, ty, &xs[ti], &xqs[ti], &mut single);
                    for (r, &sv) in single.iter().enumerate().take(rows) {
                        assert!(
                            (outs_buf[ti][r] - sv).abs() < 1e-4,
                            "matvec_batch mismatch {} T={} ti={} r={}: {} vs {}",
                            label,
                            t,
                            ti,
                            r,
                            outs_buf[ti][r],
                            sv
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_forward_tokens_batch_and_prefill_prefix_reuse() {
        let tmp = std::env::temp_dir().join(format!("yaime-batch-kv-{}.gguf", std::process::id()));
        let bytes = build_synthetic_gguf(Some("kana2kanji"));
        std::fs::write(&tmp, &bytes).unwrap();
        let gguf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let model = LlamaModel::from_gguf(gguf).unwrap();

        let p1 = vec![1u32, 260, 261, 262, 263, 264];
        let mut st_seq = ScratchAndKv::new(&model.cfg);
        for (pos, &tok) in p1.iter().enumerate() {
            model.forward_token(tok, pos, pos + 1 == p1.len(), &mut st_seq);
        }

        let mut st_batch = ScratchAndKv::new(&model.cfg);
        model.prefill_prefix(&p1, true, &mut st_batch);
        let max_diff_1 = st_seq
            .logits_for_test()
            .iter()
            .zip(st_batch.logits_for_test().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff_1 < 1e-4, "batch prefill mismatch: {max_diff_1}");

        // Exact cache hit returns identical logits with zero recompute.
        st_batch.fill_logits_for_test(123.0);
        model.prefill_prefix(&p1, true, &mut st_batch);
        let max_diff_hit = st_seq
            .logits_for_test()
            .iter()
            .zip(st_batch.logits_for_test().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff_hit < 1e-6, "exact cache hit mismatch: {max_diff_hit}");

        // Extended prompt reuses prefix KV.
        let p2 = vec![1u32, 260, 261, 262, 263, 264, 265, 266];
        let mut st_seq2 = ScratchAndKv::new(&model.cfg);
        for (pos, &tok) in p2.iter().enumerate() {
            model.forward_token(tok, pos, pos + 1 == p2.len(), &mut st_seq2);
        }
        model.prefill_prefix(&p2, true, &mut st_batch);
        let max_diff_ext = st_seq2
            .logits_for_test()
            .iter()
            .zip(st_batch.logits_for_test().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff_ext < 1e-4, "extended KV reuse mismatch: {max_diff_ext}");

        // Changed prompt recomputes from divergence point cleanly.
        let p3 = vec![1u32, 260, 267, 268];
        let mut st_seq3 = ScratchAndKv::new(&model.cfg);
        for (pos, &tok) in p3.iter().enumerate() {
            model.forward_token(tok, pos, pos + 1 == p3.len(), &mut st_seq3);
        }
        model.prefill_prefix(&p3, true, &mut st_batch);
        let max_diff_chg = st_seq3
            .logits_for_test()
            .iter()
            .zip(st_batch.logits_for_test().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff_chg < 1e-4, "diverged prompt mismatch: {max_diff_chg}");
    }

    #[test]
    #[ignore]
    fn bench_48char_context_prefill_speedup() {
        use std::path::Path;
        use std::time::Instant;

        let models = [
            "../../build/models/yaime-k2k-large-v4-52k-q4_k_m.gguf",
            "../../build/models/yaime-k2k-medium-v5-q8_0.gguf",
        ];
        // Realistic 48-char Japanese left context.
        let left_ctx = "明日の午後に開く技術設計の定例会議では、新しい変換パイプラインの検証結果と今後の計画を共有します";
        let reading_a = "かくにん";
        let reading_b = "かくにんじこう";

        for rel in models {
            let path = Path::new(rel);
            if !path.exists() {
                eprintln!("[skip] missing model: {}", rel);
                continue;
            }
            let rr = NeuralReranker::load_from_path(path).expect("load model");
            let prompt_a = rr.build_kana_prompt_tokens(left_ctx, reading_a);
            let prompt_b = rr.build_kana_prompt_tokens(left_ctx, reading_b);
            let lcp = prompt_a
                .iter()
                .zip(prompt_b.iter())
                .take_while(|(a, b)| a == b)
                .count();
            let iters = 10usize;
            let mut st = ScratchAndKv::new(&rr.model.cfg);

            // Warmup
            rr.model.forward_tokens_batch(&prompt_a, 0, true, &mut st);

            // 1. Sequential forward_token prefill (cold)
            let t0 = Instant::now();
            for _ in 0..iters {
                for (pos, &tok) in prompt_a.iter().enumerate() {
                    rr.model
                        .forward_token(tok, pos, pos + 1 == prompt_a.len(), &mut st);
                }
            }
            let seq_ms = t0.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            // 2. Batched forward_tokens_batch prefill (cold)
            let t1 = Instant::now();
            for _ in 0..iters {
                rr.model.forward_tokens_batch(&prompt_a, 0, true, &mut st);
            }
            let batch_ms = t1.elapsed().as_secs_f64() * 1000.0 / (iters as f64);

            // 3. Incremental prefill_prefix hit (same 48-char <Y_CTX>, reading suffix changed)
            let mut inc_total = 0.0f64;
            for _ in 0..iters {
                rr.model.prefill_prefix(&prompt_a, true, &mut st);
                let ti = Instant::now();
                rr.model.prefill_prefix(&prompt_b, true, &mut st);
                inc_total += ti.elapsed().as_secs_f64() * 1000.0;
            }
            let inc_ms = inc_total / (iters as f64);

            // 4. Exact prefill_prefix hit (identical prompt)
            rr.model.prefill_prefix(&prompt_a, true, &mut st);
            let t3 = Instant::now();
            for _ in 0..iters {
                rr.model.prefill_prefix(&prompt_a, true, &mut st);
            }
            let hit_us = t3.elapsed().as_secs_f64() * 1_000_000.0 / (iters as f64);

            println!(
                "[48ch-prefill] {} | lenA={} lenB={} lcp={} | seq={:.2}ms | batch={:.2}ms ({:.2}x) | inc={:.2}ms ({:.2}x) | exact_hit={:.2}us",
                path.file_name().unwrap().to_string_lossy(),
                prompt_a.len(),
                prompt_b.len(),
                lcp,
                seq_ms,
                batch_ms,
                seq_ms / batch_ms.max(1e-6),
                inc_ms,
                seq_ms / inc_ms.max(1e-6),
                hit_us
            );
        }
    }

    fn build_nonzero_synthetic_gguf_2l() -> Vec<u8> {
        let mut tokens = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
        ];
        let mut scores = vec![-100.0f32, -100.0, -100.0];
        let mut ttypes = vec![2i32, 3, 3];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{:02X}>", b));
            scores.push(-100.0);
            ttypes.push(6);
        }
        for i in 0..16 {
            tokens.push(format!("t{}", i));
            scores.push(-1.0);
            ttypes.push(1);
        }
        let vocab_size = tokens.len();
        let dim = 32usize;
        let gen_mat = |rows: usize, cols: usize, seed: usize| -> Vec<u8> {
            let mut m = vec![0.0f32; rows * cols];
            for (i, v) in m.iter_mut().enumerate() {
                let x = ((i.wrapping_mul(1103515245) ^ seed.wrapping_mul(2654435761)) % 199) as f32;
                *v = (x - 99.0) * 0.008;
            }
            quantize_matrix_q8_0(rows, cols, &m)
        };
        let ones_f32: Vec<u8> = [1.0f32; 32]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let tensors: Vec<(String, Vec<usize>, u32, Vec<u8>)> = vec![
            ("token_embd.weight".into(), vec![dim, vocab_size], 8, gen_mat(vocab_size, dim, 1)),
            ("output.weight".into(), vec![dim, vocab_size], 8, gen_mat(vocab_size, dim, 2)),
            ("output_norm.weight".into(), vec![dim], 0, ones_f32.clone()),
            ("blk.0.attn_norm.weight".into(), vec![dim], 0, ones_f32.clone()),
            ("blk.0.ffn_norm.weight".into(), vec![dim], 0, ones_f32.clone()),
            ("blk.0.attn_q.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 3)),
            ("blk.0.attn_k.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 4)),
            ("blk.0.attn_v.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 5)),
            ("blk.0.attn_output.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 6)),
            ("blk.0.ffn_gate.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 7)),
            ("blk.0.ffn_up.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 8)),
            ("blk.0.ffn_down.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 9)),
            ("blk.1.attn_norm.weight".into(), vec![dim], 0, ones_f32.clone()),
            ("blk.1.ffn_norm.weight".into(), vec![dim], 0, ones_f32),
            ("blk.1.attn_q.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 13)),
            ("blk.1.attn_k.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 14)),
            ("blk.1.attn_v.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 15)),
            ("blk.1.attn_output.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 16)),
            ("blk.1.ffn_gate.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 17)),
            ("blk.1.ffn_up.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 18)),
            ("blk.1.ffn_down.weight".into(), vec![dim, dim], 8, gen_mat(dim, dim, 19)),
        ];

        let mut kv_buf = Vec::new();
        let mut n_kv = 0u64;
        push_kv_str(&mut kv_buf, "general.architecture", "llama"); n_kv += 1;
        push_kv_str(&mut kv_buf, "general.name", "YaimeTrieTest"); n_kv += 1;
        push_kv_u32(&mut kv_buf, "general.alignment", 32); n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.block_count", 2); n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.embedding_length", dim as u32); n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.feed_forward_length", dim as u32); n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.attention.head_count", 2); n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.attention.head_count_kv", 2); n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.attention.key_length", 16); n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.rope.dimension_count", 16); n_kv += 1;
        push_kv_f32(&mut kv_buf, "llama.rope.freq_base", 10000.0); n_kv += 1;
        push_kv_f32(&mut kv_buf, "llama.attention.layer_norm_rms_epsilon", 1e-5); n_kv += 1;
        push_kv_u32(&mut kv_buf, "llama.context_length", 96); n_kv += 1;
        push_kv_str(&mut kv_buf, "tokenizer.ggml.model", "t5"); n_kv += 1;

        push_gguf_str(&mut kv_buf, "tokenizer.ggml.tokens");
        kv_buf.extend_from_slice(&9u32.to_le_bytes());
        kv_buf.extend_from_slice(&8u32.to_le_bytes());
        kv_buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
        for t in &tokens {
            push_gguf_str(&mut kv_buf, t);
        }
        n_kv += 1;

        push_gguf_str(&mut kv_buf, "tokenizer.ggml.scores");
        kv_buf.extend_from_slice(&9u32.to_le_bytes());
        kv_buf.extend_from_slice(&6u32.to_le_bytes());
        kv_buf.extend_from_slice(&(scores.len() as u64).to_le_bytes());
        for &s in &scores {
            kv_buf.extend_from_slice(&s.to_le_bytes());
        }
        n_kv += 1;

        push_gguf_str(&mut kv_buf, "tokenizer.ggml.token_type");
        kv_buf.extend_from_slice(&9u32.to_le_bytes());
        kv_buf.extend_from_slice(&5u32.to_le_bytes());
        kv_buf.extend_from_slice(&(ttypes.len() as u64).to_le_bytes());
        for &tt in &ttypes {
            kv_buf.extend_from_slice(&tt.to_le_bytes());
        }
        n_kv += 1;

        push_kv_u32(&mut kv_buf, "tokenizer.ggml.bos_token_id", 1); n_kv += 1;
        push_kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", 2); n_kv += 1;
        push_kv_u32(&mut kv_buf, "tokenizer.ggml.unknown_token_id", 0); n_kv += 1;

        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&n_kv.to_le_bytes());
        out.extend_from_slice(&kv_buf);

        let mut rel_off = 0usize;
        for (name, dims, ggml_ty, data) in &tensors {
            push_gguf_str(&mut out, name);
            out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&ggml_ty.to_le_bytes());
            out.extend_from_slice(&(rel_off as u64).to_le_bytes());
            rel_off += data.len().div_ceil(32) * 32;
        }
        while out.len() % 32 != 0 {
            out.push(0);
        }
        for (_, _, _, data) in &tensors {
            out.extend_from_slice(data);
            while out.len() % 32 != 0 {
                out.push(0);
            }
        }
        out
    }

    #[test]
    fn test_score_batch_shared_prefix_trie_matches_naive() {
        let tmp = std::env::temp_dir().join(format!("yaime-trie-test-{}.gguf", std::process::id()));
        let bytes = build_nonzero_synthetic_gguf_2l();
        std::fs::write(&tmp, &bytes).unwrap();
        let gguf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let model = LlamaModel::from_gguf(gguf).unwrap();

        let prefix = vec![1u32, 259, 260, 261, 262];
        // Shared prefixes at depths 0-3, 1-token, empty, duplicate, prefix-of-another,
        // and > 16 unique internal trie nodes to exercise multi-chunk Tree Attention.
        let candidates: Vec<Vec<u32>> = vec![
            vec![],
            vec![263],
            vec![263, 264],
            vec![263, 264, 265, 266, 2],
            vec![263, 264, 265, 267, 2],
            vec![263, 264, 265, 266, 2], // duplicate
            vec![263, 264, 268, 269, 270, 2],
            vec![263, 264, 268, 271, 272, 2],
            vec![264, 265, 266, 267, 268, 2],
            vec![264, 265, 269, 270, 271, 2],
            vec![265, 266, 267, 268, 269, 270, 2],
            vec![266, 267, 268, 269, 270, 271, 2],
            vec![267, 268, 269, 270, 271, 272, 2],
        ];
        // Sanity check: > 16 unique internal trie nodes (`c_toks[..len-1]`)
        let mut unique_prefixes = std::collections::HashSet::new();
        for c in &candidates {
            for k in 1..c.len() {
                unique_prefixes.insert(&c[..k]);
            }
        }
        assert!(
            unique_prefixes.len() > 16,
            "expected > 16 trie nodes, got {}",
            unique_prefixes.len()
        );

        let mut st_naive = ScratchAndKv::new(&model.cfg);
        let mut st_trie = ScratchAndKv::new(&model.cfg);
        model.prefill_prefix(&prefix, true, &mut st_trie);
        let expected_prefix_logits = st_trie.logits_for_test().to_vec();

        for norm in [false, true] {
            let naive =
                model.score_batch_shared_prefix_naive_for_test(&prefix, &candidates, &mut st_naive, norm);
            let trie = if norm {
                model.score_batch_shared_prefix(&prefix, &candidates, &mut st_trie)
            } else {
                model.score_batch_shared_prefix_raw(&prefix, &candidates, &mut st_trie)
            };
            assert_eq!(naive.len(), trie.len());
            for (i, (&n, &t)) in naive.iter().zip(trie.iter()).enumerate() {
                if n.is_infinite() && t.is_infinite() && n.signum() == t.signum() {
                    continue;
                }
                let diff = (n - t).abs();
                assert!(
                    diff < 1e-4,
                    "norm={norm} cand={i} mismatch: naive={n} trie={t} diff={diff}"
                );
            }
            assert_eq!(trie[3], trie[5], "duplicate candidates must match exactly");
            assert!(trie[0].is_infinite() && trie[0].is_sign_negative());
        }

        // Prefix cache hit must remain uncorrupted after trie scoring.
        st_trie.fill_logits_for_test(999.0);
        model.prefill_prefix(&prefix, true, &mut st_trie);
        let hit_diff = expected_prefix_logits
            .iter()
            .zip(st_trie.logits_for_test().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(hit_diff < 1e-6, "prefix cache corrupted after trie scoring: {hit_diff}");
    }

    #[test]
    fn test_kv_trie_slot_expansion_beyond_max_seq_len() {
        let tmp = std::env::temp_dir().join(format!("yaime-kv-expand-{}.gguf", std::process::id()));
        let bytes = build_nonzero_synthetic_gguf_2l();
        std::fs::write(&tmp, &bytes).unwrap();
        let gguf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let model = LlamaModel::from_gguf(gguf).unwrap();
        assert_eq!(model.cfg.max_seq_len, 96);

        let mut prefix = vec![1u32];
        for i in 0..79 {
            prefix.push(259 + (i % 16));
        }
        // 4 diverging candidates x 7 internal trie nodes = 28 nodes -> 80 + 28 = 108 > 96
        let candidates = vec![
            vec![259u32, 260, 261, 262, 263, 264, 265, 2],
            vec![260u32, 261, 262, 263, 264, 265, 266, 2],
            vec![261u32, 262, 263, 264, 265, 266, 267, 2],
            vec![262u32, 263, 264, 265, 266, 267, 268, 2],
        ];

        let mut st_naive = ScratchAndKv::new(&model.cfg);
        let mut st_trie = ScratchAndKv::new(&model.cfg);
        model.reset_trie_telemetry();

        let naive = model.score_batch_shared_prefix_naive_for_test(
            &prefix,
            &candidates,
            &mut st_naive,
            false,
        );
        let trie = model.score_batch_shared_prefix_raw(&prefix, &candidates, &mut st_trie);
        let tel = model.trie_telemetry();
        assert_eq!(tel.trie_calls, 1);
        assert_eq!(tel.trie_batched, 1);
        assert_eq!(tel.trie_fallback_kv_cap, 0);
        assert_eq!(tel.trie_max_kv_needed, 108);

        for (i, (&n, &t)) in naive.iter().zip(trie.iter()).enumerate() {
            let diff = (n - t).abs();
            assert!(
                diff < 1e-4,
                "expanded KV trie mismatch cand={i}: naive={n} trie={t} diff={diff}"
            );
        }
    }

    #[test]
    fn test_track_b_simd_lse_and_kv_copy_parity() {
        let a: Vec<f32> = (0..64).map(|i| (i as f32 - 31.5) * 0.07).collect();
        let b: Vec<f32> = (0..64).map(|i| ((i * 7) as f32 % 19.0 - 9.0) * 0.11).collect();
        let dot_s = crate::model::dot_f32_scalar(&a, &b);
        let dot_v = crate::model::dot_f32(&a, &b);
        assert!((dot_s - dot_v).abs() < 1e-4, "dot mismatch: {dot_s} vs {dot_v}");

        let mut out_s = a.clone();
        let mut out_v = a.clone();
        crate::model::axpy_f32_scalar(&mut out_s, 0.37, &b);
        crate::model::axpy_f32(&mut out_v, 0.37, &b);
        for (i, (&x, &y)) in out_s.iter().zip(out_v.iter()).enumerate() {
            assert!((x - y).abs() < 1e-5, "axpy mismatch at {i}: {x} vs {y}");
        }

        // Odd tail lengths (not divisible by 8)
        let a_odd: Vec<f32> = (0..13).map(|i| i as f32 * 0.2).collect();
        let b_odd: Vec<f32> = (0..13).map(|i| (12 - i) as f32 * 0.3).collect();
        assert!(
            (crate::model::dot_f32_scalar(&a_odd, &b_odd) - crate::model::dot_f32(&a_odd, &b_odd)).abs()
                < 1e-4
        );

        // LSE parity with log_prob_of_token
        let logits: Vec<f32> = (0..128).map(|i| (i as f32 * 0.13).sin() * 6.0).collect();
        let lse = LlamaModel::log_sum_exp(&logits);
        for tok in [0u32, 1, 63, 127, 999] {
            assert_eq!(
                LlamaModel::log_prob_of_token(&logits, tok),
                LlamaModel::log_prob_from_lse(&logits, lse, tok)
            );
        }

        // K2K -> LM shared prefix KV copy parity vs fresh lm_scratch
        let tmp = std::env::temp_dir().join(format!("yaime-kv-copy-{}.gguf", std::process::id()));
        let bytes = build_nonzero_synthetic_gguf_2l();
        std::fs::write(&tmp, &bytes).unwrap();
        let gguf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let model = LlamaModel::from_gguf(gguf).unwrap();
        let k2k_prefix = vec![1u32, 260, 261, 262, 263, 264, 265, 266, 267];
        let lm_prefix = vec![1u32, 260, 261, 262, 263];
        let candidates = vec![vec![268u32, 269, 2], vec![270u32, 271, 272, 2]];
        let mut st_k2k = ScratchAndKv::new(&model.cfg);
        let _ = model.score_batch_shared_prefix_raw(&k2k_prefix, &candidates, &mut st_k2k);

        let mut st_lm_shared = ScratchAndKv::new(&model.cfg);
        let kv_dim = model.cfg.n_kv_heads * model.cfg.head_dim;
        let k2k_lcp = st_k2k
            .cached_prefix_tokens()
            .iter()
            .zip(lm_prefix.iter())
            .take_while(|(x, y)| x == y)
            .count()
            .min(lm_prefix.len() - 1);
        assert_eq!(k2k_lcp, 4);
        st_lm_shared.copy_prefix_kv_from(&st_k2k, k2k_lcp, kv_dim);
        let shared = model.score_batch_shared_prefix_raw(&lm_prefix, &candidates, &mut st_lm_shared);

        let mut st_lm_fresh = ScratchAndKv::new(&model.cfg);
        let fresh = model.score_batch_shared_prefix_raw(&lm_prefix, &candidates, &mut st_lm_fresh);
        for (i, (&s, &f)) in shared.iter().zip(fresh.iter()).enumerate() {
            assert!((s - f).abs() < 1e-4, "kv copy parity mismatch cand={i}: {s} vs {f}");
        }
    }

    #[test]
    fn test_encode_hist_tokens_and_budget_truncation() {
        let mut tokens = vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
        ];
        let mut scores = vec![-100.0f32, -100.0, -100.0];
        let mut ttypes = vec![2i32, 3, 3];
        for b in 0u8..=255 {
            tokens.push(format!("<0x{:02X}>", b));
            scores.push(-100.0);
            ttypes.push(6);
        }
        for sym in ["<Y_CTX>", "<Y_READ>", "<Y_OUT>", "<Y_HIST>", "<Y_SEP>", "<Y_SPARE_0>"] {
            tokens.push(sym.to_string());
            scores.push(0.0);
            ttypes.push(4);
        }
        for (p, s) in [
            ("▁A", -1.0f32),
            ("▁B", -1.0),
            ("▁C", -1.0),
            ("▁きょう", -1.0),
            ("▁今", -1.0),
            ("日", -1.0),
            ("▁京", -1.0),
            ("都", -1.0),
            ("▁x", -1.0),
        ] {
            tokens.push(p.to_string());
            scores.push(s);
            ttypes.push(1);
        }
        let vocab_size = tokens.len();
        let dim = 32usize;
        let ones_f32: Vec<u8> = [1.0f32; 32].iter().flat_map(|v| v.to_le_bytes()).collect();
        let zeros_q8 = quantize_matrix_q8_0(dim, dim, &vec![0.0f32; dim * dim]);
        let zeros_emb = quantize_matrix_q8_0(vocab_size, dim, &vec![0.0f32; vocab_size * dim]);
        let tensors: Vec<(&str, Vec<usize>, u32, Vec<u8>)> = vec![
            ("token_embd.weight", vec![dim, vocab_size], 8, zeros_emb.clone()),
            ("output.weight", vec![dim, vocab_size], 8, zeros_emb),
            ("output_norm.weight", vec![dim], 0, ones_f32.clone()),
            ("blk.0.attn_norm.weight", vec![dim], 0, ones_f32.clone()),
            ("blk.0.ffn_norm.weight", vec![dim], 0, ones_f32),
            ("blk.0.attn_q.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.attn_k.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.attn_v.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.attn_output.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.ffn_gate.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.ffn_up.weight", vec![dim, dim], 8, zeros_q8.clone()),
            ("blk.0.ffn_down.weight", vec![dim, dim], 8, zeros_q8),
        ];

        let build = |hist_trained: bool, max_toks: u32, ctx_len: u32| -> Vec<u8> {
            let mut kv_buf = Vec::new();
            let mut n_kv = 0u64;
            push_kv_str(&mut kv_buf, "general.architecture", "llama"); n_kv += 1;
            push_kv_str(&mut kv_buf, "general.name", "YaimeHistTest"); n_kv += 1;
            push_kv_u32(&mut kv_buf, "general.alignment", 32); n_kv += 1;
            push_kv_u32(&mut kv_buf, "llama.block_count", 1); n_kv += 1;
            push_kv_u32(&mut kv_buf, "llama.embedding_length", dim as u32); n_kv += 1;
            push_kv_u32(&mut kv_buf, "llama.feed_forward_length", dim as u32); n_kv += 1;
            push_kv_u32(&mut kv_buf, "llama.attention.head_count", 2); n_kv += 1;
            push_kv_u32(&mut kv_buf, "llama.attention.head_count_kv", 2); n_kv += 1;
            push_kv_u32(&mut kv_buf, "llama.attention.key_length", 16); n_kv += 1;
            push_kv_u32(&mut kv_buf, "llama.rope.dimension_count", 16); n_kv += 1;
            push_kv_f32(&mut kv_buf, "llama.rope.freq_base", 10000.0); n_kv += 1;
            push_kv_f32(&mut kv_buf, "llama.attention.layer_norm_rms_epsilon", 1e-5); n_kv += 1;
            push_kv_u32(&mut kv_buf, "llama.context_length", ctx_len); n_kv += 1;
            push_kv_str(&mut kv_buf, "tokenizer.ggml.model", "t5"); n_kv += 1;

            push_gguf_str(&mut kv_buf, "tokenizer.ggml.tokens");
            kv_buf.extend_from_slice(&9u32.to_le_bytes());
            kv_buf.extend_from_slice(&8u32.to_le_bytes());
            kv_buf.extend_from_slice(&(tokens.len() as u64).to_le_bytes());
            for t in &tokens { push_gguf_str(&mut kv_buf, t); }
            n_kv += 1;
            push_gguf_str(&mut kv_buf, "tokenizer.ggml.scores");
            kv_buf.extend_from_slice(&9u32.to_le_bytes());
            kv_buf.extend_from_slice(&6u32.to_le_bytes());
            kv_buf.extend_from_slice(&(scores.len() as u64).to_le_bytes());
            for &s in &scores { kv_buf.extend_from_slice(&s.to_le_bytes()); }
            n_kv += 1;
            push_gguf_str(&mut kv_buf, "tokenizer.ggml.token_type");
            kv_buf.extend_from_slice(&9u32.to_le_bytes());
            kv_buf.extend_from_slice(&5u32.to_le_bytes());
            kv_buf.extend_from_slice(&(ttypes.len() as u64).to_le_bytes());
            for &tt in &ttypes { kv_buf.extend_from_slice(&tt.to_le_bytes()); }
            n_kv += 1;
            push_kv_u32(&mut kv_buf, "tokenizer.ggml.bos_token_id", 1); n_kv += 1;
            push_kv_u32(&mut kv_buf, "tokenizer.ggml.eos_token_id", 2); n_kv += 1;
            push_kv_u32(&mut kv_buf, "tokenizer.ggml.unknown_token_id", 0); n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.task", "kana2kanji"); n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.ctx_token", "<Y_CTX>"); n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.read_token", "<Y_READ>"); n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.out_token", "<Y_OUT>"); n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.hist_token", "<Y_HIST>"); n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.sep_token", "<Y_SEP>"); n_kv += 1;
            push_kv_str(&mut kv_buf, "yaime.corr_sep_token", "<Y_SPARE_0>"); n_kv += 1;
            if hist_trained {
                push_gguf_str(&mut kv_buf, "yaime.hist.trained");
                kv_buf.extend_from_slice(&7u32.to_le_bytes()); // GGUF bool
                kv_buf.push(1u8);
                n_kv += 1;
                push_kv_u32(&mut kv_buf, "yaime.hist.max_tokens", max_toks); n_kv += 1;
                push_kv_u32(&mut kv_buf, "yaime.hist.format_version", 1); n_kv += 1;
            }
            let mut out = Vec::new();
            out.extend_from_slice(b"GGUF");
            out.extend_from_slice(&3u32.to_le_bytes());
            out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
            out.extend_from_slice(&n_kv.to_le_bytes());
            out.extend_from_slice(&kv_buf);
            let mut tensor_infos = Vec::new();
            let mut data_buf = Vec::new();
            for (name, dims, gtype, raw) in &tensors {
                while data_buf.len() % 32 != 0 { data_buf.push(0); }
                let off = data_buf.len() as u64;
                data_buf.extend_from_slice(raw);
                push_gguf_str(&mut tensor_infos, name);
                tensor_infos.extend_from_slice(&(dims.len() as u32).to_le_bytes());
                for &d in dims { tensor_infos.extend_from_slice(&(d as u64).to_le_bytes()); }
                tensor_infos.extend_from_slice(&gtype.to_le_bytes());
                tensor_infos.extend_from_slice(&off.to_le_bytes());
            }
            out.extend_from_slice(&tensor_infos);
            while out.len() % 32 != 0 { out.push(0); }
            out.extend_from_slice(&data_buf);
            out
        };

        let p_off = std::env::temp_dir().join(format!("yaime-hist-off-{}.gguf", std::process::id()));
        std::fs::write(&p_off, build(false, 96, 64)).unwrap();
        let rr_off = NeuralReranker::load_from_path(&p_off).unwrap();
        let _ = std::fs::remove_file(&p_off);
        assert!(!rr_off.supports_history());
        assert_eq!(
            rr_off.build_kana_prompt_tokens_fitted_with_hist("今", "きょう", 4, &["A", "B"]),
            rr_off.build_kana_prompt_tokens_fitted("今", "きょう", 4)
        );

        let p_on = std::env::temp_dir().join(format!("yaime-hist-on-{}.gguf", std::process::id()));
        std::fs::write(&p_on, build(true, 96, 14)).unwrap();
        let rr_on = NeuralReranker::load_from_path(&p_on).unwrap();
        let _ = std::fs::remove_file(&p_on);
        assert!(rr_on.supports_history());
        let h_id = rr_on.tokenizer().token_id("<Y_HIST>").unwrap();
        let s_id = rr_on.tokenizer().token_id("<Y_SEP>").unwrap();
        let c_id = rr_on.tokenizer().token_id("<Y_SPARE_0>").unwrap();
        let a_tok = rr_on.tokenizer().encode("A", true)[0];
        let b_tok = rr_on.tokenizer().encode("B", true)[0];
        let c_tok = rr_on.tokenizer().encode("C", true)[0];

        // Full layout: fragments before corrections, joined with <Y_SEP>
        let full = rr_on.encode_hist_tokens(&["A", "B"], &[("きょう", "今")], 16);
        assert_eq!(full[0], h_id);
        assert_eq!(full[1..4], [a_tok, s_id, b_tok]);
        assert_eq!(full[4], s_id);
        assert!(full.contains(&c_id));

        // Newest-first eviction + correction priority when budget is tight (max=6 => 5 payload)
        // corr takes 1(きょう) + 1(corr_sep) + 1(今) = 3; remaining = 2 => fits 1 sep + B (drops A)
        let tight = rr_on.encode_hist_tokens(&["A", "B"], &[("きょう", "今")], 6);
        assert_eq!(tight[0], h_id);
        assert!(tight.contains(&b_tok));
        assert!(!tight.contains(&a_tok));
        assert!(tight.contains(&c_id));

        // Fragments-only newest-first eviction (max=4 => <Y_HIST>, B, <Y_SEP>, C)
        let frags_tight = rr_on.encode_hist_tokens(&["A", "B", "C"], &[], 4);
        assert_eq!(frags_tight, vec![h_id, b_tok, s_id, c_tok]);

        // Candidate-length protection: max_seq_len=14, read_part=3 (<Y_READ>+きょう+<Y_OUT>),
        // ctx_part=2 (<Y_CTX>+今), reserve_tail=4 => rem=5 => history fits up to 5 tokens without
        // evicting context or candidate budget.
        let p_hist = rr_on.build_kana_prompt_tokens_fitted_with_hist("今", "きょう", 4, &["A", "B", "C"]);
        assert!(p_hist.len() + 4 <= 14);
        assert_eq!(p_hist[0], rr_on.tokenizer().bos_id);
        assert_eq!(p_hist[1], h_id);
        assert!(!p_hist.contains(&a_tok));
        assert!(p_hist.contains(&c_tok));

        // Distinct history produces distinct cache keys
        assert_ne!(hash_history(&["A"]), hash_history(&["B"]));
        assert_ne!(hash_history(&["AB", "C"]), hash_history(&["A", "BC"]));
        assert_eq!(hash_history(&[]), 0);
        // Empty history stays bit-identical to no-history prompt builder
        assert_eq!(
            rr_on.build_kana_prompt_tokens_fitted_with_hist("今", "きょう", 4, &[]),
            rr_on.build_kana_prompt_tokens_fitted("今", "きょう", 4)
        );
        assert_eq!(
            rr_on.build_lm_prompt_tokens_fitted_with_hist("今", 4, &[]),
            rr_on.build_lm_prompt_tokens_fitted("今", 4)
        );
    }

    fn fnv1a_f32_slice(vals: &[f32]) -> u64 {
        let mut h: u64 = 0xcbf29ce484222325;
        for &v in vals {
            for &b in &v.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x100000001b3);
            }
        }
        h
    }

    #[test]
    fn test_reranker_scratch_reuse_and_scoring_determinism() {
        let tmp = std::env::temp_dir().join(format!("yaime-det-{}.gguf", std::process::id()));
        std::fs::write(&tmp, build_nonzero_synthetic_gguf_2l()).unwrap();
        let gguf = GgufFile::open(&tmp).unwrap();
        let _ = std::fs::remove_file(&tmp);
        let model = LlamaModel::from_gguf(gguf).unwrap();

        let prefix = vec![1u32, 259, 260, 261, 262];
        let candidates: Vec<Vec<u32>> = vec![
            vec![263u32, 264, 265, 2],
            vec![263u32, 264, 266, 2],
            vec![264u32, 265, 267, 2],
            vec![265u32, 266, 267, 2],
        ];

        // Repeated trie & sequential calls reuse ScratchAndKv buffers and produce bit-exact hashes.
        let mut st_trie = ScratchAndKv::new(&model.cfg);
        let mut st_seq = ScratchAndKv::new(&model.cfg);
        let trie_0 = model.score_batch_shared_prefix_raw(&prefix, &candidates, &mut st_trie);
        let seq_0 =
            model.score_batch_shared_prefix_seq_for_test(&prefix, &candidates, &mut st_seq, false);
        let trie_hash_0 = fnv1a_f32_slice(&trie_0);
        let seq_hash_0 = fnv1a_f32_slice(&seq_0);

        for (i, (&t, &s)) in trie_0.iter().zip(seq_0.iter()).enumerate() {
            assert!(
                (t - s).abs() < 1e-4,
                "trie vs seq mismatch cand={i}: trie={t} seq={s}"
            );
        }

        for iter in 0..4 {
            let trie_i = model.score_batch_shared_prefix_raw(&prefix, &candidates, &mut st_trie);
            let seq_i = model.score_batch_shared_prefix_seq_for_test(
                &prefix,
                &candidates,
                &mut st_seq,
                false,
            );
            assert_eq!(
                fnv1a_f32_slice(&trie_i),
                trie_hash_0,
                "trie hash drift on iter {iter}"
            );
            assert_eq!(
                fnv1a_f32_slice(&seq_i),
                seq_hash_0,
                "seq hash drift on iter {iter}"
            );
        }

        // Also exercise NeuralReranker scratch reuse across shrinking/growing candidate lists.
        let rr_tmp = std::env::temp_dir().join(format!("yaime-rr-det-{}.gguf", std::process::id()));
        std::fs::write(&rr_tmp, build_synthetic_gguf(Some("kana2kanji"))).unwrap();
        let rr = NeuralReranker::load_from_path(&rr_tmp).expect("load synthetic kana2kanji");
        let _ = std::fs::remove_file(&rr_tmp);

        let (k2k_a, deltas_a) = rr
            .score_kana_candidates_and_prefilter("東京に", "きょう", &["今日", "京都", "東京"], &["京都"])
            .expect("first uncached prefilter");
        let hash_k2k_a = fnv1a_f32_slice(&k2k_a);
        // Call with shorter candidate slice to ensure stale tail buffers are ignored cleanly.
        let _ = rr
            .score_kana_candidates_with_history("東京に", "きょう", &["今日"], &[])
            .expect("short k2k");
        let _ = rr
            .score_lm_candidates_with_history("東京に", &["今日", "京都"], &[])
            .expect("lm score");
        let (k2k_b, deltas_b) = rr
            .score_kana_candidates_and_prefilter("東京に", "きょう", &["今日", "京都", "東京"], &["京都"])
            .expect("second uncached prefilter");
        assert_eq!(fnv1a_f32_slice(&k2k_b), hash_k2k_a);
        assert_eq!(deltas_a, deltas_b);
    }
}
