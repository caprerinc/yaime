use std::collections::HashMap;

use crate::gguf::{GgufFile, GgufValue};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RerankStyle {
    Standard,
    Formal,
    Kana,
    None,
}

impl RerankStyle {
    pub fn from_config_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "formal" | "hard" | "kanji" => Self::Formal,
            "kana" | "soft" => Self::Kana,
            "none" | "raw" => Self::None,
            _ => Self::Standard,
        }
    }

    pub fn prefix_tag(self) -> &'static str {
        match self {
            Self::Standard => "[表記:標準]",
            Self::Formal => "[表記:硬め]",
            Self::Kana => "[表記:かな]",
            Self::None => "",
        }
    }
}

#[derive(Default)]
struct TrieNode {
    next: Vec<(u8, usize)>,
    piece: Option<(u32, f32)>,
}

pub struct UnigramTokenizer {
    pub bos_id: u32,
    pub eos_id: u32,
    pub unk_id: u32,
    pub vocab_size: usize,
    tokens: Vec<String>,
    token_types: Vec<i32>,
    special_lookup: HashMap<String, u32>,
    kana_token_lookup: HashMap<char, u32>,
    nodes: Vec<TrieNode>,
    byte_tokens: [Option<u32>; 256],
    unk_score: f32,
    add_dummy_prefix: bool,
    char_kana_mode: bool,
}

/// Normalizes context text identically across Python training and Rust inference:
/// converts fullwidth ASCII (U+FF01..=U+FF5E) to halfwidth, U+3000 to ASCII space,
/// collapses runs of ASCII spaces, preserves Japanese punctuation, and strips
/// reserved YAIME control tags so untrusted text cannot spoof prompt markers.
pub fn normalize_context_text(text: &str) -> String {
    let mut mapped_all = String::with_capacity(text.len());
    let mut prev_space = false;
    for ch in text.chars() {
        let mapped = match ch {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(ch as u32 - 0xFEE0).unwrap_or(ch),
            '\u{3000}' | '\t' | '\r' | '\n' => ' ',
            other => other,
        };
        if mapped == ' ' {
            if !prev_space {
                mapped_all.push(' ');
                prev_space = true;
            }
        } else {
            mapped_all.push(mapped);
            prev_space = false;
        }
    }
    mapped_all
        .replace("<Y_CTX>", "")
        .replace("<Y_READ>", "")
        .replace("<Y_OUT>", "")
        .trim()
        .to_string()
}

fn parse_char_kana_token(tok: &str) -> Option<char> {
    let inner = tok.strip_prefix("<Y_KANA_")?.strip_suffix('>')?;
    let mut it = inner.chars();
    let ch = it.next()?;
    if it.next().is_none() {
        Some(ch)
    } else {
        None
    }
}

fn parse_byte_token(tok: &str) -> Option<u8> {
    if tok.len() == 6 && tok.is_ascii() && tok.starts_with("<0x") && tok.ends_with('>') {
        u8::from_str_radix(&tok[3..5], 16).ok()
    } else {
        None
    }
}

fn is_special_piece_str(tok: &str) -> bool {
    tok == "<s>"
        || tok == "</s>"
        || tok == "<unk>"
        || (tok.starts_with("<Y_") && tok.ends_with('>'))
        || (tok.starts_with("<|") && tok.ends_with("|>"))
}

impl UnigramTokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, String> {
        let tokens = match gguf.metadata.get("tokenizer.ggml.tokens") {
            Some(GgufValue::StringArray(v)) => v,
            _ => return Err("Missing tokenizer.ggml.tokens in GGUF".to_string()),
        };
        let scores = match gguf.metadata.get("tokenizer.ggml.scores") {
            Some(GgufValue::Float32Array(v)) => Some(v),
            _ => None,
        };
        let ttypes = match gguf.metadata.get("tokenizer.ggml.token_type") {
            Some(GgufValue::Int32Array(v)) => Some(v),
            _ => None,
        };

        let bos_id = gguf
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(1) as u32;
        let eos_id = gguf
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(2) as u32;
        let unk_id = gguf
            .metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(|v| v.as_usize())
            .unwrap_or(0) as u32;

        let mut tok = Self::build(
            tokens,
            scores.map(|v| v.as_slice()),
            ttypes.map(|v| v.as_slice()),
            bos_id,
            eos_id,
            unk_id,
        )?;
        tok.add_dummy_prefix = match gguf.metadata.get("yaime.add_dummy_prefix") {
            Some(GgufValue::Bool(b)) => *b,
            _ => true,
        };
        tok.char_kana_mode = matches!(
            gguf.metadata
                .get("yaime.reading_mode")
                .and_then(|v| v.as_str()),
            Some("char_kana")
        );
        Ok(tok)
    }

    pub fn build(
        tokens: &[String],
        scores: Option<&[f32]>,
        ttypes: Option<&[i32]>,
        bos_id: u32,
        eos_id: u32,
        unk_id: u32,
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("Empty vocabulary".to_string());
        }
        let mut nodes = vec![TrieNode::default()];
        let mut byte_tokens: [Option<u32>; 256] = [None; 256];
        let mut min_score = 0.0f32;
        let mut has_min = false;

        let mut token_types = Vec::with_capacity(tokens.len());
        let mut special_lookup: HashMap<String, u32> = HashMap::with_capacity(tokens.len());
        let mut kana_token_lookup: HashMap<char, u32> = HashMap::new();
        for (idx, tok) in tokens.iter().enumerate() {
            special_lookup.insert(tok.clone(), idx as u32);
            if let Some(ch) = parse_char_kana_token(tok) {
                kana_token_lookup.insert(ch, idx as u32);
            }
            if let Some(b) = parse_byte_token(tok) {
                byte_tokens[b as usize] = Some(idx as u32);
            }
            let ttype = ttypes.and_then(|t| t.get(idx).copied()).unwrap_or(1);
            token_types.push(ttype);
            // Insert ONLY normal pieces (`ttype == 1`) into the Viterbi trie so
            // untrusted user text containing `<Y_OUT>` / `<|...|>` cannot inject
            // control tokens. Special / user-defined tokens (`ttype == 3/4`) remain
            // accessible via `token_id()` and explicit exact-match `encode(tag, false)`.
            if ttype == 1 && !tok.is_empty() && !is_special_piece_str(tok) {
                let sc = scores.and_then(|s| s.get(idx).copied()).unwrap_or(-10.0);
                if !has_min || sc < min_score {
                    min_score = sc;
                    has_min = true;
                }
                let mut cur = 0usize;
                for &b in tok.as_bytes() {
                    if let Some(&(_, nxt)) = nodes[cur].next.iter().find(|&&(ch, _)| ch == b) {
                        cur = nxt;
                    } else {
                        let nxt = nodes.len();
                        nodes[cur].next.push((b, nxt));
                        nodes.push(TrieNode::default());
                        cur = nxt;
                    }
                }
                nodes[cur].piece = Some((idx as u32, sc));
            }
        }

        let unk_score = if has_min { min_score - 10.0 } else { -35.0 };

        Ok(Self {
            bos_id,
            eos_id,
            unk_id,
            vocab_size: tokens.len(),
            tokens: tokens.to_vec(),
            token_types,
            special_lookup,
            kana_token_lookup,
            nodes,
            byte_tokens,
            unk_score,
            add_dummy_prefix: true,
            char_kana_mode: false,
        })
    }

    pub fn is_dummy_prefix_disabled(&self) -> bool {
        !self.add_dummy_prefix
    }

    pub fn is_char_kana_mode(&self) -> bool {
        self.char_kana_mode
    }

    pub fn has_char_kana_tokens(&self) -> bool {
        !self.kana_token_lookup.is_empty()
    }

    /// Encodes a reading string deterministically using dedicated `<Y_KANA_x>` tokens
    /// when `yaime.reading_mode == "char_kana"` and the vocabulary defines them.
    pub fn encode_char_kana(&self, reading: &str) -> Option<Vec<u32>> {
        if !self.char_kana_mode || self.kana_token_lookup.is_empty() {
            return None;
        }
        let mut out = Vec::with_capacity(reading.chars().count());
        for ch in reading.chars() {
            if let Some(&id) = self.kana_token_lookup.get(&ch) {
                out.push(id);
            } else {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                for &b in s.as_bytes() {
                    if let Some(bid) = self.byte_tokens[b as usize] {
                        out.push(bid);
                    } else {
                        out.push(self.unk_id);
                    }
                }
            }
        }
        Some(out)
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.special_lookup.get(token).copied()
    }

    pub fn is_control_or_special(&self, id: u32) -> bool {
        if id == self.bos_id || id == self.eos_id || id == self.unk_id {
            return true;
        }
        let idx = id as usize;
        if self.token_types.get(idx) == Some(&3) {
            return true;
        }
        self.tokens
            .get(idx)
            .is_some_and(|t| is_special_piece_str(t))
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            if id == self.bos_id || id == self.eos_id || id == self.unk_id {
                continue;
            }
            let idx = id as usize;
            if self.token_types.get(idx) == Some(&3) {
                continue;
            }
            let Some(tok) = self.tokens.get(idx) else {
                continue;
            };
            if let Some(b) = parse_byte_token(tok) {
                bytes.push(b);
            } else {
                bytes.extend_from_slice(tok.as_bytes());
            }
        }
        let decoded = String::from_utf8_lossy(&bytes).replace('\u{2581}', " ");
        if let Some(rest) = decoded.strip_prefix(' ') {
            rest.to_string()
        } else {
            decoded
        }
    }

    pub fn encode(&self, text: &str, leading_sp: bool) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        if !leading_sp {
            if let Some(&id) = self.special_lookup.get(text) {
                let ttype = self.token_types.get(id as usize).copied().unwrap_or(1);
                if ttype == 3 || ttype == 4 {
                    return vec![id];
                }
            }
        }
        let mut normalized = text.replace(' ', "\u{2581}");
        if leading_sp && !normalized.starts_with('\u{2581}') {
            normalized.insert(0, '\u{2581}');
        }

        let bytes = normalized.as_bytes();
        let n = bytes.len();
        let mut best_score = vec![f32::NEG_INFINITY; n + 1];
        let mut back_prev = vec![0usize; n + 1];
        // u32::MAX marks single-char byte/unk fallback
        let mut back_tok = vec![u32::MAX; n + 1];
        best_score[0] = 0.0;

        for (pos, ch) in normalized.char_indices() {
            let base_sc = best_score[pos];
            if base_sc == f32::NEG_INFINITY {
                continue;
            }
            // Fallback over 1 UTF-8 scalar value.
            let char_end = pos + ch.len_utf8();
            let fb_sc = base_sc + self.unk_score;
            if fb_sc > best_score[char_end] {
                best_score[char_end] = fb_sc;
                back_prev[char_end] = pos;
                back_tok[char_end] = u32::MAX;
            }

            // Walk piece trie from `pos`.
            let mut node_idx = 0usize;
            for (rel_p, &b) in bytes[pos..n].iter().enumerate() {
                let p = pos + rel_p;
                let Some(&(_, nxt)) = self.nodes[node_idx].next.iter().find(|&&(cb, _)| cb == b)
                else {
                    break;
                };
                node_idx = nxt;
                if let Some((tok_id, tok_sc)) = self.nodes[node_idx].piece {
                    let end = p + 1;
                    let cand_sc = base_sc + tok_sc;
                    if cand_sc > best_score[end] {
                        best_score[end] = cand_sc;
                        back_prev[end] = pos;
                        back_tok[end] = tok_id;
                    }
                }
            }
        }

        let mut spans: Vec<(usize, usize, u32)> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let prev = back_prev[cur];
            let tok = back_tok[cur];
            spans.push((prev, cur, tok));
            cur = prev;
        }
        spans.reverse();

        let mut out = Vec::with_capacity(spans.len() + 2);
        for (start, end, tok) in spans {
            if tok != u32::MAX {
                out.push(tok);
            } else {
                let slice = &bytes[start..end];
                if slice.iter().all(|&b| self.byte_tokens[b as usize].is_some()) {
                    for &b in slice {
                        out.push(self.byte_tokens[b as usize].unwrap());
                    }
                } else {
                    out.push(self.unk_id);
                }
            }
        }
        out
    }
}
