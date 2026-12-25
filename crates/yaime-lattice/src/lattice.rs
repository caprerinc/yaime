use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};
use std::sync::Arc;

use yaime_dict::{
    Dictionary, LanguageOverride, UserStore, POS_CLASS_BOUND, POS_CLASS_COUNTER,
    POS_CLASS_FINAL_PARTICLE, POS_CLASS_OTHER, POS_CLASS_PARTICLE, POS_CLASS_PERSON_NAME,
    POS_CLASS_PREFIX, POS_CLASS_SAHEN_SURU, POS_CLASS_SUFFIX,
};
use yaime_spacing::{format_tokens, RenderedToken, SpacingOptions, SpanKind, SurroundingContext};

use crate::context::{detect_code_cursor_region, CodeCursorRegion, ContextProfile};
use crate::romaji::{
    hiragana_to_katakana, is_clean_romaji_syllables, parse_romaji_span, KanaUnit,
};
use crate::tokenizer::{
    is_clean_code_phrase_token, is_explicit_title_all_caps, scan_code_and_number_spans_with_opts,
    SpanScanOptions,
};

const INF_COST: i64 = i64::MAX / 8;

#[derive(Debug, Clone, Default)]
pub struct ProfileHints {
    pub profile_topics: u32,
    pub ja_keywords: HashMap<String, Vec<String>>,
    pub latin_terms: HashMap<String, String>,
    pub avoid_surfaces: HashSet<String>,
}

#[derive(Debug, Clone)]
pub struct ConvertOptions {
    pub auto_english: bool,
    pub typo_correction: bool,
    pub live_conversion: bool,
    pub flush_trailing_n: bool,
    pub agent_notation: bool,
    pub is_code_safe: bool,
    pub code_safe_ascii_first: bool,
    pub kana_english_candidates: bool,
    pub spacing: SpacingOptions,
    pub surrounding: SurroundingContext,
    pub apply_right_boundary: bool,
    pub field_context_left: Option<String>,
    pub field_context_right: Option<String>,
    pub profile_hints: Option<Arc<ProfileHints>>,
    pub suppressed_typo_ranges: Vec<(usize, usize)>,
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            auto_english: true,
            typo_correction: true,
            live_conversion: true,
            flush_trailing_n: false,
            agent_notation: true,
            is_code_safe: false,
            code_safe_ascii_first: true,
            kana_english_candidates: false,
            spacing: SpacingOptions::default(),
            surrounding: SurroundingContext::default(),
            apply_right_boundary: false,
            field_context_left: None,
            field_context_right: None,
            profile_hints: None,
            suppressed_typo_ranges: Vec::new(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct LatticeNode {
    pub start: usize,
    pub end: usize,
    pub surface: String,
    pub reading: String,
    pub kind: SpanKind,
    pub lid: u16,
    pub rid: u16,
    pub word_cost: i32,
    pub space_bridge: bool,
    pub typo_note: Option<String>,
    pub uncorrected_surface: Option<String>,
    pub correction_kind: Option<&'static str>,
}

#[derive(Debug, Clone)]
pub struct PathCandidate {
    pub surface: String,
    pub unspaced: String,
    pub spaced_changed: bool,
    pub nodes: Vec<LatticeNode>,
    pub total_cost: i64,
    pub typo_note: Option<String>,
    pub source_label: String,
}

#[derive(Debug, Clone)]
pub struct BunsetsuClause {
    pub raw_start: usize,
    pub raw_end: usize,
    pub nodes: Vec<LatticeNode>,
    pub surface: String,
    pub unspaced: String,
    pub reading: String,
    pub typo_note: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ClauseCandidate {
    pub surface: String,
    pub source: String,
    pub annotation: String,
    pub reading: String,
    pub primary_kind: SpanKind,
    pub is_learnable: bool,
    pub morphemes: Vec<(String, String, SpanKind)>,
}

const COMMON_SHORT_EN_WORDS: &[&str] = &[
    "a", "i", "am", "an", "as", "at", "be", "by", "do", "go", "he", "hi", "if", "in", "is", "it",
    "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we",
    "and", "are", "but", "can", "for", "had", "has", "her", "him", "his", "how", "not", "now",
    "one", "our", "out", "own", "she", "the", "too", "two", "use", "was", "way", "who", "why", "you",
];

const COMMON_SHORT_CODE_TOKENS: &[&str] = &[
    "api", "awk", "buf", "cat", "cli", "cmp", "cpu", "css", "def", "dev", "div", "dns", "doc",
    "dom", "elf", "env", "eof", "err", "etc", "fmt", "gif", "git", "gpu", "gui", "http", "id",
    "ids", "img", "init", "int", "io", "ip", "json", "jwt", "key", "len", "let", "lib", "log",
    "ls", "mac", "man", "max", "min", "mod", "msg", "mut", "nav", "npm", "npx", "null", "opt",
    "os", "pdf", "pid", "pkg", "poc", "pos", "pr", "pub", "pwd", "raw", "ref", "req", "res",
    "rm", "rpc", "sdk", "sed", "sh", "sql", "src", "ssh", "std", "str", "svg", "tar", "tcp",
    "tif", "tls", "tmp", "tty", "udp", "ui", "url", "usd", "usr", "utf", "ux", "val", "var",
    "vec", "vi", "vim", "vm", "vpn", "waf", "xml", "yml",
];

fn is_short_code_or_en_ident(lower: &str, dict: &Dictionary) -> bool {
    dict.lookup_en_exact(lower).is_some()
        || COMMON_SHORT_EN_WORDS.contains(&lower)
        || COMMON_SHORT_CODE_TOKENS.contains(&lower)
}

fn is_en_or_code_compound(lower: &str, dict: &Dictionary) -> bool {
    (4..=16).contains(&lower.len())
        && lower.bytes().all(|b| b.is_ascii_lowercase())
        && (2..=lower.len() - 2).any(|k| {
            let l = &lower[..k];
            let r = &lower[k..];
            !matches!(
                l,
                "so" | "do" | "go" | "he" | "hi" | "me" | "no" | "to" | "we" | "be" | "by"
                    | "my" | "an" | "in" | "on" | "at" | "as" | "if" | "is" | "it" | "of" | "or"
            ) && is_short_code_or_en_ident(l, dict)
                && is_short_code_or_en_ident(r, dict)
                && (COMMON_SHORT_CODE_TOKENS.contains(&l)
                    || COMMON_SHORT_CODE_TOKENS.contains(&r)
                    || !is_clean_romaji_syllables(l)
                    || !is_clean_romaji_syllables(r))
        })
}

fn left_ends_with_en_phrase(left: &str) -> bool {
    if !left.ends_with(' ') {
        return false;
    }
    let trimmed = left.trim_end();
    let Some(last) = trimmed.chars().last() else {
        return false;
    };
    if !last.is_ascii_alphanumeric() && !matches!(last, '.' | ',' | '!' | '?' | '\'' | ')' | ']') {
        return false;
    }
    // Disallow English-phrase continuation if the current sentence contains CJK text
    // (e.g. "今日は Decisions API ", "Gemini に Decisions API ", "今日は hello world ").
    let current_sentence = trimmed
        .rsplit(['\n', '。', '？', '！'])
        .next()
        .unwrap_or(trimmed);
    if current_sentence.chars().any(yaime_spacing::is_cjk_text) {
        return false;
    }
    // Collect trailing ASCII-only multi-word phrase segment bounded before any non-ASCII char or sentence stop.
    let ascii_tail: String = trimmed
        .chars()
        .rev()
        .take_while(|c| c.is_ascii() && *c != '\n')
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();
    let mut ascii_word_count = 0usize;
    let mut lowercase_start_words = 0usize;
    for tok in ascii_tail.split_whitespace() {
        if let Some(first_alpha) = tok.bytes().find(|b| b.is_ascii_alphabetic()) {
            ascii_word_count += 1;
            if first_alpha.is_ascii_lowercase() {
                lowercase_start_words += 1;
            }
        }
    }
    ascii_word_count >= 2 && lowercase_start_words >= 1
}

fn chunk_inner_is_en_or_num(chunk: &str, dict: &Dictionary) -> bool {
    let cb = chunk.as_bytes();
    let mut rel_s = 0usize;
    while rel_s < cb.len() && matches!(cb[rel_s], b'[' | b'(' | b'{' | b'"' | b'\'') {
        rel_s += 1;
    }
    let mut rel_e = cb.len();
    while rel_e > rel_s {
        if matches!(
            cb[rel_e - 1],
            b',' | b'.' | b'!' | b'?' | b';' | b':' | b']' | b')' | b'}' | b'"' | b'\''
        ) {
            let stripped_close_paren = cb[rel_e - 1] == b')';
            rel_e -= 1;
            if stripped_close_paren && rel_e > rel_s && cb[rel_e - 1] == b'(' {
                rel_e -= 1;
            }
        } else {
            break;
        }
    }
    if rel_s >= rel_e {
        return false;
    }
    let core = &chunk[rel_s..rel_e];
    let lower = core.to_ascii_lowercase();
    dict.lookup_en_exact(&lower).is_some()
        || COMMON_SHORT_EN_WORDS.contains(&lower.as_str())
        || is_ascii_contraction(core)
        || is_en_compound(&lower, dict)
        || is_en_derived_word(&lower, dict)
        || (core
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b',' | b'-'))
            && core.bytes().any(|b| b.is_ascii_digit()))
}

pub fn convert_nbest(
    raw: &str,
    dict: &Dictionary,
    user_store: &UserStore,
    opts: &ConvertOptions,
    top_k: usize,
    forced_splits: &[usize],
) -> Vec<PathCandidate> {
    if raw.is_empty() {
        return Vec::new();
    }

    let sentence_start = opts
        .surrounding
        .left
        .as_deref()
        .map(|s| {
            let trimmed = s.trim_end();
            trimmed.is_empty()
                || trimmed.ends_with('。')
                || trimmed.ends_with('、')
                || trimmed.ends_with('？')
                || trimmed.ends_with('！')
                || trimmed.ends_with('.')
                || trimmed.ends_with('?')
                || trimmed.ends_with('!')
        })
        .unwrap_or(true);

    let mut nodes = build_lattice(raw, dict, user_store, opts, forced_splits);
    if let Some(ref prof) = opts.profile_hints {
        if !prof.avoid_surfaces.is_empty() {
            nodes.retain(|n| {
                n.kind == SpanKind::Bos
                    || n.kind == SpanKind::Eos
                    || !(n.correction_kind.is_some() && prof.avoid_surfaces.contains(&n.surface))
            });
            for n in &mut nodes {
                if n.kind != SpanKind::Bos
                    && n.kind != SpanKind::Eos
                    && prof.avoid_surfaces.contains(&n.surface)
                {
                    n.word_cost = n.word_cost.saturating_add(3000);
                }
            }
        }
    }
    let now_ts = yaime_dict::user_store::now_unix_secs();
    let eos_idx = nodes.len() - 1;
    let mut nodes_by_start: Vec<Vec<usize>> = vec![Vec::new(); raw.len() + 1];
    let mut nodes_by_end: Vec<Vec<usize>> = vec![Vec::new(); raw.len() + 1];

    for (idx, n) in nodes.iter().enumerate() {
        if n.kind != SpanKind::Bos && n.kind != SpanKind::Eos {
            nodes_by_start[n.start].push(idx);
            nodes_by_end[n.end].push(idx);
        }
    }
    nodes_by_end[0].push(0); // BOS
    nodes_by_start[raw.len()].push(eos_idx); // EOS

    // Forward Viterbi in ascending end-byte order
    let mut order: Vec<usize> = (0..nodes.len()).collect();
    order.sort_by_key(|&i| (nodes[i].end, nodes[i].start, i));

    let mut fwd_cost = vec![INF_COST; nodes.len()];
    let mut best_prev = vec![usize::MAX; nodes.len()];
    fwd_cost[0] = 0;

    for &curr_idx in &order {
        if curr_idx == 0 {
            continue;
        }
        let curr = &nodes[curr_idx];
        let mut best = INF_COST;
        let mut best_p = usize::MAX;
        for &prev_idx in &nodes_by_end[curr.start] {
            let prev = &nodes[prev_idx];
            if fwd_cost[prev_idx] >= INF_COST / 2 {
                continue;
            }
            let tcost = transition_cost(
                prev,
                curr,
                dict,
                user_store,
                sentence_start,
                opts.flush_trailing_n,
                now_ts,
            );
            if tcost >= INF_COST / 2 {
                continue;
            }
            let cand = fwd_cost[prev_idx] + tcost + curr.word_cost as i64;
            if cand < best {
                best = cand;
                best_p = prev_idx;
            }
        }
        fwd_cost[curr_idx] = best;
        best_prev[curr_idx] = best_p;
    }

    if fwd_cost[eos_idx] >= INF_COST / 2 {
        return Vec::new();
    }

    if top_k == 1 {
        let mut rev_path = Vec::new();
        let mut cur = best_prev[eos_idx];
        while cur != 0 && cur != usize::MAX {
            rev_path.push(cur);
            cur = best_prev[cur];
        }
        let mut path_nodes: Vec<LatticeNode> =
            rev_path.iter().rev().map(|&idx| nodes[idx].clone()).collect();
        path_nodes.retain(|n| n.kind != SpanKind::Bos && n.kind != SpanKind::Eos);

        let tokens: Vec<RenderedToken> = path_nodes
            .iter()
            .map(|n| RenderedToken {
                surface: n.surface.clone(),
                kind: n.kind,
            })
            .collect();
        let formatted = format_tokens(
            &tokens,
            &opts.surrounding,
            opts.spacing,
            opts.apply_right_boundary,
        );
        let typo_note = path_nodes.iter().find_map(|n| n.typo_note.clone());
        let source_label = classify_path_source(&path_nodes, typo_note.is_some());
        return vec![PathCandidate {
            surface: formatted.text,
            unspaced: formatted.unspaced,
            spaced_changed: formatted.spaced_changed,
            nodes: path_nodes,
            total_cost: fwd_cost[eos_idx],
            typo_note,
            source_label,
        }];
    }

    // Backward A* from EOS to BOS
    #[derive(Clone, Eq, PartialEq)]
    struct State {
        f_cost: i64,
        g_cost: i64,
        head_idx: usize,
        rev_path: Vec<usize>,
    }

    impl Ord for State {
        fn cmp(&self, other: &Self) -> std::cmp::Ordering {
            self.f_cost
                .cmp(&other.f_cost)
                .then_with(|| self.g_cost.cmp(&other.g_cost))
        }
    }

    impl PartialOrd for State {
        fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(other))
        }
    }

    let mut heap: BinaryHeap<Reverse<State>> = BinaryHeap::new();
    heap.push(Reverse(State {
        f_cost: fwd_cost[eos_idx],
        g_cost: 0,
        head_idx: eos_idx,
        rev_path: Vec::new(),
    }));

    let mut results = Vec::new();
    let mut seen_surfaces = HashSet::new();
    let mut iterations = 0usize;
    let max_iterations = 4096usize;

    while let Some(Reverse(state)) = heap.pop() {
        iterations += 1;
        if iterations > max_iterations || results.len() >= top_k {
            break;
        }

        if state.head_idx == 0 {
            let mut path_nodes: Vec<LatticeNode> = state
                .rev_path
                .iter()
                .rev()
                .map(|&idx| nodes[idx].clone())
                .collect();
            // Drop any trailing BOS/EOS if accidentally present
            path_nodes.retain(|n| n.kind != SpanKind::Bos && n.kind != SpanKind::Eos);

            let tokens: Vec<RenderedToken> = path_nodes
                .iter()
                .map(|n| RenderedToken {
                    surface: n.surface.clone(),
                    kind: n.kind,
                })
                .collect();
            let formatted = format_tokens(
                &tokens,
                &opts.surrounding,
                opts.spacing,
                opts.apply_right_boundary,
            );
            if seen_surfaces.insert(formatted.text.clone()) {
                let typo_note = path_nodes.iter().find_map(|n| n.typo_note.clone());
                let source_label = classify_path_source(&path_nodes, typo_note.is_some());
                results.push(PathCandidate {
                    surface: formatted.text,
                    unspaced: formatted.unspaced,
                    spaced_changed: formatted.spaced_changed,
                    nodes: path_nodes,
                    total_cost: state.g_cost,
                    typo_note,
                    source_label,
                });
            }
            continue;
        }

        let curr = &nodes[state.head_idx];
        for &prev_idx in &nodes_by_end[curr.start] {
            if fwd_cost[prev_idx] >= INF_COST / 2 {
                continue;
            }
            let prev = &nodes[prev_idx];
            let tcost = transition_cost(
                prev,
                curr,
                dict,
                user_store,
                sentence_start,
                opts.flush_trailing_n,
                now_ts,
            );
            if tcost >= INF_COST / 2 {
                continue;
            }
            let new_g = state.g_cost + tcost + curr.word_cost as i64;
            let new_f = fwd_cost[prev_idx] + new_g;
            let mut next_rev = state.rev_path.clone();
            if state.head_idx != eos_idx {
                next_rev.push(state.head_idx);
            }
            heap.push(Reverse(State {
                f_cost: new_f,
                g_cost: new_g,
                head_idx: prev_idx,
                rev_path: next_rev,
            }));
        }
    }

    results
}

fn classify_path_source(nodes: &[LatticeNode], has_typo: bool) -> String {
    if has_typo {
        return "✨ 誤字補正".to_string();
    }
    let has_en = nodes.iter().any(|n| n.kind.is_english_like());
    let has_ja = nodes
        .iter()
        .any(|n| matches!(n.kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback));
    match (has_ja, has_en) {
        (true, true) => "日英自動".to_string(),
        (false, true) => "自動英字".to_string(),
        _ => "逐次".to_string(),
    }
}

fn is_ascii_en_punct_surface(s: &str) -> bool {
    matches!(
        s,
        "," | "." | "!" | "?" | ";" | ":" | "[" | "]" | "(" | ")" | "{" | "}" | "\"" | "'" | "/>"
    )
}

fn transition_cost(
    prev: &LatticeNode,
    curr: &LatticeNode,
    dict: &Dictionary,
    user_store: &UserStore,
    sentence_start: bool,
    flush_trailing_n: bool,
    now_ts: u64,
) -> i64 {
    if curr.space_bridge && !(prev.kind.is_english_like() || prev.kind == SpanKind::Number) {
        return INF_COST;
    }
    if prev.space_bridge
        && !(curr.kind.is_english_like()
            || curr.kind == SpanKind::Number
            || curr.kind == SpanKind::Eos)
    {
        return INF_COST;
    }

    if prev.kind == SpanKind::Space || curr.kind == SpanKind::Space {
        if prev.space_bridge || curr.space_bridge {
            if (prev.kind == SpanKind::EnCode && is_ascii_en_punct_surface(&prev.surface))
                || (curr.kind == SpanKind::EnCode && is_ascii_en_punct_surface(&curr.surface))
            {
                return -2500;
            }
            return if curr.kind == SpanKind::Eos { -200 } else { 0 };
        }
        return 100;
    }

    let mut cost = dict.connection_cost(prev.rid, curr.lid) as i64;
    let prev_cls = dict.pos_class(prev.rid);
    let curr_cls = dict.pos_class(curr.lid);

    // Sentence-initial POS constraints (Mozc assumes upstream lattice boundary priors)
    if prev.kind == SpanKind::Bos && matches!(curr.kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback) {
        match curr_cls {
            POS_CLASS_SUFFIX => cost += 2800,
            POS_CLASS_BOUND => cost += 1600,
            POS_CLASS_PARTICLE if sentence_start => cost += 1800,
            _ => {}
        }
    }

    // Utterance-final POS priors (`connection_single_column.txt` leaves ->EOS at 0 for all POS)
    if curr.kind == SpanKind::Eos && matches!(prev.kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback) {
        let nominal_eos_suffix = matches!(
            prev.surface.as_str(),
            "内" | "外" | "上" | "下" | "側" | "版" | "化" | "用" | "向け" | "別" | "製"
                | "系" | "風" | "型" | "歴"
        );
        match prev_cls {
            POS_CLASS_FINAL_PARTICLE => cost -= 1750,
            POS_CLASS_SUFFIX if !nominal_eos_suffix => cost += 600,
            POS_CLASS_BOUND if !nominal_eos_suffix => cost += 500,
            _ => {}
        }
        if flush_trailing_n
            && prev_cls == POS_CLASS_BOUND
            && prev.reading == "い"
            && prev.surface == "い"
        {
            cost += 2200;
        }
    }

    // Numeric / unit (`80ms`, `12:45`, `100`) and English -> Japanese suffix / bound constraints
    let prev_is_numeric = prev.kind == SpanKind::Number
        || (prev.kind == SpanKind::EnCode
            && prev
                .surface
                .as_bytes()
                .first()
                .map(|b| b.is_ascii_digit())
                .unwrap_or(false));
    if prev_is_numeric && curr.kind == SpanKind::JaMorpheme {
        if matches!(
            curr.surface.as_str(),
            "以内" | "以上" | "以下" | "未満" | "前後" | "程度" | "ほど" | "ぐらい" | "くらい" | "ぶり" | "おき"
        ) {
            cost -= 900;
        } else if curr_cls == POS_CLASS_BOUND {
            cost += 1200;
        }
        if curr.reading == "いない" && curr.surface != "以内" {
            cost += 1400;
        }
        if prev.surface.contains(':') && curr.reading == "に" && curr.surface == "二" {
            cost += 1800;
        }
    } else if prev.kind.is_english_like()
        && matches!(curr.kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback)
    {
        if curr.reading == "ん" && matches!(curr.surface.as_str(), "ん" | "ン") {
            return INF_COST;
        }
        let is_productive_nominal = matches!(
            curr.surface.as_str(),
            "内" | "外" | "上" | "下" | "側" | "版" | "化" | "用" | "向け" | "別" | "製" | "系" | "風" | "型" | "歴" | "表"
        );
        match curr_cls {
            POS_CLASS_SUFFIX => {
                if is_productive_nominal {
                    cost -= 350;
                } else {
                    cost += 150;
                }
            }
            POS_CLASS_BOUND => {
                if is_productive_nominal {
                    cost -= 350;
                } else {
                    cost += 1200;
                }
            }
            _ => {}
        }
        if curr_cls == POS_CLASS_PARTICLE {
            cost -= 450;
        } else if curr.surface.starts_with('デ') && curr.reading.starts_with('で') {
            let after_de = &curr.reading['で'.len_utf8()..];
            if after_de.chars().count() >= 5
                && dict
                    .lookup_ja_exact(after_de)
                    .iter()
                    .any(|e| is_pure_katakana(&e.surface))
            {
                cost += 1400;
            }
        }
        if curr.reading == "ない" && curr.surface == "ない" {
            cost += 1400;
        }
        if curr.surface == "化" && curr.reading == "か" {
            cost -= 1200;
        } else if curr.reading == "か"
            && curr.surface == "か"
            && !prev.surface.ends_with('?')
        {
            cost += 1400;
        }
    }

    // Never glue standalone `ん`/`ン` directly after katakana or chōonpu (`マイグレーショ` + `ん`)
    if matches!(curr.kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback)
        && curr.reading == "ん"
        && matches!(curr.surface.as_str(), "ん" | "ン")
        && prev
            .surface
            .chars()
            .last()
            .is_some_and(|c| ('\u{30A1}'..='\u{30F6}').contains(&c) || c == 'ー')
    {
        return INF_COST;
    }

    // Disfavor compound particle `によって` immediately before motion verbs (`寄って行く`)
    if prev.surface == "によって"
        && (curr.reading.starts_with("いき")
            || curr.reading.starts_with("いく")
            || curr.reading.starts_with("きま")
            || curr.reading.starts_with("きた"))
    {
        cost += 1800;
    }

    // Disfavor ungrammatical case particle `が` + sentence-final particle `わ` (`OSがわ` vs `OS側`)
    if prev.kind == SpanKind::JaMorpheme
        && prev_cls == POS_CLASS_PARTICLE
        && prev.surface == "が"
        && curr.kind == SpanKind::JaMorpheme
        && curr_cls == POS_CLASS_FINAL_PARTICLE
        && curr.surface == "わ"
    {
        cost += 1800;
    }

    // Particle -> nominal suffix constraint (prevents `先程の県ですが` over `先ほどの件ですが`)
    if prev.kind == SpanKind::JaMorpheme
        && prev_cls == POS_CLASS_PARTICLE
        && curr.kind == SpanKind::JaMorpheme
        && curr_cls == POS_CLASS_SUFFIX
    {
        if matches!(
            prev.surface.as_str(),
            "の" | "を" | "が" | "に" | "は" | "で" | "と" | "も" | "へ"
        ) {
            cost += 2600;
        } else {
            cost += 1800;
        }
    }

    if prev.kind == SpanKind::JaMorpheme
        && prev.surface == "の"
        && curr.kind == SpanKind::JaMorpheme
        && curr.reading == "けん"
        && curr.surface == "県"
    {
        cost += 2200;
    }

    // Productive `〜表` suffix after English terms or Katakana loanwords (`ティア表`, `スキル表`,
    // `Type-C 表`), while keeping vote-related Katakana words (`アンチ票`, `ファン票`, etc.) unaffected.
    if curr.kind == SpanKind::JaMorpheme
        && curr_cls == POS_CLASS_SUFFIX
        && curr.reading == "ひょう"
        && curr.surface == "表"
    {
        let is_katakana_table_head = matches!(
            prev.kind,
            SpanKind::JaMorpheme | SpanKind::JaKanaFallback
        ) && prev.surface.chars().count() >= 2
            && is_pure_katakana(&prev.surface)
            && !matches!(
                prev.surface.as_str(),
                "アンチ" | "ファン" | "ネット" | "コア" | "ライト" | "タレント" | "リアル"
            );
        if prev.kind.is_english_like() || is_katakana_table_head {
            cost -= 480;
        }
    }

    // ASCII punctuation attaches cleanly inside English/code phrases (`Hello,`, `so.`, `[1,`, `3];`)
    if curr.kind == SpanKind::EnCode && is_ascii_en_punct_surface(&curr.surface) {
        let is_open_bracket = matches!(curr.surface.as_str(), "[" | "(" | "{" | "\"");
        if is_open_bracket {
            if matches!(
                prev.kind,
                SpanKind::Bos | SpanKind::Space | SpanKind::EnCode | SpanKind::EnWord | SpanKind::Number
            ) {
                cost -= 2900;
            } else {
                return INF_COST;
            }
        } else if prev.kind.is_english_like() || prev.kind == SpanKind::Number {
            cost -= 2900;
        } else {
            return INF_COST;
        }
    }
    if prev.kind == SpanKind::EnCode
        && matches!(prev.surface.as_str(), "[" | "(" | "{" | "\"" | "'")
        && (curr.kind.is_english_like() || curr.kind == SpanKind::Number)
    {
        cost -= 1800;
    }

    if prev.kind != SpanKind::Bos && curr.kind != SpanKind::Eos {
        let prev_en = prev.kind.is_english_like() || prev.kind == SpanKind::Number;
        let curr_en = curr.kind.is_english_like() || curr.kind == SpanKind::Number;
        if prev_en != curr_en && !prev.kind.is_japanese_punct() && !curr.kind.is_japanese_punct() {
            cost += 220;
        }
        let pair_bonus = user_store.pair_learning_cost_bonus_at(
            prev.surface.trim(),
            &prev.reading,
            &curr.reading,
            curr.surface.trim(),
            now_ts,
        );
        cost -= pair_bonus as i64;
    }
    cost
}

pub fn group_bunsetsu(
    path: &[LatticeNode],
    dict: &Dictionary,
    opts: &ConvertOptions,
    forced_splits: &[usize],
) -> Vec<BunsetsuClause> {
    if path.is_empty() {
        return Vec::new();
    }

    let mut groups: Vec<Vec<LatticeNode>> = Vec::new();
    for node in path {
        if groups.is_empty() {
            groups.push(vec![node.clone()]);
            continue;
        }
        let prev_group = groups.last().unwrap();
        let prev = prev_group.last().unwrap();

        let start_new = if forced_splits.contains(&node.start) {
            true
        } else if node.kind == SpanKind::Space {
            false
        } else if prev.kind == SpanKind::Space {
            true
        } else if prev.kind == SpanKind::JaPunctOpen || node.kind.is_japanese_punct() {
            false
        } else if node.kind.is_english_like() || node.kind == SpanKind::Number {
            // Merge adjacent EN/Number nodes only if no boundary? Start new bunsetsu per EN word/number
            true
        } else if node.kind == SpanKind::JaPendingRomaji {
            false
        } else if matches!(node.kind, SpanKind::JaMorpheme | SpanKind::JaKanaFallback) {
            let curr_cls = dict.pos_class(node.lid);
            let prev_cls = dict.pos_class(prev.lid);
            match curr_cls {
                POS_CLASS_OTHER
                | POS_CLASS_SUFFIX
                | POS_CLASS_BOUND
                | POS_CLASS_FINAL_PARTICLE
                | POS_CLASS_PARTICLE
                | POS_CLASS_COUNTER => false,
                POS_CLASS_PREFIX => prev_cls != POS_CLASS_PREFIX,
                POS_CLASS_SAHEN_SURU => {
                    !(prev.rid == dict.header.pos_noun_sahen || prev.kind.is_english_like())
                }
                _ => {
                    // Normal content / person-name words start a new clause unless previous was
                    // a prefix or consecutive unknown-kana fallback letters.
                    !(prev_cls == POS_CLASS_PREFIX
                        || (prev.kind == SpanKind::JaKanaFallback
                            && node.kind == SpanKind::JaKanaFallback))
                }
            }
        } else {
            false
        };

        if start_new {
            groups.push(vec![node.clone()]);
        } else {
            groups.last_mut().unwrap().push(node.clone());
        }
    }

    let num_groups = groups.len();
    groups
        .into_iter()
        .enumerate()
        .map(|(idx, nodes)| {
            let raw_start = nodes.first().map(|n| n.start).unwrap_or(0);
            let raw_end = nodes.last().map(|n| n.end).unwrap_or(0);
            let tokens: Vec<RenderedToken> = nodes
                .iter()
                .map(|n| RenderedToken {
                    surface: n.surface.clone(),
                    kind: n.kind,
                })
                .collect();
            let ctx = SurroundingContext {
                left: if idx == 0 {
                    opts.surrounding.left.clone()
                } else {
                    None
                },
                right: if idx + 1 == num_groups {
                    opts.surrounding.right.clone()
                } else {
                    None
                },
            };
            let formatted = format_tokens(
                &tokens,
                &ctx,
                opts.spacing,
                idx + 1 == num_groups && opts.apply_right_boundary,
            );
            let reading: String = nodes.iter().map(|n| n.reading.as_str()).collect();
            let typo_note = nodes.iter().find_map(|n| n.typo_note.clone());
            BunsetsuClause {
                raw_start,
                raw_end,
                nodes,
                surface: formatted.text,
                unspaced: formatted.unspaced,
                reading,
                typo_note,
            }
        })
        .collect()
}

fn extract_morphemes(nodes: &[LatticeNode]) -> Vec<(String, String, SpanKind)> {
    nodes
        .iter()
        .filter(|n| !matches!(n.kind, SpanKind::Bos | SpanKind::Eos | SpanKind::Space))
        .map(|n| (n.reading.clone(), n.surface.clone(), n.kind))
        .collect()
}

pub fn candidates_for_clause(
    raw_clause: &str,
    dict: &Dictionary,
    user_store: &UserStore,
    opts: &ConvertOptions,
    surrounding: &SurroundingContext,
) -> Vec<ClauseCandidate> {
    if raw_clause.is_empty() {
        return Vec::new();
    }
    let mut local_opts = opts.clone();
    local_opts.surrounding = surrounding.clone();
    local_opts.apply_right_boundary = false;
    local_opts.flush_trailing_n = true;
    local_opts.suppressed_typo_ranges.clear();

    let mut out: Vec<ClauseCandidate> = Vec::new();
    let paths = convert_nbest(raw_clause, dict, user_store, &local_opts, 16, &[]);

    if let Some(best) = paths.first() {
        let primary_kind = best
            .nodes
            .first()
            .map(|n| n.kind)
            .unwrap_or(SpanKind::JaMorpheme);
        let reading: String = best.nodes.iter().map(|n| n.reading.as_str()).collect();
        let annotation = best.typo_note.clone().unwrap_or_default();
        let learnable = !primary_kind.is_english_like() && primary_kind != SpanKind::Number;
        let morphemes = extract_morphemes(&best.nodes);
        push_clause_cand(
            &mut out,
            &best.surface,
            &best.source_label,
            &annotation,
            &reading,
            primary_kind,
            learnable,
            morphemes,
        );
        if best.spaced_changed {
            push_clause_cand(
                &mut out,
                &best.unspaced,
                "スペースなし",
                "密着表記",
                &reading,
                primary_kind,
                false,
                Vec::new(),
            );
        }

        // If typo correction fired, put uncorrected raw / literal kana right at position #2
        if best.typo_note.is_some() {
            let uncorrected = best
                .nodes
                .iter()
                .find_map(|n| n.uncorrected_surface.as_deref())
                .unwrap_or(raw_clause);
            let literal_span = parse_romaji_span(raw_clause, 0, true);
            if primary_kind.is_english_like() {
                push_clause_cand(
                    &mut out,
                    uncorrected,
                    "入力通り",
                    "補正なし",
                    raw_clause,
                    SpanKind::EnUnknown,
                    false,
                    Vec::new(),
                );
            } else {
                push_clause_cand(
                    &mut out,
                    &literal_span.settled_kana,
                    "入力通り",
                    "補正前の読み",
                    &literal_span.settled_kana,
                    SpanKind::JaKanaFallback,
                    false,
                    Vec::new(),
                );
            }
        }
    }

    // Add single-reading exact dictionary / user / date / reading-correction candidates
    let span = parse_romaji_span(raw_clause, 0, true);
    for (sym_surf, sym_note) in symbol_candidates(raw_clause.trim(), &span.settled_kana) {
        push_clause_cand(
            &mut out,
            sym_surf,
            "記号",
            sym_note,
            raw_clause.trim(),
            SpanKind::JaPunctClose,
            false,
            Vec::new(),
        );
    }
    if !span.settled_kana.is_empty() && span.stray_positions.is_empty() {
        let kana = &span.settled_kana;
        for (surf, _score) in user_store.ranked_learned_surfaces(kana) {
            let formatted = format_single_surface(&surf, SpanKind::JaMorpheme, surrounding, opts.spacing);
            push_clause_cand(
                &mut out,
                &formatted,
                "学習",
                "",
                kana,
                SpanKind::JaMorpheme,
                true,
                vec![(kana.clone(), formatted.clone(), SpanKind::JaMorpheme)],
            );
        }
        for u in user_store.lookup_user_dict(kana) {
            let formatted = format_single_surface(&u.surface, SpanKind::JaMorpheme, surrounding, opts.spacing);
            push_clause_cand(
                &mut out,
                &formatted,
                "ユーザー辞書",
                u.note.as_deref().unwrap_or(""),
                kana,
                SpanKind::JaMorpheme,
                true,
                vec![(kana.clone(), formatted.clone(), SpanKind::JaMorpheme)],
            );
        }
        for corr in dict.lookup_ja_corrections(kana) {
            if !corr.surface.is_empty() {
                let formatted = format_single_surface(&corr.surface, SpanKind::JaMorpheme, surrounding, opts.spacing);
                push_clause_cand(
                    &mut out,
                    &formatted,
                    "読み訂正",
                    &corr.reason,
                    &corr.right_reading,
                    SpanKind::JaMorpheme,
                    true,
                    vec![(corr.right_reading.clone(), formatted.clone(), SpanKind::JaMorpheme)],
                );
            }
        }
        for (d_surf, d_note) in date_candidates(kana) {
            push_clause_cand(
                &mut out,
                &d_surf,
                "日付",
                &d_note,
                kana,
                SpanKind::JaMorpheme,
                false,
                Vec::new(),
            );
        }
    }

    // Merge and rank remaining N-best paths alongside exact dictionary lookups by effective cost
    // so inflected multi-morpheme verbs (e.g. `成った` / `鳴った`) rank ahead of obscure person names (`夏田`)
    // and obscure katakana words.
    let top_is_katakana = paths
        .first()
        .map(|p| is_pure_katakana(&p.surface))
        .unwrap_or(false);
    let raw_is_lower_ascii = raw_clause.bytes().all(|b| b.is_ascii_lowercase());
    let mut merged: Vec<(i64, ClauseCandidate)> = Vec::new();

    for p in paths.into_iter().skip(1) {
        let mut eff_cost = p.total_cost;
        if p.nodes
            .iter()
            .any(|n| dict.pos_class(n.lid) == POS_CLASS_PERSON_NAME)
        {
            eff_cost += 2800;
        }
        if p.nodes.len() == 1
            && raw_is_lower_ascii
            && !top_is_katakana
            && is_pure_katakana(&p.surface)
        {
            eff_cost += 1800;
        }
        let primary_kind = p
            .nodes
            .first()
            .map(|n| n.kind)
            .unwrap_or(SpanKind::JaMorpheme);
        let reading: String = p.nodes.iter().map(|n| n.reading.as_str()).collect();
        let learnable = !primary_kind.is_english_like() && primary_kind != SpanKind::Number;
        let morphemes = extract_morphemes(&p.nodes);
        merged.push((
            eff_cost,
            ClauseCandidate {
                surface: p.surface,
                source: p.source_label,
                annotation: p.typo_note.unwrap_or_default(),
                reading,
                primary_kind,
                is_learnable: learnable,
                morphemes,
            },
        ));
    }

    if !span.settled_kana.is_empty() && span.stray_positions.is_empty() {
        let kana = &span.settled_kana;
        let bos = dict.header.pos_bos_eos;
        for entry in dict.lookup_ja_exact(kana).into_iter().take(24) {
            let formatted =
                format_single_surface(&entry.surface, SpanKind::JaMorpheme, surrounding, opts.spacing);
            let mut eff_cost = dict.connection_cost(bos, entry.lid) as i64
                + (entry.cost as i64)
                + dict.connection_cost(entry.rid, bos) as i64;
            if dict.pos_class(entry.lid) == POS_CLASS_PERSON_NAME {
                eff_cost += 2800;
            }
            if raw_is_lower_ascii
                && !top_is_katakana
                && is_pure_katakana(&entry.surface)
                && entry.cost > 4500
            {
                eff_cost += 1800;
            }
            merged.push((
                eff_cost,
                ClauseCandidate {
                    surface: formatted.clone(),
                    source: "辞書".to_string(),
                    annotation: String::new(),
                    reading: kana.clone(),
                    primary_kind: SpanKind::JaMorpheme,
                    is_learnable: true,
                    morphemes: vec![(kana.clone(), formatted, SpanKind::JaMorpheme)],
                },
            ));
        }
    }

    merged.sort_by_key(|(cost, _)| *cost);
    for (_cost, c) in merged {
        push_clause_cand(
            &mut out,
            &c.surface,
            &c.source,
            &c.annotation,
            &c.reading,
            c.primary_kind,
            c.is_learnable,
            c.morphemes,
        );
    }

    if opts.kana_english_candidates && !out.is_empty() {
        let mut en_cands: Vec<(&'static str, String)> = Vec::new();
        if let Some(en) = crate::kana_en_map::lookup_english_spelling(&out[0].surface) {
            en_cands.push((en, out[0].surface.clone()));
        }
        if !span.settled_kana.is_empty() {
            let kata_reading = hiragana_to_katakana(&span.settled_kana);
            if let Some(en) = crate::kana_en_map::lookup_english_spelling(&kata_reading) {
                if !en_cands.iter().any(|(e, _)| *e == en) {
                    en_cands.push((en, kata_reading));
                }
            }
        }
        for (en, kata_src) in en_cands {
            let formatted =
                format_single_surface(en, SpanKind::EnWord, surrounding, opts.spacing);
            push_clause_cand(
                &mut out,
                &formatted,
                "英語スペル",
                &kata_src,
                &span.settled_kana,
                SpanKind::EnWord,
                false,
                Vec::new(),
            );
        }
    }

    // Kana and raw ASCII fallbacks
    if !span.settled_kana.is_empty() {
        let hira = format_single_surface(
            &span.display_hiragana(),
            SpanKind::JaKanaFallback,
            surrounding,
            opts.spacing,
        );
        push_clause_cand(
            &mut out,
            &hira,
            "ひらがな",
            "F6",
            &span.settled_kana,
            SpanKind::JaKanaFallback,
            true,
            vec![(span.settled_kana.clone(), hira.clone(), SpanKind::JaKanaFallback)],
        );
        let kata = format_single_surface(
            &hiragana_to_katakana(&span.settled_kana),
            SpanKind::JaKanaFallback,
            surrounding,
            opts.spacing,
        );
        push_clause_cand(
            &mut out,
            &kata,
            "カタカナ",
            "F7",
            &span.settled_kana,
            SpanKind::JaKanaFallback,
            true,
            vec![(span.settled_kana.clone(), kata.clone(), SpanKind::JaKanaFallback)],
        );
    }

    let raw_trimmed = raw_clause.trim();
    if !raw_trimmed.is_empty() {
        if let Some(exact_en) = dict.lookup_en_exact(&raw_trimmed.to_ascii_lowercase()) {
            if exact_en.is_proper_cased() && raw_trimmed == exact_en.key {
                let canonical = format_single_surface(&exact_en.surface, SpanKind::EnWord, surrounding, opts.spacing);
                push_clause_cand(
                    &mut out,
                    &canonical,
                    "英語表記",
                    "",
                    &exact_en.key,
                    SpanKind::EnWord,
                    false,
                    Vec::new(),
                );
            }
        }
        let en_raw = format_single_surface(raw_trimmed, SpanKind::EnUnknown, surrounding, opts.spacing);
        push_clause_cand(
            &mut out,
            &en_raw,
            "半角英数",
            "F10",
            raw_trimmed,
            SpanKind::EnUnknown,
            false,
            Vec::new(),
        );
    }

    out
}

fn is_pure_katakana(s: &str) -> bool {
    !s.is_empty()
        && s.chars()
            .all(|ch| ('\u{30A1}'..='\u{30F6}').contains(&ch) || ch == 'ー' || ch == '・')
}

fn format_single_surface(
    surface: &str,
    kind: SpanKind,
    surrounding: &SurroundingContext,
    spacing: SpacingOptions,
) -> String {
    let tok = [RenderedToken {
        surface: surface.to_string(),
        kind,
    }];
    format_tokens(&tok, surrounding, spacing, false).text
}

#[allow(clippy::too_many_arguments)]
fn push_clause_cand(
    list: &mut Vec<ClauseCandidate>,
    surface: &str,
    source: &str,
    annotation: &str,
    reading: &str,
    primary_kind: SpanKind,
    is_learnable: bool,
    morphemes: Vec<(String, String, SpanKind)>,
) {
    if !surface.is_empty() && !list.iter().any(|c| c.surface == surface) {
        list.push(ClauseCandidate {
            surface: surface.to_string(),
            source: source.to_string(),
            annotation: annotation.to_string(),
            reading: reading.to_string(),
            primary_kind,
            is_learnable,
            morphemes,
        });
    }
}

fn date_candidates(reading: &str) -> Vec<(String, String)> {
    if reading != "きょう" {
        return Vec::new();
    }
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let days = (secs + 9 * 3600).div_euclid(86_400);
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    vec![
        (format!("{:04}-{:02}-{:02}", year, m, d), "今日の日付 (ISO)".to_string()),
        (format!("{}年{}月{}日", year, m, d), "今日の日付".to_string()),
        (format!("{:04}/{:02}/{:02}", year, m, d), "今日の日付".to_string()),
    ]
}

fn build_lattice(
    raw: &str,
    dict: &Dictionary,
    user_store: &UserStore,
    opts: &ConvertOptions,
    forced_splits: &[usize],
) -> Vec<LatticeNode> {
    let h = &dict.header;
    let mut nodes = Vec::with_capacity(raw.len() * 4 + 16);

    nodes.push(LatticeNode {
        start: 0,
        end: 0,
        surface: String::new(),
        reading: String::new(),
        kind: SpanKind::Bos,
        lid: h.pos_bos_eos,
        rid: h.pos_bos_eos,
        word_cost: 0,
        space_bridge: false,
        typo_note: None,
        uncorrected_surface: None, correction_kind: None,
    });

    // Space nodes
    let bytes = raw.as_bytes();
    for (idx, &b) in bytes.iter().enumerate() {
        if b == b' ' {
            nodes.push(LatticeNode {
                start: idx,
                end: idx + 1,
                surface: " ".to_string(),
                reading: String::new(),
                kind: SpanKind::Space,
                lid: h.pos_bos_eos,
                rid: h.pos_bos_eos,
                word_cost: 600,
                space_bridge: false,
                typo_note: None,
                uncorrected_surface: None, correction_kind: None,
            });
            if opts.auto_english {
                nodes.push(LatticeNode {
                    start: idx,
                    end: idx + 1,
                    surface: " ".to_string(),
                    reading: String::new(),
                    kind: SpanKind::Space,
                    lid: h.pos_noun_proper,
                    rid: h.pos_noun_proper,
                    word_cost: -2800,
                    space_bridge: true,
                    typo_note: None,
                    uncorrected_surface: None, correction_kind: None,
                });
            }
        }
    }

    // Tokenizer spans (code, URLs, paths, numbers, number+units, camelCase, ALL_CAPS, upper-initial EN)
    let mut extra_ja_starts: HashSet<usize> = HashSet::new();
    let mut extra_ja_ends: HashSet<usize> = HashSet::new();

    let at_field_start = opts
        .surrounding
        .left
        .as_deref()
        .is_none_or(|s| s.is_empty() || s.ends_with('\n'));
    let scan_opts = SpanScanOptions {
        agent_notation: opts.agent_notation,
        at_field_start,
        is_code_safe: opts.is_code_safe,
    };

    if opts.auto_english {
        for tok in scan_code_and_number_spans_with_opts(raw, dict, scan_opts) {
            extra_ja_starts.insert(tok.end);
            extra_ja_ends.insert(tok.start);
            nodes.push(LatticeNode {
                start: tok.start,
                end: tok.end,
                surface: tok.surface,
                reading: raw[tok.start..tok.end].to_ascii_lowercase(),
                kind: tok.kind,
                lid: tok.lid,
                rid: tok.rid,
                word_cost: tok.cost,
                space_bridge: false,
                typo_note: None,
                uncorrected_surface: None, correction_kind: None,
            });
        }
    } else {
        // Still recognize plain numbers even when auto_english is disabled
        for tok in scan_code_and_number_spans_with_opts(raw, dict, scan_opts) {
            if tok.kind == SpanKind::Number {
                extra_ja_starts.insert(tok.end);
                extra_ja_ends.insert(tok.start);
                nodes.push(LatticeNode {
                    start: tok.start,
                    end: tok.end,
                    surface: tok.surface,
                    reading: raw[tok.start..tok.end].to_string(),
                    kind: tok.kind,
                    lid: tok.lid,
                    rid: tok.rid,
                    word_cost: tok.cost,
                    space_bridge: false,
                    typo_note: None,
                    uncorrected_surface: None, correction_kind: None,
                });
            }
        }
    }

    // Chunk-by-chunk English + Japanese node generation
    let immediate_left = opts.surrounding.left.as_deref().unwrap_or("");
    let field_left = opts
        .field_context_left
        .as_deref()
        .unwrap_or(immediate_left);
    let field_right = opts
        .field_context_right
        .as_deref()
        .or(opts.surrounding.right.as_deref())
        .unwrap_or("");
    let buffer_kana = parse_romaji_span(raw, 0, opts.flush_trailing_n).settled_kana;
    let mut ctx_profile = ContextProfile::analyze_with_buffer(field_left, field_right, raw, &buffer_kana);
    if let Some(ref prof) = opts.profile_hints {
        ctx_profile.profile_topics = prof.profile_topics;
    }
    let region = detect_code_cursor_region(field_left, field_right);
    let immediate_left_ends_cjk = ends_with_cjk_or_ja_punct(immediate_left);
    let ascii_first_code_mode = opts.is_code_safe
        && opts.code_safe_ascii_first
        && region == CodeCursorRegion::Code
        && !immediate_left_ends_cjk;
    let force_literal_ascii = ascii_first_code_mode && looks_like_code_or_cli_line(raw, dict);
    if force_literal_ascii {
        let num_spaces = raw.bytes().filter(|&b| b == b' ').count() as i32;
        nodes.push(LatticeNode {
            start: 0,
            end: raw.len(),
            surface: raw.to_string(),
            reading: raw.to_ascii_lowercase(),
            kind: SpanKind::EnCode,
            lid: h.pos_noun_sahen,
            rid: h.pos_noun_sahen,
            word_cost: -5000 - num_spaces * 3500,
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None,
            correction_kind: None,
        });
    }
    let raw_has_spaces = raw.contains(' ');
    let raw_is_en_phrase = opts.auto_english && is_english_or_code_phrase(raw, dict);
    let left_en_phrase_ctx =
        opts.auto_english && !raw_has_spaces && left_ends_with_en_phrase(immediate_left);
    let in_en_or_code_phrase = raw_is_en_phrase || left_en_phrase_ctx;

    let mut chunk_iter = 0usize;
    while chunk_iter < bytes.len() {
        if bytes[chunk_iter] == b' ' {
            chunk_iter += 1;
            continue;
        }
        let chunk_start = chunk_iter;
        while chunk_iter < bytes.len() && bytes[chunk_iter] != b' ' {
            chunk_iter += 1;
        }
        let chunk_end = chunk_iter;
        let is_last_chunk = chunk_end == bytes.len();
        let flush_chunk = opts.flush_trailing_n || !is_last_chunk;
        let chunk = &raw[chunk_start..chunk_end];

        if opts.auto_english {
            if let Some(ref prof) = opts.profile_hints {
                if !prof.latin_terms.is_empty() {
                    let lower_chunk = chunk.to_ascii_lowercase();
                    if let Some(surf) = prof.latin_terms.get(&lower_chunk) {
                        nodes.push(LatticeNode {
                            start: chunk_start,
                            end: chunk_end,
                            surface: surf.clone(),
                            reading: lower_chunk.clone(),
                            kind: SpanKind::EnCode,
                            lid: dict.header.pos_noun_proper,
                            rid: dict.header.pos_noun_proper,
                            word_cost: 1600,
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None,
                            correction_kind: None,
                        });
                    }
                    for (k, surf) in &prof.latin_terms {
                        if lower_chunk.len() > k.len() && lower_chunk.starts_with(k.as_str()) {
                            let rem = &lower_chunk[k.len()..];
                            if is_strong_ja_particle_or_suffix_tail(rem) {
                                let mid = chunk_start + k.len();
                                nodes.push(LatticeNode {
                                    start: chunk_start,
                                    end: mid,
                                    surface: surf.clone(),
                                    reading: k.clone(),
                                    kind: SpanKind::EnCode,
                                    lid: dict.header.pos_noun_proper,
                                    rid: dict.header.pos_noun_proper,
                                    word_cost: 1600,
                                    space_bridge: false,
                                    typo_note: None,
                                    uncorrected_surface: None,
                                    correction_kind: None,
                                });
                                add_ja_nodes_for_span(
                                    raw,
                                    mid,
                                    chunk_end,
                                    flush_chunk,
                                    dict,
                                    user_store,
                                    opts.typo_correction,
                                    immediate_left,
                                    &ctx_profile,
                                    opts.profile_hints.as_deref(),
                                    &mut nodes,
                                );
                            }
                        }
                    }
                }
            }
            // If typing inside an English/code phrase, emit leading & trailing ASCII wrappers/punctuation
            // (`[`, `]`, `(`, `)`, `,`, `.`, `!`, `?`, `;`, `:`) cleanly and convert stem as English.
            let mut effective_start = chunk_start;
            let mut effective_end = chunk_end;
            let use_en_phrase_wrappers = raw_is_en_phrase
                || (left_en_phrase_ctx && chunk_inner_is_en_or_num(chunk, dict));
            if use_en_phrase_wrappers {
                let cb = chunk.as_bytes();
                let mut rel_s = 0usize;
                while rel_s < cb.len()
                    && matches!(cb[rel_s], b'[' | b'(' | b'{' | b'"' | b'\'')
                {
                    nodes.push(LatticeNode {
                        start: chunk_start + rel_s,
                        end: chunk_start + rel_s + 1,
                        surface: chunk[rel_s..rel_s + 1].to_string(),
                        reading: chunk[rel_s..rel_s + 1].to_string(),
                        kind: SpanKind::EnCode,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: 50,
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None, correction_kind: None,
                    });
                    rel_s += 1;
                }
                let mut rel_e = cb.len();
                while rel_e > rel_s {
                    if matches!(
                        cb[rel_e - 1],
                        b',' | b'.' | b'!' | b'?' | b';' | b':' | b']' | b')' | b'}' | b'"' | b'\''
                    ) {
                        let stripped_close_paren = cb[rel_e - 1] == b')';
                        rel_e -= 1;
                        nodes.push(LatticeNode {
                            start: chunk_start + rel_e,
                            end: chunk_start + rel_e + 1,
                            surface: chunk[rel_e..rel_e + 1].to_string(),
                            reading: chunk[rel_e..rel_e + 1].to_string(),
                            kind: SpanKind::EnCode,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                            word_cost: 50,
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None,
                            correction_kind: None,
                        });
                        if stripped_close_paren && rel_e > rel_s && cb[rel_e - 1] == b'(' {
                            rel_e -= 1;
                            nodes.push(LatticeNode {
                                start: chunk_start + rel_e,
                                end: chunk_start + rel_e + 1,
                                surface: chunk[rel_e..rel_e + 1].to_string(),
                                reading: chunk[rel_e..rel_e + 1].to_string(),
                                kind: SpanKind::EnCode,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                                word_cost: 50,
                                space_bridge: false,
                                typo_note: None,
                                uncorrected_surface: None,
                                correction_kind: None,
                            });
                        }
                    } else {
                        break;
                    }
                }
                if rel_s < rel_e {
                    effective_start = chunk_start + rel_s;
                    effective_end = chunk_start + rel_e;
                }
            } else {
                // Single-chunk trailing ASCII punct (`,` / `.` / `!` / `?`) after EN/upper word
                let last_b = chunk.as_bytes()[chunk.len() - 1];
                if chunk.len() >= 2
                    && matches!(last_b, b',' | b'.' | b'!' | b'?')
                    && chunk.as_bytes()[chunk.len() - 2].is_ascii_alphanumeric()
                {
                    let stem = &chunk[..chunk.len() - 1];
                    let stem_lower = stem.to_ascii_lowercase();
                    let stem_is_en = !is_clean_romaji_syllables(&stem_lower)
                        || dict.lookup_en_exact(&stem_lower).is_some()
                        || COMMON_SHORT_EN_WORDS.contains(&stem_lower.as_str());
                    let punct_cost = if raw_has_spaces || chunk.as_bytes()[0].is_ascii_uppercase() {
                        2900
                    } else if last_b == b',' && stem_is_en {
                        // Prefer ASCII `,` after unambiguous English words (`yes, it works!`)
                        // while preserving `、` after Japanese clauses.
                        3500
                    } else {
                        4400
                    };
                    nodes.push(LatticeNode {
                        start: chunk_end - 1,
                        end: chunk_end,
                        surface: chunk[chunk.len() - 1..].to_string(),
                        reading: chunk[chunk.len() - 1..].to_string(),
                        kind: SpanKind::EnCode,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: punct_cost,
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None, correction_kind: None,
                    });
                    extra_ja_ends.insert(chunk_end - 1);
                    effective_end = chunk_end - 1;
                }
            }

            if !raw_is_en_phrase && !force_literal_ascii && chunk.contains('(') && chunk.contains(')') {
                let cb = chunk.as_bytes();
                let mut p_idx = 0usize;
                while p_idx < cb.len() {
                    if cb[p_idx] == b'(' {
                        if let Some(rel_close) = chunk[p_idx + 1..].find(')') {
                            let close_idx = p_idx + 1 + rel_close;
                            let inner = &chunk[p_idx + 1..close_idx];
                            if inner.len() >= 2
                                && !inner.contains('(')
                                && inner.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
                            {
                                let inner_span = parse_romaji_span(inner, 0, true);
                                if inner_span.stray_positions.is_empty()
                                    && inner_span.pending_romaji.is_empty()
                                    && (has_clean_ja_lattice_evidence(&inner_span.settled_kana, dict)
                                        || (dict.lookup_en_exact(inner).is_none()
                                            && dict
                                                .lookup_ja_exact(&inner_span.settled_kana)
                                                .iter()
                                                .any(|e| dict.pos_class(e.lid) != POS_CLASS_PERSON_NAME)))
                                {
                                    let open_abs = chunk_start + p_idx;
                                    let close_abs = chunk_start + close_idx;
                                    nodes.push(LatticeNode {
                                        start: open_abs,
                                        end: open_abs + 1,
                                        surface: "（".to_string(),
                                        reading: "(".to_string(),
                                        kind: SpanKind::JaPunctOpen,
                                        lid: h.pos_punct_open,
                                        rid: h.pos_punct_open,
                                        word_cost: 400,
                                        space_bridge: false,
                                        typo_note: None,
                                        uncorrected_surface: None,
                                        correction_kind: None,
                                    });
                                    nodes.push(LatticeNode {
                                        start: close_abs,
                                        end: close_abs + 1,
                                        surface: "）".to_string(),
                                        reading: ")".to_string(),
                                        kind: SpanKind::JaPunctClose,
                                        lid: h.pos_punct_close,
                                        rid: h.pos_punct_close,
                                        word_cost: 400,
                                        space_bridge: false,
                                        typo_note: None,
                                        uncorrected_surface: None,
                                        correction_kind: None,
                                    });
                                    extra_ja_starts.insert(open_abs + 1);
                                    extra_ja_ends.insert(open_abs);
                                    extra_ja_ends.insert(close_abs);
                                    extra_ja_starts.insert(close_abs + 1);
                                }
                            }
                            p_idx = close_idx + 1;
                            continue;
                        }
                    }
                    p_idx += 1;
                }
            }
            if raw_is_en_phrase && effective_start < effective_end {
                let core = &raw[effective_start..effective_end];
                if core.bytes().all(|b| b.is_ascii() && !b.is_ascii_control()) {
                    let is_html_end = core == "/>";
                    nodes.push(LatticeNode {
                        start: effective_start,
                        end: effective_end,
                        surface: core.to_string(),
                        reading: core.to_ascii_lowercase(),
                        kind: if is_html_end { SpanKind::EnCode } else { SpanKind::EnWord },
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: if is_html_end {
                            50
                        } else if core.len() == 1 {
                            1200
                        } else {
                            650
                        },
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None, correction_kind: None,
                    });
                }
            }

            add_en_nodes_for_chunk(
                raw,
                effective_start,
                effective_end,
                raw_has_spaces,
                in_en_or_code_phrase,
                flush_chunk,
                dict,
                user_store,
                &ctx_profile,
                opts.typo_correction,
                &mut extra_ja_starts,
                &mut extra_ja_ends,
                &mut nodes,
            );
        }

        // Primary JA romaji parse over full chunk
        let primary_span = parse_romaji_span(chunk, chunk_start, flush_chunk);
        let primary_starts: HashSet<usize> = primary_span.units.iter().map(|u| u.raw_start).collect();
        let primary_ends: HashSet<usize> = primary_span.units.iter().map(|u| u.raw_end).collect();

        add_ja_nodes_for_span(
            raw,
            chunk_start,
            chunk_end,
            flush_chunk,
            dict,
            user_store,
            opts.typo_correction,
            immediate_left,
            &ctx_profile,
            opts.profile_hints.as_deref(),
            &mut nodes,
        );

        let mut found_oov_ja_split = false;
        if opts.auto_english
            && chunk.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
            && chunk.len() >= 6
            && !primary_span.stray_positions.is_empty()
        {
            let lower_c = chunk.to_ascii_lowercase();
            let max_split = chunk.len().saturating_sub(2).min(18);
            for split_rel in 3..=max_split {
                let prefix = &chunk[..split_rel];
                let prefix_lower = &lower_c[..split_rel];
                if prefix.as_bytes()[0].is_ascii_digit()
                    || is_clean_romaji_syllables(prefix_lower)
                    || !prefix.bytes().all(|b| b.is_ascii_alphanumeric())
                    || prefix.len() > 14
                    || dict.lookup_en_exact(prefix_lower).is_some()
                    || has_embedded_en_or_ja_tail(prefix_lower, dict)
                {
                    continue;
                }
                // Include trailing incomplete romaji consonants (`uuid`, `axios`, `redux`) in stray bounds
                let p_span = parse_romaji_span(prefix_lower, 0, true);
                let p_pending_pos = if !p_span.pending_romaji.is_empty() {
                    Some(split_rel.saturating_sub(p_span.pending_romaji.len()))
                } else {
                    None
                };
                let p_first_stray = p_span
                    .stray_positions
                    .first()
                    .copied()
                    .or(p_pending_pos)
                    .unwrap_or(99);
                let p_last_stray = p_pending_pos
                    .into_iter()
                    .chain(p_span.stray_positions.iter().copied())
                    .max()
                    .unwrap_or(0);
                if p_first_stray > 5 || split_rel.saturating_sub(p_last_stray) > 5 {
                    continue;
                }
                // Do not break uppercase camel/PascalCase mid-segment
                if chunk.as_bytes()[split_rel].is_ascii_uppercase() {
                    continue;
                }
                // Skip if an earlier embedded EN span inside `prefix` already splits cleanly into particle + tail
                let covered_by_en_particle = extra_ja_starts.iter().any(|&pos| {
                    if pos <= chunk_start || pos >= chunk_start + split_rel {
                        return false;
                    }
                    let mid_lower = &lower_c[(pos - chunk_start)..split_rel];
                    matches!(
                        mid_lower,
                        t if t.starts_with("wo")
                            || t.starts_with("de")
                            || t.starts_with("ni")
                            || t.starts_with("no")
                            || t.starts_with("ga")
                            || t.starts_with("ha")
                            || t.starts_with("wa")
                            || t.starts_with("to")
                            || t.starts_with("mo")
                            || t.starts_with("kara")
                            || t.starts_with("made")
                    )
                });
                if covered_by_en_particle {
                    continue;
                }
                let tail_lower = &lower_c[split_rel..];
                if is_strong_ja_particle_or_suffix_tail(tail_lower) {
                    found_oov_ja_split = true;
                    let p_len = prefix.len() as i32;
                    extra_ja_starts.insert(chunk_start + split_rel);
                    for plen in [2usize, 3, 4] {
                        if split_rel + plen < chunk.len() {
                            let p_str = &lower_c[split_rel..split_rel + plen];
                            if matches!(p_str, "ga" | "wo" | "ni" | "de" | "no" | "ha" | "wa" | "to" | "mo" | "kara" | "yori" | "made") {
                                let after_p_abs = chunk_start + split_rel + plen;
                                extra_ja_starts.insert(after_p_abs);
                                extra_ja_ends.insert(after_p_abs);
                                let after_p = &chunk[split_rel + plen..];
                                let after_lower = after_p.to_ascii_lowercase();
                                if after_p.len() >= 4 && !is_clean_romaji_syllables(&after_lower) {
                                    if let Some(e) = dict.lookup_en_exact(&after_lower) {
                                        nodes.push(LatticeNode {
                                            start: after_p_abs,
                                            end: chunk_end,
                                            surface: e.surface,
                                            reading: e.key,
                                            kind: SpanKind::EnWord,
                                            lid: h.pos_noun_sahen,
                                            rid: h.pos_noun_sahen,
                                            word_cost: 2400,
                                            space_bridge: false,
                                            typo_note: None,
                                            uncorrected_surface: None, correction_kind: None,
                                        });
                                    } else if !has_embedded_en_or_ja_tail(&after_lower, dict) {
                                        let alen = after_p.len() as i32;
                                        let base = if after_p
                                            .chars()
                                            .next()
                                            .map(|c| c.is_ascii_uppercase())
                                            .unwrap_or(false)
                                        {
                                            2800
                                        } else {
                                            2900
                                        };
                                        let slope = if alen <= 10 {
                                            alen * 750
                                        } else {
                                            10 * 750 + (alen - 10) * 1450
                                        };
                                        nodes.push(LatticeNode {
                                            start: after_p_abs,
                                            end: chunk_end,
                                            surface: after_p.to_string(),
                                            reading: after_lower,
                                            kind: SpanKind::EnUnknown,
                                            lid: h.pos_noun_sahen,
                                            rid: h.pos_noun_sahen,
                                            word_cost: base + slope,
                                            space_bridge: false,
                                            typo_note: None,
                                            uncorrected_surface: None, correction_kind: None,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    let p_slope = if p_len <= 10 {
                        p_len * 650
                    } else {
                        6500 + (p_len - 10) * 1450
                    };
                    nodes.push(LatticeNode {
                        start: chunk_start,
                        end: chunk_start + split_rel,
                        surface: prefix.to_string(),
                        reading: prefix_lower.to_string(),
                        kind: SpanKind::EnUnknown,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: 2900 + p_slope,
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None, correction_kind: None,
                    });
                }
            }
        }

        // Post-particle OOV non-romaji English span (e.g. `<knownEN>de<unknownEN>wotsukau`)
        if opts.auto_english
            && !primary_span.stray_positions.is_empty()
            && chunk.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
        {
            let lower_c = chunk.to_ascii_lowercase();
            let mut en_ends: Vec<usize> = extra_ja_starts
                .iter()
                .copied()
                .filter(|&pos| pos > chunk_start && pos < chunk_end)
                .collect();
            en_ends.sort_unstable();
            en_ends.dedup();
            const POST_PARTICLES: &[&str] = &[
                "kara", "yori", "made", "ga", "wo", "ni", "de", "no", "ha", "wa", "to", "mo",
            ];
            for p_abs in en_ends {
                let p_rel = p_abs - chunk_start;
                for &part in POST_PARTICLES {
                    if !lower_c[p_rel..].starts_with(part) {
                        continue;
                    }
                    let after_rel = p_rel + part.len();
                    if after_rel + 4 > chunk.len() {
                        break;
                    }
                    let max_end = (after_rel + 14).min(chunk.len());
                    for end_rel in (after_rel + 4)..=max_end {
                        if !chunk[after_rel..end_rel]
                            .bytes()
                            .all(|b| b.is_ascii_alphabetic())
                        {
                            break;
                        }
                        let boundary_ok = end_rel == chunk.len()
                            || !chunk.as_bytes()[end_rel].is_ascii_alphabetic()
                            || chunk.as_bytes()[end_rel].is_ascii_uppercase()
                            || is_strong_ja_particle_or_suffix_tail(&lower_c[end_rel..]);
                        if !boundary_ok {
                            continue;
                        }
                        let word = &chunk[after_rel..end_rel];
                        let word_lower = &lower_c[after_rel..end_rel];
                        if !is_clean_romaji_syllables(word_lower)
                            && dict.lookup_en_exact(word_lower).is_none()
                            && !has_embedded_en_or_ja_tail(word_lower, dict)
                        {
                            let abs_s = chunk_start + after_rel;
                            let abs_e = chunk_start + end_rel;
                            extra_ja_starts.insert(abs_s);
                            extra_ja_ends.insert(abs_s);
                            extra_ja_starts.insert(abs_e);
                            extra_ja_ends.insert(abs_e);
                            nodes.push(LatticeNode {
                                start: abs_s,
                                end: abs_e,
                                surface: word.to_string(),
                                reading: word_lower.to_string(),
                                kind: SpanKind::EnUnknown,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                                word_cost: 2850 + (word.len() as i32) * 700,
                                space_bridge: false,
                                typo_note: None,
                                uncorrected_surface: None, correction_kind: None,
                            });
                        }
                    }
                    break;
                }
            }
        }

        // Additional JA romaji slices ONLY at boundaries not already aligned with primary KanaUnits,
        // bounded to a local window until the next primary KanaUnit boundary to avoid O(K * N) work
        // on long space-free chunks.
        let mut starts: Vec<usize> = extra_ja_starts
            .iter()
            .copied()
            .filter(|&s| s > chunk_start && s < chunk_end && !primary_starts.contains(&s))
            .collect();
        starts.sort_unstable();
        starts.dedup();
        let mut sorted_primary_starts: Vec<usize> = primary_starts.iter().copied().collect();
        sorted_primary_starts.sort_unstable();
        for s in starts {
            let local_end = sorted_primary_starts
                .iter()
                .copied()
                .find(|&ps| ps > s)
                .map(|ps| (ps + 24).min(chunk_end))
                .unwrap_or(chunk_end);
            let local_flush = flush_chunk || local_end < chunk_end;
            add_ja_nodes_for_span(
                raw,
                s,
                local_end,
                local_flush,
                dict,
                user_store,
                opts.typo_correction,
                "",
                &ctx_profile,
                opts.profile_hints.as_deref(),
                &mut nodes,
            );
        }

        let mut ends: Vec<usize> = extra_ja_ends
            .iter()
            .copied()
            .filter(|&e| e > chunk_start && e < chunk_end && !primary_ends.contains(&e))
            .collect();
        ends.sort_unstable();
        ends.dedup();
        for e in ends {
            let local_start = sorted_primary_starts
                .iter()
                .copied()
                .rfind(|&ps| ps < e)
                .map(|ps| ps.saturating_sub(24).max(chunk_start))
                .unwrap_or(chunk_start);
            add_ja_nodes_for_span(
                raw,
                local_start,
                e,
                true,
                dict,
                user_store,
                opts.typo_correction,
                if local_start == chunk_start { immediate_left } else { "" },
                &ctx_profile,
                opts.profile_hints.as_deref(),
                &mut nodes,
            );
        }

        // Unknown English / full-chunk fallback after OOV splitting
        if opts.auto_english
            && chunk.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            let starts_upper = chunk
                .chars()
                .next()
                .map(|c| c.is_ascii_uppercase())
                .unwrap_or(false);
            if chunk.len() == 1 && raw_has_spaces && chunk.as_bytes()[0].is_ascii_alphabetic() {
                nodes.push(LatticeNode {
                    start: chunk_start,
                    end: chunk_end,
                    surface: chunk.to_string(),
                    reading: chunk.to_ascii_lowercase(),
                    kind: SpanKind::EnUnknown,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                    word_cost: if raw_is_en_phrase { 1400 } else { 5600 },
                    space_bridge: false,
                    typo_note: None,
                    uncorrected_surface: None, correction_kind: None,
                });
            } else {
                let has_leading_small_kana_without_ja = primary_span
                    .settled_kana
                    .chars()
                    .next()
                    .map(|c| matches!(c, 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ'))
                    .unwrap_or(false)
                    && dict.lookup_ja_exact(&primary_span.settled_kana).is_empty();
                let has_en_ja_split = found_oov_ja_split
                    || (extra_ja_starts
                        .iter()
                        .any(|&p| p > chunk_start && p < chunk_end)
                        && nodes.iter().any(|n| {
                            n.start == chunk_start
                                && n.end < chunk_end
                                && n.kind.is_english_like()
                        }));
                let chunk_lower = chunk.to_ascii_lowercase();
                let is_en_or_code_compound_pending = !primary_span.pending_romaji.is_empty()
                    && !primary_span.pending_romaji.eq_ignore_ascii_case("n")
                    && is_en_or_code_compound(&chunk_lower, dict);
                let has_unambiguous_pending_en_tail = !primary_span.pending_romaji.is_empty()
                    && !primary_span.pending_romaji.eq_ignore_ascii_case("n")
                    && (is_short_code_or_en_ident(&chunk_lower, dict)
                        || is_en_or_code_compound_pending
                        || primary_span
                            .settled_kana
                            .chars()
                            .any(|c| matches!(c, 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ'))
                        || primary_span
                            .pending_romaji
                            .bytes()
                            .any(|b| matches!(b.to_ascii_lowercase(), b'x' | b'q' | b'v' | b'l'))
                        || (chunk.len() >= 4
                            && !has_en_ja_split
                            && !has_embedded_en_or_ja_tail(&chunk_lower, dict)
                            && primary_span.settled_kana.chars().count() >= 2
                            && dict.lookup_ja_exact(&primary_span.settled_kana).is_empty()));
                let has_pending_tail_en = !primary_span.pending_romaji.is_empty()
                    && (flush_chunk || has_unambiguous_pending_en_tail);
                if chunk.len() >= 2
                    && (!primary_span.stray_positions.is_empty()
                        || starts_upper
                        || has_pending_tail_en
                        || has_leading_small_kana_without_ja)
                {
                    let len = chunk.len() as i32;
                    let base = if starts_upper { 2800 } else { 2900 };
                    let slope = if len <= 10 {
                        len * 750
                    } else {
                        10 * 750 + (len - 10) * 1450
                    };
                    let split_penalty = if has_en_ja_split && !is_en_or_code_compound_pending {
                        3600
                    } else {
                        0
                    };
                    nodes.push(LatticeNode {
                        start: chunk_start,
                        end: chunk_end,
                        surface: chunk.to_string(),
                        reading: chunk.to_ascii_lowercase(),
                        kind: SpanKind::EnUnknown,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: base + slope + split_penalty,
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None, correction_kind: None,
                    });
                }
            }
        }
    }

    // Apply forced bunsetsu boundary splits if user pressed Shift+Left / Shift+Right
    if !forced_splits.is_empty() {
        nodes.retain(|n| {
            n.kind == SpanKind::Bos
                || n.kind == SpanKind::Eos
                || !forced_splits.iter().any(|&s| n.start < s && n.end > s)
        });
    }

    if !opts.suppressed_typo_ranges.is_empty() {
        for n in &mut nodes {
            if n.correction_kind == Some("en_spell")
                && opts
                    .suppressed_typo_ranges
                    .iter()
                    .any(|&(rs, re)| n.start < re && n.end > rs)
            {
                if let Some(raw_frag) = n.uncorrected_surface.take() {
                    n.surface = raw_frag;
                    n.kind = SpanKind::EnUnknown;
                    n.word_cost = 1900;
                    n.typo_note = None;
                    n.correction_kind = None;
                }
            }
        }
        nodes.retain(|n| {
            (n.correction_kind.is_none() && n.typo_note.is_none())
                || !opts
                    .suppressed_typo_ranges
                    .iter()
                    .any(|&(rs, re)| n.start < re && n.end > rs)
        });
    }

    // Deduplicate identical (start, end, space_bridge, surface, kind, lid, rid) keeping lowest cost
    nodes.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| a.space_bridge.cmp(&b.space_bridge))
            .then_with(|| a.surface.cmp(&b.surface))
            .then_with(|| a.lid.cmp(&b.lid))
            .then_with(|| a.rid.cmp(&b.rid))
            .then_with(|| a.word_cost.cmp(&b.word_cost))
    });
    nodes.dedup_by(|a, b| {
        a.start == b.start
            && a.end == b.end
            && a.space_bridge == b.space_bridge
            && a.surface == b.surface
            && a.kind == b.kind
            && a.lid == b.lid
            && a.rid == b.rid
    });

    nodes.push(LatticeNode {
        start: raw.len(),
        end: raw.len(),
        surface: String::new(),
        reading: String::new(),
        kind: SpanKind::Eos,
        lid: h.pos_bos_eos,
        rid: h.pos_bos_eos,
        word_cost: 0,
        space_bridge: false,
        typo_note: None,
        uncorrected_surface: None, correction_kind: None,
    });

    nodes
}

fn strip_outer_ascii_punct(tok: &str) -> (&str, &str, &str) {
    let bytes = tok.as_bytes();
    let mut s = 0usize;
    while s < bytes.len()
        && matches!(bytes[s], b'[' | b'(' | b'{' | b'"' | b'\'' | b'`')
    {
        s += 1;
    }
    let mut e = bytes.len();
    while e > s
        && matches!(
            bytes[e - 1],
            b',' | b'.' | b'!' | b'?' | b';' | b':' | b']' | b')' | b'}' | b'"' | b'\'' | b'`'
        )
    {
        e -= 1;
    }
    (&tok[..s], &tok[s..e], &tok[e..])
}

fn is_ascii_contraction(core: &str) -> bool {
    let Some((stem, tail)) = core.split_once('\'') else {
        return false;
    };
    !stem.is_empty()
        && stem.bytes().all(|b| b.is_ascii_alphabetic())
        && matches!(
            tail.to_ascii_lowercase().as_str(),
            "s" | "t" | "m" | "re" | "ve" | "ll" | "d"
        )
}

fn is_cjk_or_ja_punct(c: char) -> bool {
    yaime_spacing::is_cjk_text(c)
        || matches!(
            c,
            '、' | '。' | '「' | '」' | '『' | '』' | '（' | '）' | '【' | '】' | '・' | '！' | '？'
                | '：' | '；' | '〜' | '…' | '‥'
        )
}

fn ends_with_cjk_or_ja_punct(s: &str) -> bool {
    s.chars().last().is_some_and(is_cjk_or_ja_punct)
}

fn is_code_safe_short_or_cli(lower: &str) -> bool {
    COMMON_SHORT_EN_WORDS.contains(&lower)
        || COMMON_SHORT_CODE_TOKENS.contains(&lower)
        || matches!(
            lower,
            "cd" | "cp"
                | "mv"
                | "ln"
                | "df"
                | "du"
                | "ps"
                | "wc"
                | "gh"
                | "uv"
                | "rg"
                | "fd"
                | "jq"
                | "yq"
                | "fx"
                | "tr"
                | "cc"
                | "ld"
                | "nm"
                | "su"
                | "dd"
                | "nc"
                | "ed"
                | "fn"
                | "ok"
                | "nil"
                | "mut"
                | "vec"
                | "err"
                | "foo"
                | "bar"
                | "baz"
                | "qux"
                | "sudo"
                | "chmod"
                | "chown"
                | "const"
                | "struct"
                | "async"
                | "nginx"
                | "pytest"
                | "uikit"
                | "endif"
                | "poc"
                | "systemctl"
                | "compose"
                | "oneline"
        )
}

pub(crate) fn has_clean_ja_lattice_evidence(kana: &str, dict: &Dictionary) -> bool {
    if kana.is_empty() {
        return false;
    }
    let Some(first) = kana.chars().next() else {
        return false;
    };
    if matches!(
        first,
        'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ' | 'っ' | 'ん' | 'ー'
    ) {
        return false;
    }
    let char_cnt = kana.chars().count();
    let has_exact = dict.lookup_ja_exact(kana).iter().any(|e| {
        e.cost < 5800
            && (char_cnt >= 3 || dict.pos_class(e.lid) != POS_CLASS_PERSON_NAME)
    });
    if has_exact {
        return true;
    }
    if char_cnt < 3 {
        return false;
    }

    // Small byte-offset DP checking whether Mozc morphemes cover `kana` cleanly.
    let len = kana.len();
    let mut reachable = vec![false; len + 1];
    let mut had_multi_char = vec![false; len + 1];
    reachable[0] = true;
    for (pos, _) in kana.char_indices() {
        if !reachable[pos] {
            continue;
        }
        dict.common_prefix_search_ja(&kana[pos..], |m_len, entries| {
            let m_chars = kana[pos..pos + m_len].chars().count();
            let valid_entry = entries.iter().any(|e| {
                let cls = dict.pos_class(e.lid);
                if m_chars == 1 {
                    e.cost < 5200
                        && matches!(
                            cls,
                            POS_CLASS_PARTICLE
                                | POS_CLASS_FINAL_PARTICLE
                                | POS_CLASS_PREFIX
                                | POS_CLASS_SUFFIX
                                | POS_CLASS_SAHEN_SURU
                                | POS_CLASS_BOUND
                        )
                } else {
                    e.cost < 6500 && (m_chars >= 3 || cls != POS_CLASS_PERSON_NAME)
                }
            });
            if valid_entry {
                reachable[pos + m_len] = true;
                if m_chars >= 2 || had_multi_char[pos] {
                    had_multi_char[pos + m_len] = true;
                }
            }
        });
    }
    reachable[len] && had_multi_char[len]
}

fn is_pure_code_syntax_token(tok: &str) -> bool {
    if tok.is_empty() {
        return false;
    }
    if tok.ends_with('/')
        && tok.len() >= 2
        && tok[..tok.len() - 1]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return true;
    }
    let s = tok.trim_end_matches([';', ',', ':']);
    if s.is_empty() {
        return true;
    }
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
        || (s.starts_with('`') && s.ends_with('`') && s.len() >= 2)
    {
        return true;
    }
    if s.ends_with("()")
        || s.ends_with("![]")
        || s.ends_with("!()")
        || s.ends_with("[]")
        || (s.contains('(') && s.ends_with(')') && !s.starts_with('('))
        || (s.contains('[') && s.ends_with(']') && !s.starts_with('['))
        || (s.contains('<') && s.ends_with('>') && !s.starts_with('<'))
    {
        return true;
    }
    s.bytes().all(|b| b.is_ascii_punctuation())
}

fn has_ja_mixed_tail_token(tok: &str, dict: &Dictionary) -> bool {
    if tok.is_empty() || !tok.is_ascii() {
        return false;
    }
    if is_clean_code_phrase_token(tok, tok, dict) || is_pure_code_syntax_token(tok) {
        return false;
    }
    let scan_opts = SpanScanOptions {
        agent_notation: true,
        at_field_start: true,
        is_code_safe: true,
    };
    let spans = scan_code_and_number_spans_with_opts(tok, dict, scan_opts);
    if spans
        .iter()
        .any(|s| s.start == 0 && s.end == tok.len() && (s.kind == SpanKind::EnCode || s.kind == SpanKind::Number))
    {
        return false;
    }

    let core = tok.trim_end_matches(['?', '!', '.', ',']);
    if core.is_empty() {
        return false;
    }
    if core.bytes().all(|b| b.is_ascii_alphabetic()) {
        let lower = core.to_ascii_lowercase();
        if dict.lookup_en_exact(&lower).is_some()
            || is_code_safe_short_or_cli(&lower)
            || is_en_compound(&lower, dict)
            || is_en_derived_word(&lower, dict)
        {
            return false;
        }
        if has_embedded_en_ja_tail_in_phrase(&lower, dict) {
            return true;
        }
        if core.as_bytes()[0].is_ascii_uppercase() {
            let core_spans = scan_code_and_number_spans_with_opts(core, dict, scan_opts);
            for s in &core_spans {
                if s.start == 0 && s.end < core.len() && (s.kind == SpanKind::EnWord || s.kind == SpanKind::EnCode) {
                    let rem_lower = core[s.end..].to_ascii_lowercase();
                    if is_strong_ja_particle_or_suffix_tail(&rem_lower)
                        || (rem_lower.len() >= 2 && is_clean_romaji_syllables(&rem_lower))
                    {
                        return true;
                    }
                }
            }
        }
        return false;
    }

    // Mixed symbols (`@`, `/`, `$`, `.`, `-`, digits, `[...]`) with attached Japanese tail
    if !core.bytes().any(|b| matches!(b, b'=' | b';' | b'<' | b'>' | b'+' | b'*')) {
        let core_spans = scan_code_and_number_spans_with_opts(core, dict, scan_opts);
        for s in &core_spans {
            if (s.kind == SpanKind::EnCode || s.kind == SpanKind::EnWord || s.kind == SpanKind::Number)
                && (s.end < core.len() || s.start > 0)
            {
                let after = &core[s.end..];
                if !after.is_empty() {
                    let after_lower = after.to_ascii_lowercase();
                    if is_strong_ja_particle_or_suffix_tail(&after_lower)
                        || (after_lower.len() >= 3 && is_clean_romaji_syllables(&after_lower))
                    {
                        return true;
                    }
                }
                let before = &core[..s.start];
                if !before.is_empty() {
                    let before_lower = before.to_ascii_lowercase();
                    if (before_lower.len() >= 3 && is_clean_romaji_syllables(&before_lower))
                        || has_embedded_en_ja_tail_in_phrase(&before_lower, dict)
                    {
                        return true;
                    }
                }
            }
        }
        // Hyphen as katakana chōonpu (`konoera-wonaosite`, `brewdeinsuto-rusitaYAIMEgane`)
        if core.contains('-') && !core.starts_with('-') {
            let lower = core.to_ascii_lowercase();
            let rspan = parse_romaji_span(&lower, 0, true);
            if rspan.stray_positions.is_empty()
                && rspan.pending_romaji.is_empty()
                && rspan.settled_kana.contains('ー')
            {
                let no_bar: String = rspan.settled_kana.chars().filter(|&c| c != 'ー').collect();
                let tail_after_dash = lower.rsplit_once('-').map(|(_, t)| t).unwrap_or("");
                if has_clean_ja_lattice_evidence(&rspan.settled_kana, dict)
                    || has_clean_ja_lattice_evidence(&no_bar, dict)
                    || is_strong_ja_particle_or_suffix_tail(tail_after_dash)
                {
                    return true;
                }
            }
        }
    }

    false
}

fn is_ascii_code_or_en_single_token(tok: &str, dict: &Dictionary) -> bool {
    if has_ja_mixed_tail_token(tok, dict) {
        return false;
    }
    if is_clean_code_phrase_token(tok, tok, dict) || is_pure_code_syntax_token(tok) {
        return true;
    }
    let scan_opts = SpanScanOptions {
        agent_notation: true,
        at_field_start: true,
        is_code_safe: true,
    };
    if scan_code_and_number_spans_with_opts(tok, dict, scan_opts)
        .iter()
        .any(|s| s.start == 0 && s.end == tok.len() && (s.kind == SpanKind::EnCode || s.kind == SpanKind::Number))
    {
        return true;
    }
    let stem = tok.trim_end_matches(['?', '!', '.', ',']);
    if stem.is_empty() || !stem.bytes().all(|b| b.is_ascii_alphabetic()) {
        return true;
    }
    if stem.len() <= 2 {
        return true;
    }
    if stem.bytes().all(|b| b.is_ascii_uppercase()) {
        return true;
    }
    if stem.as_bytes()[0].is_ascii_lowercase()
        && stem
            .as_bytes()
            .windows(2)
            .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
    {
        return true;
    }
    let lower = stem.to_ascii_lowercase();
    if dict.lookup_en_exact(&lower).is_some()
        || is_code_safe_short_or_cli(&lower)
        || is_en_compound(&lower, dict)
        || is_en_derived_word(&lower, dict)
        || !is_clean_romaji_syllables(&lower)
    {
        return true;
    }
    let kana = parse_romaji_span(&lower, 0, true).settled_kana;
    !has_clean_ja_lattice_evidence(&kana, dict)
}

fn is_ascii_code_or_en_multi_token(tok: &str, dict: &Dictionary) -> bool {
    if is_clean_code_phrase_token(tok, tok, dict) || is_pure_code_syntax_token(tok) {
        return true;
    }
    let scan_opts = SpanScanOptions {
        agent_notation: true,
        at_field_start: true,
        is_code_safe: true,
    };
    if scan_code_and_number_spans_with_opts(tok, dict, scan_opts)
        .iter()
        .any(|s| s.start == 0 && s.end == tok.len() && (s.kind == SpanKind::EnCode || s.kind == SpanKind::Number))
    {
        return true;
    }
    let (_l, core, _r) = strip_outer_ascii_punct(tok);
    if core.is_empty() {
        return true;
    }
    if core
        .bytes()
        .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b',' | b'-' | b'x' | b'X' | b'a'..=b'f' | b'A'..=b'F'))
        && core.bytes().any(|b| b.is_ascii_digit())
    {
        return true;
    }
    if core.len() == 1 && core.as_bytes()[0].is_ascii_alphabetic() {
        return true;
    }
    let lower = core.to_ascii_lowercase();
    if dict.lookup_en_exact(&lower).is_some()
        || is_code_safe_short_or_cli(&lower)
        || is_en_compound(&lower, dict)
        || is_en_derived_word(&lower, dict)
        || is_ascii_contraction(core)
        || !is_clean_romaji_syllables(&lower)
    {
        return true;
    }
    let kana = parse_romaji_span(&lower, 0, true).settled_kana;
    !has_clean_ja_lattice_evidence(&kana, dict)
}

fn looks_like_code_or_cli_line(raw: &str, dict: &Dictionary) -> bool {
    if raw.is_empty() || !raw.bytes().all(|b| b.is_ascii() && !b.is_ascii_control()) {
        return false;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return true;
    }
    let tokens: Vec<&str> = trimmed.split(' ').filter(|t| !t.is_empty()).collect();
    if tokens.len() == 1 {
        return is_ascii_code_or_en_single_token(tokens[0], dict);
    }
    if tokens.iter().any(|&tok| has_ja_mixed_tail_token(tok, dict)) {
        return false;
    }
    let has_open_html_tag = tokens.windows(2).any(|w| {
        w[0].starts_with('<')
            && w[0].len() >= 2
            && w[0][1..].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && w[1] == "/>"
    });
    if has_open_html_tag {
        return true;
    }
    tokens
        .iter()
        .all(|&tok| is_ascii_code_or_en_multi_token(tok, dict))
}

fn is_ja_long_vowel_romaji_word(core: &str, dict: &Dictionary) -> bool {
    if core.len() < 3
        || !core.contains('-')
        || core.starts_with('-')
        || core.contains("--")
        || !core.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
    {
        return false;
    }
    let span = parse_romaji_span(core, 0, true);
    if !span.stray_positions.is_empty()
        || !span.pending_romaji.is_empty()
        || !span.settled_kana.contains('ー')
    {
        return false;
    }
    // Reject all-English hyphenated compounds such as `to-do`, `in-app`, `re-run`.
    if core
        .split('-')
        .filter(|s| !s.is_empty())
        .all(|s| {
            (s.len() >= 3 && dict.lookup_en_exact(s).is_some_and(|e| !e.is_upper_only()))
                || COMMON_SHORT_EN_WORDS.contains(&s)
                || matches!(s, "re" | "co" | "ex")
        })
    {
        return false;
    }
    dict.lookup_ja_exact(&span.settled_kana)
        .iter()
        .any(|e| e.cost < 7000)
        || has_clean_ja_lattice_evidence(&span.settled_kana, dict)
}

fn is_in_progress_ja_romaji(core: &str, dict: &Dictionary) -> bool {
    if core.len() < 4 || !core.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    if dict.lookup_en_exact(core).is_some()
        || is_en_compound(core, dict)
        || is_en_derived_word(core, dict)
    {
        return false;
    }
    let span = parse_romaji_span(core, 0, false);
    if !span.stray_positions.is_empty()
        || span.pending_romaji.is_empty()
        || span.pending_romaji.starts_with(['l', 'x', 'q', 'v'])
        || span.settled_kana.chars().count() < 2
    {
        return false;
    }
    dict.lookup_ja_exact(&span.settled_kana)
        .iter()
        .any(|e| e.cost < 7000)
        || has_clean_ja_lattice_evidence(&span.settled_kana, dict)
}

fn is_english_or_code_phrase(raw: &str, dict: &Dictionary) -> bool {
    const COMMON_SHORT_CLI_HEADS: &[&str] = &[
        "go", "vi", "ip", "cp", "mv", "rm", "ls", "cd", "ps", "df", "du", "ln", "wc", "sh", "gh",
        "uv", "rg", "fd", "jq", "tr", "cc", "ld", "nm", "su", "id", "dd", "nc", "ed",
    ];
    if !raw.contains(' ') {
        return false;
    }
    let tokens: Vec<&str> = raw.split(' ').filter(|t| !t.is_empty()).collect();
    if tokens.len() < 2 {
        return false;
    }
    let has_self_closing_html_tag = tokens.windows(2).any(|w| {
        w[0].starts_with('<')
            && w[0].len() >= 2
            && w[0][1..].bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && w[1] == "/>"
    });
    let has_code_op = has_self_closing_html_tag
        || tokens.iter().any(|t| {
            matches!(
                *t,
                "=" | "+=" | "-=" | "*=" | "/=" | "==" | "!=" | "<=" | ">=" | "&&" | "||" | "=>" | "->" | "::" | "+" | "*" | ";" | "|" | "/>"
            ) || t.contains('[')
                || t.contains('(')
                || t.contains('{')
                || t.contains(';')
                || t.starts_with('#')
                || (t.starts_with('+') && t.len() >= 2 && t.as_bytes()[1].is_ascii_alphanumeric())
                || (t.starts_with('<') && t.ends_with('>') && t.len() >= 3)
                || t.starts_with('"')
                || t.starts_with('\'')
        });
    let mut strong_count = usize::from(has_self_closing_html_tag);
    let first_is_cli_head = {
        let (_l, c, _r) = strip_outer_ascii_punct(tokens[0]);
        COMMON_SHORT_CLI_HEADS.contains(&c.to_ascii_lowercase().as_str())
    };
    for (idx, &tok) in tokens.iter().enumerate() {
        let (_lead, mut core, _trail) = strip_outer_ascii_punct(tok);
        if tok.starts_with('#') || (tok.starts_with('<') && tok.ends_with('>')) {
            core = core.trim_start_matches(['#', '<']).trim_end_matches('>');
        } else if has_self_closing_html_tag && tok.starts_with('<') {
            core = tok.trim_start_matches('<');
        } else if tok.ends_with("()") && tok.len() > 2 {
            core = tok.trim_end_matches("()");
        }
        if tok == "." || tok == ".." {
            strong_count += 1;
            continue;
        }
        if core.is_empty() {
            let pure_op = tok.bytes().all(|b| b.is_ascii_punctuation());
            if !pure_op {
                return false;
            }
            strong_count += 1;
            continue;
        }
        let lower = core.to_ascii_lowercase();
        if !has_code_op && !first_is_cli_head && is_ja_long_vowel_romaji_word(core, dict) {
            return false;
        }
        if !has_code_op
            && !first_is_cli_head
            && idx + 1 == tokens.len()
            && is_in_progress_ja_romaji(core, dict)
        {
            return false;
        }
        let is_num = core
            .bytes()
            .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b',' | b'-'))
            && core.bytes().any(|b| b.is_ascii_digit());
        let is_exact_en = dict.lookup_en_exact(&lower).is_some();
        let is_short_fn = COMMON_SHORT_EN_WORDS.contains(&lower.as_str());
        let is_short_cli_head = idx == 0 && first_is_cli_head;
        let is_single_en_word = (tokens.len() >= 3
            || (tokens.len() == 2
                && (strong_count >= 1
                    || has_code_op
                    || (idx == 0
                        && (tokens[1].len() >= 2
                            || tokens[1].bytes().all(|b| b.is_ascii_punctuation()))))))
            && matches!(lower.as_str(), "i" | "a");
        let is_cli_arg_typing = idx == 1
            && tokens.len() == 2
            && first_is_cli_head
            && core.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-');
        let is_contraction = is_ascii_contraction(core);
        let is_hyphen_code_tok = core.contains('-')
            && !core.starts_with('-')
            && !core.ends_with('-')
            && core.split('-').all(|seg| {
                let sl = seg.to_ascii_lowercase();
                !seg.is_empty()
                    && seg.bytes().all(|b| b.is_ascii_alphanumeric())
                    && (dict.lookup_en_exact(&sl).is_some()
                        || COMMON_SHORT_CODE_TOKENS.contains(&sl.as_str())
                        || !is_clean_romaji_syllables(&sl))
            });
        let is_code_tok = is_clean_code_phrase_token(core, tok, dict)
            || is_hyphen_code_tok
            || core.bytes().all(|b| b.is_ascii_punctuation());
        let is_single_var = has_code_op && core.len() == 1 && core.as_bytes()[0].is_ascii_alphabetic();
        let is_single_upper_letter =
            core.len() == 1 && core.as_bytes()[0].is_ascii_uppercase();
        let is_non_romaji_ident = core.len() >= 2
            && core.len() <= 14
            && core.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && !is_clean_romaji_syllables(&lower)
            && (!has_embedded_en_ja_tail_in_phrase(&lower, dict) || (idx > 0 && first_is_cli_head));

        if !(is_num
            || is_exact_en
            || is_short_fn
            || is_short_cli_head
            || is_single_en_word
            || is_cli_arg_typing
            || is_contraction
            || is_code_tok
            || is_single_var
            || is_single_upper_letter
            || is_non_romaji_ident)
        {
            return false;
        }
        if is_num
            || is_contraction
            || is_code_tok
            || (is_exact_en && core.len() >= 3)
            || (idx > 0 && first_is_cli_head && is_non_romaji_ident)
        {
            strong_count += 1;
        }
    }
    let first_is_short_en_starter = matches!(
        tokens[0].to_ascii_lowercase().as_str(),
        "i" | "a" | "no" | "so" | "to" | "do" | "be" | "one" | "we" | "he" | "it" | "my" | "in"
            | "on" | "is" | "if" | "as" | "at" | "by" | "or" | "of" | "up" | "an"
    );
    strong_count >= 1
        || tokens.len() >= 3
        || has_code_op
        || (tokens.len() == 2
            && (first_is_cli_head || first_is_short_en_starter)
            && tokens[1].bytes().all(|b| {
                b.is_ascii_alphanumeric()
                    || matches!(b, b'-' | b'/' | b'.' | b'\'' | b'&' | b'|' | b'=' | b'+')
            }))
}

fn symbol_candidates(raw_trimmed: &str, settled_kana: &str) -> Vec<(&'static str, &'static str)> {
    match raw_trimmed {
        "[" => vec![
            ("「", "鉤括弧・開"),
            ("[", "半角角括弧・開"),
            ("【", "隅付き括弧・開"),
            ("『", "二重鉤括弧・開"),
            ("［", "全角角括弧・開"),
            ("〔", "亀甲括弧・開"),
            ("《", "二重山括弧・開"),
            ("〈", "山括弧・開"),
        ],
        "]" => vec![
            ("」", "鉤括弧・閉"),
            ("]", "半角角括弧・閉"),
            ("】", "隅付き括弧・閉"),
            ("』", "二重鉤括弧・閉"),
            ("］", "全角角括弧・閉"),
            ("〕", "亀甲括弧・閉"),
            ("》", "二重山括弧・閉"),
            ("〉", "山括弧・閉"),
        ],
        "[]" => vec![
            ("【】", "隅付き括弧"),
            ("「」", "鉤括弧"),
            ("『』", "二重鉤括弧"),
            ("［］", "全角角括弧"),
            ("[]", "半角角括弧"),
            ("〔〕", "亀甲括弧"),
            ("《》", "二重山括弧"),
            ("〈〉", "山括弧"),
        ],
        "(" => vec![("(", "半角丸括弧・開"), ("（", "全角丸括弧・開")],
        ")" => vec![(")", "半角丸括弧・閉"), ("）", "全角丸括弧・閉")],
        "()" => vec![("（）", "全角丸括弧"), ("()", "半角丸括弧")],
        "{" => vec![("{", "半角波括弧・開"), ("｛", "全角波括弧・開")],
        "}" => vec![("}", "半角波括弧・閉"), ("｝", "全角波括弧・閉")],
        "{}" => vec![("｛｝", "全角波括弧"), ("{}", "半角波括弧")],
        "/" => vec![
            ("・", "中黒"),
            ("・・・", "三連中黒"),
            ("…", "三点リーダー"),
            ("/", "半角スラッシュ"),
            ("／", "全角スラッシュ"),
        ],
        "///" => vec![
            ("・・・", "三連中黒"),
            ("…", "三点リーダー"),
            ("……", "二倍三点リーダー"),
        ],
        "..." => vec![
            ("…", "三点リーダー"),
            ("・・・", "三連中黒"),
            ("...", "半角三点"),
            ("……", "二倍三点リーダー"),
        ],
        "." => vec![
            ("。", "句点"),
            (".", "ピリオド"),
            ("．", "全角ピリオド"),
            ("…", "三点リーダー"),
            ("・・・", "三連中黒"),
        ],
        "," => vec![("、", "読点"), (",", "カンマ"), ("，", "全角カンマ")],
        "-" => vec![
            ("ー", "長音"),
            ("-", "ハイフン"),
            ("−", "マイナス"),
            ("―", "ダッシュ"),
            ("〜", "波ダッシュ"),
            ("－", "全角ハイフン"),
        ],
        "z[" | "z]" | "z." | "z/" => match settled_kana {
            "『" => vec![("『", "二重鉤括弧・開"), ("【", "隅付き括弧・開"), ("「", "鉤括弧・開"), ("［", "全角角括弧・開")],
            "』" => vec![("』", "二重鉤括弧・閉"), ("】", "隅付き括弧・閉"), ("」", "鉤括弧・閉"), ("］", "全角角括弧・閉")],
            "…" => vec![("…", "三点リーダー"), ("・・・", "三連中黒"), ("……", "二倍三点リーダー")],
            _ => vec![("・", "中黒"), ("・・・", "三連中黒"), ("…", "三点リーダー")],
        },
        _ => match settled_kana {
            "「" => vec![("「", "鉤括弧・開"), ("[", "半角角括弧・開"), ("【", "隅付き括弧・開"), ("『", "二重鉤括弧・開"), ("［", "全角角括弧・開")],
            "」" => vec![("」", "鉤括弧・閉"), ("]", "半角角括弧・閉"), ("】", "隅付き括弧・閉"), ("』", "二重鉤括弧・閉"), ("］", "全角角括弧・閉")],
            "・" => vec![("・", "中黒"), ("・・・", "三連中黒"), ("…", "三点リーダー"), ("/", "半角スラッシュ"), ("／", "全角スラッシュ")],
            "・・・" => vec![("・・・", "三連中黒"), ("…", "三点リーダー"), ("……", "二倍三点リーダー")],
            "かっこ" => vec![
                ("「」", "鉤括弧"),
                ("（）", "全角丸括弧"),
                ("【】", "隅付き括弧"),
                ("『』", "二重鉤括弧"),
                ("［］", "全角角括弧"),
                ("〔〕", "亀甲括弧"),
                ("《》", "二重山括弧"),
                ("〈〉", "山括弧"),
                ("[]", "半角角括弧"),
                ("()", "半角丸括弧"),
            ],
            "だいかっこ" | "かくかっこ" => vec![
                ("［］", "全角角括弧"),
                ("【】", "隅付き括弧"),
                ("[]", "半角角括弧"),
                ("〔〕", "亀甲括弧"),
            ],
            "すみつきかっこ" | "すみかっこ" => {
                vec![("【】", "隅付き括弧"), ("〔〕", "亀甲括弧")]
            }
            "なかぐろ" | "なかてん" => vec![
                ("・", "中黒"),
                ("・・・", "三連中黒"),
                ("…", "三点リーダー"),
                ("……", "二倍三点リーダー"),
            ],
            "てんてんてん" | "さんてん" | "さんてんりーだー" | "てんりーだー" => {
                vec![
                    ("・・・", "三連中黒"),
                    ("…", "三点リーダー"),
                    ("……", "二倍三点リーダー"),
                    ("...", "半角三点"),
                ]
            }
            _ => Vec::new(),
        },
    }
}

fn is_strong_ja_particle_or_suffix_tail(tail_lower: &str) -> bool {
    const PARTICLES: &[&str] = &[
        "kara", "made", "mada", "desu", "nado", "deha", "toha", "nimo", "demo", "node", "noni",
        "kedo", "nara", "tame", "tte", "yori", "dake", "muke", "goto", "ppoi", "suru", "sita",
        "shita", "naku", "de", "wo", "ni", "ha", "wa", "ga", "no", "to", "mo", "ka",
    ];
    for p in PARTICLES {
        if let Some(rem) = tail_lower.strip_prefix(p) {
            if rem.is_empty()
                || is_clean_romaji_syllables(rem)
                || (matches!(*p, "ga" | "wo" | "ni" | "de" | "no" | "to" | "ha" | "mo" | "yori")
                    && rem.len() >= 3)
            {
                return true;
            }
        }
    }
    false
}

fn has_embedded_en_or_ja_tail(after_lower: &str, dict: &Dictionary) -> bool {
    let mut found = false;
    dict.common_prefix_search_en(after_lower, |len, entry| {
        let min_len = if entry.is_dev_glossary() && !entry.is_upper_only() {
            3
        } else {
            4
        };
        if len >= min_len && !entry.is_upper_only() {
            found = true;
        }
    });
    if found {
        return true;
    }
    let bytes = after_lower.as_bytes();
    for i in 2..bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            let tail = &after_lower[i..];
            for p in ["wo", "kara", "yori", "made", "desu", "suru", "sita", "shita", "ga", "ni", "de", "no", "to", "mo"] {
                if let Some(rem) = tail.strip_prefix(p) {
                    let min_rem = if matches!(p, "wo" | "kara" | "yori" | "made" | "desu") {
                        3
                    } else if matches!(p, "suru" | "sita" | "shita") {
                        0
                    } else {
                        5
                    };
                    if rem.len() >= min_rem && (rem.is_empty() || is_clean_romaji_syllables(rem)) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Like `has_embedded_en_or_ja_tail`, but inside multi-token EN/code phrases only rejects
/// an embedded EN prefix when the remaining tail (`len >= 2`) looks like a real JA
/// particle or clean romaji syllable sequence (so ASCII commands like `chown` = `chow`+`n`
/// are not misclassified as glued EN+JA).
fn has_embedded_en_ja_tail_in_phrase(token_lower: &str, dict: &Dictionary) -> bool {
    let mut found = false;
    dict.common_prefix_search_en(token_lower, |len, entry| {
        let min_len = if entry.is_dev_glossary() && !entry.is_upper_only() {
            3
        } else {
            4
        };
        if len >= min_len && len < token_lower.len() && !entry.is_upper_only() {
            let rem = &token_lower[len..];
            if rem.len() >= 2
                && (is_strong_ja_particle_or_suffix_tail(rem) || is_clean_romaji_syllables(rem))
            {
                found = true;
            }
        }
    });
    if found {
        return true;
    }
    let bytes = token_lower.as_bytes();
    for i in 2..bytes.len() {
        if bytes[i].is_ascii_alphabetic() {
            let tail = &token_lower[i..];
            for p in ["wo", "kara", "yori", "made", "desu", "suru", "sita", "shita", "ga", "ni", "de", "no", "to", "mo"] {
                if let Some(rem) = tail.strip_prefix(p) {
                    let min_rem = if matches!(p, "wo" | "kara" | "yori" | "made" | "desu") {
                        3
                    } else if matches!(p, "suru" | "sita" | "shita") {
                        0
                    } else {
                        5
                    };
                    if rem.len() >= min_rem && (rem.is_empty() || is_clean_romaji_syllables(rem)) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn is_consonant_only_acronym(sub: &str) -> bool {
    (2..=4).contains(&sub.len())
        && sub
            .bytes()
            .all(|b| b.is_ascii_lowercase() && !matches!(b, b'a' | b'i' | b'u' | b'e' | b'o'))
        && !sub.bytes().all(|b| b == b'n')
}

fn is_en_compound(lower: &str, dict: &Dictionary) -> bool {
    if !(6..=18).contains(&lower.len())
        || !lower.bytes().all(|b| b.is_ascii_lowercase())
        || dict.lookup_en_exact(lower).is_some()
    {
        return false;
    }
    if lower.len() >= 5
        && matches!(
            &lower[..2],
            "de" | "wo" | "ni" | "no" | "ga" | "ha" | "wa" | "to" | "mo"
        )
        && dict.lookup_en_exact(&lower[2..]).is_some()
    {
        return false;
    }
    let clean_romaji = is_clean_romaji_syllables(lower);
    if clean_romaji {
        let full_kana = parse_romaji_span(lower, 0, true).settled_kana;
        if dict
            .lookup_ja_exact(&full_kana)
            .iter()
            .any(|e| e.cost < 7000)
        {
            return false;
        }
        // Also reject clean-romaji spans that split cleanly into a known Japanese word
        // plus a trailing particle (`moderude` -> `モデル+で`, `dankaide` -> `段階+で`)
        // or two known >=2-char Japanese words (`sitawake` -> `した+わけ`).
        for (byte_idx, _) in full_kana.char_indices().skip(1) {
            let head = &full_kana[..byte_idx];
            let tail = &full_kana[byte_idx..];
            if head.chars().count() < 2 {
                continue;
            }
            if matches!(
                tail,
                "で" | "に" | "を" | "が" | "は" | "の" | "と" | "も" | "へ" | "か" | "ね" | "よ"
            ) && dict
                .lookup_ja_exact(head)
                .iter()
                .any(|e| e.cost < 5500)
            {
                return false;
            }
            if tail.chars().count() >= 2
                && dict
                    .lookup_ja_exact(head)
                    .iter()
                    .any(|e| e.cost < 5200)
                && dict
                    .lookup_ja_exact(tail)
                    .iter()
                    .any(|e| e.cost < 5200)
            {
                return false;
            }
        }
    }
    for split in 2..=(lower.len() - 2) {
        let w1 = &lower[..split];
        let w2 = &lower[split..];
        let w1_short_ok = matches!(w1, "go" | "re" | "un" | "de" | "in" | "on" | "to" | "co" | "by");
        let w2_short_ok = matches!(
            w2,
            "of" | "js" | "ts" | "py" | "go" | "io" | "db" | "ui" | "ai" | "id" | "os" | "up"
                | "in" | "on" | "at" | "by"
        );
        if (w1.len() < 3 && !w1_short_ok) || (w2.len() < 3 && !w2_short_ok) {
            continue;
        }
        if matches!(
            w2,
            "site" | "siteru" | "shite" | "shiteru" | "suru" | "sita" | "shita" | "kara" | "made" | "desu"
        ) {
            continue;
        }
        if clean_romaji && (w2.len() < 4 || (w1.len() < 3 && w1 != "go")) {
            continue;
        }
        if matches!(
            w2,
            "made" | "demo" | "kara" | "yori" | "dake" | "kedo" | "nado" | "desu" | "muke"
                | "goto" | "nara" | "noni" | "toha" | "deha" | "suru" | "sita" | "shita"
                | "you" | "tame"
        ) {
            continue;
        }
        let (Some(e1), Some(e2)) = (dict.lookup_en_exact(w1), dict.lookup_en_exact(w2)) else {
            continue;
        };
        if e1.is_upper_only()
            || e2.is_upper_only()
            || (e1.is_proper_cased() && w1 != "go")
            || e2.is_proper_cased()
            || e2.surface.bytes().all(|b| !b.is_ascii_lowercase())
            || !(e2.is_common_tier35() || e2.is_dev_glossary())
        {
            continue;
        }
        if clean_romaji && !((e1.is_common_tier35() || e1.is_dev_glossary()) && (e2.is_common_tier35() || e2.is_dev_glossary())) {
            continue;
        }
        if w1.len() <= 3 && !(w1 == "go" && w2.len() >= 5) && is_clean_romaji_syllables(w1) {
            let w1_kana = parse_romaji_span(w1, 0, true).settled_kana;
            let blocks_counter_or_core_ja = dict.lookup_ja_exact(&w1_kana).iter().any(|e| {
                dict.pos_class(e.lid) == POS_CLASS_COUNTER
                    || (e.cost < 1500
                        && matches!(
                            dict.pos_class(e.lid),
                            yaime_dict::POS_CLASS_CONTENT | POS_CLASS_PARTICLE
                        ))
            });
            if blocks_counter_or_core_ja {
                continue;
            }
        }
        if e1.is_common_tier35()
            || e1.is_dev_glossary()
            || e2.is_common_tier35()
            || e2.is_dev_glossary()
        {
            return true;
        }
    }
    false
}

fn is_en_derived_word(lower: &str, dict: &Dictionary) -> bool {
    if !(5..=20).contains(&lower.len())
        || !lower.bytes().all(|b| b.is_ascii_lowercase())
        || is_clean_romaji_syllables(lower)
        || dict.lookup_en_exact(lower).is_some()
    {
        return false;
    }
    const TECH_SUFFIXES: &[&str] = &["js", "ts", "py", "rs", "db", "io", "ui", "ai", "go"];
    for suf in TECH_SUFFIXES {
        if let Some(stem) = lower.strip_suffix(suf) {
            if stem.len() >= 4 {
                if let Some(e) = dict.lookup_en_exact(stem) {
                    if !e.is_upper_only() && (e.is_common_tier35() || e.is_dev_glossary()) {
                        return true;
                    }
                }
            }
        }
    }
    const EN_SUFFIXES: &[&str] = &[
        "tion", "sion", "ment", "ness", "able", "ible", "ify", "ize", "ise", "ing", "only",
    ];
    for suf in EN_SUFFIXES {
        if let Some(stem) = lower.strip_suffix(suf) {
            if stem.len() >= 4 {
                if let Some(e) = dict.lookup_en_exact(stem) {
                    if !e.is_upper_only() && (e.is_common_tier35() || e.is_dev_glossary()) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

fn is_single_adjacent_transposition(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() || a.len() < 2 {
        return false;
    }
    let diffs: Vec<usize> = (0..a.len()).filter(|&i| a[i] != b[i]).collect();
    diffs.len() == 2
        && diffs[1] == diffs[0] + 1
        && a[diffs[0]] == b[diffs[1]]
        && a[diffs[1]] == b[diffs[0]]
}

fn qwerty_coord(b: u8) -> Option<(i32, i32)> {
    const ROWS: [&[u8]; 3] = [b"qwertyuiop", b"asdfghjkl", b"zxcvbnm"];
    let lb = b.to_ascii_lowercase();
    for (r, row) in ROWS.iter().enumerate() {
        if let Some(c) = row.iter().position(|&ch| ch == lb) {
            return Some((r as i32, c as i32));
        }
    }
    None
}

fn qwerty_adjacent(a: u8, b: u8) -> bool {
    if a.eq_ignore_ascii_case(&b) {
        return true;
    }
    match (qwerty_coord(a), qwerty_coord(b)) {
        (Some((r1, c1)), Some((r2, c2))) => (r1 - r2).abs() <= 1 && (c1 - c2).abs() <= 1,
        _ => false,
    }
}

fn is_safe_short_symspell_match(input_lower: &str, key_lower: &str) -> bool {
    let in_flat: String = input_lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    let key_flat: String = key_lower
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .collect();
    if in_flat.is_empty() || key_flat.is_empty() {
        return false;
    }
    if key_flat.starts_with(&in_flat) {
        return false;
    }
    if in_flat.len() > key_flat.len() && in_flat.starts_with(&key_flat) {
        let fb = in_flat.as_bytes();
        if fb.len() < 2 || fb[fb.len() - 1] != fb[fb.len() - 2] {
            return false;
        }
    }
    let ab = input_lower.as_bytes();
    let kb = key_lower.as_bytes();
    if ab.is_empty()
        || kb.is_empty()
        || (ab[0] != kb[0] && !(ab.len() == kb.len() && is_single_adjacent_transposition(ab, kb)))
    {
        return false;
    }
    if ab.len() == kb.len() && ab.len() <= 8 {
        let mut diffs = [0usize; 2];
        let mut ndiff = 0usize;
        for idx in 0..ab.len() {
            if ab[idx] != kb[idx] {
                if ndiff < 2 {
                    diffs[ndiff] = idx;
                }
                ndiff += 1;
            }
        }
        if ndiff == 1 && !qwerty_adjacent(ab[diffs[0]], kb[diffs[0]]) {
            return false;
        }
    }
    true
}

const GLUED_UPPER_ACRONYMS: &[&str] = &[
    "vm", "ssh", "pdf", "csv", "kpi", "mvp", "sla", "ng", "ok", "js", "ts", "dm", "sns", "ec",
    "hr", "rdb", "pc", "tv", "cd", "pr", "db", "mr", "jwt", "cli", "sdk", "cpu", "gpu", "dns",
    "tls", "ssl", "xml", "sql", "llm", "nlp", "cdn", "vpc", "rds", "sqs", "ecs", "eks", "gcs",
    "php", "npm", "qa", "ui", "ux", "ci", "ai", "id", "ip", "os", "aws", "s3", "ec2", "api",
    "url", "ime", "ide", "lp",
];

const GLUED_LOWER_CLI_TOOLS: &[&str] = &[
    "uv", "jq", "sed", "awk", "rg", "fd", "ls", "ps", "du", "df", "wc", "cp", "mv", "rm", "ln",
    "tr", "cat",
];

fn preceded_by_dev_particle(lower_prefix: &str, dev_en_spans: &[(usize, usize)]) -> bool {
    const LHS_PARTICLES: &[&str] = &["yori", "kara", "made", "no", "ni", "to", "de", "wo", "ga"];
    LHS_PARTICLES.iter().any(|&p| {
        if lower_prefix.ends_with(p) {
            let split = lower_prefix.len() - p.len();
            dev_en_spans.iter().any(|&(_, de)| de == split)
        } else {
            false
        }
    })
}

fn has_glued_acronym_tail_ok(sub: &str, tail_lower: &str, has_vowel_or_digit: bool) -> bool {
    if tail_lower.is_empty() {
        return false;
    }
    let b0 = tail_lower.as_bytes()[0];
    if !has_vowel_or_digit {
        if tail_lower.starts_with("yori")
            || tail_lower.starts_with("saito")
            || tail_lower.starts_with("bumon")
            || tail_lower.starts_with("ki-")
        {
            return true;
        }
        return !matches!(b0, b'a' | b'i' | b'u' | b'e' | b'o' | b'y')
            && is_strong_ja_particle_or_suffix_tail(tail_lower);
    }
    if sub == "s3" || sub == "ec2" {
        return is_strong_ja_particle_or_suffix_tail(tail_lower);
    }
    if sub == "ec" && tail_lower.starts_with("saito") {
        return true;
    }
    if sub == "ai" {
        if tail_lower.starts_with("niik")
            || tail_lower.starts_with("nik")
            || tail_lower.starts_with("wokanj")
            || tail_lower.starts_with("wokome")
        {
            return false;
        }
        return tail_lower.starts_with("wotukau")
            || tail_lower.starts_with("wotsukau")
            || tail_lower.starts_with("de")
            || tail_lower.starts_with("ga")
            || tail_lower.starts_with("no")
            || tail_lower.starts_with("ha")
            || tail_lower.starts_with("wa")
            || tail_lower.starts_with("mo");
    }
    if sub == "ui" {
        return tail_lower.starts_with("wokaeru")
            || tail_lower.starts_with("wotukuru")
            || tail_lower.starts_with("wotsukuru")
            || tail_lower.starts_with("nosekkei")
            || tail_lower.starts_with("nisuru")
            || tail_lower.starts_with("de")
            || tail_lower.starts_with("ga");
    }
    if tail_lower.starts_with("yori")
        || tail_lower.starts_with("desu")
        || tail_lower.starts_with("saito")
        || tail_lower.starts_with("bumon")
    {
        return true;
    }
    is_strong_ja_particle_or_suffix_tail(tail_lower)
}

fn is_romaji_onset_prefix(sub: &str) -> bool {
    let b = sub.as_bytes();
    if b.len() != 2 {
        return false;
    }
    b[0] == b[1]
        || b[1] == b'y'
        || b[1] == b'h'
        || matches!(
            sub,
            "ts" | "ch" | "sh" | "wh" | "ph" | "th" | "kw" | "gw" | "dw" | "tw" | "sw" | "fw"
        )
}

fn is_exact_en_plus_pending_consonant(lower: &str, dict: &Dictionary) -> bool {
    if lower.len() < 5 {
        return false;
    }
    let stem = &lower[..lower.len() - 1];
    let last_b = lower.as_bytes()[lower.len() - 1];
    if !last_b.is_ascii_alphabetic() {
        return false;
    }
    dict.lookup_en_exact(stem)
        .is_some_and(|e| !e.is_upper_only())
}

#[allow(clippy::too_many_arguments)]
fn add_en_nodes_for_chunk(
    raw: &str,
    chunk_start: usize,
    chunk_end: usize,
    _raw_has_spaces: bool,
    in_en_phrase: bool,
    flush_chunk: bool,
    dict: &Dictionary,
    user_store: &UserStore,
    ctx_profile: &ContextProfile,
    typo_correction: bool,
    extra_ja_starts: &mut HashSet<usize>,
    extra_ja_ends: &mut HashSet<usize>,
    nodes: &mut Vec<LatticeNode>,
) {
    if chunk_start >= chunk_end {
        return;
    }
    let h = &dict.header;
    let chunk = &raw[chunk_start..chunk_end];
    let lower_chunk = chunk.to_ascii_lowercase();
    let starts_upper = chunk.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false);
    let any_upper = chunk.bytes().any(|b| b.is_ascii_uppercase());

    // 1. Whole-chunk exact EN match (plus in-field entity echo)
    let mut has_exact_whole = false;
    if let Some(entry) = dict.lookup_en_exact(&lower_chunk) {
        let user_ov = user_store.get_lang_override(&lower_chunk);
        let is_short_en = COMMON_SHORT_EN_WORDS.contains(&lower_chunk.as_str());
        if !entry.is_upper_only()
            || any_upper
            || user_ov == Some(LanguageOverride::English)
            || (in_en_phrase && is_short_en)
        {
            has_exact_whole = true;
            let mut cost = entry.base_cost as i32;
            match user_ov {
                Some(LanguageOverride::English) => cost -= 2400,
                Some(LanguageOverride::Japanese) => cost += 4800,
                None => {}
            }
            let echoed = ctx_profile.en_echo_surface(&lower_chunk);
            if echoed.is_some() {
                cost -= 550;
            }
            if in_en_phrase {
                cost = if is_short_en { 250 } else { cost.min(1100) };
            } else if starts_upper {
                cost -= 800;
            } else if is_short_en {
                cost = 5350;
            } else if lower_chunk.len() <= 4
                && is_clean_romaji_syllables(&lower_chunk)
                && !entry.is_dev_glossary()
                && echoed.is_none()
            {
                let kana = parse_romaji_span(&lower_chunk, 0, true).settled_kana;
                let ja_min = dict
                    .lookup_ja_exact(&kana)
                    .first()
                    .map(|e| e.cost as i32)
                    .unwrap_or(9999);
                if ja_min < 5500 {
                    if lower_chunk.len() <= 3 {
                        cost += 2400;
                    } else {
                        cost += 500;
                    }
                }
            }

            // Preserve lowercase when user typed a standalone lowercase token, unless echoed uppercase
            // or uppercase-only; canonicalize proper brand casing when mixed with uppercase/JA.
            let explicit_title_all_caps = is_explicit_title_all_caps(
                chunk,
                &entry.surface,
                entry.is_upper_only(),
                entry.is_dev_glossary(),
            );
            let surface = if in_en_phrase {
                if !any_upper || explicit_title_all_caps {
                    chunk.to_string()
                } else if entry.is_upper_only() || entry.is_proper_cased() {
                    entry.surface.clone()
                } else {
                    chunk.to_string()
                }
            } else if explicit_title_all_caps {
                chunk.to_string()
            } else if any_upper || entry.is_upper_only() {
                if entry.is_proper_cased() || entry.is_upper_only() {
                    entry.surface.clone()
                } else {
                    chunk.to_string()
                }
            } else if let Some(echo) = echoed {
                echo.to_string()
            } else {
                chunk.to_string()
            };
            nodes.push(LatticeNode {
                start: chunk_start,
                end: chunk_end,
                surface,
                reading: lower_chunk.clone(),
                kind: SpanKind::EnWord,
                lid: h.pos_noun_sahen,
                rid: h.pos_noun_sahen,
                word_cost: cost,
                space_bridge: false,
                typo_note: None,
                uncorrected_surface: None, correction_kind: None,
            });
        }
    } else if COMMON_SHORT_EN_WORDS.contains(&lower_chunk.as_str()) {
        has_exact_whole = true;
        nodes.push(LatticeNode {
            start: chunk_start,
            end: chunk_end,
            surface: if chunk == "I" { "I".to_string() } else { chunk.to_string() },
            reading: lower_chunk.clone(),
            kind: SpanKind::EnWord,
            lid: h.pos_noun_sahen,
            rid: h.pos_noun_sahen,
            word_cost: if in_en_phrase {
                250
            } else if chunk == "I" {
                4200
            } else {
                5350
            },
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None, correction_kind: None,
        });
    } else if chunk.len() == 1 && chunk.as_bytes()[0].is_ascii_uppercase() {
        has_exact_whole = true;
        nodes.push(LatticeNode {
            start: chunk_start,
            end: chunk_end,
            surface: chunk.to_string(),
            reading: lower_chunk.clone(),
            kind: SpanKind::EnWord,
            lid: h.pos_noun_sahen,
            rid: h.pos_noun_sahen,
            word_cost: if in_en_phrase { 250 } else { 1400 },
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None,
            correction_kind: None,
        });
    } else if in_en_phrase && is_ascii_contraction(chunk) {
        has_exact_whole = true;
        nodes.push(LatticeNode {
            start: chunk_start,
            end: chunk_end,
            surface: chunk.to_string(),
            reading: lower_chunk.clone(),
            kind: SpanKind::EnWord,
            lid: h.pos_noun_sahen,
            rid: h.pos_noun_sahen,
            word_cost: 1100,
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None, correction_kind: None,
        });
    } else if let Some(echoed) = ctx_profile.en_echo_surface(&lower_chunk) {
        if lower_chunk.len() > 3
            || !is_clean_romaji_syllables(&lower_chunk)
            || echoed.bytes().any(|b| b.is_ascii_uppercase())
        {
            has_exact_whole = true;
            nodes.push(LatticeNode {
                start: chunk_start,
                end: chunk_end,
                surface: echoed.to_string(),
                reading: lower_chunk.clone(),
                kind: SpanKind::EnWord,
                lid: h.pos_noun_sahen,
                rid: h.pos_noun_sahen,
                word_cost: 2150,
                space_bridge: false,
                typo_note: None,
                uncorrected_surface: None, correction_kind: None,
            });
        }
    } else if is_en_compound(&lower_chunk, dict) || is_en_derived_word(&lower_chunk, dict) {
        has_exact_whole = true;
        nodes.push(LatticeNode {
            start: chunk_start,
            end: chunk_end,
            surface: chunk.to_string(),
            reading: lower_chunk.clone(),
            kind: SpanKind::EnWord,
            lid: h.pos_noun_sahen,
            rid: h.pos_noun_sahen,
            word_cost: if in_en_phrase { 2100 } else { 2550 },
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None, correction_kind: None,
        });
    }

    // 2. Embedded EN matches inside continuous chunks (`dev_glossary` >= 3 chars, 2-char consonant acronyms, other EN >= 4 chars)
    let cb = lower_chunk.as_bytes();
    let chunk_is_low_cost_ja = !in_en_phrase
        && is_clean_romaji_syllables(&lower_chunk)
        && dict
            .lookup_ja_exact(&parse_romaji_span(&lower_chunk, 0, true).settled_kana)
            .iter()
            .any(|e| e.cost < 5500);
    let mut dev_en_spans: Vec<(usize, usize)> = Vec::new();
    let mut dev_en_ends: HashSet<usize> = HashSet::new();
    for rel_start in 0..cb.len() {
        if cb.len() - rel_start < 2 {
            break;
        }
        if !cb[rel_start].is_ascii_alphabetic() {
            continue;
        }
        let follows_dev = rel_start > 0 && dev_en_ends.contains(&rel_start);
        if !follows_dev && !is_valid_en_embed_start(chunk, rel_start) {
            continue;
        }
        let abs_start = chunk_start + rel_start;
        let mut en_w1_lens: Vec<usize> = Vec::new();
        dict.common_prefix_search_en(&lower_chunk[rel_start..], |len, entry| {
            let abs_end = abs_start + len;
            let rel_end = rel_start + len;
            let raw_slice = &raw[abs_start..abs_end];
            let next_byte = cb.get(rel_end).copied();
            let raw_all_upper = len >= 2
                && raw_slice.bytes().all(|b| b.is_ascii_uppercase())
                && !next_byte.map(|b| b.is_ascii_uppercase()).unwrap_or(false);
            let sub = &lower_chunk[rel_start..rel_end];
            if (len >= 3
                || matches!(
                    sub,
                    "go" | "re" | "un" | "de" | "in" | "on" | "to" | "co" | "by"
                ))
                && !entry.is_upper_only()
                && (!entry.is_proper_cased() || sub == "go")
                && (entry.is_common_tier35() || entry.is_dev_glossary())
            {
                en_w1_lens.push(len);
            }
            let end_acr_live_or_flushed = flush_chunk
                || (!is_romaji_onset_prefix(sub)
                    && rel_start >= 4
                    && !has_exact_whole
                    && matches!(cb[rel_start - 1], b'a' | b'i' | b'u' | b'e' | b'o'));
            let is_end_consonant_acronym_after_ja = !in_en_phrase
                && rel_start > 0
                && rel_end == cb.len()
                && end_acr_live_or_flushed
                && entry.is_dev_glossary()
                && entry.is_upper_only()
                && is_consonant_only_acronym(sub);
            let tail_lower = &lower_chunk[rel_end..];
            let is_lower_consonant_dev_acronym = !in_en_phrase
                && (2..=4).contains(&len)
                && entry.is_dev_glossary()
                && entry.is_upper_only()
                && is_consonant_only_acronym(sub)
                && !GLUED_LOWER_CLI_TOOLS.contains(&sub)
                && ((rel_end < cb.len()
                    && (chunk
                        .as_bytes()
                        .get(rel_end)
                        .map(|b| b.is_ascii_uppercase())
                        .unwrap_or(false)
                        || has_glued_acronym_tail_ok(sub, tail_lower, false)))
                    || is_end_consonant_acronym_after_ja);
            let is_glued_tech_acr = !in_en_phrase
                && !chunk_is_low_cost_ja
                && GLUED_UPPER_ACRONYMS.contains(&sub)
                && (rel_start == 0
                    || follows_dev
                    || preceded_by_dev_particle(&lower_chunk[..rel_start], &dev_en_spans)
                    || is_end_consonant_acronym_after_ja)
                && ((rel_end == cb.len() && rel_start > 0 && end_acr_live_or_flushed)
                    || has_glued_acronym_tail_ok(sub, tail_lower, !is_consonant_only_acronym(sub)));
            let explicit_title_all_caps = is_explicit_title_all_caps(
                raw_slice,
                &entry.surface,
                entry.is_upper_only(),
                entry.is_dev_glossary(),
            );
            let min_len = if (entry.is_upper_only() && (raw_all_upper || explicit_title_all_caps))
                || is_lower_consonant_dev_acronym
                || is_glued_tech_acr
            {
                len
            } else if entry.is_dev_glossary() && !entry.is_upper_only() {
                3
            } else {
                4
            };
            if len < min_len
                || (entry.is_upper_only()
                    && !raw_all_upper
                    && !explicit_title_all_caps
                    && !is_lower_consonant_dev_acronym
                    && !is_glued_tech_acr)
            {
                return;
            }
            if rel_start == 0 && len == cb.len() {
                return;
            }
            // Do not slice a 3-letter `dev_glossary` match out of a longer romaji word unless followed
            // by another EN boundary, non-letter, or likely JA particle (`no`, `wo`, `ga`, `ni`, `de`, etc.)
            if len == 3 {
                let tail_lower = &lower_chunk[rel_end..];
                let clean_boundary = next_byte.map(|b| !b.is_ascii_alphabetic()).unwrap_or(true)
                    || tail_lower.starts_with("no")
                    || tail_lower.starts_with("wo")
                    || tail_lower.starts_with("ga")
                    || tail_lower.starts_with("ni")
                    || tail_lower.starts_with("de")
                    || tail_lower.starts_with("ha")
                    || tail_lower.starts_with("wa")
                    || tail_lower.starts_with("to")
                    || tail_lower.starts_with("mo")
                    || tail_lower.starts_with("muke")
                    || tail_lower.starts_with("yo")
                    || tail_lower.starts_with("desu")
                    || dict.lookup_en_exact(tail_lower).is_some()
                    || !is_clean_romaji_syllables(sub);
                if !clean_boundary {
                    return;
                }
            }
            if rel_end + 1 == cb.len()
                && cb[rel_end] == b'n'
                && !entry.is_dev_glossary()
                && !entry.is_proper_cased()
                && !entry.is_upper_only()
                && !raw_slice.starts_with(|c: char| c.is_ascii_uppercase())
            {
                return;
            }
            // Reject lowercase English words immediately following a hyphen that actually
            // continues a known katakana chōonpu word (`tu-rude` -> `ツール+で`, not `ツー rude`).
            if rel_start >= 2
                && cb[rel_start - 1] == b'-'
                && !entry.is_dev_glossary()
                && !entry.is_upper_only()
                && !raw_slice.starts_with(|c: char| c.is_ascii_uppercase())
                && is_clean_romaji_syllables(sub)
            {
                let dash_pos = rel_start - 1;
                let mut lhs_start = dash_pos;
                while lhs_start > 0
                    && dash_pos - lhs_start < 16
                    && cb[lhs_start - 1].is_ascii_lowercase()
                {
                    lhs_start -= 1;
                }
                let rhs_kana = parse_romaji_span(sub, 0, true).settled_kana;
                for s_off in lhs_start..dash_pos {
                    let lhs_rom = &lower_chunk[s_off..dash_pos];
                    if !is_clean_romaji_syllables(lhs_rom) {
                        continue;
                    }
                    let lhs_kana = parse_romaji_span(lhs_rom, 0, true).settled_kana;
                    if lhs_kana.is_empty() {
                        continue;
                    }
                    let mut spans_known_katakana = false;
                    for (r_end, _) in rhs_kana.char_indices().skip(1).chain(std::iter::once((rhs_kana.len(), '\0'))) {
                        let rhs_pref = &rhs_kana[..r_end];
                        if rhs_pref.is_empty() || rhs_pref.chars().count() > 6 {
                            continue;
                        }
                        let cand = format!("{lhs_kana}ー{rhs_pref}");
                        if cand.chars().count() >= 3
                            && dict
                                .lookup_ja_exact(&cand)
                                .iter()
                                .any(|e| is_pure_katakana(&e.surface) && e.cost < 5500)
                        {
                            spans_known_katakana = true;
                            break;
                        }
                    }
                    if spans_known_katakana {
                        return;
                    }
                }
            }

            let echoed = ctx_profile.en_echo_surface(sub);
            let mut cost = entry.base_cost as i32;
            let raw_slice = &raw[abs_start..abs_end];
            let slice_starts_upper = raw_slice
                .chars()
                .next()
                .map(|c| c.is_ascii_uppercase())
                .unwrap_or(false);
            let is_glued_acr_surface = !in_en_phrase
                && !chunk_is_low_cost_ja
                && GLUED_UPPER_ACRONYMS.contains(&sub)
                && ((rel_end == cb.len() && rel_start > 0 && end_acr_live_or_flushed)
                    || has_glued_acronym_tail_ok(
                        sub,
                        &lower_chunk[rel_end..],
                        !is_consonant_only_acronym(sub),
                    ));
            let is_lower_cons_dev_preserve =
                is_lower_consonant_dev_acronym && !is_glued_acr_surface;
            if is_lower_cons_dev_preserve || is_glued_acr_surface {
                cost = if is_glued_acr_surface {
                    cost.min(1550)
                } else {
                    cost + 350
                };
                dev_en_ends.insert(rel_end);
                dev_en_spans.push((rel_start, rel_end));
            } else if entry.is_dev_glossary() {
                cost += if len == 3 && is_clean_romaji_syllables(sub) {
                    700
                } else {
                    250
                };
                dev_en_ends.insert(rel_end);
                dev_en_spans.push((rel_start, rel_end));
            } else if entry.is_common_tier35() {
                cost += 1100;
            } else if rel_start > 0 && !slice_starts_upper {
                cost += 4400;
            } else {
                cost += 2400;
            }
            if echoed.is_some() {
                cost -= 550;
            }
            if !entry.is_dev_glossary()
                && !is_glued_acr_surface
                && echoed.is_none()
                && is_clean_romaji_syllables(sub)
            {
                let kana = parse_romaji_span(sub, 0, true).settled_kana;
                if dict.lookup_ja_exact(&kana).first().map(|e| e.cost).unwrap_or(9999) < 4800 {
                    cost += 2200;
                }
            }
            let slice_any_upper = raw_slice.bytes().any(|b| b.is_ascii_uppercase());
            let surface = if is_lower_cons_dev_preserve {
                if explicit_title_all_caps {
                    raw_slice.to_string()
                } else if entry.is_proper_cased() || entry.is_upper_only() {
                    entry.surface.clone()
                } else {
                    raw_slice.to_string()
                }
            } else if is_glued_acr_surface {
                sub.to_ascii_uppercase()
            } else if explicit_title_all_caps {
                raw_slice.to_string()
            } else if entry.is_proper_cased() || entry.is_upper_only() {
                entry.surface.clone()
            } else if slice_any_upper {
                raw_slice.to_string()
            } else if let Some(echo) = echoed {
                echo.to_string()
            } else {
                raw_slice.to_string()
            };
            extra_ja_starts.insert(abs_end);
            extra_ja_ends.insert(abs_start);
            nodes.push(LatticeNode {
                start: abs_start,
                end: abs_end,
                surface,
                reading: sub.to_string(),
                kind: SpanKind::EnWord,
                lid: h.pos_noun_sahen,
                rid: h.pos_noun_sahen,
                word_cost: cost,
                space_bridge: false,
                typo_note: None,
                uncorrected_surface: None, correction_kind: None,
            });
        });

        // Embedded glued acronyms (`vm`, `ssh`, `pdf`, `mvp`, `ok`, `ec`, `qa`, `ui`, `ci`, `ai`, `id`, `ip`, `os`, `aws`, `s3`, `ec2`) and glued CLI (`uv`, `jq`, `sed`)
        let starts_after_vowel_n = rel_start > 0
            && cb[rel_start] == b'n'
            && matches!(cb[rel_start - 1], b'a' | b'i' | b'u' | b'e' | b'o');
        if !in_en_phrase
            && !starts_after_vowel_n
            && !dev_en_spans
                .iter()
                .any(|&(ds, de)| rel_start >= ds && rel_start < de)
        {
            for acr_len in (2..=4usize).rev() {
                let rel_end = rel_start + acr_len;
                if rel_end > cb.len()
                    || !cb[rel_start..rel_end].iter().all(|b| b.is_ascii_alphanumeric())
                {
                    continue;
                }
                if dev_en_spans
                    .iter()
                    .any(|&(ds, de)| ds <= rel_start && rel_end <= de)
                {
                    break;
                }
                let sub = &lower_chunk[rel_start..rel_end];
                let is_lower_cli = rel_start == 0
                    && rel_end < cb.len()
                    && GLUED_LOWER_CLI_TOOLS.contains(&sub)
                    && !chunk_is_low_cost_ja
                    && is_strong_ja_particle_or_suffix_tail(&lower_chunk[rel_end..]);
                let is_known_upper_acr = GLUED_UPPER_ACRONYMS.contains(&sub);
                let is_unlisted_cons_acr = is_consonant_only_acronym(sub)
                    && dict.lookup_en_exact(sub).is_none()
                    && !GLUED_LOWER_CLI_TOOLS.contains(&sub)
                    && !matches!(sub, "sh" | "gh" | "cc" | "ld" | "nm" | "dd" | "nc" | "cd");
                if !is_lower_cli && !is_known_upper_acr && !is_unlisted_cons_acr {
                    continue;
                }
                if (is_known_upper_acr && !is_consonant_only_acronym(sub)) && chunk_is_low_cost_ja {
                    continue;
                }
                let end_cons_acr_after_ja = rel_end == cb.len()
                    && (flush_chunk || !is_romaji_onset_prefix(sub))
                    && is_known_upper_acr
                    && is_consonant_only_acronym(sub)
                    && rel_start >= 4
                    && !has_exact_whole
                    && !is_en_compound(&lower_chunk, dict)
                    && !is_en_derived_word(&lower_chunk, dict)
                    && matches!(cb[rel_start - 1], b'a' | b'i' | b'u' | b'e' | b'o')
                    && (is_clean_romaji_syllables(&lower_chunk[..rel_start])
                        || (2..=rel_start.saturating_sub(2)).any(|sp| {
                            is_clean_romaji_syllables(&lower_chunk[sp..rel_start])
                                && dict.lookup_en_exact(&lower_chunk[..sp]).is_some()
                        }));
                let left_ok = rel_start == 0
                    || follows_dev
                    || preceded_by_dev_particle(&lower_chunk[..rel_start], &dev_en_spans)
                    || end_cons_acr_after_ja;
                if !left_ok {
                    continue;
                }
                let next_ok = if rel_end == cb.len() {
                    rel_start > 0 && (flush_chunk || end_cons_acr_after_ja)
                } else {
                    let tail_lower = &lower_chunk[rel_end..];
                    chunk.as_bytes()[rel_end].is_ascii_uppercase()
                        || has_glued_acronym_tail_ok(
                            sub,
                            tail_lower,
                            !is_consonant_only_acronym(sub),
                        )
                };
                if is_lower_cli || next_ok {
                    let abs_end = chunk_start + rel_end;
                    let surface = if is_known_upper_acr {
                        sub.to_ascii_uppercase()
                    } else {
                        raw[abs_start..abs_end].to_string()
                    };
                    extra_ja_starts.insert(abs_end);
                    extra_ja_ends.insert(abs_start);
                    nodes.push(LatticeNode {
                        start: abs_start,
                        end: abs_end,
                        surface,
                        reading: sub.to_string(),
                        kind: if is_lower_cli {
                            SpanKind::EnCode
                        } else {
                            SpanKind::EnWord
                        },
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: if is_known_upper_acr || is_lower_cli { 1550 } else { 2150 },
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None,
                        correction_kind: None,
                    });
                    dev_en_ends.insert(rel_end);
                    dev_en_spans.push((rel_start, rel_end));
                    break;
                }
            }
        }

        // Embedded 2-word English compound recognizer (`keymap`, `unitest`, `worktree`, `tanstack`)
        let after_digit = rel_start > 0 && cb[rel_start - 1].is_ascii_digit();
        if !after_digit && !en_w1_lens.is_empty() && cb.len() - rel_start >= 6 {
            let max_end = (rel_start + 18).min(cb.len());
            for rel_end in (rel_start + 6)..=max_end {
                if !cb[rel_start..rel_end].iter().all(|b| b.is_ascii()) {
                    break;
                }
                if rel_start == 0 && rel_end == cb.len() {
                    continue;
                }
                let boundary_ok = rel_end == cb.len()
                    || !cb[rel_end].is_ascii_alphabetic()
                    || chunk.as_bytes()[rel_end].is_ascii_uppercase()
                    || is_strong_ja_particle_or_suffix_tail(&lower_chunk[rel_end..]);
                if !boundary_ok {
                    continue;
                }
                let sub_raw = &raw[abs_start..chunk_start + rel_end];
                let has_internal_camel = sub_raw
                    .as_bytes()
                    .windows(2)
                    .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
                if has_internal_camel {
                    continue;
                }
                let sub = &lower_chunk[rel_start..rel_end];
                let allow_clean_romaji_compound = en_w1_lens.iter().any(|&l| {
                    (l >= 3 && sub.len() >= l + 4)
                        || (l == 2 && sub.starts_with("go") && sub.len() >= 7)
                });
                if (!is_clean_romaji_syllables(sub) || allow_clean_romaji_compound)
                    && (is_en_compound(sub, dict) || is_en_derived_word(sub, dict))
                {
                    let abs_end = chunk_start + rel_end;
                    extra_ja_starts.insert(abs_end);
                    extra_ja_ends.insert(abs_start);
                    nodes.push(LatticeNode {
                        start: abs_start,
                        end: abs_end,
                        surface: raw[abs_start..abs_end].to_string(),
                        reading: sub.to_string(),
                        kind: SpanKind::EnWord,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: 2550,
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None, correction_kind: None,
                    });
                }
            }
        }
    }

    // 2b. Embedded out-of-dictionary Latin terms echoed from current input field
    if !ctx_profile.latin_terms.is_empty() {
        for (echo_key, echo_surface) in &ctx_profile.latin_terms {
            if echo_key.len() < 3 || echo_key.len() > cb.len() {
                continue;
            }
            if dict.lookup_en_exact(echo_key).is_some() {
                continue;
            }
            if echo_key.len() <= 3
                && is_clean_romaji_syllables(echo_key)
                && !echo_surface.as_bytes()[0].is_ascii_uppercase()
            {
                continue;
            }
            for rel_start in 0..=cb.len() - echo_key.len() {
                if rel_start == 0 && echo_key.len() == cb.len() {
                    continue;
                }
                if is_valid_en_embed_start(chunk, rel_start)
                    && lower_chunk[rel_start..].starts_with(echo_key.as_str())
                {
                    let abs_start = chunk_start + rel_start;
                    let abs_end = abs_start + echo_key.len();
                    extra_ja_starts.insert(abs_end);
                    extra_ja_ends.insert(abs_start);
                    nodes.push(LatticeNode {
                        start: abs_start,
                        end: abs_end,
                        surface: echo_surface.clone(),
                        reading: echo_key.clone(),
                        kind: SpanKind::EnWord,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: 2150,
                        space_bridge: false,
                        typo_note: None,
                        uncorrected_surface: None, correction_kind: None,
                    });
                }
            }
        }
    }

    // 3. Layer 2 SymSpell Fuzzy English
    // Safety invariant (P0-1): generic SCOWL fuzzy matches NEVER auto-overwrite valid unknown
    // English/code words (only dev_glossary entries len >= 5 can auto-repair distance-1 typos).
    if typo_correction {
        let span = parse_romaji_span(chunk, chunk_start, true);
        let is_pure_alpha = chunk.chars().all(|c| c.is_ascii_alphabetic());

        if !has_exact_whole
            && !in_en_phrase
            && chunk.len() >= 5
            && is_pure_alpha
            && (!span.stray_positions.is_empty() || starts_upper)
            && !is_exact_en_plus_pending_consonant(&lower_chunk, dict)
            && !has_exact_en_plus_ja_split(&lower_chunk, dict)
            && !is_en_compound(&lower_chunk, dict)
            && !is_en_derived_word(&lower_chunk, dict)
        {
            for entry in dict.symspell_lookup(&lower_chunk, 1) {
                let allow_auto = entry.is_dev_glossary()
                    && entry.key.len() >= 5
                    && is_safe_short_symspell_match(&lower_chunk, &entry.key);
                if !allow_auto {
                    continue;
                }
                let surface = if starts_upper || entry.is_proper_cased() {
                    entry.surface.clone()
                } else {
                    entry.key.clone()
                };
                nodes.push(LatticeNode {
                    start: chunk_start,
                    end: chunk_end,
                    surface: surface.clone(),
                    reading: entry.key.clone(),
                    kind: SpanKind::EnWord,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                    word_cost: entry.base_cost as i32 + 1300,
                    space_bridge: false,
                    typo_note: Some(format!("スペル補正: {} → {}", chunk, surface)),
                    correction_kind: if !chunk.eq_ignore_ascii_case(&surface) {
                        Some("en_spell")
                    } else {
                        None
                    },
                    uncorrected_surface: Some(chunk.to_string()),
                });
            }
        }

        // Embedded SymSpell windows overlapping stray consonants (dev_glossary len >= 5 only)
        if !span.stray_positions.is_empty() {
            let mut tested: HashSet<(usize, usize)> = HashSet::new();
            for &stray_abs in &span.stray_positions {
                let stray_rel = stray_abs - chunk_start;
                let s_min = stray_rel.saturating_sub(11);
                for s_rel in s_min..=stray_rel {
                    if !is_valid_en_embed_start(chunk, s_rel)
                        || dev_en_spans.iter().any(|&(ds, de)| s_rel > ds && s_rel < de)
                    {
                        continue;
                    }
                    let e_min = (stray_rel + 1).max(s_rel + 5);
                    let e_max = (s_rel + 15).min(cb.len());
                    for e_rel in e_min..=e_max {
                        if !lower_chunk.is_char_boundary(s_rel)
                            || !lower_chunk.is_char_boundary(e_rel)
                            || !tested.insert((s_rel, e_rel))
                        {
                            continue;
                        }
                        let e_ok = e_rel == cb.len()
                            || !cb[e_rel].is_ascii_alphabetic()
                            || chunk.as_bytes()[e_rel].is_ascii_uppercase()
                            || is_strong_ja_particle_or_suffix_tail(&lower_chunk[e_rel..])
                            || is_clean_romaji_syllables(&lower_chunk[e_rel..]);
                        if !e_ok {
                            continue;
                        }
                        let sub = &lower_chunk[s_rel..e_rel];
                        let clean_romaji_sub = is_clean_romaji_syllables(sub);
                        let allow_proper_dev_clean = clean_romaji_sub
                            && sub.len() >= 6
                            && dict
                                .lookup_ja_exact(&parse_romaji_span(sub, 0, true).settled_kana)
                                .is_empty();
                        if !sub.bytes().all(|b| b.is_ascii_alphabetic())
                            || (clean_romaji_sub && !allow_proper_dev_clean)
                            || dict.lookup_en_exact(sub).is_some()
                            || has_exact_en_plus_ja_split(sub, dict)
                            || is_en_compound(sub, dict)
                            || is_en_derived_word(sub, dict)
                        {
                            continue;
                        }
                        for entry in dict.symspell_lookup(sub, 1) {
                            if !entry.is_dev_glossary()
                                || entry.key.len() < 5
                                || !is_safe_short_symspell_match(sub, &entry.key)
                                || (allow_proper_dev_clean && !entry.is_proper_cased())
                            {
                                continue;
                            }
                            let abs_s = chunk_start + s_rel;
                            let abs_e = chunk_start + e_rel;
                            let raw_slice = &raw[abs_s..abs_e];
                            let slice_upper = raw_slice
                                .chars()
                                .next()
                                .map(|c| c.is_ascii_uppercase())
                                .unwrap_or(false);
                            let surface = if slice_upper || entry.is_proper_cased() {
                                entry.surface.clone()
                            } else {
                                entry.key.clone()
                            };
                            let cost = entry.base_cost as i32 + 1150;
                            extra_ja_starts.insert(abs_e);
                            extra_ja_ends.insert(abs_s);
                            nodes.push(LatticeNode {
                                start: abs_s,
                                end: abs_e,
                                surface: surface.clone(),
                                reading: entry.key.clone(),
                                kind: SpanKind::EnWord,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                                word_cost: cost,
                                space_bridge: false,
                                typo_note: Some(format!("スペル補正: {} → {}", raw_slice, surface)),
                                correction_kind: if !raw_slice.eq_ignore_ascii_case(&surface) {
                                    Some("en_spell")
                                } else {
                                    None
                                },
                                uncorrected_surface: Some(raw_slice.to_string()),
                            });
                        }
                    }
                }
            }
        } else if !in_en_phrase && is_pure_alpha && cb.len() >= 8 {
            // Clean-romaji prefix-before-particle SymSpell for proper dev brands (e.g. `notoinnimatomeru` -> `Notion にまとめる`)
            let max_end = 12usize.min(cb.len().saturating_sub(2));
            for e_rel in 6..=max_end {
                if !lower_chunk.is_char_boundary(e_rel)
                    || !is_strong_ja_particle_or_suffix_tail(&lower_chunk[e_rel..])
                {
                    continue;
                }
                let sub = &lower_chunk[..e_rel];
                if !sub.bytes().all(|b| b.is_ascii_alphabetic())
                    || dict.lookup_en_exact(sub).is_some()
                    || (3..sub.len()).any(|sp| {
                        dict.lookup_en_exact(&sub[..sp])
                            .is_some_and(|e| e.is_dev_glossary())
                            && is_strong_ja_particle_or_suffix_tail(&sub[sp..])
                    })
                    || is_en_compound(sub, dict)
                    || is_en_derived_word(sub, dict)
                    || !dict
                        .lookup_ja_exact(&parse_romaji_span(sub, 0, true).settled_kana)
                        .is_empty()
                {
                    continue;
                }
                for entry in dict.symspell_lookup(sub, 1) {
                    if !entry.is_dev_glossary()
                        || !entry.is_proper_cased()
                        || entry.key.len() < 6
                        || !is_safe_short_symspell_match(sub, &entry.key)
                    {
                        continue;
                    }
                    let abs_s = chunk_start;
                    let abs_e = chunk_start + e_rel;
                    let raw_slice = &raw[abs_s..abs_e];
                    let surface = entry.surface.clone();
                    extra_ja_starts.insert(abs_e);
                    nodes.push(LatticeNode {
                        start: abs_s,
                        end: abs_e,
                        surface: surface.clone(),
                        reading: entry.key.clone(),
                        kind: SpanKind::EnWord,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                        word_cost: entry.base_cost as i32 + 1150,
                        space_bridge: false,
                        typo_note: Some(format!("スペル補正: {} → {}", raw_slice, surface)),
                        correction_kind: if !raw_slice.eq_ignore_ascii_case(&surface) {
                            Some("en_spell")
                        } else {
                            None
                        },
                        uncorrected_surface: Some(raw_slice.to_string()),
                    });
                }
            }
        }
    }
}

fn has_exact_en_plus_ja_split(lower: &str, dict: &Dictionary) -> bool {
    if lower.len() < 5 {
        return false;
    }
    for split_len in 3..lower.len() {
        let prefix = &lower[..split_len];
        let tail = &lower[split_len..];
        let Some(en_entry) = dict.lookup_en_exact(prefix) else {
            continue;
        };
        if en_entry.is_upper_only() {
            continue;
        }
        if matches!(
            tail,
            "de" | "wo"
                | "ni"
                | "ha"
                | "wa"
                | "ga"
                | "no"
                | "to"
                | "mo"
                | "ka"
                | "he"
                | "ya"
                | "da"
                | "kara"
                | "made"
                | "desu"
                | "tte"
                | "shita"
                | "suru"
                | "nado"
                | "yori"
                | "demo"
                | "dake"
                | "kedo"
                | "node"
                | "noni"
        ) {
            return true;
        }
        if tail.len() >= 2 && is_clean_romaji_syllables(tail) {
            let kana = parse_romaji_span(tail, 0, true).settled_kana;
            if dict
                .lookup_ja_exact(&kana)
                .first()
                .map(|e| e.cost < 5500)
                .unwrap_or(false)
            {
                return true;
            }
        }
    }
    false
}

fn is_valid_en_embed_start(chunk: &str, rel_pos: usize) -> bool {
    if rel_pos == 0 {
        return true;
    }
    let bytes = chunk.as_bytes();
    let prev = bytes[rel_pos - 1];
    if !prev.is_ascii_alphabetic() {
        return true;
    }
    if bytes[rel_pos].is_ascii_uppercase() {
        return true;
    }
    let pl = prev.to_ascii_lowercase();
    if matches!(pl, b'a' | b'i' | b'u' | b'e' | b'o') {
        return true;
    }
    // Single 'n' followed by non-vowel/non-y forms 'ん' in Japanese romaji (e.g. `3ken` + `review`)
    if pl == b'n' {
        let next = bytes[rel_pos].to_ascii_lowercase();
        if !matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y') {
            return true;
        }
    }
    false
}

#[allow(clippy::too_many_arguments)]
fn add_ja_nodes_for_span(
    raw: &str,
    span_start: usize,
    span_end: usize,
    flush_n: bool,
    dict: &Dictionary,
    user_store: &UserStore,
    typo_correction: bool,
    left_context: &str,
    ctx_profile: &ContextProfile,
    profile_hints: Option<&ProfileHints>,
    nodes: &mut Vec<LatticeNode>,
) {
    add_ja_nodes_for_span_inner(
        raw,
        span_start,
        span_end,
        flush_n,
        dict,
        user_store,
        typo_correction,
        left_context,
        ctx_profile,
        profile_hints,
        true,
        raw.len(),
        0,
        nodes,
    );
}

/// Penalize overly long pure-hiragana/katakana polite endings so standard kanji forms win cleanly.
fn polite_kana_penalty(reading: &str, surface: &str) -> i32 {
    if matches!(
        reading,
        "よろしくおねがいします" | "よろしくおねがいいたします"
    ) && (surface == reading
        || surface
            .chars()
            .all(|c| ('\u{30A1}'..='\u{30F6}').contains(&c) || c == 'ー'))
    {
        2600
    } else {
        0
    }
}

#[allow(clippy::too_many_arguments)]
fn add_ja_nodes_for_span_inner(
    raw: &str,
    span_start: usize,
    span_end: usize,
    flush_n: bool,
    dict: &Dictionary,
    user_store: &UserStore,
    typo_correction: bool,
    left_context: &str,
    ctx_profile: &ContextProfile,
    profile_hints: Option<&ProfileHints>,
    allow_nn_alt: bool,
    raw_len: usize,
    alt_penalty: i32,
    nodes: &mut Vec<LatticeNode>,
) {
    if span_start >= span_end {
        return;
    }
    let h = &dict.header;
    let slice = &raw[span_start..span_end];
    let span = parse_romaji_span(slice, span_start, flush_n);

    // Live trailing `n` preview for genuine Japanese dictionary words ending in `ん`
    // (e.g. `kakunin` -> `確認`, `kousin` -> `更新`) so live preedit matches Enter commit.
    if !flush_n
        && slice.len() >= 2
        && slice.ends_with(['n', 'N'])
        && !slice.ends_with("nn")
        && !slice.ends_with("NN")
    {
        let slice_lower = slice.to_ascii_lowercase();
        let whole_is_en = dict
            .lookup_en_exact(&slice_lower)
            .is_some_and(|e| !e.is_upper_only())
            || COMMON_SHORT_EN_WORDS.contains(&slice_lower.as_str());
        if !whole_is_en {
            let f_span = parse_romaji_span(slice, span_start, true);
            if f_span.pending_romaji.is_empty()
                && f_span
                    .units
                    .last()
                    .is_some_and(|u| u.kana == "ん" && !u.is_stray)
            {
                let f_units = &f_span.units;
                let mut f_offs = Vec::with_capacity(f_units.len() + 1);
                let mut acc = 0usize;
                for u in f_units {
                    f_offs.push(acc);
                    acc += u.kana.len();
                }
                f_offs.push(acc);
                for u_idx in 0..f_units.len() {
                    if f_units[u_idx..].iter().any(|u| u.is_stray) {
                        continue;
                    }
                    let base_off = f_offs[u_idx];
                    let reading = &f_span.settled_kana[base_off..];
                    let char_cnt = reading.chars().count();
                    let allow_standalone_n = reading == "ん"
                        && u_idx > 0
                        && !f_units[u_idx - 1].is_stray
                        && f_units[u_idx - 1].kana != "ん"
                        && f_units[u_idx - 1].kana != "っ";
                    if char_cnt < 2 && !allow_standalone_n {
                        continue;
                    }
                    if reading
                        .chars()
                        .next()
                        .is_some_and(|c| matches!(c, 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ'))
                    {
                        continue;
                    }
                    let raw_start = f_units[u_idx].raw_start;
                    let raw_end = span_end;
                    let is_full_clause = raw_start == 0 && raw_end == raw_len;
                    let mut matched_exact = false;
                    for entry in dict
                        .lookup_ja_exact(reading)
                        .into_iter()
                        .filter(|e| {
                            (e.cost < 5500 || (char_cnt >= 4 && e.cost < 9000))
                                && (char_cnt >= 3
                                    || allow_standalone_n
                                    || (e.cost < 4500
                                        && dict.pos_class(e.lid)
                                            != yaime_dict::POS_CLASS_PERSON_NAME))
                        })
                        .take(12)
                    {
                        matched_exact = true;
                        let kind = classify_ja_pos(entry.lid, h);
                        let solo_bonus = if is_full_clause {
                            user_store.solo_learning_cost_bonus(reading, &entry.surface)
                        } else {
                            0
                        };
                        let bonus = user_store.learning_cost_bonus(reading, &entry.surface)
                            + solo_bonus
                            + ctx_profile.ja_surface_bonus(
                                &f_span.settled_kana,
                                base_off,
                                left_context,
                                &entry.surface,
                            );
                        nodes.push(LatticeNode {
                            start: raw_start,
                            end: raw_end,
                            surface: entry.surface.clone(),
                            reading: reading.to_string(),
                            kind,
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: (entry.cost as i32)
                                + alt_penalty
                                + 80
                                - bonus
                                + polite_kana_penalty(reading, &entry.surface),
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None,
                            correction_kind: None,
                        });
                    }
                    for uent in user_store.lookup_user_dict(reading) {
                        matched_exact = true;
                        nodes.push(LatticeNode {
                            start: raw_start,
                            end: raw_end,
                            surface: uent.surface.clone(),
                            reading: reading.to_string(),
                            kind: SpanKind::JaMorpheme,
                            lid: h.pos_noun_general,
                            rid: h.pos_noun_general,
                            word_cost: 1580 + alt_penalty,
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None,
                            correction_kind: None,
                        });
                    }
                    if typo_correction && char_cnt >= 2 {
                        dict.common_prefix_search_ja_corrections(reading, |kana_len, corr| {
                            if kana_len != reading.len() || !corr.is_strong {
                                return;
                            }
                            matched_exact = true;
                            if !corr.surface.is_empty() {
                                nodes.push(LatticeNode {
                                    start: raw_start,
                                    end: raw_end,
                                    surface: corr.surface,
                                    reading: corr.right_reading,
                                    kind: SpanKind::JaMorpheme,
                                    lid: h.pos_noun_general,
                                    rid: h.pos_noun_general,
                                    word_cost: 1980 + alt_penalty,
                                    space_bridge: false,
                                    typo_note: Some(corr.reason),
                                    uncorrected_surface: None,
                                    correction_kind: None,
                                });
                            } else if let Some(first) =
                                dict.lookup_ja_exact(&corr.right_reading).first()
                            {
                                nodes.push(LatticeNode {
                                    start: raw_start,
                                    end: raw_end,
                                    surface: first.surface.clone(),
                                    reading: corr.right_reading,
                                    kind: classify_ja_pos(first.lid, h),
                                    lid: first.lid,
                                    rid: first.rid,
                                    word_cost: first.cost as i32 + 480 + alt_penalty,
                                    space_bridge: false,
                                    typo_note: Some(corr.reason),
                                    uncorrected_surface: None,
                                    correction_kind: None,
                                });
                            }
                        });
                    }
                    if !matched_exact && (4..=14).contains(&char_cnt) {
                        let r_chars: Vec<char> = reading.chars().collect();
                        let starts_particle = matches!(
                            r_chars[0],
                            'を' | 'が' | 'は' | 'に' | 'で' | 'の' | 'へ' | 'と' | 'も'
                        );
                        let looks_loanword = !starts_particle
                            && (reading.contains('ー')
                                || r_chars.iter().any(|&c| {
                                    matches!(
                                        c,
                                        'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ'
                                            | 'ぱ' | 'ぴ' | 'ぷ' | 'ぺ' | 'ぽ' | 'ゔ'
                                    )
                                }));
                        if looks_loanword {
                            let stripped: Vec<char> =
                                r_chars.iter().copied().filter(|&c| c != 'ー').collect();
                            if stripped.len() >= 4 {
                                let mut cands: Vec<String> = Vec::with_capacity(stripped.len() + 1);
                                if reading.contains('ー') {
                                    let s: String = stripped.iter().collect();
                                    if s != reading {
                                        cands.push(s);
                                    }
                                }
                                for idx in 0..stripped.len() {
                                    if matches!(stripped[idx], 'っ' | 'ん' | 'ー') {
                                        continue;
                                    }
                                    if idx + 1 < stripped.len()
                                        && matches!(
                                            stripped[idx + 1],
                                            'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ'
                                        )
                                    {
                                        continue;
                                    }
                                    let mut cand = String::with_capacity(reading.len() + 3);
                                    for (k, &ch) in stripped.iter().enumerate() {
                                        cand.push(ch);
                                        if k == idx {
                                            cand.push('ー');
                                        }
                                    }
                                    if cand != reading {
                                        cands.push(cand);
                                    }
                                }
                                for cand in cands {
                                    let mut emitted = 0usize;
                                    for entry in dict.lookup_ja_exact(&cand) {
                                        if is_pure_katakana(&entry.surface) && entry.cost < 7500 {
                                            matched_exact = true;
                                            nodes.push(LatticeNode {
                                                start: raw_start,
                                                end: raw_end,
                                                surface: entry.surface,
                                                reading: cand.clone(),
                                                kind: classify_ja_pos(entry.lid, h),
                                                lid: entry.lid,
                                                rid: entry.rid,
                                                word_cost: (entry.cost as i32) + 430 + alt_penalty,
                                                space_bridge: false,
                                                typo_note: None,
                                                uncorrected_surface: None,
                                                correction_kind: None,
                                            });
                                            emitted += 1;
                                            if emitted >= 3 {
                                                break;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if !matched_exact
                        && reading.contains('ー')
                        && (3..=12).contains(&char_cnt)
                        && !reading.starts_with('ー')
                        && !reading.starts_with('ん')
                        && !reading.starts_with('っ')
                        && !reading.starts_with('を')
                        && !has_known_ja_choonpu_prefix(reading, dict)
                        && !has_known_ja_choonpu_after_leading_particle(reading, dict)
                        && reading
                            .chars()
                            .all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
                    {
                        nodes.push(LatticeNode {
                            start: raw_start,
                            end: raw_end,
                            surface: hiragana_to_katakana(reading),
                            reading: reading.to_string(),
                            kind: SpanKind::JaKanaFallback,
                            lid: h.pos_noun_general,
                            rid: h.pos_noun_general,
                            word_cost: 4180 + (char_cnt as i32) * 700 + alt_penalty,
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None,
                            correction_kind: None,
                        });
                    }
                }
            }
        }
    }

    // Handle JIS X 4063 / common IME `nn` + vowel/y ambiguity (e.g. `konnichiha`, `tanakasanni`)
    // AND single `n` + `y[auo]` ambiguity (`gokakuninyorosiku` -> `ごかくにん` + `よろしく`, `kinyoubi`)
    // by inserting an explicit `'n\''` variant parse so both multi-character Mozc words
    // (`こんにちは`, `近年`, `みんな`) and split endings (`田中さんに`, `ご確認よろしく`) match directly.
    if allow_nn_alt && slice.len() >= 4 {
        let lower_b = slice.to_ascii_lowercase().into_bytes();
        let mut insert_positions: Vec<(usize, bool)> = Vec::new();
        for j in 1..lower_b.len().saturating_sub(2) {
            if lower_b[j] == b'n'
                && lower_b[j + 1] == b'n'
                && lower_b[j - 1] != b'n'
                && matches!(lower_b[j + 2], b'a' | b'i' | b'u' | b'e' | b'o' | b'y')
            {
                insert_positions.push((j + 1, false));
            } else if matches!(lower_b[j], b'a' | b'i' | b'u' | b'e' | b'o')
                && lower_b[j + 1] == b'n'
                && j + 3 < lower_b.len()
                && lower_b[j + 2] == b'y'
                && matches!(lower_b[j + 3], b'a' | b'u' | b'o')
            {
                insert_positions.push((j + 2, true));
            }
            if insert_positions.len() >= 4 {
                break;
            }
        }
        for (split_rel, is_ny) in insert_positions {
            let split_abs = span_start + split_rel;
            let mut alt = String::with_capacity(slice.len() + 1);
            alt.push_str(&slice[..split_rel]);
            alt.push('\'');
            alt.push_str(&slice[split_rel..]);
            let alt_span = parse_romaji_span(&alt, 0, flush_n);
            let mut alt_units = Vec::with_capacity(alt_span.units.len());
            for mut u in alt_span.units {
                if u.raw_end <= split_rel {
                    u.raw_start += span_start;
                    u.raw_end += span_start;
                } else if u.raw_start <= split_rel && u.raw_end > split_rel {
                    // The `"n'"` token consumes the inserted quote; map it strictly back to first `'n'`.
                    u.raw_start += span_start;
                    u.raw_end = split_abs;
                } else {
                    u.raw_start = span_start + u.raw_start.saturating_sub(1);
                    u.raw_end = span_start + u.raw_end.saturating_sub(1);
                }
                alt_units.push(u);
            }
            let mut alt_offs = Vec::with_capacity(alt_units.len() + 1);
            let mut acc = 0usize;
            for u in &alt_units {
                alt_offs.push(acc);
                acc += u.kana.len();
            }
            alt_offs.push(acc);
            let whole_alt_pen = if is_ny { 1800 } else { 140 };
            let split_alt_pen = if is_ny { 500 } else { 0 };
            for u_idx in 0..alt_units.len() {
                if alt_units[u_idx].is_stray {
                    continue;
                }
                let base_kana_off = alt_offs[u_idx];
                let kana_tail = &alt_span.settled_kana[base_kana_off..];
                dict.common_prefix_search_ja(kana_tail, |kana_len, entries| {
                    let target_off = base_kana_off + kana_len;
                    let Ok(end_u) = alt_offs.binary_search(&target_off) else {
                        return;
                    };
                    let raw_s = alt_units[u_idx].raw_start;
                    let raw_e = alt_units[end_u - 1].raw_end;
                    if raw_s > split_abs || raw_e < split_abs {
                        return;
                    }
                    let reading = &kana_tail[..kana_len];
                    for entry in entries.iter().take(12) {
                        let solo_bonus = if raw_s == 0 && raw_e == raw_len {
                            user_store.solo_learning_cost_bonus(reading, &entry.surface)
                        } else {
                            0
                        };
                        let bonus = user_store.learning_cost_bonus(reading, &entry.surface)
                            + solo_bonus
                            + ctx_profile.ja_surface_bonus(
                                &alt_span.settled_kana,
                                base_kana_off,
                                left_context,
                                &entry.surface,
                            );
                        nodes.push(LatticeNode {
                            start: raw_s,
                            end: raw_e,
                            surface: entry.surface.clone(),
                            reading: reading.to_string(),
                            kind: classify_ja_pos(entry.lid, h),
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: (entry.cost as i32)
                                + whole_alt_pen
                                + alt_penalty
                                - bonus
                                + polite_kana_penalty(reading, &entry.surface),
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None, correction_kind: None,
                        });
                    }
                });
                if typo_correction {
                    dict.common_prefix_search_ja_corrections(kana_tail, |kana_len, corr| {
                        if !corr.is_strong || corr.surface.is_empty() {
                            return;
                        }
                        let target_off = base_kana_off + kana_len;
                        let Ok(end_u) = alt_offs.binary_search(&target_off) else {
                            return;
                        };
                        let raw_s = alt_units[u_idx].raw_start;
                        let raw_e = alt_units[end_u - 1].raw_end;
                        if raw_s > split_abs || raw_e < split_abs {
                            return;
                        }
                        let wrong_kana = &kana_tail[..kana_len];
                        let right_entries = dict.lookup_ja_exact(&corr.right_reading);
                        let matched = right_entries
                            .iter()
                            .find(|e| e.surface == corr.surface)
                            .or_else(|| right_entries.first());
                        let wrong_min_cost = dict
                            .lookup_ja_exact(wrong_kana)
                            .first()
                            .map(|e| e.cost as i32)
                            .unwrap_or(4000);
                        let right_cost = matched.map(|e| e.cost as i32).unwrap_or(1400);
                        let lid = matched.map(|e| e.lid).unwrap_or(h.pos_noun_general);
                        let rid = matched.map(|e| e.rid).unwrap_or(h.pos_noun_general);
                        let kind = matched
                            .map(|e| classify_ja_pos(e.lid, h))
                            .unwrap_or(SpanKind::JaMorpheme);
                        let word_cost = right_cost.min(wrong_min_cost.saturating_sub(500)).min(1400)
                            + whole_alt_pen
                            + alt_penalty;
                        nodes.push(LatticeNode {
                            start: raw_s,
                            end: raw_e,
                            surface: corr.surface,
                            reading: corr.right_reading,
                            kind,
                            lid,
                            rid,
                            word_cost,
                            space_bridge: false,
                            typo_note: Some(corr.reason),
                            uncorrected_surface: Some(wrong_kana.to_string()),
                            correction_kind: Some("kana_typo"),
                        });
                    });
                }
            }
            // Also include prefix ending at `'ん'` (`田中さん`, `30分`) and suffix starting at `'n[aiueoy]'` (`に...`)
            add_ja_nodes_for_span_inner(
                raw,
                span_start,
                split_abs,
                true,
                dict,
                user_store,
                false,
                left_context,
                ctx_profile,
                profile_hints,
                false,
                raw_len,
                alt_penalty + split_alt_pen,
                nodes,
            );
            add_ja_nodes_for_span_inner(
                raw,
                split_abs,
                span_end,
                flush_n,
                dict,
                user_store,
                false,
                "",
                ctx_profile,
                profile_hints,
                false,
                raw_len,
                alt_penalty + split_alt_pen,
                nodes,
            );
        }
    }

    // Map KanaUnit boundaries into `span.settled_kana`
    let units = &span.units;
    let mut unit_kana_offs = Vec::with_capacity(units.len() + 1);
    let mut acc = 0usize;
    for u in units {
        unit_kana_offs.push(acc);
        acc += u.kana.len();
    }
    unit_kana_offs.push(acc);
    let span_chars: Vec<char> = span.settled_kana.chars().collect();
    let mut unit_char_offs = Vec::with_capacity(units.len() + 1);
    let mut char_acc = 0usize;
    for u in units {
        unit_char_offs.push(char_acc);
        char_acc += u.kana.chars().count();
    }
    unit_char_offs.push(char_acc);
    let has_user_dict = user_store.has_user_dict();

    for u_idx in 0..units.len() {
        let u = &units[u_idx];
        if u.is_stray {
            nodes.push(LatticeNode {
                start: u.raw_start,
                end: u.raw_end,
                surface: u.kana.clone(),
                reading: u.kana.clone(),
                kind: SpanKind::JaKanaFallback,
                lid: h.pos_noun_general,
                rid: h.pos_noun_general,
                word_cost: 8800,
                space_bridge: false,
                typo_note: None,
                uncorrected_surface: None, correction_kind: None,
            });
            continue;
        }

        // Single-unit kana or punctuation fallback
        let (fallback_kind, fallback_lid, mut fallback_cost) = match u.kana.as_str() {
            "「" | "『" => (SpanKind::JaPunctOpen, h.pos_punct_open, 1300),
            "」" | "』" => (SpanKind::JaPunctClose, h.pos_punct_close, 1300),
            "。" | "？" | "！" => (SpanKind::JaPunctClose, h.pos_punct_period, 1200),
            "、" => (SpanKind::JaPunctClose, h.pos_punct_comma, 1200),
            "・" => (SpanKind::JaPunctClose, h.pos_punct_comma, 2200),
            "…" | "〜" => (SpanKind::JaPunctClose, h.pos_punct_close, 1300),
            _ => (SpanKind::JaKanaFallback, h.pos_noun_general, 6800),
        };
        if fallback_kind == SpanKind::JaKanaFallback
            && u_idx == 0
            && u.kana
                .chars()
                .next()
                .map(|c| matches!(c, 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ'))
                .unwrap_or(false)
            && dict.lookup_ja_exact(&span.settled_kana).is_empty()
        {
            fallback_cost = 10800;
        }
        nodes.push(LatticeNode {
            start: u.raw_start,
            end: u.raw_end,
            surface: u.kana.clone(),
            reading: u.kana.clone(),
            kind: fallback_kind,
            lid: fallback_lid,
            rid: fallback_lid,
            word_cost: fallback_cost,
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None, correction_kind: None,
        });

        let kana_tail = &span.settled_kana[unit_kana_offs[u_idx]..];
        let base_kana_off = unit_kana_offs[u_idx];
        let mut has_exact_span = [false; 17];
        let mut has_low_cost_span = [false; 17];
        let mut has_good_kata_span = [false; 17];
        let mut min_non_person_cost = [i32::MAX; 17];

        let has_split_small_vowel = u_idx == 0
            && u.kana
                .chars()
                .next()
                .is_some_and(|c| matches!(c, 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ'))
            && span_start > 0
            && raw[..span_start].ends_with(|c: char| c.is_ascii_alphabetic());

        // Mozc dictionary prefix search
        if !has_split_small_vowel {
        dict.common_prefix_search_ja(kana_tail, |kana_len, entries| {
            let target_off = base_kana_off + kana_len;
            let Ok(end_u) = unit_kana_offs.binary_search(&target_off) else {
                return;
            };
            let raw_start = units[u_idx].raw_start;
            let raw_end = units[end_u - 1].raw_end;
            let reading = &kana_tail[..kana_len];
            let is_full_clause = raw_start == 0 && raw_end == raw_len;
            let span_u_len = end_u - u_idx;
            if span_u_len <= 16 {
                has_exact_span[span_u_len] = true;
                for e in entries {
                    if e.cost < 5000 {
                        has_low_cost_span[span_u_len] = true;
                    }
                    if is_pure_katakana(&e.surface) && e.cost < 7500 {
                        has_good_kata_span[span_u_len] = true;
                    }
                    if dict.pos_class(e.lid) != yaime_dict::POS_CLASS_PERSON_NAME {
                        min_non_person_cost[span_u_len] =
                            min_non_person_cost[span_u_len].min(e.cost as i32);
                    }
                }
            }

            for entry in entries.iter().take(24) {
                let kind = classify_ja_pos(entry.lid, h);
                let solo_bonus = if is_full_clause {
                    user_store.solo_learning_cost_bonus(reading, &entry.surface)
                } else {
                    0
                };
                let bonus = user_store.learning_cost_bonus(reading, &entry.surface)
                    + solo_bonus
                    + ctx_profile.ja_surface_bonus(
                        &span.settled_kana,
                        base_kana_off,
                        left_context,
                        &entry.surface,
                    );
                let polite_penalty = polite_kana_penalty(reading, &entry.surface);
                nodes.push(LatticeNode {
                    start: raw_start,
                    end: raw_end,
                    surface: entry.surface.clone(),
                    reading: reading.to_string(),
                    kind,
                    lid: entry.lid,
                    rid: entry.rid,
                    word_cost: (entry.cost as i32) + alt_penalty - bonus + polite_penalty,
                    space_bridge: false,
                    typo_note: None,
                    uncorrected_surface: None, correction_kind: None,
                });
            }

            // User dict entries for same reading
            for uent in user_store.lookup_user_dict(reading) {
                let solo_bonus = if is_full_clause {
                    user_store.solo_learning_cost_bonus(reading, &uent.surface)
                } else {
                    0
                };
                let bonus = user_store.learning_cost_bonus(reading, &uent.surface) + solo_bonus;
                nodes.push(LatticeNode {
                    start: raw_start,
                    end: raw_end,
                    surface: uent.surface.clone(),
                    reading: reading.to_string(),
                    kind: SpanKind::JaMorpheme,
                    lid: h.pos_noun_general,
                    rid: h.pos_noun_general,
                    word_cost: 1500 + alt_penalty - bonus,
                    space_bridge: false,
                    typo_note: None,
                    uncorrected_surface: None, correction_kind: None,
                });
            }
        });
        }

        // Also check user dict and morphological heuristics directly on unit boundaries
        for end_u in (u_idx + 1)..=units.len().min(u_idx + 16) {
            let reading = &span.settled_kana[base_kana_off..unit_kana_offs[end_u]];
            if let Some(prof) = profile_hints {
                if let Some(surfaces) = prof.ja_keywords.get(reading) {
                    let kw_start = units[u_idx].raw_start;
                    let kw_end = units[end_u - 1].raw_end;
                    for surf in surfaces {
                        nodes.push(LatticeNode {
                            start: kw_start,
                            end: kw_end,
                            surface: surf.clone(),
                            reading: reading.to_string(),
                            kind: SpanKind::JaMorpheme,
                            lid: h.pos_noun_general,
                            rid: h.pos_noun_general,
                            word_cost: 1500 + alt_penalty,
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None,
                            correction_kind: None,
                        });
                    }
                }
            }
            let span_u_len = end_u - u_idx;
            // Normalized loanword lookup (`みーちんぐ` -> `みーてぃんぐ` / `こーぢんぐ` -> `こーでぃんぐ`)
            if (reading.contains('ち') || reading.contains('ぢ'))
                && (reading.contains('ー') || reading.contains('ん'))
            {
                let ti_norm = reading.replace('ち', "てぃ").replace('ぢ', "でぃ");
                let ti_entries = dict.lookup_ja_exact(&ti_norm);
                if !ti_entries.is_empty() {
                    let raw_start = units[u_idx].raw_start;
                    let raw_end = units[end_u - 1].raw_end;
                    for entry in ti_entries.iter().take(4) {
                        nodes.push(LatticeNode {
                            start: raw_start,
                            end: raw_end,
                            surface: entry.surface.clone(),
                            reading: ti_norm.clone(),
                            kind: classify_ja_pos(entry.lid, h),
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: (entry.cost as i32) + 100,
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None, correction_kind: None,
                        });
                    }
                }
            }

            let has_stray = units[u_idx..end_u].iter().any(|u| u.is_stray);
            let r_chars = &span_chars[unit_char_offs[u_idx]..unit_char_offs[end_u]];
            let char_count = r_chars.len();
            let has_low_cost_exact = has_low_cost_span[span_u_len];

            // Katakana vowel-doubling normalization (`りいだーしっぷ` -> `りーだーしっぷ`, `めえる` -> `めーる`)
            if !has_stray && !has_low_cost_exact && (3..=16).contains(&char_count) {
                let mut dbl_positions = Vec::new();
                for idx in 1..char_count {
                    let v = r_chars[idx];
                    if matches!(v, 'あ' | 'い' | 'う' | 'え' | 'お')
                        && kana_vowel_class(r_chars[idx - 1]) == Some(v)
                    {
                        dbl_positions.push(idx);
                    }
                }
                if !dbl_positions.is_empty() {
                    let mut cands: Vec<String> = Vec::with_capacity(8);
                    for &pos in dbl_positions.iter().take(6) {
                        let mut buf = r_chars.to_vec();
                        buf[pos] = 'ー';
                        cands.push(buf.into_iter().collect());
                    }
                    if dbl_positions.len() >= 2 && cands.len() < 8 {
                        let mut buf = r_chars.to_vec();
                        for &pos in &dbl_positions {
                            buf[pos] = 'ー';
                        }
                        cands.push(buf.into_iter().collect());
                    }
                    let raw_start = units[u_idx].raw_start;
                    let raw_end = units[end_u - 1].raw_end;
                    for cand in cands {
                        for entry in dict.lookup_ja_exact(&cand).into_iter().take(4) {
                            if is_pure_katakana(&entry.surface) {
                                nodes.push(LatticeNode {
                                    start: raw_start,
                                    end: raw_end,
                                    surface: entry.surface,
                                    reading: cand.clone(),
                                    kind: classify_ja_pos(entry.lid, h),
                                    lid: entry.lid,
                                    rid: entry.rid,
                                    word_cost: (entry.cost as i32) + 220,
                                    space_bridge: false,
                                    typo_note: None,
                                    uncorrected_surface: None, correction_kind: None,
                                });
                            }
                        }
                    }
                }
            }

            // Katakana chōonpu omission or displacement (`すけじゅる` -> `すけじゅーる`,
            // `こんふぃーぐれしょん` -> `こんふぃぐれーしょん`)
            if !has_stray && !has_low_cost_exact && (4..=14).contains(&char_count) {
                let has_good_katakana = has_good_kata_span[span_u_len];
                let starts_particle = matches!(
                    r_chars[0],
                    'を' | 'が' | 'は' | 'に' | 'で' | 'の' | 'へ' | 'と' | 'も'
                );
                let looks_loanword = !starts_particle
                    && (reading.contains('ー')
                        || r_chars.iter().any(|&c| {
                            matches!(
                                c,
                                'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ'
                                    | 'ぱ' | 'ぴ' | 'ぷ' | 'ぺ' | 'ぽ' | 'ゔ'
                            )
                        }));
                if !has_good_katakana && looks_loanword {
                    let stripped: Vec<char> =
                        r_chars.iter().copied().filter(|&c| c != 'ー').collect();
                    if stripped.len() >= 4 {
                        let raw_start = units[u_idx].raw_start;
                        let raw_end = units[end_u - 1].raw_end;
                        let mut cands: Vec<String> = Vec::with_capacity(stripped.len() + 1);
                        if reading.contains('ー') {
                            let s: String = stripped.iter().collect();
                            if s != reading {
                                cands.push(s);
                            }
                        }
                        for idx in 0..stripped.len() {
                            if matches!(stripped[idx], 'っ' | 'ん' | 'ー') {
                                continue;
                            }
                            if idx + 1 < stripped.len()
                                && matches!(
                                    stripped[idx + 1],
                                    'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ' | 'ゃ' | 'ゅ' | 'ょ'
                                )
                            {
                                continue;
                            }
                            let mut cand = String::with_capacity(reading.len() + 3);
                            for (k, &ch) in stripped.iter().enumerate() {
                                cand.push(ch);
                                if k == idx {
                                    cand.push('ー');
                                }
                            }
                            if cand != reading {
                                cands.push(cand);
                            }
                        }
                        for cand in cands {
                            let mut emitted = 0usize;
                            for entry in dict.lookup_ja_exact(&cand) {
                                if is_pure_katakana(&entry.surface) && entry.cost < 7500 {
                                    nodes.push(LatticeNode {
                                        start: raw_start,
                                        end: raw_end,
                                        surface: entry.surface,
                                        reading: cand.clone(),
                                        kind: classify_ja_pos(entry.lid, h),
                                        lid: entry.lid,
                                        rid: entry.rid,
                                        word_cost: (entry.cost as i32) + 350,
                                        space_bridge: false,
                                        typo_note: None,
                                        uncorrected_surface: None, correction_kind: None,
                                    });
                                    emitted += 1;
                                    if emitted >= 3 {
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Dev-context katakana chōonpu (`PRをまじ` -> `PRをマージ`, preserving `まじで`)
            if !has_stray
                && (ctx_profile.topics & crate::context::TOPIC_DEV) != 0
                && reading == "まじ"
            {
                let after_kana = &span.settled_kana[unit_kana_offs[end_u]..];
                let prev_is_boundary = u_idx == 0
                    || matches!(
                        units[u_idx - 1].kana.as_str(),
                        "を" | "の" | "が" | "は" | "も" | "に"
                    );
                if !after_kana.starts_with('で') && prev_is_boundary {
                    let raw_start = units[u_idx].raw_start;
                    let raw_end = units[end_u - 1].raw_end;
                    if let Some(entry) = dict
                        .lookup_ja_exact("まーじ")
                        .into_iter()
                        .find(|e| e.surface == "マージ")
                    {
                        nodes.push(LatticeNode {
                            start: raw_start,
                            end: raw_end,
                            surface: entry.surface,
                            reading: "まーじ".to_string(),
                            kind: classify_ja_pos(entry.lid, h),
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: 2200,
                            space_bridge: false,
                            typo_note: Some("長音補正: まじ → マージ".to_string()),
                            uncorrected_surface: None, correction_kind: None,
                        });
                    }
                }
            }

            // Missing-sokuon (`っ`) rescue for dropped doubled consonants (`せてい` -> `せってい` = `設定`)
            let sokuon_orig_min = min_non_person_cost[span_u_len];
            let sokuon_orig_high = sokuon_orig_min >= 5400
                || (char_count == 2
                    && u_idx == 0
                    && sokuon_orig_min >= 4100
                    && !dict
                        .lookup_ja_exact(reading)
                        .into_iter()
                        .any(|e| {
                            e.cost < 4950
                                && e.surface != reading
                                && matches!(
                                    dict.pos_class(e.lid),
                                    yaime_dict::POS_CLASS_CONTENT | yaime_dict::POS_CLASS_SAHEN_SURU
                                )
                        }));
            let sokuon_particle_mid = u_idx > 0
                && char_count == 2
                && matches!(
                    r_chars[0],
                    'が' | 'は' | 'に' | 'で' | 'の' | 'へ' | 'と' | 'も'
                );
            if typo_correction
                && !has_stray
                && (2..=6).contains(&char_count)
                && !reading.contains('っ')
                && !reading.contains('ー')
                && sokuon_orig_high
                && !sokuon_particle_mid
                && !matches!(r_chars[0], 'を' | 'っ' | 'ん')
            {
                let raw_start = units[u_idx].raw_start;
                let raw_end = units[end_u - 1].raw_end;
                for ins_idx in 1..char_count {
                    if !is_voiceless_obstruent_kana(r_chars[ins_idx]) {
                        continue;
                    }
                    let mut cand = String::with_capacity(reading.len() + 3);
                    for (k, &ch) in r_chars.iter().enumerate() {
                        if k == ins_idx {
                            cand.push('っ');
                        }
                        cand.push(ch);
                    }
                    for entry in dict
                        .lookup_ja_exact(&cand)
                        .into_iter()
                        .filter(|e| {
                            e.cost < 4950
                                && e.surface.chars().count() >= 2
                                && e.surface
                                    .chars()
                                    .any(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
                                && matches!(
                                    dict.pos_class(e.lid),
                                    yaime_dict::POS_CLASS_CONTENT | yaime_dict::POS_CLASS_SAHEN_SURU
                                )
                        })
                        .take(1)
                    {
                        let sokuon_cost =
                            if char_count == 2 && u_idx == 0 && sokuon_orig_min >= 4100 {
                                (entry.cost as i32) + 250
                            } else if entry.cost >= 4150 && sokuon_orig_min >= 4100 {
                                (entry.cost as i32) + 850
                            } else {
                                (entry.cost as i32) + 1450
                            };
                        nodes.push(LatticeNode {
                            start: raw_start,
                            end: raw_end,
                            surface: entry.surface,
                            reading: cand.clone(),
                            kind: classify_ja_pos(entry.lid, h),
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: sokuon_cost,
                            space_bridge: false,
                            typo_note: Some(format!("促音補正: {} → {}", reading, cand)),
                            uncorrected_surface: Some(reading.to_string()),
                            correction_kind: Some("kana_typo"),
                        });
                    }
                }
            }

            // Contiguous katakana fallback ONLY for genuinely unknown loanwords with chōonpu `ー`.
            // Skip whenever the slice contains stray/unconverted ASCII letters or starts with particle `を`,
            // or when a shorter prefix already resolves to a known Mozc word + particle/known tail.
            if !has_stray
                && reading.contains('ー')
                && (3..=12).contains(&char_count)
                && r_chars
                    .iter()
                    .all(|&c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
                && !reading.starts_with('ー')
                && !reading.starts_with('ん')
                && !reading.starts_with('っ')
                && !reading.starts_with('を')
                && (reading.ends_with('ー')
                    || !matches!(
                        r_chars.last().copied(),
                        Some('を' | 'が' | 'は' | 'に' | 'で' | 'の' | 'へ' | 'と' | 'も' | 'よ' | 'ね' | 'し' | 'て' | 'た')
                    ))
                && !has_exact_span[span_u_len]
                && !has_known_ja_choonpu_prefix(reading, dict)
                && !has_known_ja_choonpu_after_leading_particle(reading, dict)
                && !raw[units[u_idx].raw_start..units[end_u - 1].raw_end]
                    .bytes()
                    .any(|b| b.is_ascii_uppercase())
            {
                let kata = hiragana_to_katakana(reading);
                let char_len = char_count as i32;
                let raw_start = units[u_idx].raw_start;
                let raw_end = units[end_u - 1].raw_end;
                nodes.push(LatticeNode {
                    start: raw_start,
                    end: raw_end,
                    surface: kata,
                    reading: reading.to_string(),
                    kind: SpanKind::JaKanaFallback,
                    lid: h.pos_noun_general,
                    rid: h.pos_noun_general,
                    word_cost: 4100 + char_len * 700,
                    space_bridge: false,
                    typo_note: None,
                    uncorrected_surface: None, correction_kind: None,
                });
            }

            if has_user_dict {
                let user_entries = user_store.lookup_user_dict(reading);
                if !user_entries.is_empty() {
                    let raw_start = units[u_idx].raw_start;
                    let raw_end = units[end_u - 1].raw_end;
                    let is_full_clause = raw_start == 0 && raw_end == raw_len;
                    for uent in user_entries {
                        let solo_bonus = if is_full_clause {
                            user_store.solo_learning_cost_bonus(reading, &uent.surface)
                        } else {
                            0
                        };
                        let bonus = user_store.learning_cost_bonus(reading, &uent.surface) + solo_bonus;
                        nodes.push(LatticeNode {
                            start: raw_start,
                            end: raw_end,
                            surface: uent.surface.clone(),
                            reading: reading.to_string(),
                            kind: SpanKind::JaMorpheme,
                            lid: h.pos_noun_general,
                            rid: h.pos_noun_general,
                            word_cost: 1500 + alt_penalty - bonus,
                            space_bridge: false,
                            typo_note: None,
                            uncorrected_surface: None, correction_kind: None,
                        });
                    }
                }
            }
        }

        // Layer 3: Japanese misreading / orthography correction
        if typo_correction {
            dict.common_prefix_search_ja_corrections(kana_tail, |kana_len, corr| {
                let target_off = base_kana_off + kana_len;
                let Ok(end_u) = unit_kana_offs.binary_search(&target_off) else {
                    return;
                };
                if !corr.is_strong {
                    return;
                }
                let raw_start = units[u_idx].raw_start;
                let raw_end = units[end_u - 1].raw_end;
                let wrong_kana = &kana_tail[..kana_len];
                if !corr.surface.is_empty() {
                    let right_entries = dict.lookup_ja_exact(&corr.right_reading);
                    let matched = right_entries
                        .iter()
                        .find(|e| e.surface == corr.surface)
                        .or_else(|| right_entries.first());
                    let wrong_min_cost = dict
                        .lookup_ja_exact(wrong_kana)
                        .first()
                        .map(|e| e.cost as i32)
                        .unwrap_or(4000);
                    let right_cost = matched.map(|e| e.cost as i32).unwrap_or(1400);
                    let lid = matched.map(|e| e.lid).unwrap_or(h.pos_noun_general);
                    let rid = matched.map(|e| e.rid).unwrap_or(h.pos_noun_general);
                    let kind = matched
                        .map(|e| classify_ja_pos(e.lid, h))
                        .unwrap_or(SpanKind::JaMorpheme);
                    let word_cost = right_cost.min(wrong_min_cost.saturating_sub(500)).min(1400);
                    nodes.push(LatticeNode {
                        start: raw_start,
                        end: raw_end,
                        surface: corr.surface,
                        reading: corr.right_reading,
                        kind,
                        lid,
                        rid,
                        word_cost,
                        space_bridge: false,
                        typo_note: Some(corr.reason),
                        uncorrected_surface: Some(wrong_kana.to_string()),
                        correction_kind: Some("kana_typo"),
                    });
                } else if let Some(first) = dict.lookup_ja_exact(&corr.right_reading).first() {
                    nodes.push(LatticeNode {
                        start: raw_start,
                        end: raw_end,
                        surface: first.surface.clone(),
                        reading: corr.right_reading,
                        kind: classify_ja_pos(first.lid, h),
                        lid: first.lid,
                        rid: first.rid,
                        word_cost: first.cost as i32 + 400,
                        space_bridge: false,
                        typo_note: Some(corr.reason),
                        uncorrected_surface: Some(wrong_kana.to_string()),
                        correction_kind: Some("kana_typo"),
                    });
                }
            });

            // Suffix rule: 〜づつ -> 〜ずつ (except つづつ)
            for end_u in (u_idx + 2)..=units.len().min(u_idx + 12) {
                let sub = &span.settled_kana[base_kana_off..unit_kana_offs[end_u]];
                if sub.ends_with("づつ") && sub != "つづつ" && sub.chars().count() >= 3 {
                    let prefix = sub.strip_suffix("づつ").unwrap();
                    let right_reading = format!("{}ずつ", prefix);
                    let raw_start = units[u_idx].raw_start;
                    let raw_end = units[end_u - 1].raw_end;
                    if let Some(pref_top) = dict.lookup_ja_exact(prefix).first() {
                        nodes.push(LatticeNode {
                            start: raw_start,
                            end: raw_end,
                            surface: format!("{}ずつ", pref_top.surface),
                            reading: right_reading,
                            kind: SpanKind::JaMorpheme,
                            lid: pref_top.lid,
                            rid: h.pos_noun_general,
                            word_cost: pref_top.cost as i32 + 1200,
                            space_bridge: false,
                            typo_note: Some("表記補正: 〜づつ → 〜ずつ".to_string()),
                            uncorrected_surface: None, correction_kind: None,
                        });
                    }
                }
            }
        }
    }

    // Pending romaji tail (while typing mid-syllable during live conversion)
    if !span.pending_romaji.is_empty() {
        let lower_slice = slice.to_ascii_lowercase();
        let whole_is_en = span.pending_romaji != "n"
            && (is_short_code_or_en_ident(&lower_slice, dict)
                || is_en_or_code_compound(&lower_slice, dict));
        nodes.push(LatticeNode {
            start: span.pending_start,
            end: span_end,
            surface: span.pending_romaji.clone(),
            reading: span.pending_romaji.clone(),
            kind: SpanKind::JaPendingRomaji,
            lid: h.pos_noun_general,
            rid: h.pos_noun_general,
            word_cost: if flush_n || whole_is_en { 8800 } else { 4000 },
            space_bridge: false,
            typo_note: None,
            uncorrected_surface: None, correction_kind: None,
        });
    }

    // Layer 1: General Romaji Keystroke Repair
    if typo_correction {
        add_layer1_romaji_repairs(
            raw,
            span_start,
            span_end,
            flush_n,
            &span.units,
            &span.stray_positions,
            dict,
            nodes,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn add_layer1_romaji_repairs(
    raw: &str,
    span_start: usize,
    span_end: usize,
    flush_n: bool,
    units: &[KanaUnit],
    stray_positions: &[usize],
    dict: &Dictionary,
    nodes: &mut Vec<LatticeNode>,
) {
    let h = &dict.header;

    // 1. Stray consonant local repair (adjacent swaps, single deletion, triple consonant collapse)
    if !stray_positions.is_empty() {
        let mut tried_windows: HashSet<(usize, usize)> = HashSet::new();
        for &stray_abs in stray_positions {
            // Collect candidate boundary positions around stray_abs
            let mut starts: Vec<usize> = units
                .iter()
                .map(|u| u.raw_start)
                .filter(|&s| s <= stray_abs && stray_abs - s <= 8)
                .collect();
            if !starts.contains(&span_start) && stray_abs - span_start <= 8 {
                starts.push(span_start);
            }
            let mut ends: Vec<usize> = units
                .iter()
                .map(|u| u.raw_end)
                .filter(|&e| e > stray_abs && e - stray_abs <= 10)
                .collect();
            if !ends.contains(&span_end) && span_end - stray_abs <= 10 {
                ends.push(span_end);
            }

            for &w_s in &starts {
                for &w_e in &ends {
                    if w_e <= w_s || w_e - w_s < 3 || w_e - w_s > 14 || !tried_windows.insert((w_s, w_e)) {
                        continue;
                    }
                    let orig = &raw[w_s..w_e];
                    if !orig.chars().all(|c| c.is_ascii_alphabetic()) {
                        continue;
                    }
                    let orig_lower = orig.to_ascii_lowercase();
                    let stray_rel = stray_abs - w_s;

                    let mut candidates: Vec<String> = Vec::with_capacity(8);
                    // Adjacent swaps around stray_rel
                    let sw_min = stray_rel.saturating_sub(2);
                    let sw_max = (stray_rel + 1).min(orig_lower.len().saturating_sub(2));
                    for j in sw_min..=sw_max {
                        let mut b = orig_lower.as_bytes().to_vec();
                        if b[j] != b[j + 1] {
                            b.swap(j, j + 1);
                            if let Ok(s) = String::from_utf8(b) {
                                candidates.push(s);
                            }
                        }
                    }
                    // Delete stray consonant (key-bounce) — guard against mangling incomplete EN spans
                    // or explicitly Shift-typed uppercase letters (`3Dmoderu,` -> never `3 モデル、`).
                    let adjacent_stray = (w_e < span_end && stray_positions.contains(&w_e))
                        || (w_s > span_start && stray_positions.contains(&(w_s - 1)));
                    let stray_is_upper = raw.as_bytes()[stray_abs].is_ascii_uppercase();
                    if orig_lower.len() >= 4 && !adjacent_stray && !stray_is_upper {
                        let mut b = orig_lower.as_bytes().to_vec();
                        b.remove(stray_rel);
                        if let Ok(s) = String::from_utf8(b) {
                            candidates.push(s);
                        }
                    }

                    let whole_span_stray = w_s == span_start && w_e == span_end;
                    let has_en_prefix_plus_single_consonant = orig_lower.len() >= 5
                        && orig_lower.as_bytes().last().is_some_and(|b| {
                            b.is_ascii_alphabetic() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
                        })
                        && dict
                            .lookup_en_exact(&orig_lower[..orig_lower.len() - 1])
                            .is_some_and(|e| !e.is_upper_only());
                    if orig_lower.len() >= 4
                        && dict
                            .lookup_en_exact(&orig_lower)
                            .is_some_and(|e| !e.is_upper_only())
                    {
                        continue;
                    }
                    if whole_span_stray
                        && (is_en_or_code_compound(&orig_lower, dict)
                            || has_en_prefix_plus_single_consonant)
                    {
                        continue;
                    }
                    for rep in candidates {
                        let end_flush =
                            flush_n || w_e < span_end || orig_lower.ends_with('n') || rep.ends_with('n');
                        let rep_span = parse_romaji_span(&rep, 0, end_flush);
                        if !rep_span.stray_positions.is_empty()
                            || !rep_span.pending_romaji.is_empty()
                            || rep_span.settled_kana.is_empty()
                        {
                            continue;
                        }
                        for entry in dict
                            .lookup_ja_exact(&rep_span.settled_kana)
                            .into_iter()
                            .filter(|e| {
                                e.cost < 5500
                                    && (!whole_span_stray
                                        || (e.surface.chars().count() >= 2
                                            && e.cost < 5200
                                            && dict.pos_class(e.lid)
                                                != yaime_dict::POS_CLASS_PERSON_NAME))
                            })
                            .take(2)
                        {
                            nodes.push(LatticeNode {
                                start: w_s,
                                end: w_e,
                                surface: entry.surface,
                                reading: rep_span.settled_kana.clone(),
                                kind: classify_ja_pos(entry.lid, h),
                                lid: entry.lid,
                                rid: entry.rid,
                                word_cost: (entry.cost as i32) + 1500,
                                space_bridge: false,
                                typo_note: Some(format!("誤打鍵補正: {} → {}", orig, rep)),
                                uncorrected_surface: None,
                                correction_kind: if !orig.eq_ignore_ascii_case(&rep) {
                                    Some("kana_typo")
                                } else {
                                    None
                                },
                            });
                        }
                    }
                }
            }
        }
    }

    // 2. Common vowel-order transpositions (e.g. `kyuo`->`kyou`, `tuo`->`tou`) verified against Mozc
    let lower_slice = raw[span_start..span_end].to_ascii_lowercase();
    const VOWEL_SWAPS: &[(&str, &str, i32)] = &[
        ("kyuo", "kyou", 900),
        ("syuo", "syou", 900),
        ("shuo", "shou", 900),
        ("tyuo", "tyou", 900),
        ("chuo", "chou", 900),
        ("ryuo", "ryou", 900),
        ("nyuo", "nyou", 900),
        ("hyuo", "hyou", 900),
        ("myuo", "myou", 900),
        ("tuo", "tou", 1050),
        ("tsuo", "tsou", 1050),
        ("gia", "gai", 1050),
        ("sia", "sai", 1050),
        ("tia", "tai", 1050),
        ("nia", "nai", 1050),
    ];

    for &(wrong_pat, right_pat, penalty) in VOWEL_SWAPS {
        let mut search_from = 0usize;
        while let Some(rel) = lower_slice[search_from..].find(wrong_pat) {
            let p_rel = search_from + rel;
            let p_abs = span_start + p_rel;
            let p_end_abs = p_abs + wrong_pat.len();
            search_from = p_rel + 1;

            let w_starts: Vec<usize> = std::iter::once(span_start)
                .chain(units.iter().map(|u| u.raw_start))
                .filter(|&s| s <= p_abs && p_abs - s <= 8)
                .collect();
            let w_ends: Vec<usize> = std::iter::once(span_end)
                .chain(units.iter().map(|u| u.raw_end))
                .filter(|&e| e >= p_end_abs && e - p_end_abs <= 6)
                .collect();

            for &ws in &w_starts {
                for &we in &w_ends {
                    if we - ws > 16 {
                        continue;
                    }
                    let orig = &raw[ws..we];
                    let orig_l = orig.to_ascii_lowercase();
                    let orig_kana = parse_romaji_span(&orig_l, 0, flush_n || we < span_end);
                    if orig_kana.stray_positions.is_empty()
                        && orig_kana.pending_romaji.is_empty()
                        && !orig_kana.settled_kana.is_empty()
                        && dict
                            .lookup_ja_exact(&orig_kana.settled_kana)
                            .iter()
                            .any(|e| e.cost < 4800)
                    {
                        continue;
                    }
                    let rel_in_win = p_abs - ws;
                    let mut rep = String::with_capacity(orig_l.len());
                    rep.push_str(&orig_l[..rel_in_win]);
                    rep.push_str(right_pat);
                    rep.push_str(&orig_l[rel_in_win + wrong_pat.len()..]);

                    let end_flush = flush_n || we < span_end;
                    let rep_span = parse_romaji_span(&rep, 0, end_flush);
                    if !rep_span.stray_positions.is_empty()
                        || !rep_span.pending_romaji.is_empty()
                        || rep_span.settled_kana.is_empty()
                    {
                        continue;
                    }
                    for entry in dict
                        .lookup_ja_exact(&rep_span.settled_kana)
                        .into_iter()
                        .filter(|e| e.cost < 5000)
                        .take(2)
                    {
                        nodes.push(LatticeNode {
                            start: ws,
                            end: we,
                            surface: entry.surface,
                            reading: rep_span.settled_kana.clone(),
                            kind: classify_ja_pos(entry.lid, h),
                            lid: entry.lid,
                            rid: entry.rid,
                            word_cost: (entry.cost as i32) + penalty,
                            space_bridge: false,
                            typo_note: Some(format!("誤打鍵補正: {} → {}", orig, rep)),
                            uncorrected_surface: None,
                            correction_kind: if !orig.eq_ignore_ascii_case(&rep) {
                                Some("kana_typo")
                            } else {
                                None
                            },
                        });
                    }
                }
            }
        }
    }

    // 3. Triple+ identical consonant collapse (key-bounce like `kkkensaku` -> `kensaku` or `kkensaku`)
    let slice_bytes = &raw.as_bytes()[span_start..span_end];
    let mut b_idx = 0usize;
    while b_idx + 2 < slice_bytes.len() {
        let ch = slice_bytes[b_idx].to_ascii_lowercase();
        let is_cons = ch.is_ascii_alphabetic() && !matches!(ch, b'a' | b'i' | b'u' | b'e' | b'o' | b'n');
        if is_cons
            && slice_bytes[b_idx + 1].to_ascii_lowercase() == ch
            && slice_bytes[b_idx + 2].to_ascii_lowercase() == ch
        {
            let run_start = span_start + b_idx;
            let mut run_end = run_start + 3;
            while run_end < span_end && slice_bytes[run_end - span_start].to_ascii_lowercase() == ch {
                run_end += 1;
            }
            let w_starts: Vec<usize> = std::iter::once(span_start)
                .chain(units.iter().map(|u| u.raw_start))
                .filter(|&s| s <= run_start && run_start - s <= 4)
                .collect();
            let w_ends: Vec<usize> = std::iter::once(span_end)
                .chain(units.iter().map(|u| u.raw_end))
                .filter(|&e| e >= run_end && e - run_end <= 10)
                .collect();
            for &ws in &w_starts {
                for &we in &w_ends {
                    if we - ws > 16 {
                        continue;
                    }
                    let orig = &raw[ws..we];
                    let prefix = orig[..(run_start - ws)].to_ascii_lowercase();
                    let suffix = orig[(run_end - ws)..].to_ascii_lowercase();
                    for keep in [1usize, 2usize] {
                        let mut rep = prefix.clone();
                        for _ in 0..keep {
                            rep.push(ch as char);
                        }
                        rep.push_str(&suffix);
                        let end_flush = flush_n || we < span_end;
                        let rep_span = parse_romaji_span(&rep, 0, end_flush);
                        if !rep_span.stray_positions.is_empty()
                            || !rep_span.pending_romaji.is_empty()
                            || rep_span.settled_kana.is_empty()
                        {
                            continue;
                        }
                        for entry in dict
                            .lookup_ja_exact(&rep_span.settled_kana)
                            .into_iter()
                            .filter(|e| e.cost < 5500)
                            .take(2)
                        {
                            nodes.push(LatticeNode {
                                start: ws,
                                end: we,
                                surface: entry.surface,
                                reading: rep_span.settled_kana.clone(),
                                kind: classify_ja_pos(entry.lid, h),
                                lid: entry.lid,
                                rid: entry.rid,
                                word_cost: (entry.cost as i32) + 900,
                                space_bridge: false,
                                typo_note: Some(format!("誤打鍵補正: {} → {}", orig, rep)),
                                uncorrected_surface: None,
                                correction_kind: if !orig.eq_ignore_ascii_case(&rep) {
                                    Some("kana_typo")
                                } else {
                                    None
                                },
                            });
                        }
                    }
                }
            }
            b_idx = run_end - span_start;
        } else {
            b_idx += 1;
        }
    }
}

fn kana_vowel_class(c: char) -> Option<char> {
    match c {
        'あ' | 'か' | 'が' | 'さ' | 'ざ' | 'た' | 'だ' | 'な' | 'は' | 'ば' | 'ぱ' | 'ま'
        | 'や' | 'ら' | 'わ' | 'ぁ' | 'ゃ' => Some('あ'),
        'い' | 'き' | 'ぎ' | 'し' | 'じ' | 'ち' | 'ぢ' | 'に' | 'ひ' | 'び' | 'ぴ' | 'み'
        | 'り' | 'ゐ' | 'ぃ' => Some('い'),
        'う' | 'く' | 'ぐ' | 'す' | 'ず' | 'つ' | 'づ' | 'ぬ' | 'ふ' | 'ぶ' | 'ぷ' | 'む'
        | 'ゆ' | 'る' | 'ゔ' | 'ぅ' | 'ゅ' => Some('う'),
        'え' | 'け' | 'げ' | 'せ' | 'ぜ' | 'て' | 'で' | 'ね' | 'へ' | 'べ' | 'ぺ' | 'め'
        | 'れ' | 'ゑ' | 'ぇ' => Some('え'),
        'お' | 'こ' | 'ご' | 'そ' | 'ぞ' | 'と' | 'ど' | 'の' | 'ほ' | 'ぼ' | 'ぽ' | 'も'
        | 'よ' | 'ろ' | 'を' | 'ぉ' | 'ょ' => Some('お'),
        _ => None,
    }
}

fn is_voiceless_obstruent_kana(c: char) -> bool {
    matches!(
        c,
        'か' | 'き' | 'く' | 'け' | 'こ'
            | 'さ' | 'し' | 'す' | 'せ' | 'そ'
            | 'た' | 'ち' | 'つ' | 'て' | 'と'
            | 'ぱ' | 'ぴ' | 'ぷ' | 'ぺ' | 'ぽ'
    )
}

fn has_known_ja_choonpu_prefix(reading: &str, dict: &Dictionary) -> bool {
    let mut prev_has_bar = false;
    for (byte_idx, ch) in reading.char_indices() {
        if byte_idx > 0 && prev_has_bar {
            let prefix = &reading[..byte_idx];
            if matches!(ch, 'を' | 'が' | 'は' | 'に' | 'で' | 'の' | 'へ') {
                return true;
            }
            if matches!(ch, 'と' | 'も')
                && prefix.chars().count() >= 3
                && dict
                    .lookup_ja_exact(prefix)
                    .iter()
                    .any(|e| is_pure_katakana(&e.surface) && e.cost < 5500)
            {
                return true;
            }
            let tail = &reading[byte_idx..];
            if tail.chars().count() >= 2 {
                let mut prefix_known = !dict.lookup_ja_exact(prefix).is_empty();
                if !prefix_known {
                    let pchars: Vec<char> = prefix.chars().collect();
                    for idx in 1..pchars.len() {
                        let v = pchars[idx];
                        if matches!(v, 'あ' | 'い' | 'う' | 'え' | 'お')
                            && kana_vowel_class(pchars[idx - 1]) == Some(v)
                        {
                            let mut norm = pchars.clone();
                            norm[idx] = 'ー';
                            let norm_s: String = norm.into_iter().collect();
                            if !dict.lookup_ja_exact(&norm_s).is_empty() {
                                prefix_known = true;
                                break;
                            }
                        }
                    }
                }
                if prefix_known {
                    let mut tail_known = !dict.lookup_ja_exact(tail).is_empty();
                    if !tail_known {
                        dict.common_prefix_search_ja(tail, |len, entries| {
                            if tail[..len].chars().count() >= 2
                                && entries.iter().any(|e| e.cost < 5000)
                            {
                                tail_known = true;
                            }
                        });
                    }
                    if tail_known {
                        return true;
                    }
                }
            }
        }
        if ch == 'ー' {
            prev_has_bar = true;
        }
    }
    false
}

fn has_known_ja_choonpu_after_leading_particle(reading: &str, dict: &Dictionary) -> bool {
    for (byte_idx, _) in reading.char_indices().skip(1) {
        let head = &reading[..byte_idx];
        let tail = &reading[byte_idx..];
        if !tail.contains('ー')
            || tail.starts_with('ー')
            || tail.chars().count() < 3
        {
            continue;
        }
        let mut tail_known = !dict.lookup_ja_exact(tail).is_empty();
        if !tail_known
            && matches!(
                head,
                "で" | "に" | "を" | "が" | "の" | "と" | "は" | "も"
            )
        {
            dict.common_prefix_search_ja(tail, |m_len, entries| {
                if !tail_known
                    && tail[..m_len].chars().count() >= 3
                    && entries.iter().any(|e| is_pure_katakana(&e.surface))
                {
                    tail_known = true;
                }
            });
        }
        if !tail_known {
            let mut known_katakana_before_particle = false;
            dict.common_prefix_search_ja(tail, |m_len, entries| {
                let matched = &tail[..m_len];
                if matched.chars().count() >= 3
                    && matched.contains('ー')
                    && entries
                        .iter()
                        .any(|e| is_pure_katakana(&e.surface) && e.cost < 5500)
                {
                    let rem = &tail[m_len..];
                    if rem.chars().next().is_some_and(|c| {
                        matches!(c, 'を' | 'が' | 'は' | 'に' | 'で' | 'の' | 'へ' | 'と' | 'も')
                    }) {
                        known_katakana_before_particle = true;
                    } else if rem.chars().count() >= 2 {
                        let mut rem_known = false;
                        dict.common_prefix_search_ja(rem, |r_len, r_entries| {
                            if rem[..r_len].chars().count() >= 2
                                && r_entries.iter().any(|e| e.cost < 5000)
                            {
                                rem_known = true;
                            }
                        });
                        if rem_known {
                            tail_known = true;
                        }
                    }
                }
            });
            if known_katakana_before_particle {
                return true;
            }
        }
        if !tail_known {
            continue;
        }
        let head_ends_ja_boundary = head
            .chars()
            .last()
            .map(|c| {
                matches!(
                    c,
                    'を' | 'が' | 'は' | 'に' | 'で' | 'の' | 'と' | 'も' | 'へ'
                        | 'た' | 'て' | 'な' | 'い' | 'く' | 'す' | 'る'
                )
            })
            .unwrap_or(false);
        if head_ends_ja_boundary {
            return true;
        }
        let mut head_has_known = false;
        dict.common_prefix_search_ja(head, |len, entries| {
            if head[..len].chars().count() >= 2 && entries.iter().any(|e| e.cost < 5500) {
                head_has_known = true;
            }
        });
        if head_has_known {
            return true;
        }
    }
    false
}

fn classify_ja_pos(lid: u16, h: &yaime_dict::format::DictHeader) -> SpanKind {
    if lid == h.pos_punct_open {
        SpanKind::JaPunctOpen
    } else if lid == h.pos_punct_close || lid == h.pos_punct_period || lid == h.pos_punct_comma {
        SpanKind::JaPunctClose
    } else {
        SpanKind::JaMorpheme
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use yaime_dict::build_mini_test_dict;

    fn test_dict() -> Dictionary {
        Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict")
    }

    fn conv(dict: &Dictionary, input: &str) -> String {
        let store = UserStore::new();
        let opts = ConvertOptions {
            flush_trailing_n: true,
            apply_right_boundary: true,
            ..Default::default()
        };
        let paths = convert_nbest(input, dict, &store, &opts, 5, &[]);
        paths.into_iter().next().map(|p| p.surface).unwrap_or_default()
    }

    #[test]
    fn test_bilingual_lattice_cases_on_mini_dict() {
        let dict = test_dict();
        assert_eq!(conv(&dict, "nihongo"), "日本語");
        assert_eq!(conv(&dict, "henkan"), "変換");
        assert_eq!(conv(&dict, "mondai"), "問題");
        assert_eq!(conv(&dict, "hontou"), "本当");
        assert_eq!(conv(&dict, "kantan"), "簡単");
        assert_eq!(conv(&dict, "kore"), "これ");
        assert_eq!(conv(&dict, "neko"), "猫");
        assert_eq!(conv(&dict, "kaimono"), "買い物");
        assert_eq!(conv(&dict, "hon."), "本。");
        assert_eq!(conv(&dict, "matcha"), "抹茶");
        assert_eq!(conv(&dict, "kyouhagithubdekensaku"), "今日は GitHub で検索");
        assert_eq!(conv(&dict, "GitHubdekensaku"), "GitHub で検索");
        assert_eq!(conv(&dict, "kyouhaPRwo3kenreviewshita"), "今日は PR を 3 件 review した");
        assert_eq!(conv(&dict, "Reactnohookswotsukau"), "React の hooks を使う");
        assert_eq!(conv(&dict, "100msdeoutousuru"), "100ms で応答する");
        assert_eq!(conv(&dict, "[GitHub]wotsukau."), "「GitHub」を使う。");
        assert_eq!(conv(&dict, "hello world"), "hello world");
        assert_eq!(conv(&dict, "git commit -m"), "git commit -m");
        assert_eq!(conv(&dict, "make install"), "make install");
        assert_eq!(conv(&dict, "maketa"), "負けた");
        assert_eq!(conv(&dict, "kyuohagithbudekensaku"), "今日は GitHub で検索");
        assert_eq!(conv(&dict, "typscriptdekaku"), "TypeScript で書く");
        assert_eq!(conv(&dict, "dcokerdekidou"), "Docker で起動");
        assert_eq!(conv(&dict, "fuinki"), "雰囲気");
        assert_eq!(conv(&dict, "shumire-shon"), "シミュレーション");
        assert_eq!(conv(&dict, "knesaku"), "検索");
        assert_eq!(conv(&dict, "yorosihku"), "よろしく");
        assert_eq!(conv(&dict, "henakn"), "変換");
        assert_eq!(conv(&dict, "arigatuo"), "ありがとう");
        assert_eq!(conv(&dict, "sukoshidutu"), "少しずつ");
        assert_eq!(conv(&dict, "kore.sore."), "これ。それ。");
        assert_eq!(conv(&dict, "hon?"), "本？");
        assert_eq!(conv(&dict, "main.rs"), "main.rs");
        assert_eq!(conv(&dict, "example.com"), "example.com");
        assert_eq!(conv(&dict, "Next.js"), "Next.js");
        assert_eq!(conv(&dict, "kore.GitHub"), "これ。GitHub");
        assert_eq!(
            conv(&dict, "nihongokaigi.example.co.jp"),
            "日本語会議。example.co.jp"
        );
        assert_eq!(
            conv(&dict, "sub.example.co.jpdekensaku"),
            "sub.example.co.jp で検索"
        );
        assert_eq!(conv(&dict, "example.co.jp/review"), "example.co.jp/review");
        assert_eq!(
            conv(&dict, "example.co.jp/reactwokakunin"),
            "example.co.jp/react を確認"
        );
    }

    #[test]
    fn test_field_context_disambiguation_and_entity_echo() {
        let dict = test_dict();
        let store = UserStore::new();
        let opts = ConvertOptions {
            flush_trailing_n: true,
            apply_right_boundary: true,
            field_context_left: Some("MyApp をテストしている。".to_string()),
            ..Default::default()
        };
        let echoed = convert_nbest("myapp", &dict, &store, &opts, 5, &[])
            .into_iter()
            .next()
            .map(|p| p.surface)
            .unwrap_or_default();
        assert_eq!(echoed, "MyApp");

        let mixed_echo = convert_nbest("myappwotsukau", &dict, &store, &opts, 5, &[])
            .into_iter()
            .next()
            .map(|p| p.surface)
            .unwrap_or_default();
        assert_eq!(mixed_echo, "MyApp を使う");
    }

    #[test]
    fn test_person_name_entries_demoted_behind_inflected_paths() {
        use yaime_dict::builder::{build_dict_from_parts, RawJaEntry, SpecialPosIds};
        use yaime_dict::POS_CLASS_CONTENT;

        // POS table:
        // 0: BOS/EOS
        // 1: Noun General
        // 2: Noun Sahen
        // 3: Noun Proper
        // 4: Noun Number
        // 5: Verb Stem (content)
        // 6: Suffix / Aux ("た")
        // 7: Person Name (POS_CLASS_PERSON_NAME)
        let pos_size = 8u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,       // 0
            POS_CLASS_CONTENT,     // 1
            POS_CLASS_SAHEN_SURU,  // 2
            POS_CLASS_CONTENT,     // 3
            POS_CLASS_CONTENT,     // 4
            POS_CLASS_CONTENT,     // 5
            POS_CLASS_SUFFIX,      // 6
            POS_CLASS_PERSON_NAME, // 7
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![2000i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, cost: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = cost;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 400);
            set_conn(p, 0, 400);
        }
        set_conn(5, 6, 150);

        let ja_entries = vec![
            RawJaEntry {
                reading: "なった".to_string(),
                lid: 5,
                rid: 6,
                cost: 2200,
                surface: "なった".to_string(),
            },
            RawJaEntry {
                reading: "なった".to_string(),
                lid: 7,
                rid: 7,
                cost: 4200,
                surface: "夏田".to_string(),
            },
            RawJaEntry {
                reading: "なっ".to_string(),
                lid: 5,
                rid: 5,
                cost: 2200,
                surface: "成っ".to_string(),
            },
            RawJaEntry {
                reading: "なっ".to_string(),
                lid: 5,
                rid: 5,
                cost: 2400,
                surface: "鳴っ".to_string(),
            },
            RawJaEntry {
                reading: "た".to_string(),
                lid: 6,
                rid: 6,
                cost: 1600,
                surface: "た".to_string(),
            },
            RawJaEntry {
                reading: "なった".to_string(),
                lid: 1,
                rid: 1,
                cost: 5200,
                surface: "ナッタ".to_string(),
            },
        ];

        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            Vec::new(),
        )
        .expect("build person name test dict");
        let dict = Dictionary::from_bytes(bytes).expect("open person name test dict");
        let store = UserStore::new();
        let opts = ConvertOptions {
            flush_trailing_n: true,
            ..Default::default()
        };

        let cands = candidates_for_clause("natta", &dict, &store, &opts, &SurroundingContext::default());
        let surfaces: Vec<&str> = cands.iter().map(|c| c.surface.as_str()).collect();
        let pos_naru = surfaces.iter().position(|&s| s == "成った").expect("成った present");
        let pos_nak = surfaces.iter().position(|&s| s == "鳴った").expect("鳴った present");
        let pos_natsuda = surfaces.iter().position(|&s| s == "夏田").expect("夏田 present");
        let pos_kata = surfaces.iter().position(|&s| s == "ナッタ").expect("ナッタ present");
        assert!(
            pos_naru < pos_natsuda && pos_nak < pos_natsuda,
            "inflected verbs should rank ahead of person name: {:?}",
            surfaces
        );
        assert!(
            pos_naru < pos_kata,
            "inflected verb should rank ahead of obscure pure katakana: {:?}",
            surfaces
        );
    }

    #[test]
    fn test_ny_split_di_norm_yes_comma_and_en_phrase_guard() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::POS_CLASS_CONTENT;

        assert!(left_ends_with_en_phrase("he said "));
        assert!(left_ends_with_en_phrase("what do you "));
        assert!(!left_ends_with_en_phrase("GitHub "));
        assert!(!left_ends_with_en_phrase("GitHub"));
        assert!(!left_ends_with_en_phrase("今日は GitHub "));

        let pos_size = 5u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![400i16; (pos_size * pos_size) as usize];
        conn[0] = 200;
        let ja_entries = vec![
            RawJaEntry {
                reading: "ごかくにん".to_string(),
                lid: 1,
                rid: 1,
                cost: 2200,
                surface: "ご確認".to_string(),
            },
            RawJaEntry {
                reading: "よろしく".to_string(),
                lid: 1,
                rid: 1,
                cost: 2200,
                surface: "よろしく".to_string(),
            },
            RawJaEntry {
                reading: "こーでぃんぐ".to_string(),
                lid: 1,
                rid: 1,
                cost: 2400,
                surface: "コーディング".to_string(),
            },
        ];
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            vec![RawEnEntry {
                key: "yes".to_string(),
                surface: "yes".to_string(),
                base_cost: 2000,
                flags: 0x04,
            }],
        )
        .expect("build synthetic dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");
        assert_eq!(conv(&dict, "gokakuninyorosiku"), "ご確認よろしく");
        assert_eq!(conv(&dict, "ko-dingu"), "コーディング");
        assert_eq!(conv(&dict, "yes,"), "yes,");
    }

    #[test]
    fn test_hyou_table_vs_vote_and_katakana_stray_guard() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{POS_CLASS_CONTENT, POS_CLASS_PARTICLE};

        // 0: BOS/EOS, 1: Noun General, 2: Noun Sahen, 3: Noun Proper, 4: Noun Number,
        // 5: Suffix (`表`/`票`), 6: Particle (`を`/`の`/`で`/`に`)
        let pos_size = 7u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_SUFFIX,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![600i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 300);
            set_conn(p, 0, 300);
        }
        set_conn(1, 5, 200);
        set_conn(1, 6, 150);
        set_conn(5, 6, 150);
        set_conn(6, 1, 200);

        let ja_entries = vec![
            RawJaEntry {
                reading: "ひょう".to_string(),
                lid: 5,
                rid: 5,
                cost: 2521,
                surface: "票".to_string(),
            },
            RawJaEntry {
                reading: "ひょう".to_string(),
                lid: 5,
                rid: 5,
                cost: 2828,
                surface: "表".to_string(),
            },
            RawJaEntry {
                reading: "ひょう".to_string(),
                lid: 1,
                rid: 1,
                cost: 3767,
                surface: "票".to_string(),
            },
            RawJaEntry {
                reading: "ひょう".to_string(),
                lid: 1,
                rid: 1,
                cost: 5646,
                surface: "表".to_string(),
            },
            RawJaEntry {
                reading: "ぴょう".to_string(),
                lid: 5,
                rid: 5,
                cost: 2521,
                surface: "票".to_string(),
            },
            RawJaEntry {
                reading: "てぃあ".to_string(),
                lid: 1,
                rid: 1,
                cost: 5444,
                surface: "ティア".to_string(),
            },
            RawJaEntry {
                reading: "あんち".to_string(),
                lid: 1,
                rid: 1,
                cost: 3200,
                surface: "アンチ".to_string(),
            },
            RawJaEntry {
                reading: "けーぶる".to_string(),
                lid: 1,
                rid: 1,
                cost: 2200,
                surface: "ケーブル".to_string(),
            },
            RawJaEntry {
                reading: "もにたー".to_string(),
                lid: 1,
                rid: 1,
                cost: 2200,
                surface: "モニター".to_string(),
            },
            RawJaEntry {
                reading: "を".to_string(),
                lid: 6,
                rid: 6,
                cost: 1200,
                surface: "を".to_string(),
            },
            RawJaEntry {
                reading: "の".to_string(),
                lid: 6,
                rid: 6,
                cost: 1200,
                surface: "の".to_string(),
            },
            RawJaEntry {
                reading: "で".to_string(),
                lid: 6,
                rid: 6,
                cost: 1200,
                surface: "で".to_string(),
            },
            RawJaEntry {
                reading: "つくって".to_string(),
                lid: 1,
                rid: 1,
                cost: 2000,
                surface: "作って".to_string(),
            },
            RawJaEntry {
                reading: "つくる".to_string(),
                lid: 1,
                rid: 1,
                cost: 2000,
                surface: "作る".to_string(),
            },
            RawJaEntry {
                reading: "いれる".to_string(),
                lid: 1,
                rid: 1,
                cost: 2000,
                surface: "入れる".to_string(),
            },
            RawJaEntry {
                reading: "せつぞく".to_string(),
                lid: 1,
                rid: 1,
                cost: 2000,
                surface: "接続".to_string(),
            },
            RawJaEntry {
                reading: "。".to_string(),
                lid: 0,
                rid: 0,
                cost: 1000,
                surface: "。".to_string(),
            },
        ];
        let en_entries = vec![RawEnEntry {
            key: "type".to_string(),
            surface: "Type".to_string(),
            base_cost: 2200,
            flags: 0x05,
        }];
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            en_entries,
        )
        .expect("build hyou/katakana guard test dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");

        assert_eq!(conv(&dict, "thiahyou"), "ティア表");
        assert_eq!(conv(&dict, "ke-burunothiahyouwotukutte."), "ケーブルのティア表を作って。");
        assert_eq!(conv(&dict, "hyouwotukuru"), "表を作る");
        assert_eq!(conv(&dict, "anchihyou"), "アンチ票");
        assert_eq!(conv(&dict, "3pyou"), "3 票");
        assert_eq!(conv(&dict, "hyouwoireru"), "票を入れる");
        let connector = conv(&dict, "monita-woType-Cke-burudesetuzoku");
        assert_eq!(connector, "モニターを Type-C ケーブルで接続");
        assert!(!connector.contains("ヲTyペーC"));
    }

    #[test]
    fn test_compound_en_katakana_sokuon_and_suffix_guards() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{
            EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_PROPER_CASED, EN_FLAG_UPPER_ONLY,
            POS_CLASS_BOUND, POS_CLASS_CONTENT, POS_CLASS_PARTICLE, POS_CLASS_PERSON_NAME,
            POS_CLASS_SAHEN_SURU, POS_CLASS_SUFFIX,
        };

        // 0: BOS/EOS, 1: Content, 2: Sahen, 3: Proper, 4: Number, 5: Suffix, 6: Particle,
        // 7: Bound, 8: PersonName
        let pos_size = 9u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_SUFFIX,
            POS_CLASS_PARTICLE,
            POS_CLASS_BOUND,
            POS_CLASS_PERSON_NAME,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![600i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 300);
            set_conn(p, 0, 300);
        }
        set_conn(1, 6, 150);
        set_conn(2, 6, 150);
        set_conn(6, 1, 200);
        set_conn(6, 2, 200);
        set_conn(1, 5, 250);
        set_conn(2, 5, 250);

        let ja_entries = vec![
            RawJaEntry { reading: "りーだー".into(), lid: 1, rid: 1, cost: 2600, surface: "リーダー".into() },
            RawJaEntry { reading: "めーる".into(), lid: 1, rid: 1, cost: 2200, surface: "メール".into() },
            RawJaEntry { reading: "すけじゅーる".into(), lid: 1, rid: 1, cost: 3887, surface: "スケジュール".into() },
            RawJaEntry { reading: "こんふぃぐれーしょん".into(), lid: 1, rid: 1, cost: 6061, surface: "コンフィグレーション".into() },
            RawJaEntry { reading: "おおきい".into(), lid: 1, rid: 1, cost: 1800, surface: "大きい".into() },
            RawJaEntry { reading: "おかあさん".into(), lid: 1, rid: 1, cost: 1800, surface: "お母さん".into() },
            RawJaEntry { reading: "まじ".into(), lid: 1, rid: 1, cost: 2695, surface: "マジ".into() },
            RawJaEntry { reading: "まーじ".into(), lid: 2, rid: 2, cost: 5328, surface: "マージ".into() },
            RawJaEntry { reading: "で".into(), lid: 6, rid: 6, cost: 1000, surface: "で".into() },
            RawJaEntry { reading: "を".into(), lid: 6, rid: 6, cost: 1000, surface: "を".into() },
            RawJaEntry { reading: "が".into(), lid: 6, rid: 6, cost: 1000, surface: "が".into() },
            RawJaEntry { reading: "に".into(), lid: 6, rid: 6, cost: 1000, surface: "に".into() },
            RawJaEntry { reading: "に".into(), lid: 4, rid: 4, cost: 4787, surface: "二".into() },
            RawJaEntry { reading: "の".into(), lid: 6, rid: 6, cost: 1000, surface: "の".into() },
            RawJaEntry { reading: "せてい".into(), lid: 8, rid: 8, cost: 5711, surface: "瀬底".into() },
            RawJaEntry { reading: "せってい".into(), lid: 2, rid: 2, cost: 2762, surface: "設定".into() },
            RawJaEntry { reading: "いない".into(), lid: 1, rid: 1, cost: 2000, surface: "いない".into() },
            RawJaEntry { reading: "いない".into(), lid: 7, rid: 7, cost: 0, surface: "以内".into() },
            RawJaEntry { reading: "ない".into(), lid: 1, rid: 1, cost: 2000, surface: "ない".into() },
            RawJaEntry { reading: "ない".into(), lid: 5, rid: 5, cost: 2100, surface: "内".into() },
            RawJaEntry { reading: "よろしくおねがいします".into(), lid: 1, rid: 1, cost: 5250, surface: "よろしくおねがいします".into() },
            RawJaEntry { reading: "よろしく".into(), lid: 1, rid: 1, cost: 2116, surface: "よろしく".into() },
            RawJaEntry { reading: "おねがいします".into(), lid: 2, rid: 2, cost: 3572, surface: "お願いします".into() },
            RawJaEntry { reading: "つかった".into(), lid: 1, rid: 1, cost: 2400, surface: "使った".into() },
            RawJaEntry { reading: "つく".into(), lid: 1, rid: 1, cost: 2200, surface: "着く".into() },
            RawJaEntry { reading: "つかう".into(), lid: 1, rid: 1, cost: 2000, surface: "使う".into() },
            RawJaEntry { reading: "かう".into(), lid: 1, rid: 1, cost: 2000, surface: "買う".into() },
            RawJaEntry { reading: "ほぞん".into(), lid: 2, rid: 2, cost: 2200, surface: "保存".into() },
            RawJaEntry { reading: "かく".into(), lid: 1, rid: 1, cost: 2200, surface: "書く".into() },
            RawJaEntry { reading: "かいぎ".into(), lid: 1, rid: 1, cost: 2200, surface: "会議".into() },
            RawJaEntry { reading: "たん".into(), lid: 1, rid: 1, cost: 4000, surface: "単".into() },
            RawJaEntry { reading: "けま".into(), lid: 1, rid: 1, cost: 4000, surface: "毛馬".into() },
            RawJaEntry { reading: "まで".into(), lid: 6, rid: 6, cost: 1200, surface: "まで".into() },
        ];
        let en_entries = vec![
            RawEnEntry { key: "key".into(), surface: "key".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "map".into(), surface: "map".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "work".into(), surface: "work".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "tree".into(), surface: "tree".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "lock".into(), surface: "lock".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "file".into(), surface: "file".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "tan".into(), surface: "tan".into(), base_cost: 2400, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "stack".into(), surface: "stack".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "next".into(), surface: "next".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "made".into(), surface: "made".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "slack".into(), surface: "Slack".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "github".into(), surface: "GitHub".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "docker".into(), surface: "Docker".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "claude".into(), surface: "Claude".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "api".into(), surface: "API".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "lp".into(), surface: "LP".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "db".into(), surface: "DB".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "ts".into(), surface: "TS".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
        ];
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            en_entries,
        )
        .expect("build structural guard dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");

        assert_eq!(conv(&dict, "keymapwokaku"), "keymap を書く");
        assert_eq!(conv(&dict, "worktreewotsukau"), "worktree を使う");
        assert_eq!(conv(&dict, "lockfilewohozon"), "lockfile を保存");
        assert_eq!(conv(&dict, "tanstackwotsukau"), "tanstack を使う");
        assert_eq!(conv(&dict, "Dockermade"), "Docker まで");

        assert_eq!(conv(&dict, "claudeAPIwotsukau"), "Claude API を使う");
        assert_eq!(conv(&dict, "nexttsukattalp"), "next 使った LP");
        assert_eq!(conv(&dict, "dbnihozon"), "DB に保存");
        assert_eq!(conv(&dict, "tsukau"), "使う");

        assert_eq!(conv(&dict, "riidaa"), "リーダー");
        assert_eq!(conv(&dict, "meeru"), "メール");
        assert_eq!(conv(&dict, "sukejuru"), "スケジュール");
        assert_eq!(conv(&dict, "konfi-guresyon"), "コンフィグレーション");
        assert_eq!(conv(&dict, "ookii"), "大きい");
        assert_eq!(conv(&dict, "okaasan"), "お母さん");

        assert_eq!(conv(&dict, "GitHubwomaji"), "GitHub をマージ");
        assert_eq!(conv(&dict, "majide"), "マジで");
        assert_eq!(conv(&dict, "setei"), "設定");

        assert_eq!(conv(&dict, "80msinai"), "80ms 以内");
        assert_eq!(conv(&dict, "GitHubnai"), "GitHub 内");
        assert_eq!(conv(&dict, "GitHubganai"), "GitHub がない");
        assert_eq!(conv(&dict, "10:30nikaigi"), "10:30 に会議");
        assert_eq!(conv(&dict, "yorosikuonegaisimasu"), "よろしくお願いします");
    }

    #[test]
    fn test_phase1_regressions_and_symbols() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{
            EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_PROPER_CASED, EN_FLAG_UPPER_ONLY,
            POS_CLASS_BOUND, POS_CLASS_CONTENT, POS_CLASS_OTHER, POS_CLASS_PARTICLE,
            POS_CLASS_SAHEN_SURU, POS_CLASS_SUFFIX,
        };

        let pos_size = 9u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_SUFFIX,
            POS_CLASS_PARTICLE,
            POS_CLASS_BOUND,
            POS_CLASS_CONTENT,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![600i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 300);
            set_conn(p, 0, 300);
        }
        set_conn(1, 6, 150);
        set_conn(2, 6, 150);
        set_conn(6, 1, 200);
        set_conn(6, 2, 200);

        let ja_entries = vec![
            RawJaEntry { reading: "きょう".into(), lid: 1, rid: 1, cost: 1800, surface: "今日".into() },
            RawJaEntry { reading: "ぎじろく".into(), lid: 1, rid: 1, cost: 2200, surface: "議事録".into() },
            RawJaEntry { reading: "かくにん".into(), lid: 2, rid: 2, cost: 2000, surface: "確認".into() },
            RawJaEntry { reading: "して".into(), lid: 6, rid: 6, cost: 1100, surface: "して".into() },
            RawJaEntry { reading: "きにゅう".into(), lid: 2, rid: 2, cost: 2600, surface: "記入".into() },
            RawJaEntry { reading: "きんゆう".into(), lid: 1, rid: 1, cost: 2200, surface: "金融".into() },
            RawJaEntry { reading: "まんえん".into(), lid: 1, rid: 1, cost: 2000, surface: "万円".into() },
            RawJaEntry { reading: "まんねん".into(), lid: 1, rid: 1, cost: 2300, surface: "万年".into() },
            RawJaEntry { reading: "の".into(), lid: 6, rid: 6, cost: 1000, surface: "の".into() },
            RawJaEntry { reading: "つかう".into(), lid: 1, rid: 1, cost: 2000, surface: "使う".into() },
            RawJaEntry { reading: "を".into(), lid: 6, rid: 6, cost: 1000, surface: "を".into() },
            RawJaEntry { reading: "か".into(), lid: 5, rid: 5, cost: 2600, surface: "化".into() },
            RawJaEntry { reading: "か".into(), lid: 6, rid: 6, cost: 1900, surface: "か".into() },
        ];
        let en_entries = vec![
            RawEnEntry { key: "async".into(), surface: "async".into(), base_cost: 2000, flags: EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "nest".into(), surface: "nest".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "string".into(), surface: "string".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "include".into(), surface: "include".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "claude".into(), surface: "Claude".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "list".into(), surface: "list".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "mtg".into(), surface: "MTG".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "lp".into(), surface: "LP".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "pr".into(), surface: "PR".into(), base_cost: 1900, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "docker".into(), surface: "Docker".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "go".into(), surface: "Go".into(), base_cost: 2000, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "routine".into(), surface: "routine".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
        ];
        let mut ja_entries = ja_entries;
        ja_entries.push(RawJaEntry { reading: "ご".into(), lid: 1, rid: 1, cost: 1100, surface: "ご".into() });
        ja_entries.push(RawJaEntry { reading: "けん".into(), lid: 1, rid: 1, cost: 2200, surface: "県".into() });
        ja_entries.push(RawJaEntry { reading: "けん".into(), lid: 1, rid: 1, cost: 2400, surface: "件".into() });
        ja_entries.push(RawJaEntry { reading: "ですが".into(), lid: 6, rid: 6, cost: 1200, surface: "ですが".into() });
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            en_entries,
        )
        .expect("build phase1 regression dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");
        let store = UserStore::default();
        let opts = ConvertOptions::default();
        let surr = SurroundingContext::default();

        // User-reported fixes + CLI/code protection
        assert_eq!(conv(&dict, "kyounomtgnogijirokukakuninsite"), "今日の MTG の議事録確認して");
        assert_eq!(conv(&dict, "cd .."), "cd ..");
        assert_eq!(conv(&dict, "gh pr list"), "gh pr list");
        assert_eq!(conv(&dict, "lp -d"), "lp -d");
        assert_eq!(conv(&dict, "rsync"), "rsync");
        assert_eq!(conv(&dict, "nestjs"), "nestjs");
        assert_eq!(conv(&dict, "stringify"), "stringify");
        assert_eq!(conv(&dict, "uuid"), "uuid");
        assert_eq!(conv(&dict, "axios"), "axios");
        assert_eq!(conv(&dict, "redux"), "redux");
        assert_eq!(conv(&dict, "lua"), "lua");
        assert_eq!(conv(&dict, "#include <stdio.h>"), "#include <stdio.h>");
        assert_eq!(conv(&dict, "kinyuu"), "記入");
        assert_eq!(conv(&dict, "Dockerka"), "Docker 化");
        assert_eq!(conv(&dict, "goroutine"), "goroutine");
        assert_eq!(conv(&dict, "nokendesuga"), "の件ですが");
        assert_eq!(conv(&dict, "【"), "【");

        // Symbol candidates for brackets & ellipsis
        let bracket_cands = candidates_for_clause("[", &dict, &store, &opts, &surr);
        for expected in ["「", "[", "【", "『", "［"] {
            assert!(
                bracket_cands.iter().any(|c| c.surface == expected),
                "expected '{}' in `[` candidates: {:?}",
                expected,
                bracket_cands.iter().map(|c| c.surface.as_str()).collect::<Vec<_>>()
            );
        }
        let slash_cands = candidates_for_clause("/", &dict, &store, &opts, &surr);
        assert!(slash_cands.iter().any(|c| c.surface == "・・・"));
        assert!(slash_cands.iter().any(|c| c.surface == "…"));
        let dots_cands = candidates_for_clause("...", &dict, &store, &opts, &surr);
        assert!(dots_cands.iter().any(|c| c.surface == "…"));
        assert!(dots_cands.iter().any(|c| c.surface == "・・・"));
    }

    #[test]
    fn test_topic_misfire_end_to_end_guards() {
        use yaime_dict::builder::{build_dict_from_parts, RawJaEntry, SpecialPosIds};
        use yaime_dict::POS_CLASS_CONTENT;

        let pos_size = 7u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
            POS_CLASS_SUFFIX,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let conn = vec![50i16; (pos_size * pos_size) as usize];
        let ja_entries = vec![
            RawJaEntry { reading: "くも".into(), lid: 1, rid: 1, cost: 3400, surface: "雲".into() },
            RawJaEntry { reading: "くも".into(), lid: 1, rid: 1, cost: 4200, surface: "蜘蛛".into() },
            RawJaEntry { reading: "がおおい".into(), lid: 5, rid: 5, cost: 1500, surface: "が多い".into() },
            RawJaEntry { reading: "かみ".into(), lid: 1, rid: 1, cost: 3200, surface: "髪".into() },
            RawJaEntry { reading: "を".into(), lid: 5, rid: 5, cost: 1000, surface: "を".into() },
            RawJaEntry { reading: "きる".into(), lid: 1, rid: 1, cost: 3100, surface: "切る".into() },
            RawJaEntry { reading: "きる".into(), lid: 1, rid: 1, cost: 3900, surface: "着る".into() },
            RawJaEntry { reading: "あした".into(), lid: 1, rid: 1, cost: 2600, surface: "明日".into() },
            RawJaEntry { reading: "から".into(), lid: 5, rid: 5, cost: 1100, surface: "から".into() },
            RawJaEntry { reading: "しよう".into(), lid: 2, rid: 2, cost: 3200, surface: "しよう".into() },
            RawJaEntry { reading: "しよう".into(), lid: 2, rid: 2, cost: 3600, surface: "仕様".into() },
            RawJaEntry { reading: "とおもう".into(), lid: 6, rid: 6, cost: 1200, surface: "と思う".into() },
            RawJaEntry { reading: "いどう".into(), lid: 2, rid: 2, cost: 3100, surface: "移動".into() },
            RawJaEntry { reading: "いどう".into(), lid: 2, rid: 2, cost: 3900, surface: "異動".into() },
            RawJaEntry { reading: "する".into(), lid: 6, rid: 6, cost: 1100, surface: "する".into() },
            RawJaEntry { reading: "あたらしい".into(), lid: 1, rid: 1, cost: 2800, surface: "新しい".into() },
            RawJaEntry { reading: "せいど".into(), lid: 1, rid: 1, cost: 3466, surface: "制度".into() },
            RawJaEntry { reading: "せいど".into(), lid: 1, rid: 1, cost: 4112, surface: "精度".into() },
            RawJaEntry { reading: "をつくる".into(), lid: 6, rid: 6, cost: 1400, surface: "を作る".into() },
        ];
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            Vec::new(),
        )
        .expect("build topic guard dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");
        let store = UserStore::default();

        let run = |raw: &str, left: &str| {
            let opts = ConvertOptions {
                flush_trailing_n: true,
                apply_right_boundary: false,
                field_context_left: Some(left.to_string()),
                ..Default::default()
            };
            convert_nbest(raw, &dict, &store, &opts, 3, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default()
        };

        assert_eq!(run("kumogaooi", "小林さんと話した。"), "雲が多い");
        assert_eq!(run("kamiwokiru", "苦手を克服した。"), "髪を切る");
        assert_eq!(run("asitakarasiyoutoomou", "AI の話。"), "明日からしようと思う");
        assert_eq!(run("idousuru", "チームで話した。"), "移動する");
        assert_eq!(run("atarasiiseidowotukuru", "モデルさんと会った。"), "新しい制度を作る");

        // Positive cases still work
        assert_eq!(run("kumo", "森の奥で大きな"), "蜘蛛");
        assert_eq!(run("siyou", "API の"), "仕様");
        assert_eq!(run("seido", "LLM の"), "精度");
        assert_eq!(run("idou", "人事"), "異動");
    }

    #[test]
    fn test_short_cli_and_english_phrases() {
        let mut dict = test_dict();
        let extra_en = r#"{"schema_version":1,"version":"test-cli","ja_entries":[],"en_entries":[{"key":"test","surface":"test","cost":1800},{"key":"main","surface":"main","cost":1800},{"key":"developer","surface":"developer","cost":1800},{"key":"am","surface":"am","cost":1800},{"key":"git","surface":"git","cost":1800},{"key":"add","surface":"add","cost":1800},{"key":"docker","surface":"docker","cost":1800},{"key":"run","surface":"run","cost":1800},{"key":"redis","surface":"redis","cost":1800}],"ja_corrections":[]}"#;
        let ov = yaime_dict::OverlayDict::from_json_bytes(
            extra_en.as_bytes(),
            dict.header.pos_noun_general,
        )
        .unwrap();
        dict = dict.with_overlay(Some(std::sync::Arc::new(ov)));

        assert!(is_english_or_code_phrase("go test", &dict));
        assert!(is_english_or_code_phrase("go test ./...", &dict));
        assert!(is_english_or_code_phrase("vi main.rs", &dict));
        assert!(is_english_or_code_phrase("ip addr", &dict));
        assert!(is_english_or_code_phrase("git add .", &dict));
        assert!(is_english_or_code_phrase("docker run redis:7", &dict));
        assert!(is_english_or_code_phrase("I am a developer", &dict));
        assert!(!is_english_or_code_phrase("kyou ha ii tenki", &dict));
        assert!(!is_english_or_code_phrase("kore ha kore de ii", &dict));
    }

    #[test]
    fn test_code_safe_ascii_first_synthetic() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_PROPER_CASED, POS_CLASS_CONTENT, POS_CLASS_PARTICLE, POS_CLASS_SAHEN_SURU};

        let pos_size = 7u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
            POS_CLASS_SUFFIX,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 4,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![600i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 300);
            set_conn(p, 0, 300);
        }
        set_conn(1, 5, 150);
        set_conn(2, 5, 150);
        set_conn(5, 1, 200);
        set_conn(5, 2, 200);

        let ja_entries = vec![
            RawJaEntry { reading: "この".into(), lid: 1, rid: 1, cost: 2000, surface: "この".into() },
            RawJaEntry { reading: "ばぐ".into(), lid: 1, rid: 1, cost: 2400, surface: "バグ".into() },
            RawJaEntry { reading: "を".into(), lid: 5, rid: 5, cost: 1000, surface: "を".into() },
            RawJaEntry { reading: "なおして".into(), lid: 1, rid: 1, cost: 2200, surface: "直して".into() },
            RawJaEntry { reading: "で".into(), lid: 5, rid: 5, cost: 1000, surface: "で".into() },
            RawJaEntry { reading: "つかう".into(), lid: 1, rid: 1, cost: 2000, surface: "使う".into() },
            RawJaEntry { reading: "よんで".into(), lid: 1, rid: 1, cost: 2200, surface: "読んで".into() },
            RawJaEntry { reading: "えらー".into(), lid: 1, rid: 1, cost: 2400, surface: "エラー".into() },
            RawJaEntry { reading: "が".into(), lid: 5, rid: 5, cost: 1000, surface: "が".into() },
            RawJaEntry { reading: "おきました".into(), lid: 1, rid: 1, cost: 2400, surface: "起きました".into() },
            RawJaEntry { reading: "まけ".into(), lid: 1, rid: 1, cost: 1600, surface: "負け".into() },
            RawJaEntry { reading: "ので".into(), lid: 5, rid: 5, cost: 1800, surface: "ので".into() },
            RawJaEntry { reading: "かね".into(), lid: 1, rid: 1, cost: 2200, surface: "金".into() },
        ];
        let en_entries = vec![
            RawEnEntry { key: "make".into(), surface: "make".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "node".into(), surface: "node".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "code".into(), surface: "code".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "install".into(), surface: "install".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "return".into(), surface: "return".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "claude".into(), surface: "Claude".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "claudecode".into(), surface: "Claude Code".into(), base_cost: 1800, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "cursor".into(), surface: "Cursor".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "docker".into(), surface: "Docker".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "vec".into(), surface: "Vec".into(), base_cost: 1900, flags: EN_FLAG_PROPER_CASED | EN_FLAG_DEV_GLOSSARY },
        ];
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            en_entries,
        )
        .expect("build code-safe synthetic dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");
        let store = UserStore::new();

        let run = |raw: &str, left: &str, right: &str, code_safe: bool, ascii_first: bool| {
            let opts = ConvertOptions {
                flush_trailing_n: true,
                apply_right_boundary: false,
                is_code_safe: code_safe,
                code_safe_ascii_first: ascii_first,
                typo_correction: !code_safe,
                surrounding: SurroundingContext {
                    left: if left.is_empty() { None } else { Some(left.to_string()) },
                    right: if right.is_empty() { None } else { Some(right.to_string()) },
                },
                field_context_left: Some(left.to_string()),
                field_context_right: Some(right.to_string()),
                ..Default::default()
            };
            convert_nbest(raw, &dict, &store, &opts, 5, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default()
        };

        // Code & CLI stay literal ASCII (including proper-cased dict words like docker/vec)
        assert_eq!(run("cd ..", "", "", true, true), "cd ..");
        assert_eq!(run("mv a b", "", "", true, true), "mv a b");
        assert_eq!(run("return ok", "", "", true, true), "return ok");
        assert_eq!(run("for i in items", "", "", true, true), "for i in items");
        assert_eq!(run("let mut items = vec![]", "", "", true, true), "let mut items = vec![]");
        assert_eq!(run("docker compose up -d", "", "", true, true), "docker compose up -d");
        assert_eq!(run("fn main()", "", "", true, true), "fn main()");
        assert_eq!(run("endif", "", "", true, true), "endif");
        assert_eq!(run("uikit", "", "", true, true), "uikit");
        assert_eq!(run("poc", "", "", true, true), "poc");
        assert_eq!(run("make", "", "", true, true), "make");
        assert_eq!(run("node", "", "", true, true), "node");

        // Comment & string regions convert Japanese normally
        assert_eq!(run("konobaguwonaosite", "// ", "", true, true), "このバグを直して");
        assert_eq!(run("era-gaokimasita", "const msg = \"", "\"", true, true), "エラーが起きました");
        assert_eq!(run("make", "// ", "", true, true), "負け");

        // Immediate left ending in CJK converts Japanese normally
        assert_eq!(run("naosite", "このバグを", "", true, true), "直して");

        // Intentional Japanese terminal AI agent prompts convert even in Code region
        assert_eq!(run("konobaguwonaosite", "", "", true, true), "このバグを直して");
        assert_eq!(run("claudecodede/planwotsukau", "", "", true, true), "Claude Code で /plan を使う");
        assert_eq!(run("Claude Codede@src/main.rswoyonde", "", "", true, true), "Claude Code で @src/main.rs を読んで");
        assert_eq!(run("Cursorde$skillwotsukau", "", "", true, true), "Cursor で $skill を使う");

        // Disabled code_safe_ascii_first falls back to legacy is_code_safe behavior
        assert_eq!(run("make", "", "", true, false), "負け");

        // Candidate list still exposes Japanese alternatives behind ASCII #1 when Space is pressed
        let make_opts = ConvertOptions {
            flush_trailing_n: true,
            is_code_safe: true,
            code_safe_ascii_first: true,
            typo_correction: false,
            ..Default::default()
        };
        let cands = candidates_for_clause("make", &dict, &store, &make_opts, &SurroundingContext::default());
        let surfaces: Vec<&str> = cands.iter().map(|c| c.surface.as_str()).collect();
        assert_eq!(surfaces.first().copied(), Some("make"));
        assert!(surfaces.contains(&"負け"), "expected 負け fallback in {:?}", surfaces);
    }

    #[test]
    fn test_real_dict_cli_words_and_agent_prompts_in_code_safe() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let dict_path = root.join("build/yaime.dict");
        if !dict_path.exists() {
            return;
        }
        let mut dict = Dictionary::open(&dict_path).expect("open yaime.dict");
        let overlay_path = root.join("data/overlay_dict.json");
        if overlay_path.exists() {
            let ov_bytes = std::fs::read(&overlay_path).expect("read overlay_dict.json");
            let ov = yaime_dict::OverlayDict::from_json_bytes(&ov_bytes, dict.header.pos_noun_general)
                .expect("parse overlay_dict.json");
            dict = dict.with_overlay(Some(std::sync::Arc::new(ov)));
        }
        let store = UserStore::new();

        let run_cs = |raw: &str, left: &str, right: &str| {
            let opts = ConvertOptions {
                flush_trailing_n: true,
                apply_right_boundary: false,
                is_code_safe: true,
                code_safe_ascii_first: true,
                typo_correction: false,
                surrounding: SurroundingContext {
                    left: if left.is_empty() { None } else { Some(left.to_string()) },
                    right: if right.is_empty() { None } else { Some(right.to_string()) },
                },
                field_context_left: Some(left.to_string()),
                field_context_right: Some(right.to_string()),
                ..Default::default()
            };
            convert_nbest(raw, &dict, &store, &opts, 5, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default()
        };

        // Single-token CLI / code keywords stay verbatim lowercase ASCII
        for tok in [
            "cd", "for", "in", "make", "rm", "mv", "su", "ok", "fn", "ls", "git", "cargo", "run",
            "up", "nginx", "vim", "cat", "cut", "tar", "man", "done", "else", "case", "type",
            "var", "def", "end", "endif", "uikit", "poc", "sudo", "docker", "uv", "vec",
        ] {
            assert_eq!(run_cs(tok, "", ""), tok, "CLI/code token '{}' changed", tok);
        }

        // Additional multi-token CLI & code expressions stay verbatim ASCII
        for line in [
            "curl https://example.com",
            "cat /etc/hosts",
            "vim ~/.zshrc",
            "docker run -p 8080:80 nginx",
            "cargo run --bin yaime-cli",
            "echo $HOME",
            "ls *.rs",
        ] {
            assert_eq!(run_cs(line, "", ""), line, "CLI line '{}' changed", line);
        }

        // Terminal AI-agent Japanese prompts & comment/string regions convert cleanly
        assert_eq!(
            run_cs("brewdeinsuto-rusitaYAIMEgane", "", ""),
            "brew でインストールした YAIME がね"
        );
        assert_eq!(
            run_cs("konokansuuhakousokudesu", "// ", ""),
            "この関数は高速です"
        );
        assert_eq!(
            run_cs("era-gahasseisimasita", "const msg = \"", "\""),
            "エラーが発生しました"
        );
        assert_eq!(
            run_cs("konokansuuhakousokudesu", "/*\n * ", "\n */"),
            "この関数は高速です"
        );
        assert_eq!(
            run_cs("kokowohensyuu", "def foo():\n    \"\"\"\n    ", "\n    \"\"\""),
            "ここを編集"
        );
        assert_eq!(
            run_cs("naosite", "このバグを", ""),
            "直して"
        );

        // Non-code-safe mode remains completely unchanged on eval_corpus.tsv
        let eval_path = root.join("data/eval_corpus.tsv");
        if eval_path.exists() {
            let eval_tsv = std::fs::read_to_string(&eval_path).expect("read eval_corpus.tsv");
            let mut e_total = 0usize;
            let mut e_pass = 0usize;
            let mut e_fails = Vec::new();
            for line in eval_tsv.lines() {
                let line = line.trim_end_matches(&['\r', '\n'][..]);
                if line.trim().is_empty() || line.trim_start().starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 5 {
                    continue;
                }
                let opts = ConvertOptions {
                    flush_trailing_n: true,
                    apply_right_boundary: !cols[3].is_empty(),
                    is_code_safe: false,
                    surrounding: SurroundingContext {
                        left: if cols[2].is_empty() { None } else { Some(cols[2].to_string()) },
                        right: if cols[3].is_empty() { None } else { Some(cols[3].to_string()) },
                    },
                    field_context_left: if cols[2].is_empty() { None } else { Some(cols[2].to_string()) },
                    field_context_right: if cols[3].is_empty() { None } else { Some(cols[3].to_string()) },
                    ..Default::default()
                };
                let got = convert_nbest(cols[1], &dict, &store, &opts, 5, &[])
                    .into_iter()
                    .next()
                    .map(|p| p.surface)
                    .unwrap_or_default();
                e_total += 1;
                if got == cols[4] {
                    e_pass += 1;
                } else {
                    e_fails.push(format!("'{}' -> got='{}', expected='{}'", cols[1], got, cols[4]));
                }
            }
            assert_eq!(e_pass, e_total, "eval_corpus regression: {:?}", e_fails);
        }

        // Verify agent_notation.tsv (non-code-safe) and key agent prompts in code_safe=true
        let agent_path = root.join("data/agent_notation.tsv");
        if agent_path.exists() {
            let agent_tsv = std::fs::read_to_string(&agent_path).expect("read agent_notation.tsv");
            let mut a_total = 0usize;
            let mut a_pass = 0usize;
            let mut a_fails = Vec::new();
            for line in agent_tsv.lines() {
                let line = line.trim_end_matches(&['\r', '\n'][..]);
                if line.trim().is_empty() || line.trim_start().starts_with('#') {
                    continue;
                }
                let cols: Vec<&str> = line.split('\t').collect();
                if cols.len() < 5 {
                    continue;
                }
                let opts = ConvertOptions {
                    flush_trailing_n: true,
                    apply_right_boundary: !cols[3].is_empty(),
                    is_code_safe: false,
                    surrounding: SurroundingContext {
                        left: if cols[2].is_empty() { None } else { Some(cols[2].to_string()) },
                        right: if cols[3].is_empty() { None } else { Some(cols[3].to_string()) },
                    },
                    field_context_left: if cols[2].is_empty() { None } else { Some(cols[2].to_string()) },
                    field_context_right: if cols[3].is_empty() { None } else { Some(cols[3].to_string()) },
                    ..Default::default()
                };
                let got = convert_nbest(cols[1], &dict, &store, &opts, 5, &[])
                    .into_iter()
                    .next()
                    .map(|p| p.surface)
                    .unwrap_or_default();
                a_total += 1;
                if got == cols[4] {
                    a_pass += 1;
                } else {
                    a_fails.push(format!("[{}] '{}' -> got='{}', expected='{}'", cols[0], cols[1], got, cols[4]));
                }
            }
            assert_eq!(a_pass, a_total, "agent_notation regression: {:?}", a_fails);
        }

        // Verify live composing (flush_trailing_n=false) matches WYSIWYG on cs_cli/cs_code and key prompts
        let run_live = |raw: &str| {
            let opts = ConvertOptions {
                flush_trailing_n: false,
                apply_right_boundary: false,
                is_code_safe: true,
                code_safe_ascii_first: true,
                typo_correction: false,
                ..Default::default()
            };
            convert_nbest(raw, &dict, &store, &opts, 5, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default()
        };
        assert_eq!(run_live("cd .."), "cd ..");
        assert_eq!(run_live("let mut items = vec![]"), "let mut items = vec![]");
        assert_eq!(run_live("fn main()"), "fn main()");
        assert_eq!(run_live("endif"), "endif");
        assert_eq!(run_live("uikit"), "uikit");
        assert_eq!(run_live("poc"), "poc");
        assert_eq!(run_live("ma"), "ma");
        assert_eq!(run_live("su"), "su");
        assert_eq!(run_live("konobaguwonaosite"), "このバグを直して");
        assert_eq!(run_live("claudecodede/planwotsukau"), "Claude Code で /plan を使う");
        assert_eq!(run_live("Claude Codede@src/main.rswoyonde"), "Claude Code で @src/main.rs を読んで");
        assert_eq!(run_live("Cursorde$skillwotsukau"), "Cursor で $skill を使う");
    }

    #[test]
    fn test_real_dict_code_safe_eval_corpus() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let dict_path = root.join("build/yaime.dict");
        let corpus_path = root.join("data/code_safe_eval.tsv");
        if !dict_path.exists() || !corpus_path.exists() {
            return;
        }
        let mut dict = Dictionary::open(&dict_path).expect("open yaime.dict");
        let overlay_path = root.join("data/overlay_dict.json");
        if overlay_path.exists() {
            let ov_bytes = std::fs::read(&overlay_path).expect("read overlay_dict.json");
            let ov = yaime_dict::OverlayDict::from_json_bytes(&ov_bytes, dict.header.pos_noun_general)
                .expect("parse overlay_dict.json");
            dict = dict.with_overlay(Some(std::sync::Arc::new(ov)));
        }
        let store = UserStore::new();
        let tsv = std::fs::read_to_string(&corpus_path).expect("read code_safe_eval.tsv");

        let mut total = 0usize;
        let mut passed = 0usize;
        let mut failures = Vec::new();
        for line in tsv.lines() {
            let line = line.trim_end_matches(&['\r', '\n'][..]);
            if line.trim().is_empty() || line.trim_start().starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = line.split('\t').collect();
            assert!(cols.len() >= 5, "invalid code_safe_eval row: {}", line);
            let cat = cols[0];
            let input = cols[1];
            let left_ctx = cols[2];
            let right_ctx = cols[3];
            let expected = cols[4];

            let opts = ConvertOptions {
                flush_trailing_n: true,
                apply_right_boundary: false,
                is_code_safe: true,
                code_safe_ascii_first: true,
                typo_correction: false,
                surrounding: SurroundingContext {
                    left: if left_ctx.is_empty() { None } else { Some(left_ctx.to_string()) },
                    right: if right_ctx.is_empty() { None } else { Some(right_ctx.to_string()) },
                },
                field_context_left: Some(left_ctx.to_string()),
                field_context_right: Some(right_ctx.to_string()),
                ..Default::default()
            };
            let got = convert_nbest(input, &dict, &store, &opts, 5, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default();
            total += 1;
            if got == expected {
                passed += 1;
            } else {
                failures.push(format!("[{}] '{}' (left='{}') -> got='{}', expected='{}'", cat, input, left_ctx, got, expected));
            }
        }
        assert_eq!(total, 45, "expected 45 cases in code_safe_eval.tsv");
        assert!(
            passed >= 44,
            "code_safe_eval scored {}/{}:\n{}",
            passed,
            total,
            failures.join("\n")
        );
        // Verify we also report exact failures if < 45
        assert_eq!(
            passed,
            total,
            "code_safe_eval failures ({}/{}):\n{}",
            passed,
            total,
            failures.join("\n")
        );
    }

    #[test]
    fn test_step2_to_5_lattice_guards_and_phrases() {
        assert!(!is_safe_short_symspell_match("kubectx", "kubectl"));
        assert!(is_safe_short_symspell_match("typscript", "typescript"));

        let mut dict = test_dict();
        let ov_json = r#"{
            "schema_version": 1,
            "version": "test-step5",
            "ja_entries": [
                {"reading": "かり", "surface": "仮", "cost": 2200}
            ],
            "en_entries": [
                {"key": "claudecode", "surface": "Claude Code", "cost": 1900, "dev_glossary": true, "proper_cased": true},
                {"key": "am", "surface": "am", "cost": 1800},
                {"key": "main", "surface": "main", "cost": 1800},
                {"key": "be", "surface": "be", "cost": 1800},
                {"key": "to", "surface": "to", "cost": 1800}
            ],
            "ja_corrections": []
        }"#;
        let ov = yaime_dict::OverlayDict::from_json_bytes(
            ov_json.as_bytes(),
            dict.header.pos_noun_general,
        )
        .unwrap();
        dict = dict.with_overlay(Some(std::sync::Arc::new(ov)));

        let sym = dict.symspell_lookup("claudcode", 2);
        assert!(
            sym.iter().any(|e| e.surface == "Claude Code"),
            "overlay 1-char omission should resolve claudcode -> Claude Code: {:?}",
            sym
        );

        assert!(is_english_or_code_phrase("I am", &dict));
        assert!(is_english_or_code_phrase("to be", &dict));
        assert!(is_english_or_code_phrase("fn main()", &dict));
        assert!(is_english_or_code_phrase("a && b", &dict));

        assert_eq!(conv(&dict, "(kari)"), "（仮）");
        assert_eq!(conv(&dict, "cd .."), "cd ..");
    }

    #[test]
    fn test_wave2_typos_casing_acronyms_and_help_guard() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let dict_path = root.join("build/yaime.dict");
        if !dict_path.exists() {
            return;
        }
        let mut dict = Dictionary::open(&dict_path).expect("open yaime.dict");
        let overlay_path = root.join("data/overlay_dict.json");
        if overlay_path.exists() {
            let ov_bytes = std::fs::read(&overlay_path).expect("read overlay_dict.json");
            let ov = yaime_dict::OverlayDict::from_json_bytes(
                &ov_bytes,
                dict.header.pos_noun_general,
            )
            .expect("parse overlay_dict.json");
            dict = dict.with_overlay(Some(std::sync::Arc::new(ov)));
        }
        let store = UserStore::new();
        let convert = |raw: &str| {
            let opts = ConvertOptions {
                flush_trailing_n: true,
                apply_right_boundary: false,
                ..Default::default()
            };
            convert_nbest(raw, &dict, &store, &opts, 5, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default()
        };
        assert_eq!(convert("konnitiwa"), "こんにちは");
        assert_eq!(convert("notoinnimatomeru"), "Notion にまとめる");
        assert_eq!(convert("zasiwoyomu"), "雑誌を読む");
        assert_eq!(convert("Unixkei"), "Unix 系");
        assert_eq!(convert("tsukuttadb"), "作った DB");
        assert_eq!(convert("help"), "help");
    }

    #[test]
    fn test_exp_a_kana_english_candidates_default_off_and_top1_invariant() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let dict_path = root.join("build/yaime.dict");
        if !dict_path.exists() {
            return;
        }
        let dict = Dictionary::open(&dict_path).expect("open yaime.dict");
        let store = UserStore::new();
        let opts_off = ConvertOptions {
            flush_trailing_n: true,
            ..Default::default()
        };
        let opts_on = ConvertOptions {
            flush_trailing_n: true,
            kana_english_candidates: true,
            ..Default::default()
        };
        let surrounding = SurroundingContext::default();
        let cands_off = candidates_for_clause("kyasshu", &dict, &store, &opts_off, &surrounding);
        let cands_on = candidates_for_clause("kyasshu", &dict, &store, &opts_on, &surrounding);
        assert!(!cands_off.is_empty());
        assert_eq!(cands_off[0].surface, "キャッシュ");
        assert_eq!(cands_on[0].surface, cands_off[0].surface);
        assert!(
            !cands_off.iter().any(|c| c.surface == "cache" && c.source == "英語スペル"),
            "default OFF must not append English spelling candidate"
        );
        let en_idx = cands_on
            .iter()
            .position(|c| c.surface == "cache" && c.source == "英語スペル" && !c.is_learnable);
        assert!(
            matches!(en_idx, Some(i) if i >= 1),
            "ON must append cache at rank >= 1 without changing top-1: {:?}",
            cands_on.iter().map(|c| (&c.surface, &c.source)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_choonpu_katakana_fallback_does_not_swallow_known_loanword_before_to_mo() {
        use yaime_dict::builder::{build_dict_from_parts, RawJaEntry, SpecialPosIds};
        use yaime_dict::{POS_CLASS_CONTENT, POS_CLASS_PARTICLE, POS_CLASS_SAHEN_SURU};

        // 0: BOS/EOS, 1: Noun/Content, 2: Sahen, 3: Particle
        let pos_size = 4u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 1,
            noun_number: 1,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![400i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 200);
            set_conn(p, 0, 200);
        }
        set_conn(1, 3, 120);
        set_conn(2, 3, 120);
        set_conn(3, 1, 150);
        set_conn(3, 2, 150);

        let ja_entries = vec![
            RawJaEntry { reading: "きぞん".into(), lid: 1, rid: 1, cost: 2800, surface: "既存".into() },
            RawJaEntry { reading: "の".into(), lid: 3, rid: 3, cost: 1200, surface: "の".into() },
            RawJaEntry { reading: "さーびす".into(), lid: 1, rid: 1, cost: 2200, surface: "サービス".into() },
            RawJaEntry { reading: "さーばー".into(), lid: 1, rid: 1, cost: 2300, surface: "サーバー".into() },
            RawJaEntry { reading: "と".into(), lid: 3, rid: 3, cost: 1200, surface: "と".into() },
            RawJaEntry { reading: "ようりょう".into(), lid: 1, rid: 1, cost: 2600, surface: "容量".into() },
            RawJaEntry { reading: "を".into(), lid: 3, rid: 3, cost: 1200, surface: "を".into() },
            RawJaEntry { reading: "ひかく".into(), lid: 2, rid: 2, cost: 2400, surface: "比較".into() },
            RawJaEntry { reading: "します".into(), lid: 1, rid: 1, cost: 2000, surface: "します".into() },
            RawJaEntry { reading: "あっぷでーと".into(), lid: 1, rid: 1, cost: 2500, surface: "アップデート".into() },
        ];
        let (bytes, _stats) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            Vec::new(),
        )
        .expect("build choonpu guard test dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");

        let guarded = |s: &str| {
            has_known_ja_choonpu_prefix(s, &dict)
                || has_known_ja_choonpu_after_leading_particle(s, &dict)
        };
        assert!(guarded("きぞんのさーびすとよう"));
        assert!(guarded("きぞんおさーびすとよう"));
        assert!(guarded("ぞんおさーばーとよりょう"));
        assert!(guarded("さーびすとよう"));
        assert!(!guarded("りふれっとー"));
        assert!(!guarded("くーばねてぃす"));
        assert!(!guarded("すーぱーばいざー"));
        assert!(!guarded("こんふぃぐれーしょん"));
        assert!(!guarded("あっぷでーと"));

        let store = UserStore::new();
        let opts = ConvertOptions {
            flush_trailing_n: true,
            apply_right_boundary: false,
            ..Default::default()
        };
        for raw in [
            "kizonnnosa-bisutoyouryouwohikakusimasu",
            "kizonnosa-bisutoyouryouwohikakusimasu",
        ] {
            let got = convert_nbest(raw, &dict, &store, &opts, 5, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default();
            assert_eq!(got, "既存のサービスと容量を比較します", "raw={raw}");
        }
    }

    #[test]
    fn test_clean_romaji_ja_not_hijacked_by_en_compound_or_post_choonpu_en() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{
            EN_FLAG_COMMON_TIER35, POS_CLASS_CONTENT, POS_CLASS_PARTICLE, POS_CLASS_SAHEN_SURU,
        };

        // 0: BOS/EOS, 1: Noun/Content, 2: Sahen, 3: Particle
        let pos_size = 4u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 1,
            noun_number: 1,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![400i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 200);
            set_conn(p, 0, 200);
        }
        set_conn(1, 3, 120);
        set_conn(2, 3, 120);
        set_conn(3, 1, 150);
        set_conn(1, 1, 180);

        let ja_entries = vec![
            RawJaEntry { reading: "もでる".into(), lid: 1, rid: 1, cost: 2400, surface: "モデル".into() },
            RawJaEntry { reading: "だんかい".into(), lid: 1, rid: 1, cost: 2500, surface: "段階".into() },
            RawJaEntry { reading: "で".into(), lid: 3, rid: 3, cost: 1100, surface: "で".into() },
            RawJaEntry { reading: "した".into(), lid: 1, rid: 1, cost: 1800, surface: "した".into() },
            RawJaEntry { reading: "わけ".into(), lid: 1, rid: 1, cost: 2200, surface: "わけ".into() },
            RawJaEntry { reading: "つーる".into(), lid: 1, rid: 1, cost: 2300, surface: "ツール".into() },
        ];
        let en_entries = vec![
            RawEnEntry { key: "mode".into(), surface: "mode".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "rude".into(), surface: "rude".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "dank".into(), surface: "dank".into(), base_cost: 1200, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "aide".into(), surface: "aide".into(), base_cost: 1200, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "sita".into(), surface: "sita".into(), base_cost: 1200, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "wake".into(), surface: "wake".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "key".into(), surface: "key".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "map".into(), surface: "map".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "work".into(), surface: "work".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "tree".into(), surface: "tree".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "go".into(), surface: "go".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "routine".into(), surface: "routine".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "cargo".into(), surface: "cargo".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "nextest".into(), surface: "nextest".into(), base_cost: 900, flags: EN_FLAG_COMMON_TIER35 },
        ];
        let (bytes, _stats) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            en_entries,
        )
        .expect("build en intrusion guard test dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");
        let store = UserStore::new();
        let opts = ConvertOptions {
            flush_trailing_n: true,
            apply_right_boundary: false,
            ..Default::default()
        };
        let conv = |raw: &str| {
            convert_nbest(raw, &dict, &store, &opts, 5, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default()
        };

        assert_eq!(conv("moderude"), "モデルで");
        assert_eq!(conv("dankaide"), "段階で");
        assert_eq!(conv("sitawake"), "したわけ");
        assert_eq!(conv("tu-rude"), "ツールで");
        assert_eq!(conv("keymap"), "keymap");
        assert_eq!(conv("worktree"), "worktree");
        assert_eq!(conv("goroutine"), "goroutine");
        assert_eq!(conv("cargo-nextest"), "cargo-nextest");
    }

    #[test]
    fn test_left_en_phrase_and_katakana_hyphen_do_not_trap_japanese() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{
            EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_UPPER_ONLY, POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE, POS_CLASS_SAHEN_SURU,
        };

        assert!(left_ends_with_en_phrase("he said "));
        assert!(left_ends_with_en_phrase("what do you "));
        assert!(left_ends_with_en_phrase("今日は。he said "));
        assert!(left_ends_with_en_phrase("Hello world "));
        assert!(left_ends_with_en_phrase("The API is "));

        assert!(!left_ends_with_en_phrase("Decisions API "));
        assert!(!left_ends_with_en_phrase("Claude Code "));
        assert!(!left_ends_with_en_phrase("GitHub Actions "));
        assert!(!left_ends_with_en_phrase("App Router "));
        assert!(!left_ends_with_en_phrase("Gemini Decisions API "));
        assert!(!left_ends_with_en_phrase("今日は Decisions API "));
        assert!(!left_ends_with_en_phrase("Gemini に Decisions API "));
        assert!(!left_ends_with_en_phrase("今日は hello world "));

        let pos_size = 5u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 1,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![400i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 200);
            set_conn(p, 0, 200);
        }
        set_conn(1, 4, 120);
        set_conn(2, 4, 120);
        set_conn(4, 1, 150);

        let ja_entries = vec![
            RawJaEntry { reading: "きょう".into(), lid: 1, rid: 1, cost: 2000, surface: "今日".into() },
            RawJaEntry { reading: "は".into(), lid: 4, rid: 4, cost: 1100, surface: "は".into() },
            RawJaEntry { reading: "を".into(), lid: 4, rid: 4, cost: 1100, surface: "を".into() },
            RawJaEntry { reading: "つかう".into(), lid: 1, rid: 1, cost: 2200, surface: "使う".into() },
            RawJaEntry { reading: "の".into(), lid: 4, rid: 4, cost: 1100, surface: "の".into() },
            RawJaEntry { reading: "こーど".into(), lid: 1, rid: 1, cost: 2100, surface: "コード".into() },
            RawJaEntry { reading: "もーど".into(), lid: 1, rid: 1, cost: 2100, surface: "モード".into() },
            RawJaEntry { reading: "すぺーす".into(), lid: 1, rid: 1, cost: 2100, surface: "スペース".into() },
        ];
        let en_entries = vec![
            RawEnEntry { key: "decisions".into(), surface: "Decisions".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "api".into(), surface: "API".into(), base_cost: 1800, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "hello".into(), surface: "hello".into(), base_cost: 1800, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "world".into(), surface: "world".into(), base_cost: 1800, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "yes".into(), surface: "yes".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "git".into(), surface: "git".into(), base_cost: 1800, flags: EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "commit".into(), surface: "commit".into(), base_cost: 1800, flags: EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "react".into(), surface: "React".into(), base_cost: 1800, flags: EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "dom".into(), surface: "dom".into(), base_cost: 2200, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "ko".into(), surface: "KO".into(), base_cost: 2200, flags: EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "mo".into(), surface: "MO".into(), base_cost: 2200, flags: EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "app".into(), surface: "app".into(), base_cost: 1800, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "run".into(), surface: "run".into(), base_cost: 1800, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "developer".into(), surface: "developer".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
        ];
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            en_entries,
        )
        .expect("build en phrase guard dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");
        let store = UserStore::new();
        let conv_ctx = |left: &str, raw: &str| {
            let opts = ConvertOptions {
                flush_trailing_n: false,
                apply_right_boundary: false,
                surrounding: SurroundingContext {
                    left: Some(left.to_string()),
                    right: None,
                },
                ..Default::default()
            };
            convert_nbest(raw, &dict, &store, &opts, 3, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default()
        };

        assert_eq!(conv_ctx("Decisions API ", "kyouha"), "今日は");
        assert_eq!(conv_ctx("Decisions API ", "wotsukau"), "を使う");
        assert_eq!(conv_ctx("he said ", "kyouha"), "今日は");
        assert_eq!(conv_ctx("he said ", "wotsukau"), "を使う");
        assert_eq!(conv_ctx("he said ", "no"), "no");
        assert_eq!(conv_ctx("he said ", "yes"), "yes");
        assert_eq!(conv_ctx("he said ", "yes."), "yes.");
        assert_eq!(conv_ctx("he said ", "kyouha."), "今日は。");

        assert!(!is_english_or_code_phrase("Decisions API ko-do", &dict));
        assert!(!is_english_or_code_phrase("Decisions API mo-do", &dict));
        assert!(!is_english_or_code_phrase("Decisions API supe-su", &dict));
        assert!(!is_english_or_code_phrase("Decisions API kyouh", &dict));
        assert!(is_english_or_code_phrase("git commit -m", &dict));
        assert!(is_english_or_code_phrase("hello world", &dict));
        assert!(is_english_or_code_phrase("I am a developer", &dict));
        assert!(!is_english_or_code_phrase("to-do", &dict));
        assert!(is_english_or_code_phrase("hello to-do", &dict));
        assert!(is_english_or_code_phrase("hello go-to", &dict));
        assert!(is_english_or_code_phrase("hello in-app", &dict));
        assert!(is_english_or_code_phrase("hello re-run", &dict));
        assert!(is_english_or_code_phrase("hello react-dom", &dict));
    }

    #[test]
    fn test_uppercase_single_letter_and_dev_word_casing_preserved() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{
            EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_PROPER_CASED, EN_FLAG_UPPER_ONLY,
            POS_CLASS_CONTENT, POS_CLASS_PARTICLE, POS_CLASS_SAHEN_SURU,
        };

        let pos_size = 5u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 1,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![400i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 200);
            set_conn(p, 0, 200);
        }
        set_conn(1, 4, 120);
        set_conn(2, 4, 120);
        set_conn(4, 1, 150);

        let ja_entries = vec![
            RawJaEntry { reading: "あ".into(), lid: 1, rid: 1, cost: 2200, surface: "あ".into() },
            RawJaEntry { reading: "え".into(), lid: 1, rid: 1, cost: 2200, surface: "得".into() },
            RawJaEntry { reading: "お".into(), lid: 1, rid: 1, cost: 2200, surface: "お".into() },
            RawJaEntry { reading: "う".into(), lid: 1, rid: 1, cost: 2200, surface: "う".into() },
            RawJaEntry { reading: "を".into(), lid: 4, rid: 4, cost: 1100, surface: "を".into() },
        ];
        let en_entries = vec![
            RawEnEntry { key: "a".into(), surface: "a".into(), base_cost: 2000, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "test".into(), surface: "test".into(), base_cost: 1800, flags: EN_FLAG_COMMON_TIER35 | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "config".into(), surface: "config".into(), base_cost: 1800, flags: EN_FLAG_COMMON_TIER35 | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "option".into(), surface: "option".into(), base_cost: 1800, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "to".into(), surface: "to".into(), base_cost: 1900, flags: EN_FLAG_COMMON_TIER35 },
            RawEnEntry { key: "github".into(), surface: "GitHub".into(), base_cost: 1800, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_PROPER_CASED },
            RawEnEntry { key: "api".into(), surface: "API".into(), base_cost: 1800, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
        ];
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            en_entries,
        )
        .expect("build uppercase test dict");
        let dict = Dictionary::from_bytes(bytes).expect("open dict");
        let store = UserStore::new();
        let conv = |raw: &str| {
            let opts = ConvertOptions {
                flush_trailing_n: false,
                apply_right_boundary: false,
                ..Default::default()
            };
            convert_nbest(raw, &dict, &store, &opts, 3, &[])
                .into_iter()
                .next()
                .map(|p| p.surface)
                .unwrap_or_default()
        };

        assert_eq!(conv("A"), "A");
        assert_eq!(conv("E"), "E");
        assert_eq!(conv("O"), "O");
        assert_eq!(conv("U"), "U");
        assert_eq!(conv("a"), "あ");
        assert_eq!(conv("Test"), "Test");
        assert_eq!(conv("TEST"), "TEST");
        assert_eq!(conv("Config"), "Config");
        assert_eq!(conv("A to B"), "A to B");
        assert_eq!(conv("Option E"), "Option E");
        assert_eq!(conv("Github"), "GitHub");
        assert_eq!(conv("Api"), "API");
    }

    #[test]
    fn test_lattice_deterministic_fnv_across_threads_and_runs() {
        use yaime_dict::builder::{build_dict_from_parts, RawEnEntry, RawJaEntry, SpecialPosIds};
        use yaime_dict::{
            EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_UPPER_ONLY, POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE, POS_CLASS_SAHEN_SURU,
        };

        let pos_size = 5u32;
        let pos_classes = vec![
            POS_CLASS_OTHER,
            POS_CLASS_CONTENT,
            POS_CLASS_SAHEN_SURU,
            POS_CLASS_CONTENT,
            POS_CLASS_PARTICLE,
        ];
        let special = SpecialPosIds {
            bos_eos: 0,
            noun_general: 1,
            noun_sahen: 2,
            noun_proper: 3,
            noun_number: 1,
            punct_open: 0,
            punct_close: 0,
            punct_period: 0,
            punct_comma: 0,
        };
        let mut conn = vec![400i16; (pos_size * pos_size) as usize];
        let mut set_conn = |l: u16, r: u16, c: i16| {
            conn[(l as usize) * (pos_size as usize) + (r as usize)] = c;
        };
        for p in 0..pos_size as u16 {
            set_conn(0, p, 200);
            set_conn(p, 0, 200);
        }
        set_conn(1, 4, 120);
        set_conn(2, 4, 120);
        set_conn(4, 1, 150);

        let ja_entries = vec![
            RawJaEntry { reading: "きょう".into(), lid: 1, rid: 1, cost: 2000, surface: "今日".into() },
            RawJaEntry { reading: "は".into(), lid: 4, rid: 4, cost: 1100, surface: "は".into() },
            RawJaEntry { reading: "いい".into(), lid: 1, rid: 1, cost: 2000, surface: "いい".into() },
            RawJaEntry { reading: "てんき".into(), lid: 1, rid: 1, cost: 2100, surface: "天気".into() },
            RawJaEntry { reading: "です".into(), lid: 4, rid: 4, cost: 1200, surface: "です".into() },
            RawJaEntry { reading: "もでる".into(), lid: 1, rid: 1, cost: 2100, surface: "モデル".into() },
            RawJaEntry { reading: "の".into(), lid: 4, rid: 4, cost: 1100, surface: "の".into() },
            RawJaEntry { reading: "しよう".into(), lid: 1, rid: 1, cost: 2200, surface: "仕様".into() },
            RawJaEntry { reading: "しよう".into(), lid: 1, rid: 1, cost: 2250, surface: "使用".into() },
            RawJaEntry { reading: "と".into(), lid: 4, rid: 4, cost: 1100, surface: "と".into() },
            RawJaEntry { reading: "ちがい".into(), lid: 1, rid: 1, cost: 2100, surface: "違い".into() },
            RawJaEntry { reading: "こうせい".into(), lid: 2, rid: 2, cost: 2100, surface: "校正".into() },
            RawJaEntry { reading: "こうせい".into(), lid: 2, rid: 2, cost: 2120, surface: "構成".into() },
            RawJaEntry { reading: "する".into(), lid: 4, rid: 4, cost: 1200, surface: "する".into() },
        ];
        let en_entries = vec![
            RawEnEntry { key: "api".into(), surface: "API".into(), base_cost: 1800, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
            RawEnEntry { key: "unity".into(), surface: "Unity".into(), base_cost: 1800, flags: EN_FLAG_COMMON_TIER35 | EN_FLAG_DEV_GLOSSARY },
            RawEnEntry { key: "ue".into(), surface: "UE".into(), base_cost: 1800, flags: EN_FLAG_DEV_GLOSSARY | EN_FLAG_UPPER_ONLY },
        ];
        let (bytes, _) = build_dict_from_parts(
            pos_size,
            special,
            &pos_classes,
            &conn,
            ja_entries,
            Vec::new(),
            en_entries,
        )
        .expect("build determinism test dict");
        let dict = Arc::new(Dictionary::from_bytes(bytes).expect("open dict"));

        let inputs = [
            "きょうはいいてんきです",
            "3Dもでる",
            "APIのしよう",
            "UE5とUnity6のちがいは?",
            "こうせいする",
        ];

        let run_and_hash = move |d: &Dictionary| -> u64 {
            let store = UserStore::new();
            let opts = ConvertOptions {
                flush_trailing_n: true,
                apply_right_boundary: false,
                ..Default::default()
            };
            let mut h: u64 = 0xcbf29ce484222325;
            for input in inputs {
                let cands = convert_nbest(input, d, &store, &opts, 5, &[]);
                assert!(!cands.is_empty(), "empty lattice result for {input}");
                for cand in cands {
                    for &b in cand.surface.as_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                    for &b in &cand.total_cost.to_le_bytes() {
                        h ^= b as u64;
                        h = h.wrapping_mul(0x100000001b3);
                    }
                }
            }
            h
        };

        let baseline = run_and_hash(&dict);
        for run in 0..4 {
            assert_eq!(run_and_hash(&dict), baseline, "single-thread drift on run {run}");
        }

        let mut handles = Vec::new();
        for _ in 0..4 {
            let d = Arc::clone(&dict);
            handles.push(std::thread::spawn(move || {
                (0..4).map(|_| run_and_hash(&d)).collect::<Vec<_>>()
            }));
        }
        for (tid, handle) in handles.into_iter().enumerate() {
            for (run, h) in handle.join().expect("thread join").into_iter().enumerate() {
                assert_eq!(h, baseline, "thread {tid} run {run} hash mismatch");
            }
        }
    }
}
