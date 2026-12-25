use yaime_dict::Dictionary;
use yaime_spacing::SpanKind;

#[inline]
pub(crate) fn is_explicit_title_all_caps(
    raw_slice: &str,
    entry_surface: &str,
    is_upper_only: bool,
    is_dev_glossary: bool,
) -> bool {
    raw_slice.len() >= 4
        && raw_slice.as_bytes()[0].is_ascii_uppercase()
        && raw_slice.bytes().skip(1).any(|b| b.is_ascii_lowercase())
        && entry_surface.bytes().all(|b| !b.is_ascii_lowercase())
        && (is_upper_only || !is_dev_glossary)
}

#[derive(Debug, Clone)]
pub struct TokenSpan {
    pub start: usize,
    pub end: usize,
    pub surface: String,
    pub kind: SpanKind,
    pub cost: i32,
    pub lid: u16,
    pub rid: u16,
}

const KNOWN_LOWER_UNITS: &[&str] = &[
    "ms", "us", "ns", "px", "em", "rem", "vh", "vw", "pt", "pc", "kb", "mb", "gb", "tb", "pb",
    "kib", "mib", "gib", "hz", "khz", "mhz", "ghz", "fps", "bps", "kbps", "mbps", "gbps", "kg",
    "mg", "km", "cm", "mm", "ml", "dl", "dcg", "ldk", "sldk", "dk", "dpi", "ppi", "rpm", "bpm",
    "db",
];

#[derive(Debug, Clone, Copy)]
pub struct SpanScanOptions {
    pub agent_notation: bool,
    pub at_field_start: bool,
    pub is_code_safe: bool,
}

impl Default for SpanScanOptions {
    fn default() -> Self {
        Self {
            agent_notation: true,
            at_field_start: false,
            is_code_safe: false,
        }
    }
}

pub fn scan_code_and_number_spans(raw: &str, dict: &Dictionary) -> Vec<TokenSpan> {
    scan_code_and_number_spans_with_opts(raw, dict, SpanScanOptions::default())
}

pub fn scan_code_and_number_spans_with_opts(
    raw: &str,
    dict: &Dictionary,
    opts: SpanScanOptions,
) -> Vec<TokenSpan> {
    let out = scan_code_and_number_spans_inner(raw, dict, opts);
    let _ = dict.header.pos_noun_proper;
    out
}

fn canonical_dotted_surface(raw_sub: &str, dict: &Dictionary) -> String {
    if raw_sub.contains('.') && !raw_sub.bytes().any(|b| b.is_ascii_uppercase()) {
        if let Some(entry) = dict.lookup_en_exact(&raw_sub.to_ascii_lowercase()) {
            if entry.is_proper_cased() && entry.key.contains('.') {
                return entry.surface;
            }
        }
    }
    raw_sub.to_string()
}

fn scan_code_and_number_spans_inner(
    raw: &str,
    dict: &Dictionary,
    opts: SpanScanOptions,
) -> Vec<TokenSpan> {
    let mut out = Vec::new();
    let bytes = raw.as_bytes();
    let h = &dict.header;

    // Split by spaces into whitespace-delimited chunks
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b' ' {
            i += 1;
            continue;
        }
        let chunk_start = i;
        while i < bytes.len() && bytes[i] != b' ' {
            i += 1;
        }
        let chunk_end = i;
        let chunk = &raw[chunk_start..chunk_end];

        // 1. Whole-chunk URL / path / CLI flag / snake_case / scope / arrow / domain / operator / email / @path
        if is_whole_code_chunk(chunk, dict) {
            out.push(TokenSpan {
                start: chunk_start,
                end: chunk_end,
                surface: canonical_dotted_surface(chunk, dict),
                kind: SpanKind::EnCode,
                cost: 1550,
                lid: h.pos_noun_sahen,
                rid: h.pos_noun_sahen,
            });
            continue;
        }

        // 1a. Paths/URLs/emails/@path/CLI-flags that have a Japanese particle or verb tail attached without space
        scan_path_url_email_with_tail(raw, chunk_start, chunk_end, dict, opts, &mut out);

        // 1a-ext. AI agent `/command` candidate spans (gated by `opts.agent_notation`)
        if opts.agent_notation {
            scan_agent_slash_commands(raw, chunk_start, chunk_end, dict, opts, &mut out);
        }

        // 1b. Embedded domain / domain+path / version / IP / filename / method-call spans
        scan_embedded_domains(raw, chunk_start, chunk_end, dict, &mut out);

        // 1c. Hyphenated English / kebab-case tokens (never triggers on katakana chōonpu)
        scan_hyphenated_en_spans(raw, chunk_start, chunk_end, dict, &mut out);

        // 1d. Space-less CLI subcommands & multi-word tech phrases with optional JA tail
        scan_spaceless_cli_and_compound_spans(raw, chunk_start, chunk_end, dict, &mut out);

        // 2. Scan inside chunk for numbers, number+units, camelCase, PascalCase, ALL_CAPS, symbols
        let mut p = chunk_start;
        while p < chunk_end {
            let b = bytes[p];
            if !b.is_ascii() {
                p += raw[p..chunk_end]
                    .chars()
                    .next()
                    .map(|c| c.len_utf8())
                    .unwrap_or(1);
                continue;
            }

            // Currency/env/skill `$...` and issue ref `#...` spans
            if b == b'$'
                && p + 1 < chunk_end
                && (p == chunk_start
                    || !bytes[p - 1].is_ascii_alphanumeric()
                    || (bytes[p + 1].is_ascii_digit()
                        && has_dollar_lhs_particle(&raw[chunk_start..p], dict))
                    || (opts.agent_notation && is_agent_lhs_with_particle(&raw[chunk_start..p], dict)))
            {
                let next_b = bytes[p + 1];
                if (next_b == b'?' || next_b == b'$') && (p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric()) {
                    out.push(TokenSpan {
                        start: p,
                        end: p + 2,
                        surface: raw[p..p + 2].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1450,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                    p += 2;
                    continue;
                }
                if next_b == b'(' {
                    if let Some(close_rel) = raw[p + 2..chunk_end].find(')') {
                        let span_len = 2 + close_rel + 1;
                        if span_len <= 40 && raw[p..p + span_len].is_ascii() {
                            out.push(TokenSpan {
                                start: p,
                                end: p + span_len,
                                surface: raw[p..p + span_len].to_string(),
                                kind: SpanKind::EnCode,
                                cost: 1400,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                            p += span_len;
                            continue;
                        }
                    }
                }
                if next_b == b'{' {
                    if let Some(close_rel) = raw[p + 2..chunk_end].find('}') {
                        let span_len = 2 + close_rel + 1;
                        let after_brace = p + span_len;
                        if span_len <= 40
                            && raw[p..after_brace].is_ascii()
                            && !(after_brace < chunk_end && bytes[after_brace] == b'/')
                        {
                            out.push(TokenSpan {
                                start: p,
                                end: after_brace,
                                surface: raw[p..after_brace].to_string(),
                                kind: SpanKind::EnCode,
                                cost: 1400,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                            p = after_brace;
                            continue;
                        }
                    }
                }
                if next_b.is_ascii_digit() {
                    if let Some(cur_len) = scan_currency_or_issue_prefix_len(&raw[p..chunk_end]) {
                        let tail = &raw[p + cur_len..chunk_end];
                        let tail_lower = tail.to_ascii_lowercase();
                        if tail.is_empty()
                            || !tail.as_bytes()[0].is_ascii_alphanumeric()
                            || is_valid_ja_romaji_with_particle(&tail_lower)
                        {
                            out.push(TokenSpan {
                                start: p,
                                end: p + cur_len,
                                surface: raw[p..p + cur_len].to_string(),
                                kind: SpanKind::Number,
                                cost: 1450,
                                lid: h.pos_noun_number,
                                rid: h.pos_noun_number,
                            });
                            p += cur_len;
                            continue;
                        }
                    }
                }
                if opts.agent_notation && (next_b.is_ascii_alphabetic() || next_b == b'_') {
                    if let Some((span_end, split_cost)) = scan_dollar_skill_span(raw, p, chunk_end, dict) {
                        out.push(TokenSpan {
                            start: p,
                            end: span_end,
                            surface: raw[p..span_end].to_string(),
                            kind: SpanKind::EnCode,
                            cost: split_cost,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                        });
                        p = span_end;
                        continue;
                    }
                }
            }

            if b == b'#'
                && (p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric())
                && p + 1 < chunk_end
                && bytes[p + 1].is_ascii_digit()
            {
                if let Some(issue_len) = scan_currency_or_issue_prefix_len(&raw[p..chunk_end]) {
                    let tail = &raw[p + issue_len..chunk_end];
                    let tail_lower = tail.to_ascii_lowercase();
                    if tail.is_empty()
                        || !tail.as_bytes()[0].is_ascii_alphanumeric()
                        || is_valid_ja_romaji_with_particle(&tail_lower)
                    {
                        out.push(TokenSpan {
                            start: p,
                            end: p + issue_len,
                            surface: raw[p..p + issue_len].to_string(),
                            kind: SpanKind::Number,
                            cost: 1450,
                            lid: h.pos_noun_number,
                            rid: h.pos_noun_number,
                        });
                        p += issue_len;
                        continue;
                    }
                }
            }

            // Quoted ASCII string literal with attached JA tail (e.g. `"hello"tohyouji`)
            if b == b'"' && (p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric()) && p + 2 < chunk_end {
                if let Some(close_rel) = raw[p + 1..chunk_end].find('"') {
                    let span_len = 1 + close_rel + 1;
                    if (3..=34).contains(&span_len)
                        && raw[p + 1..p + 1 + close_rel]
                            .bytes()
                            .all(|c| c.is_ascii() && !c.is_ascii_control())
                    {
                        let end_pos = p + span_len;
                        let after = &raw[end_pos..chunk_end];
                        let after_lower = after.to_ascii_lowercase();
                        if after.is_empty()
                            || !after.as_bytes()[0].is_ascii_alphanumeric()
                            || is_valid_ja_romaji_with_particle(&after_lower)
                            || is_valid_ja_romaji_after_agent_token_case(after)
                        {
                            out.push(TokenSpan {
                                start: p,
                                end: end_pos,
                                surface: raw[p..end_pos].to_string(),
                                kind: SpanKind::EnCode,
                                cost: 1450,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                            p = end_pos;
                            continue;
                        }
                    }
                }
            }

            // Bang CSS/directive token with JA tail (e.g. `!important ha tsukawanai`)
            if b == b'!'
                && (p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric())
                && p + 4 < chunk_end
                && bytes[p + 1].is_ascii_alphabetic()
            {
                let mut alpha_end = p + 1;
                while alpha_end < chunk_end && bytes[alpha_end].is_ascii_alphabetic() {
                    alpha_end += 1;
                }
                let run_lower = raw[p + 1..alpha_end].to_ascii_lowercase();
                let mut best_bang: Option<usize> = None;
                dict.common_prefix_search_en(&run_lower, |len, entry| {
                    if !entry.is_upper_only() && len >= 4 {
                        let cand_end = p + 1 + len;
                        let rem = &raw[cand_end..chunk_end];
                        let rem_lower = rem.to_ascii_lowercase();
                        if (rem.is_empty()
                            || !rem.as_bytes()[0].is_ascii_alphanumeric()
                            || is_valid_ja_romaji_with_particle(&rem_lower))
                            && best_bang.map(|prev| len > prev).unwrap_or(true)
                        {
                            best_bang = Some(len);
                        }
                    }
                });
                if let Some(len) = best_bang {
                    let end_pos = p + 1 + len;
                    out.push(TokenSpan {
                        start: p,
                        end: end_pos,
                        surface: raw[p..end_pos].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1400,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                    p = end_pos;
                    continue;
                }
            }

            // Compact inline single-letter math/assignment expressions (`a+bwokeisan`, `x*2`)
            if b.is_ascii_alphabetic()
                && (p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric())
                && p + 2 < chunk_end
                && matches!(bytes[p + 1], b'+' | b'*' | b'=')
                && bytes[p + 2].is_ascii_alphanumeric()
            {
                let mut rhs_end = p + 2;
                while rhs_end < chunk_end
                    && (rhs_end - (p + 2)) < 4
                    && bytes[rhs_end].is_ascii_alphanumeric()
                    && (rhs_end == p + 2 || bytes[p + 2].is_ascii_digit())
                {
                    rhs_end += 1;
                }
                let rem = &raw[rhs_end..chunk_end];
                let rem_lower = rem.to_ascii_lowercase();
                if rem.is_empty()
                    || !rem.as_bytes()[0].is_ascii_alphanumeric()
                    || is_valid_ja_romaji_with_particle(&rem_lower)
                {
                    out.push(TokenSpan {
                        start: p,
                        end: rhs_end,
                        surface: raw[p..rhs_end].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1450,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                    p = rhs_end;
                    continue;
                }
            }

            // Short `v<digits>` version tags (`v2karav3heikou`)
            if b == b'v'
                && (p == chunk_start
                    || !bytes[p - 1].is_ascii_alphanumeric()
                    || has_dollar_lhs_particle(&raw[chunk_start..p], dict))
                && p + 1 < chunk_end
                && bytes[p + 1].is_ascii_digit()
            {
                let mut v_end = p + 1;
                while v_end < chunk_end && (v_end - (p + 1)) < 3 && bytes[v_end].is_ascii_digit() {
                    v_end += 1;
                }
                let has_dot_after = v_end < chunk_end && bytes[v_end] == b'.';
                if !has_dot_after && v_end > p + 1 {
                    let rem = &raw[v_end..chunk_end];
                    let rem_lower = rem.to_ascii_lowercase();
                    let rem_next_v_ok = (1..rem.len().saturating_sub(1)).any(|q| {
                        rem.as_bytes()[q] == b'v'
                            && rem.as_bytes()[q + 1].is_ascii_digit()
                            && is_valid_ja_romaji_with_particle(&rem_lower[..q])
                    });
                    if rem.is_empty()
                        || !rem.as_bytes()[0].is_ascii_alphanumeric()
                        || is_valid_ja_romaji_with_particle(&rem_lower)
                        || is_valid_ja_romaji_after_agent_token_case(rem)
                        || rem_next_v_ok
                    {
                        out.push(TokenSpan {
                            start: p,
                            end: v_end,
                            surface: raw[p..v_end].to_string(),
                            kind: SpanKind::EnCode,
                            cost: 1650,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                        });
                        p = v_end;
                        continue;
                    }
                }
            }

            // Language names C++ / C# / F# (e.g. `C++dekaku`)
            if matches!(b, b'C' | b'c' | b'F') && (p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric()) {
                if raw[p..chunk_end].starts_with("C++") || raw[p..chunk_end].starts_with("c++") {
                    out.push(TokenSpan {
                        start: p,
                        end: p + 3,
                        surface: "C++".to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1500,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                    p += 3;
                    continue;
                }
                if raw[p..chunk_end].starts_with("C#") || raw[p..chunk_end].starts_with("F#") {
                    out.push(TokenSpan {
                        start: p,
                        end: p + 2,
                        surface: raw[p..p + 2].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1500,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                    p += 2;
                    continue;
                }
            }

            // Two-char ASCII code operators (`+=`, `-=`, `*=`, `/=`, `==`, `!=`, `<=`, `>=`, `&&`, `||`, `=>`, `->`, `::`, `++`, `--`)
            if p + 1 < chunk_end && bytes[p + 1].is_ascii() {
                let pair = &raw[p..p + 2];
                if matches!(
                    pair,
                    "+=" | "-=" | "*=" | "/=" | "==" | "!=" | "<=" | ">=" | "&&" | "||" | "=>" | "->" | "::" | "++" | "--"
                ) {
                    out.push(TokenSpan {
                        start: p,
                        end: p + 2,
                        surface: pair.to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1550,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                    p += 2;
                    continue;
                }
            }

            // Single-char code delimiters / operators (`=`, `+`, `*`, `;`)
            if matches!(b, b'=' | b'+' | b'*' | b';') {
                out.push(TokenSpan {
                    start: p,
                    end: p + 1,
                    surface: raw[p..p + 1].to_string(),
                    kind: SpanKind::EnCode,
                    cost: 1650,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
                p += 1;
                continue;
            }

            // Ellipsis `...` -> `…` in JA or `...` in EN
            if raw[p..chunk_end].starts_with("...") {
                out.push(TokenSpan {
                    start: p,
                    end: p + 3,
                    surface: "…".to_string(),
                    kind: SpanKind::JaPunctClose,
                    cost: 1100,
                    lid: h.pos_punct_period,
                    rid: h.pos_punct_period,
                });
                out.push(TokenSpan {
                    start: p,
                    end: p + 3,
                    surface: "...".to_string(),
                    kind: SpanKind::EnCode,
                    cost: 2900,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
                p += 3;
                continue;
            }

            // Contractions like `it's`, `don't`, `won't`, `I'm`
            if b.is_ascii_alphabetic() && (p == chunk_start || !bytes[p - 1].is_ascii_alphabetic()) {
                let mut c_mid = p;
                while c_mid < chunk_end && bytes[c_mid].is_ascii_alphabetic() {
                    c_mid += 1;
                }
                if c_mid > p
                    && c_mid + 1 < chunk_end
                    && bytes[c_mid] == b'\''
                    && bytes[c_mid + 1].is_ascii_alphabetic()
                {
                    let mut c_end = c_mid + 1;
                    while c_end < chunk_end && bytes[c_end].is_ascii_alphabetic() {
                        c_end += 1;
                    }
                    let tail = &raw[c_mid + 1..c_end];
                    if matches!(tail.to_ascii_lowercase().as_str(), "s" | "t" | "m" | "re" | "ve" | "ll" | "d") {
                        out.push(TokenSpan {
                            start: p,
                            end: c_end,
                            surface: raw[p..c_end].to_string(),
                            kind: SpanKind::EnWord,
                            cost: 1850,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                        });
                    }
                }
            }

            // Alnum technical abbreviations like `i18n`, `l10n`, `k8s`, `a11y` (including optional JA tail like `k8snosettei`)
            if b.is_ascii_alphabetic()
                && (p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric())
            {
                let mut l1_end = p;
                while l1_end < chunk_end && bytes[l1_end].is_ascii_alphabetic() && (l1_end - p) < 4 {
                    l1_end += 1;
                }
                if l1_end > p
                    && l1_end < chunk_end
                    && bytes[l1_end].is_ascii_digit()
                {
                    let mut d_end = l1_end;
                    while d_end < chunk_end && bytes[d_end].is_ascii_digit() && (d_end - l1_end) < 3 {
                        d_end += 1;
                    }
                    if d_end < chunk_end && bytes[d_end].is_ascii_alphabetic() {
                        let tail_after = &raw[d_end + 1..chunk_end].to_ascii_lowercase();
                        let clean_tail = tail_after.is_empty()
                            || !bytes[d_end + 1].is_ascii_alphanumeric()
                            || ((l1_end - p) == 1
                                && matches!(bytes[d_end].to_ascii_lowercase(), b's' | b'n' | b'y')
                                && (starts_with_strong_ja_particle(tail_after)
                                    || crate::romaji::is_clean_romaji_syllables(tail_after)));
                        if clean_tail {
                            out.push(TokenSpan {
                                start: p,
                                end: d_end + 1,
                                surface: raw[p..d_end + 1].to_string(),
                                kind: SpanKind::EnCode,
                                cost: 1700,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                        }
                    }
                }
            }

            // Negative integer/decimal like `-1`, `-42.5` at chunk start
            if b == b'-'
                && p == chunk_start
                && p + 1 < chunk_end
                && bytes[p + 1].is_ascii_digit()
            {
                let mut n_end = p + 1;
                while n_end < chunk_end && bytes[n_end].is_ascii_digit() {
                    n_end += 1;
                }
                if n_end + 1 < chunk_end && bytes[n_end] == b'.' && bytes[n_end + 1].is_ascii_digit() {
                    n_end += 1;
                    while n_end < chunk_end && bytes[n_end].is_ascii_digit() {
                        n_end += 1;
                    }
                }
                if n_end == chunk_end || !bytes[n_end].is_ascii_alphanumeric() {
                    out.push(TokenSpan {
                        start: p,
                        end: n_end,
                        surface: raw[p..n_end].to_string(),
                        kind: SpanKind::Number,
                        cost: 1700,
                        lid: h.pos_noun_number,
                        rid: h.pos_noun_number,
                    });
                    p = n_end;
                    continue;
                }
            }

            // Fraction `N/M` or Date `YYYY/MM/DD` (e.g. `3/4nokakuritu`, `2026/12/17nikaisai`, `10/3madeni`, `1/2`)
            // and Time `HH:MM` (e.g. `10:30` in `10:30nikaigi`) and Numbers + units
            if b.is_ascii_digit() {
                let num_start = p;
                if let Some(frac_len) = scan_fraction_or_date_prefix_len(&raw[num_start..chunk_end]) {
                    let after = &raw[num_start + frac_len..chunk_end];
                    if after.is_empty()
                        || !after.as_bytes()[0].is_ascii_alphanumeric()
                        || is_valid_ja_romaji_with_particle(&after.to_ascii_lowercase())
                    {
                        out.push(TokenSpan {
                            start: num_start,
                            end: num_start + frac_len,
                            surface: raw[num_start..num_start + frac_len].to_string(),
                            kind: SpanKind::Number,
                            cost: 1500,
                            lid: h.pos_noun_number,
                            rid: h.pos_noun_number,
                        });
                        p = num_start + frac_len;
                        continue;
                    }
                }
                let mut d_end = p;
                while d_end < chunk_end && bytes[d_end].is_ascii_digit() {
                    d_end += 1;
                }
                if (d_end - num_start) <= 2
                    && d_end + 2 < chunk_end
                    && bytes[d_end] == b':'
                    && bytes[d_end + 1].is_ascii_digit()
                    && bytes[d_end + 2].is_ascii_digit()
                    && (d_end + 3 == chunk_end || !bytes[d_end + 3].is_ascii_digit())
                {
                    let hh: u32 = raw[num_start..d_end].parse().unwrap_or(99);
                    let mm: u32 = raw[d_end + 1..d_end + 3].parse().unwrap_or(99);
                    if hh <= 23 && mm <= 59 {
                        out.push(TokenSpan {
                            start: num_start,
                            end: d_end + 3,
                            surface: raw[num_start..d_end + 3].to_string(),
                            kind: SpanKind::Number,
                            cost: 1600,
                            lid: h.pos_noun_number,
                            rid: h.pos_noun_number,
                        });
                        p = d_end + 3;
                        continue;
                    }
                }

                p = d_end;
                // Comma-grouped numbers e.g. `1,000`, `1,234,567`
                if p + 3 < chunk_end
                    && bytes[p] == b','
                    && bytes[p + 1..p + 4].iter().all(|c| c.is_ascii_digit())
                    && (p + 4 == chunk_end || !bytes[p + 4].is_ascii_digit())
                {
                    while p + 3 < chunk_end
                        && bytes[p] == b','
                        && bytes[p + 1..p + 4].iter().all(|c| c.is_ascii_digit())
                        && (p + 4 == chunk_end || !bytes[p + 4].is_ascii_digit())
                    {
                        p += 4;
                    }
                }
                if p + 1 < chunk_end && bytes[p] == b'.' && bytes[p + 1].is_ascii_digit() {
                    p += 1;
                    while p < chunk_end && bytes[p].is_ascii_digit() {
                        p += 1;
                    }
                }
                let num_end = p;
                if num_end < chunk_end && bytes[num_end] == b'%' {
                    let after_pct = &raw[num_end + 1..chunk_end];
                    let after_lower = after_pct.to_ascii_lowercase();
                    let after_pct_ok = after_pct.is_empty()
                        || !after_pct.as_bytes()[0].is_ascii_alphanumeric()
                        || is_valid_ja_romaji_with_particle(&after_lower)
                        || is_valid_ja_romaji_after_agent_token_case(after_pct)
                        || (after_lower.len() >= 3
                            && crate::romaji::is_clean_romaji_syllables(&after_lower)
                            && crate::lattice::has_clean_ja_lattice_evidence(
                                &crate::romaji::parse_romaji_span(&after_lower, 0, true)
                                    .settled_kana,
                                dict,
                            ));
                    if after_pct_ok {
                        out.push(TokenSpan {
                            start: num_start,
                            end: num_end + 1,
                            surface: raw[num_start..num_end + 1].to_string(),
                            kind: SpanKind::Number,
                            cost: 1700,
                            lid: h.pos_noun_number,
                            rid: h.pos_noun_number,
                        });
                    }
                }
                out.push(TokenSpan {
                    start: num_start,
                    end: num_end,
                    surface: raw[num_start..num_end].to_string(),
                    kind: SpanKind::Number,
                    cost: 2200,
                    lid: h.pos_noun_number,
                    rid: h.pos_noun_number,
                });

                // Check unit suffix immediately after number
                let mut u_end = num_end;
                while u_end < chunk_end && bytes[u_end].is_ascii_alphabetic() && (u_end - num_end) < 6 {
                    u_end += 1;
                }
                if u_end > num_end {
                    let mut full_alpha_end = num_end;
                    while full_alpha_end < chunk_end && bytes[full_alpha_end].is_ascii_alphabetic() {
                        full_alpha_end += 1;
                    }
                    let full_alpha_lower = raw[num_end..full_alpha_end].to_ascii_lowercase();
                    let max_cand = u_end - num_end;
                    for u_len in (1..=max_cand).rev() {
                        let cand_end = num_end + u_len;
                        let unit_str = &raw[num_end..cand_end];
                        let unit_lower = unit_str.to_ascii_lowercase();
                        let next_byte = if cand_end < chunk_end {
                            Some(bytes[cand_end])
                        } else {
                            None
                        };
                        let next_not_vowel_or_y = !next_byte
                            .map(|nb| matches!(nb.to_ascii_lowercase(), b'a' | b'i' | b'u' | b'e' | b'o' | b'y'))
                            .unwrap_or(false);
                        let next_is_upper = next_byte.map(|nb| nb.is_ascii_uppercase()).unwrap_or(false);
                        let next_is_lower = next_byte.map(|nb| nb.is_ascii_lowercase()).unwrap_or(false);
                        let next_starts_title_word = next_is_upper
                            && cand_end + 1 < chunk_end
                            && bytes[cand_end + 1].is_ascii_lowercase();
                        let is_title_en_word = next_is_lower
                            && full_alpha_end - num_end >= 3
                            && dict.lookup_en_exact(&full_alpha_lower).is_some();
                        let is_known_unit = KNOWN_LOWER_UNITS.contains(&unit_lower.as_str())
                            || (matches!(unit_str, "s" | "d") && next_not_vowel_or_y)
                            || (matches!(unit_str, "k" | "g")
                                && next_not_vowel_or_y
                                && next_byte != Some(unit_str.as_bytes()[0]))
                            || (unit_str.chars().all(|c| c.is_ascii_uppercase())
                                && ((matches!(unit_str, "D" | "K" | "G" | "F" | "W" | "V" | "A")
                                    && (!next_is_upper || next_starts_title_word)
                                    && !is_title_en_word)
                                    || matches!(
                                        unit_str,
                                        "KB" | "MB" | "GB" | "TB" | "PB" | "PX" | "MS" | "HZ"
                                    )));
                        if is_known_unit {
                            out.push(TokenSpan {
                                start: num_start,
                                end: cand_end,
                                surface: raw[num_start..cand_end].to_string(),
                                kind: SpanKind::EnCode,
                                cost: 1800,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                            break;
                        }
                    }
                }
                continue;
            }

            // Lowercase SI rate units or EN/EN slash pairs (`km/hdehakaru`, `client/servernokousei`, `iOS/Android`)
            if b.is_ascii_lowercase()
                && (p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric())
                && raw[p..chunk_end].contains('/')
                && !raw[p..chunk_end].starts_with("http://")
                && !raw[p..chunk_end].starts_with("https://")
            {
                if let Some(slash_end) = scan_slash_pair_end(raw, p, chunk_end, dict) {
                    out.push(TokenSpan {
                        start: p,
                        end: slash_end,
                        surface: raw[p..slash_end].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1450,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                }
            }

            // camelCase / lowercase-initial brand (e.g. `iPhone`, `macOS`, `useState`) with optional JA tail
            if b.is_ascii_lowercase()
                && (p == chunk_start || !bytes[p - 1].is_ascii_alphabetic())
            {
                let mut a_end = p;
                let mut has_upper = false;
                while a_end < chunk_end && bytes[a_end].is_ascii_alphanumeric() {
                    if bytes[a_end].is_ascii_uppercase() {
                        has_upper = true;
                    }
                    a_end += 1;
                }
                if has_upper {
                    let run = &raw[p..a_end];
                    let run_lower = run.to_ascii_lowercase();
                    dict.common_prefix_search_en(&run_lower, |len, entry| {
                        let raw_sub = &raw[p..p + len];
                        if len >= 3
                            && entry.is_proper_cased()
                            && raw_sub != &run_lower[..len]
                            && !is_explicit_title_all_caps(
                                raw_sub,
                                &entry.surface,
                                entry.is_upper_only(),
                                entry.is_dev_glossary(),
                            )
                        {
                            out.push(TokenSpan {
                                start: p,
                                end: p + len,
                                surface: entry.surface,
                                kind: SpanKind::EnWord,
                                cost: 1850,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                        }
                    });
                    let starts_after_non_alnum =
                        p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric();
                    if starts_after_non_alnum {
                        if is_pure_camel_or_ident(run, dict) {
                            out.push(TokenSpan {
                                start: p,
                                end: a_end,
                                surface: run.to_string(),
                                kind: SpanKind::EnCode,
                                cost: 1950,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                        } else if let Some(prefix_len) = find_camel_ident_plus_ja_tail(run, dict) {
                            out.push(TokenSpan {
                                start: p,
                                end: p + prefix_len,
                                surface: run[..prefix_len].to_string(),
                                kind: SpanKind::EnCode,
                                cost: 1750,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                        }
                    }
                }
            }

            // Uppercase-started span (`PR`, `API`, `GitHub`, `MacBook`, `GitHubActions`, `A/B`, `CI/CD`, `Go/Rust`)
            if b.is_ascii_uppercase() {
                if p == chunk_start || !bytes[p - 1].is_ascii_alphanumeric() {
                    if let Some(slash_end) = scan_slash_pair_end(raw, p, chunk_end, dict) {
                        out.push(TokenSpan {
                            start: p,
                            end: slash_end,
                            surface: raw[p..slash_end].to_string(),
                            kind: SpanKind::EnCode,
                            cost: 1550,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                        });
                    }
                }

                let u_start = p;
                let mut caps_end = p;
                while caps_end < chunk_end && bytes[caps_end].is_ascii_uppercase() {
                    caps_end += 1;
                }
                let caps_len = caps_end - u_start;

                if caps_len <= 2
                    && caps_end < chunk_end
                    && bytes[caps_end].is_ascii_digit()
                    && (u_start == chunk_start || !bytes[u_start - 1].is_ascii_alphanumeric())
                {
                    let mut alnum_end = caps_end;
                    while alnum_end < chunk_end && bytes[alnum_end].is_ascii_digit() {
                        alnum_end += 1;
                    }
                    let tail_lower = raw[alnum_end..chunk_end].to_ascii_lowercase();
                    if (alnum_end - caps_end) <= 3
                        && (alnum_end == chunk_end
                            || !bytes[alnum_end].is_ascii_lowercase()
                            || starts_with_strong_ja_particle(&tail_lower))
                    {
                        out.push(TokenSpan {
                            start: u_start,
                            end: alnum_end,
                            surface: raw[u_start..alnum_end].to_string(),
                            kind: SpanKind::EnCode,
                            cost: 1450,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                        });
                    }
                }

                if caps_len >= 2 {
                    let all_caps = &raw[u_start..caps_end];
                    let lower_caps = all_caps.to_ascii_lowercase();
                    let in_dict = dict.lookup_en_exact(&lower_caps).is_some();
                    let is_explicit_caps_before_ja = (2..=5).contains(&caps_len)
                        && (u_start == chunk_start || !bytes[u_start - 1].is_ascii_alphanumeric())
                        && caps_end < chunk_end
                        && bytes[caps_end].is_ascii_lowercase()
                        && {
                            let rem_lower = raw[caps_end..chunk_end].to_ascii_lowercase();
                            let rem_span = crate::romaji::parse_romaji_span(&rem_lower, 0, true);
                            starts_with_strong_ja_particle(&rem_lower)
                                || (rem_lower.bytes().all(|b| b.is_ascii_lowercase() || b == b'-')
                                    && rem_span.pending_romaji.is_empty()
                                    && rem_span.stray_positions.is_empty())
                        };
                    let (kind, cost) = if is_explicit_caps_before_ja {
                        (
                            if in_dict {
                                SpanKind::EnWord
                            } else {
                                SpanKind::EnCode
                            },
                            1250,
                        )
                    } else if in_dict {
                        (SpanKind::EnWord, 2000)
                    } else {
                        (SpanKind::EnCode, 2300)
                    };
                    out.push(TokenSpan {
                        start: u_start,
                        end: caps_end,
                        surface: all_caps.to_string(),
                        kind,
                        cost,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                    if caps_end < chunk_end && bytes[caps_end] == b':' {
                        let rem = &raw[caps_end + 1..chunk_end];
                        let rem_lower = rem.to_ascii_lowercase();
                        let rem_ok = rem.is_empty()
                            || !rem.as_bytes()[0].is_ascii_alphanumeric()
                            || is_valid_ja_romaji_with_particle(&rem_lower)
                            || (rem_lower.len() >= 3
                                && crate::romaji::is_clean_romaji_syllables(&rem_lower)
                                && (crate::lattice::has_clean_ja_lattice_evidence(
                                    &crate::romaji::parse_romaji_span(&rem_lower, 0, true)
                                        .settled_kana,
                                    dict,
                                ) || (rem_lower.len() >= 5
                                    && dict.lookup_en_exact(&rem_lower).is_none()
                                    && rem.bytes().all(|c| c.is_ascii_lowercase()))));
                        if rem_ok {
                            out.push(TokenSpan {
                                start: u_start,
                                end: caps_end + 1,
                                surface: raw[u_start..caps_end + 1].to_string(),
                                kind: SpanKind::EnCode,
                                cost: 1450,
                                lid: h.pos_noun_sahen,
                                rid: h.pos_noun_sahen,
                            });
                        }
                    }
                }

                let mut run_end = u_start;
                while run_end < chunk_end && bytes[run_end].is_ascii_alphanumeric() {
                    run_end += 1;
                }
                let lower_tail = raw[u_start..run_end].to_ascii_lowercase();
                dict.common_prefix_search_en(&lower_tail, |len, entry| {
                    if len >= 2 {
                        let c_end = u_start + len;
                        let raw_sub = &raw[u_start..c_end];
                        let surface = if entry.is_proper_cased()
                            && !is_explicit_title_all_caps(
                                raw_sub,
                                &entry.surface,
                                entry.is_upper_only(),
                                entry.is_dev_glossary(),
                            ) {
                            entry.surface
                        } else {
                            raw_sub.to_string()
                        };
                        out.push(TokenSpan {
                            start: u_start,
                            end: c_end,
                            surface,
                            kind: SpanKind::EnWord,
                            cost: 1950,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                        });
                    }
                });

                // Compound PascalCase product/brand name followed by lowercase JA tail
                // e.g. `MacBookwokatta`, `GitHubActionsdedeploy`, `JavaScriptdekaku`
                if u_start == chunk_start
                    || !bytes[u_start - 1].is_ascii_alphabetic()
                    || is_agent_lhs_with_particle(&raw[chunk_start..u_start], dict)
                {
                    emit_compound_pascal_prefix(raw, u_start, chunk_end, dict, &mut out);
                }

                let mut alpha_end = u_start;
                while alpha_end < chunk_end && bytes[alpha_end].is_ascii_alphabetic() {
                    alpha_end += 1;
                }
                if alpha_end > u_start + 1 && caps_len == 1 {
                    let slice = &raw[u_start..alpha_end];
                    let has_camel_transition = slice
                        .as_bytes()
                        .windows(2)
                        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
                    let cost = if has_camel_transition && slice.len() <= 16 {
                        2500 + (slice.len() as i32) * 450
                    } else if slice.len() <= 10 {
                        2800 + (slice.len() as i32) * 750
                    } else {
                        2800 + 10 * 750 + ((slice.len() as i32) - 10) * 1450
                    };
                    out.push(TokenSpan {
                        start: u_start,
                        end: alpha_end,
                        surface: slice.to_string(),
                        kind: SpanKind::EnCode,
                        cost,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                }
            }

            p += 1;
        }
    }

    out
}

const KNOWN_EXT_OR_TLD: &[&str] = &[
    "rs", "ts", "tsx", "js", "jsx", "mjs", "cjs", "py", "go", "rb", "swift", "c", "h", "cc",
    "cpp", "hpp", "java", "kt", "cs", "php", "sh", "zsh", "bash", "sql", "html", "css", "scss",
    "json", "toml", "yaml", "yml", "xml", "md", "txt", "csv", "tsv", "env", "lock", "log",
    "conf", "lua", "ini", "cfg", "db", "sqlite", "plist", "app", "dmg", "zip", "gz", "tar",
    "png", "jpg", "jpeg", "webp", "svg", "gif", "pdf", "wasm", "dylib", "so", "dll", "exe",
    "dict", "com", "org", "net", "io", "dev", "jp", "ai", "co", "edu", "gov", "local", "localhost",
];

fn is_short_html_tag(chunk: &str) -> bool {
    let Some(inner) = chunk.strip_prefix('<').and_then(|s| s.strip_suffix('>')) else {
        return false;
    };
    if inner.is_empty() || inner.len() > 20 {
        return false;
    }
    let inner = inner.strip_prefix('/').unwrap_or(inner);
    let inner = inner.strip_suffix('/').unwrap_or(inner);
    !inner.is_empty()
        && inner.as_bytes()[0].is_ascii_alphabetic()
        && inner
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || c == b'-' || c == b':')
}

fn is_array_subscript_chunk(chunk: &str) -> bool {
    let trimmed = chunk.trim_end_matches([';', ',']);
    let Some(open) = trimmed.find('[') else {
        return false;
    };
    let Some(rest) = trimmed.strip_suffix(']') else {
        return false;
    };
    if open == 0 || open > 16 || open + 1 >= rest.len() {
        return false;
    }
    let ident = &trimmed[..open];
    let idx = &rest[open + 1..];
    ident
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'_')
        && idx.len() <= 12
        && idx.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}

fn is_ssh_git_or_scp_chunk(chunk: &str, dict: &Dictionary) -> bool {
    if !chunk.is_ascii() || chunk.len() > 96 {
        return false;
    }
    if let Some((lhs, rhs)) = chunk.split_once(':') {
        if lhs.is_empty() || rhs.is_empty() || rhs.contains(' ') {
            return false;
        }
        // `git@github.com:org/repo.git`
        if let Some((user, host)) = lhs.split_once('@') {
            return !user.is_empty()
                && user
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
                && host.contains('.')
                && host
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
                && (rhs.contains('/') || rhs.contains('.'))
                && rhs
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~'))
                && !rhs
                    .rsplit_once('/')
                    .map(|(_, tail)| has_dotfile_or_path_ja_tail(tail, dict))
                    .unwrap_or(false);
        }
        // SCP path `host:/tmp`, `host:~/foo`, `host:./foo`
        if (rhs.starts_with('/') || rhs.starts_with("~/") || rhs.starts_with("./"))
            && lhs.len() >= 2
            && lhs.len() <= 48
            && lhs
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-' | b'_'))
            && rhs
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~'))
        {
            let tail = rhs.rsplit('/').next().unwrap_or("");
            return !has_dotfile_or_path_ja_tail(tail, dict);
        }
    }
    false
}

fn is_env_assignment_chunk(chunk: &str) -> bool {
    let Some((lhs, rhs)) = chunk.split_once('=') else {
        return false;
    };
    !lhs.is_empty()
        && lhs.len() <= 32
        && (lhs.as_bytes()[0].is_ascii_alphabetic() || lhs.as_bytes()[0] == b'_')
        && lhs
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
        && !rhs.is_empty()
        && rhs.len() <= 96
        && rhs.bytes().all(|b| b.is_ascii_graphic())
        && (rhs.contains('$') || rhs.contains('/') || rhs.contains(':'))
}

fn is_strong_ja_tail_with_lattice(tail: &str, dict: &Dictionary) -> bool {
    if tail.is_empty() || !tail.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    let tail_lower = tail.to_ascii_lowercase();
    const PARTICLES: &[&str] = &[
        "kara", "made", "desu", "nado", "deha", "toha", "nimo", "demo", "tte", "wo", "ni",
        "de", "ga", "ha", "wa", "to", "mo", "no",
    ];
    for &p in PARTICLES {
        if let Some(rest) = tail_lower.strip_prefix(p) {
            if rest.len() >= 2
                && crate::romaji::is_clean_romaji_syllables(rest)
                && crate::romaji::parse_romaji_span(rest, 0, true)
                    .pending_romaji
                    .is_empty()
            {
                let kana = crate::romaji::parse_romaji_span(&tail_lower, 0, true).settled_kana;
                if crate::lattice::has_clean_ja_lattice_evidence(&kana, dict) {
                    return true;
                }
            }
        }
    }
    false
}

fn is_whole_code_chunk(chunk: &str, dict: &Dictionary) -> bool {
    if chunk.is_empty() {
        return false;
    }
    if chunk == ".."
        || matches!(
            chunk,
            "#include" | "#define" | "#ifdef" | "#ifndef" | "#endif" | "#pragma" | "#else" | "#elif"
        )
    {
        return true;
    }
    // Quoted ASCII literal, JSON key/value, bracketed numeric list item, C/C++ header, or ALL_CAPS label (`TODO:`)
    let trimmed_q = chunk.trim_end_matches([',', ';', ':', '}', ']', ')']);
    if trimmed_q.len() >= 2
        && trimmed_q.len() <= 48
        && trimmed_q.bytes().all(|c| c.is_ascii() && !c.is_ascii_control())
        && ((trimmed_q.starts_with('"') && trimmed_q.ends_with('"'))
            || (trimmed_q.starts_with('\'') && trimmed_q.ends_with('\'')))
    {
        return true;
    }
    if (chunk.starts_with("{\"") || chunk.starts_with("{'"))
        && chunk.len() <= 48
        && chunk.bytes().all(|c| c.is_ascii() && !c.is_ascii_control())
    {
        return true;
    }
    let cb = chunk.as_bytes();
    if (chunk.starts_with('[')
        && chunk.len() >= 2
        && cb[1].is_ascii_digit()
        && (chunk.ends_with(',') || chunk.ends_with(']')))
        || (chunk.starts_with('<')
            && chunk.ends_with('>')
            && chunk.len() >= 3
            && chunk.len() <= 48
            && chunk.contains('.'))
        || (chunk.len() >= 2
            && chunk.ends_with(']')
            && cb[0].is_ascii_digit()
            && chunk[..chunk.len() - 1]
                .bytes()
                .all(|c| c.is_ascii_digit() || c == b'.'))
        || (chunk.len() >= 3
            && chunk.len() <= 16
            && chunk.ends_with(':')
            && chunk[..chunk.len() - 1]
                .bytes()
                .all(|c| c.is_ascii_uppercase() || c == b'_'))
        || (chunk.starts_with('+')
            && chunk.len() >= 2
            && chunk.len() <= 8
            && cb[1..].iter().all(|c| c.is_ascii_alphabetic()))
    {
        return true;
    }
    if is_method_call_chunk(chunk)
        || is_short_html_tag(chunk)
        || is_array_subscript_chunk(chunk)
    {
        return true;
    }
    // Common dotted ASCII abbreviations (`e.g.`, `i.e.`)
    if chunk.len() == 4 {
        let cb = chunk.as_bytes();
        if cb[0].is_ascii_alphabetic() && cb[1] == b'.' && cb[2].is_ascii_alphabetic() && cb[3] == b'.'
        {
            return true;
        }
    }
    // Standalone increment/decrement code statement (`i++;`, `count--;`)
    let inc_stem = chunk.strip_suffix(';').unwrap_or(chunk);
    if let Some(var) = inc_stem.strip_suffix("++").or_else(|| inc_stem.strip_suffix("--")) {
        if !var.is_empty()
            && var.len() <= 16
            && (var.as_bytes()[0].is_ascii_alphabetic() || var.as_bytes()[0] == b'_')
            && var.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
        {
            return true;
        }
    }
    // Standalone dotfiles like `.gitignore`, `.zshrc`, `.npmrc`, `.env` (never `.kore`)
    if let Some(after_dot) = chunk.strip_prefix('.') {
        if !after_dot.is_empty()
            && after_dot.len() >= 2
            && after_dot.len() <= 32
            && !after_dot.contains("..")
            && after_dot
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            && !crate::romaji::is_clean_romaji_syllables(&after_dot.to_ascii_lowercase())
            && !has_dotfile_or_path_ja_tail(chunk, dict)
        {
            return true;
        }
    }
    if chunk.starts_with("http://") || chunk.starts_with("https://") {
        let after_scheme = chunk.split("://").nth(1).unwrap_or("");
        if let Some((_, tail)) = after_scheme.rsplit_once('/') {
            return !has_slash_ja_tail(tail, dict)
                && !is_strong_ja_tail_with_lattice(tail, dict);
        }
        return true;
    }
    if is_ssh_git_or_scp_chunk(chunk, dict) || is_env_assignment_chunk(chunk) {
        return true;
    }
    if chunk.starts_with("./")
        || chunk.starts_with("../")
        || chunk.starts_with("~/")
        || chunk.starts_with(".\\")
        || chunk.contains("::")
        || chunk.contains("->")
    {
        if let Some((_, tail)) = chunk.rsplit_once('/') {
            if has_dotfile_or_path_ja_tail(tail, dict) {
                return false;
            }
        }
        return true;
    }
    // Leading-slash POSIX paths (`/usr/local/bin`)
    if chunk.starts_with('/')
        && chunk.len() >= 4
        && chunk[1..].contains('/')
        && chunk[1..]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~'))
    {
        if let Some((_, tail)) = chunk.rsplit_once('/') {
            if has_dotfile_or_path_ja_tail(tail, dict) {
                return false;
            }
        }
        return true;
    }
    // Whole `@path` file references like `@README.md`, `@src/main.rs`
    if is_whole_at_path(chunk, dict) {
        return true;
    }
    // `@handle` mentions (e.g. `@alice`) and short `x@y` pairs (e.g. `a@b`), leaving `@example_botnimention` and `@Makefilenita-...` to tail-splitter
    if let Some((l, r)) = chunk.split_once('@') {
        if !l.is_empty()
            && l.len() <= 2
            && !r.is_empty()
            && r.len() <= 2
            && l.bytes().all(|b| b.is_ascii_alphanumeric())
            && r.bytes().all(|b| b.is_ascii_alphanumeric())
        {
            return true;
        }
    }
    if chunk.starts_with('@')
        && chunk.len() >= 2
        && chunk[1..]
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return !has_handle_ja_tail(&chunk[1..], dict)
            && find_at_path_prefix_len(chunk, dict).is_none();
    }
    // Shell substitutions & short shell status literals (`$(...)`, `${...}`, `$?`, `$$`)
    if chunk == "$?"
        || chunk == "$$"
        || (chunk.starts_with("$(") && chunk.ends_with(')') && chunk.len() >= 3 && chunk.is_ascii())
        || (chunk.starts_with("${") && chunk.ends_with('}') && chunk.len() >= 4 && chunk.is_ascii())
    {
        return true;
    }
    if chunk.starts_with('$')
        && chunk.len() >= 3
        && scan_dollar_skill_span(chunk, 0, chunk.len(), dict)
            .is_some_and(|(end_pos, _)| end_pos < chunk.len())
    {
        return false;
    }
    // Mixed secret/token/password patterns containing `&` or `$` or `#` (not currency/issue+JA tail, embedded `$20desu`, or bare `?`/`!`)
    let has_embedded_currency_or_issue = chunk
        .match_indices(['$', '#'])
        .any(|(pos, _)| {
            let sub = &chunk[pos..];
            scan_currency_or_issue_prefix_len(sub).is_some()
                && (has_currency_or_issue_ja_tail(sub)
                    || (pos > 0 && has_dollar_lhs_particle(&chunk[..pos], dict)))
        });
    let has_percent_ja_tail = !chunk.bytes().any(|b| matches!(b, b'&' | b'$' | b'#' | b'!'))
        && chunk.split_once('%').is_some_and(|(num, tail)| {
            !num.is_empty()
                && num.bytes().any(|b| b.is_ascii_digit())
                && num.bytes().all(|b| b.is_ascii_digit() || b == b'.')
                && !tail.is_empty()
                && tail.bytes().all(|b| b.is_ascii_lowercase())
                && crate::romaji::is_clean_romaji_syllables(tail)
        });
    if chunk.len() >= 4
        && chunk.bytes().all(|b| b.is_ascii_graphic())
        && chunk.bytes().any(|b| b.is_ascii_alphabetic())
        && chunk.bytes().any(|b| b.is_ascii_digit())
        && chunk.bytes().any(|b| matches!(b, b'&' | b'$' | b'%' | b'#' | b'!'))
        && !chunk.ends_with('?')
        && !chunk.ends_with('!')
        && !has_currency_or_issue_ja_tail(chunk)
        && !has_embedded_currency_or_issue
        && !has_percent_ja_tail
    {
        return true;
    }
    // Pure ASCII code operators
    if matches!(
        chunk,
        "=" | "+" | "*" | ";" | "+=" | "-=" | "*=" | "/=" | "==" | "!=" | "<=" | ">=" | "&&" | "||" | "=>" | "->" | "::" | "++" | "--"
    ) {
        return true;
    }
    let has_sentence_punct = chunk.contains(',') || chunk.contains('?') || chunk.contains('!');
    if chunk.contains('_') && !has_sentence_punct {
        if chunk.starts_with('@') && find_at_path_prefix_len(chunk, dict).is_some() {
            return false;
        }
        let last_seg = chunk.rsplit('/').next().unwrap_or(chunk);
        if has_dotfile_or_path_ja_tail(last_seg, dict) {
            return false;
        }
        if let Some((_, tail)) = last_seg.rsplit_once('_') {
            if has_slash_ja_tail(tail, dict) || has_dotfile_or_path_ja_tail(tail, dict) {
                return false;
            }
        }
        return true;
    }
    if is_hyphen_code_or_en(chunk, dict) {
        return true;
    }
    // Whole email address without trailing JA tail
    if is_exact_email_chunk(chunk) {
        return true;
    }
    // Windows drive path e.g. C:\foo
    let b = chunk.as_bytes();
    if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')
    {
        return true;
    }
    // CLI flags like -m, --release (rejecting flags with attached JA tail)
    if chunk.starts_with("--")
        && chunk.len() >= 3
        && b[2].is_ascii_alphanumeric()
        && chunk[2..].bytes().all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'=' | b'.'))
    {
        return find_cli_flag_prefix_len(chunk, dict).is_none();
    }
    if chunk.starts_with('-')
        && chunk.len() >= 2
        && chunk.len() <= 24
        && b[1].is_ascii_alphabetic()
        && chunk[1..].bytes().all(|c| c.is_ascii_alphanumeric() || c == b'-')
    {
        return find_cli_flag_prefix_len(chunk, dict).is_none();
    }
    if has_sentence_punct {
        return false;
    }
    if is_slash_code_path(chunk, dict) {
        return true;
    }
    if is_dotted_code_or_domain(chunk, dict) {
        return true;
    }
    false
}

fn is_method_call_chunk(chunk: &str) -> bool {
    let Some(open) = chunk.find('(') else {
        return false;
    };
    if open == 0 {
        return false;
    }
    let head = &chunk[..open];
    let head_ok = head.contains('.')
        && !head.starts_with('.')
        && !head.ends_with('.')
        && head
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_'));
    if !head_ok {
        return false;
    }
    if chunk.ends_with(')') {
        let args = &chunk[open + 1..chunk.len() - 1];
        return args
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b',' | b'"' | b'\''));
    }
    let args = &chunk[open + 1..];
    !args.contains(')')
        && args
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b',' | b'"' | b'\''))
}

fn is_exact_email_chunk(chunk: &str) -> bool {
    let Some((local, dom)) = chunk.split_once('@') else {
        return false;
    };
    !local.is_empty()
        && local
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'))
        && dom.contains('.')
        && !dom.starts_with('.')
        && !dom.ends_with('.')
        && dom
            .split('.')
            .all(|seg| !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-'))
        && dom
            .rsplit_once('.')
            .map(|(_, tld)| KNOWN_EMBED_DOMAIN_TLDS.contains(&tld.to_ascii_lowercase().as_str()))
            .unwrap_or(false)
}

fn has_handle_ja_tail(handle_body: &str, dict: &Dictionary) -> bool {
    if let Some((_, last)) = handle_body.rsplit_once('_') {
        if has_slash_ja_tail(last, dict) {
            return true;
        }
    }
    if handle_body.len() >= 6 {
        let lower = handle_body.to_ascii_lowercase();
        let mut found = false;
        dict.common_prefix_search_en(&lower, |len, _| {
            if len >= 3 && len + 2 <= lower.len() {
                let rem = &lower[len..];
                if starts_with_strong_ja_particle(rem)
                    && crate::romaji::is_clean_romaji_syllables(rem)
                {
                    found = true;
                }
            }
        });
        if found {
            return true;
        }
    }
    false
}

fn has_en_prefix_plus_ja_tail(seg_lower: &str, dict: &Dictionary) -> bool {
    let mut found = false;
    dict.common_prefix_search_en(seg_lower, |len, entry| {
        if !entry.is_upper_only() && len >= 2 && len + 2 <= seg_lower.len() {
            let rem = &seg_lower[len..];
            if starts_with_strong_ja_particle(rem) && crate::romaji::is_clean_romaji_syllables(rem)
            {
                found = true;
            }
        }
    });
    found
}

fn is_hyphen_code_or_en(s: &str, dict: &Dictionary) -> bool {
    if !s.contains('-') || s.starts_with('-') || s.ends_with('-') || s.len() < 3 {
        return false;
    }
    if !s.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
        return false;
    }
    let segs: Vec<&str> = s.split('-').collect();
    if segs.len() < 2 || segs.iter().any(|p| p.is_empty() || p.len() > 16) {
        return false;
    }

    // Reject katakana chōonpu with number+kana prefix (`100pa-sento`, `3pe-jime`, `5me-toru`, `2ko-su`)
    // and trailing JA particle attached to trailing digits (`utf-8ni`).
    if segs.iter().any(|p| p.bytes().any(|b| b.is_ascii_digit())) {
        for idx in 0..segs.len() {
            let seg = segs[idx];
            if seg.bytes().any(|b| b.is_ascii_uppercase())
                && !seg.bytes().all(|b| !b.is_ascii_alphabetic() || b.is_ascii_uppercase())
                && seg[1..].bytes().any(|b| b.is_ascii_uppercase())
                && has_en_prefix_plus_ja_tail(&seg.to_ascii_lowercase(), dict)
            {
                return false;
            }
            if seg.as_bytes()[0].is_ascii_digit() {
                let d_end = seg
                    .bytes()
                    .take_while(|b| b.is_ascii_digit())
                    .count();
                let alpha_tail = &seg[d_end..];
                if !alpha_tail.is_empty() {
                    let lower_tail = alpha_tail.to_ascii_lowercase();
                    let unit_stripped_tail = ["DCG", "dcg", "LDK", "ldk", "SLDK", "sldk", "DK", "dk"]
                        .iter()
                        .find_map(|p| alpha_tail.strip_prefix(p))
                        .or_else(|| {
                            let first = alpha_tail.as_bytes()[0];
                            if matches!(
                                first,
                                b'D' | b'd' | b'K' | b'k' | b'G' | b'g' | b'F' | b'W' | b'V' | b'A'
                            ) && alpha_tail.len() >= 2
                                && alpha_tail.as_bytes()[1].is_ascii_lowercase()
                            {
                                Some(&alpha_tail[1..])
                            } else {
                                None
                            }
                        });
                    let romaji_before_hyphen = crate::romaji::is_clean_romaji_syllables(&lower_tail)
                        || unit_stripped_tail.is_some_and(|t| {
                            t.bytes().all(|b| b.is_ascii_lowercase())
                                && crate::romaji::is_clean_romaji_syllables(t)
                        });
                    if romaji_before_hyphen {
                        if let Some(next_seg) = segs.get(idx + 1) {
                            let next_lower = next_seg.to_ascii_lowercase();
                            let next_is_real_en = next_lower.len() >= 3
                                && dict
                                    .lookup_en_exact(&next_lower)
                                    .is_some_and(|e| !e.is_upper_only());
                            if next_seg.bytes().all(|b| b.is_ascii_lowercase())
                                && crate::romaji::is_clean_romaji_syllables(&next_lower)
                                && !next_is_real_en
                            {
                                return false;
                            }
                        }
                        if idx + 1 == segs.len()
                            && crate::romaji::is_clean_romaji_syllables(&lower_tail)
                            && starts_with_strong_ja_particle(&lower_tail)
                        {
                            return false;
                        }
                    }
                }
            }
        }
        return segs.iter().all(|seg| {
            seg.bytes().any(|b| b.is_ascii_digit())
                || dict.lookup_en_exact(&seg.to_ascii_lowercase()).is_some()
                || (seg.len() <= 6 && seg.bytes().all(|b| b.is_ascii_uppercase()))
                || (seg.len() <= 10
                    && !crate::romaji::is_clean_romaji_syllables(&seg.to_ascii_lowercase())
                    && !has_en_prefix_plus_ja_tail(&seg.to_ascii_lowercase(), dict))
        });
    }

    // Alphabetic hyphenated tokens: never allow internal `[a-z][A-Z]` romaji/brand hybrids
    // (`brewdeinsuto-rusitaYAIMEgane`) or katakana chōonpu phrases (`T-syatu`, `Wi-Figatunagaranai`).
    let mut dict_hit_count = 0usize;
    let is_wifi_pair = segs.len() == 2
        && segs[0] == "Wi"
        && segs[1] == "Fi";
    if is_wifi_pair {
        return true;
    }

    for (idx, &seg) in segs.iter().enumerate() {
        let lower = seg.to_ascii_lowercase();
        let all_upper = seg.bytes().all(|b| b.is_ascii_uppercase());
        if !all_upper && seg[1..].bytes().any(|b| b.is_ascii_uppercase()) {
            return false;
        }
        if has_en_prefix_plus_ja_tail(&lower, dict) {
            return false;
        }
        let in_dict = dict.lookup_en_exact(&lower).is_some();
        if in_dict {
            dict_hit_count += 1;
        }
        let valid_seg = if in_dict {
            seg.len() >= 3
                || (idx == 0 && lower == "e")
                || all_upper
                || (seg.len() == 2 && segs.len() == 2 && !crate::romaji::is_clean_romaji_syllables(&lower))
        } else if all_upper
            && ((2..=6).contains(&seg.len())
                || (seg.len() == 1
                    && (idx > 0 || (segs.len() == 2 && segs[1].as_bytes()[0].is_ascii_uppercase()))))
        {
            true
        } else {
            (3..=10).contains(&seg.len())
                && !crate::romaji::is_clean_romaji_syllables(&lower)
                && segs.len() >= 2
        };
        if !valid_seg {
            return false;
        }
    }
    let both_lower_clean_romaji = segs.len() == 2
        && segs
            .iter()
            .all(|seg| !seg.bytes().any(|b| b.is_ascii_uppercase()) && crate::romaji::is_clean_romaji_syllables(&seg.to_ascii_lowercase()))
        && !segs[0].eq_ignore_ascii_case("e")
        && !segs[0].eq_ignore_ascii_case("my")
        && dict.lookup_en_exact(&segs.concat().to_ascii_lowercase()).is_none();
    if both_lower_clean_romaji {
        return false;
    }

    dict_hit_count >= 1
        || (segs
            .iter()
            .all(|seg| (1..=6).contains(&seg.len()) && seg.bytes().all(|b| b.is_ascii_uppercase()))
            && (segs.len() == 2 || segs.iter().any(|seg| seg.len() >= 2)))
}

const POSIX_BASENAMES: &[&str] = &[
    "hosts", "bin", "sbin", "etc", "usr", "var", "tmp", "opt", "dev", "env", "log", "lib",
    "libexec", "home", "root", "proc", "sys", "mnt", "srv", "boot", "conf",
];

const AGENT_SLASH_COMMANDS: &[&str] = &[
    "add-dir", "agent", "agents", "boost", "browser", "btw", "bug", "clear", "code-review",
    "command", "compact", "config", "context", "cost", "debug", "diff", "docs", "doctor", "exit",
    "export", "fast", "files", "find", "goal", "grill-me", "help", "hooks", "ide", "init",
    "install", "learn", "lint", "login", "logout", "loop", "mcp", "memory", "model", "models",
    "new", "permissions", "plan", "plugins", "pr", "quit", "refactor", "release", "rename",
    "report", "reset", "resume", "review", "rewind", "rules", "schedule", "search", "security",
    "security-review", "settings", "skills", "stats", "status", "statusline", "swarm", "tasks",
    "teamwork", "terminal", "test", "theme", "think", "tmp", "todos", "tools", "undo", "upgrade",
    "usage", "vim", "worktree",
];

fn is_valid_ja_romaji_after_agent_token_case(tail: &str) -> bool {
    const AGENT_BOUNDARIES: &[&str] = &[
        "shimasita", "simasita", "shimasu", "simasu", "shiyou", "syou", "shinai", "sinai",
        "shite", "site", "shita", "sita", "suru", "sasete", "sareta", "sareru", "dekiru",
        "dekinai", "kudasai", "mitai", "mo-do",
        "sann", "san", "zennin", "zenin",
        "kara", "made", "desu", "nado", "deha", "toha", "nimo", "demo", "kedo", "node", "noni",
        "yori", "dake", "tte",
        "kore", "sore", "are",
        "de", "wo", "ni", "ha", "wa", "ga", "no", "to", "mo", "ka", "he",
    ];
    let tail_lower = tail.to_ascii_lowercase();
    for &p in AGENT_BOUNDARIES {
        if let Some(rem_lower) = tail_lower.strip_prefix(p) {
            let rem_orig = &tail[p.len()..];
            if rem_orig.is_empty()
                || !rem_orig.as_bytes()[0].is_ascii_lowercase()
                || crate::romaji::is_clean_romaji_syllables(rem_lower)
                || crate::romaji::parse_romaji_span(rem_lower, 0, false)
                    .stray_positions
                    .is_empty()
            {
                return true;
            }
        }
    }
    false
}

fn scan_fraction_or_date_prefix_len(slice: &str) -> Option<usize> {
    let b = slice.as_bytes();
    let mut p = 0usize;
    let mut parts = 0usize;
    while p < b.len() && parts < 3 {
        let seg_s = p;
        while p < b.len() && b[p].is_ascii_digit() && (p - seg_s) < 4 {
            p += 1;
        }
        if p == seg_s || (p < b.len() && b[p].is_ascii_digit()) {
            return None;
        }
        parts += 1;
        if p < b.len() && b[p] == b'/' && p + 1 < b.len() && b[p + 1].is_ascii_digit() {
            p += 1;
        } else {
            break;
        }
    }
    if parts >= 2 {
        Some(p)
    } else {
        None
    }
}

fn has_low_cost_ja_entry(lower_romaji: &str, dict: &Dictionary) -> bool {
    if !crate::romaji::is_clean_romaji_syllables(lower_romaji) {
        return false;
    }
    let kana = crate::romaji::parse_romaji_span(lower_romaji, 0, true).settled_kana;
    if kana.is_empty() {
        return false;
    }
    dict.lookup_ja_exact(&kana)
        .first()
        .map(|e| e.cost < 5500)
        .unwrap_or(false)
}

fn is_valid_ja_romaji_with_particle(tail_lower: &str) -> bool {
    const PARTICLES: &[&str] = &[
        "kara", "made", "desu", "nado", "deha", "toha", "nimo", "demo", "tte", "de", "wo", "ni",
        "ha", "wa", "ga", "no", "to", "mo", "ka",
    ];
    for &p in PARTICLES {
        if let Some(rem) = tail_lower.strip_prefix(p) {
            if rem.is_empty()
                || crate::romaji::is_clean_romaji_syllables(rem)
                || crate::romaji::parse_romaji_span(rem, 0, false)
                    .stray_positions
                    .is_empty()
            {
                return true;
            }
        }
    }
    false
}

fn scan_currency_or_issue_prefix_len(slice: &str) -> Option<usize> {
    let b = slice.as_bytes();
    if b.len() < 2 || !matches!(b[0], b'$' | b'#') || !b[1].is_ascii_digit() {
        return None;
    }
    let mut p = 1usize;
    while p < b.len() && b[p].is_ascii_digit() {
        p += 1;
    }
    if b[0] == b'$' {
        while p + 3 < b.len()
            && b[p] == b','
            && b[p + 1..p + 4].iter().all(|c| c.is_ascii_digit())
            && (p + 4 == b.len() || !b[p + 4].is_ascii_digit())
        {
            p += 4;
        }
        if p + 1 < b.len() && b[p] == b'.' && b[p + 1].is_ascii_digit() {
            p += 1;
            while p < b.len() && b[p].is_ascii_digit() {
                p += 1;
            }
        }
    }
    Some(p)
}

fn has_currency_or_issue_ja_tail(chunk: &str) -> bool {
    let Some(plen) = scan_currency_or_issue_prefix_len(chunk) else {
        return false;
    };
    let tail = &chunk[plen..];
    !tail.is_empty() && is_valid_ja_romaji_with_particle(&tail.to_ascii_lowercase())
}

fn find_cli_flag_prefix_len(chunk: &str, dict: &Dictionary) -> Option<usize> {
    if chunk.starts_with('-')
        && !chunk.starts_with("--")
        && chunk.len() >= 5
        && chunk.as_bytes()[1].is_ascii_alphabetic()
        && chunk[1..].bytes().all(|b| b.is_ascii_alphanumeric())
    {
        let tail = &chunk[2..];
        let tail_lower = tail.to_ascii_lowercase();
        let whole_lower = chunk[1..].to_ascii_lowercase();
        if dict.lookup_en_exact(&whole_lower).is_none()
            && !has_low_cost_ja_entry(&whole_lower, dict)
            && crate::romaji::is_clean_romaji_syllables(&tail_lower)
        {
            let kana = crate::romaji::parse_romaji_span(&tail_lower, 0, true).settled_kana;
            if crate::lattice::has_clean_ja_lattice_evidence(&kana, dict) {
                return Some(2);
            }
        }
    }
    let prefix_len = if chunk.starts_with("--") {
        2usize
    } else if chunk.starts_with('-') {
        1usize
    } else {
        return None;
    };
    if chunk.len() <= prefix_len + 2 {
        return None;
    }
    let body = &chunk[prefix_len..];
    if !body.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'-') {
        return None;
    }
    let last_dash = body.rfind('-');
    let seg_start_in_chunk = prefix_len + last_dash.map(|d| d + 1).unwrap_or(0);
    let last_seg = &chunk[seg_start_in_chunk..];
    if last_seg.len() < 4 {
        return None;
    }
    let last_lower = last_seg.to_ascii_lowercase();
    let mut best_word_len: Option<usize> = None;
    dict.common_prefix_search_en(&last_lower, |len, entry| {
        if !entry.is_upper_only() && len >= 3 && len + 2 <= last_lower.len() {
            let rem = &last_lower[len..];
            if is_valid_ja_romaji_with_particle(rem)
                && best_word_len.map(|prev| len > prev).unwrap_or(true)
            {
                best_word_len = Some(len);
            }
        }
    });
    best_word_len.map(|len| seg_start_in_chunk + len)
}

fn has_dollar_lhs_particle(lhs: &str, dict: &Dictionary) -> bool {
    if lhs.is_empty() {
        return false;
    }
    let lower = lhs.to_ascii_lowercase();
    if is_agent_lhs_with_particle(lhs, dict) || crate::romaji::is_clean_romaji_syllables(&lower) {
        return true;
    }
    const PARTICLES: &[&str] = &[
        "kara", "made", "yori", "nado", "de", "wo", "ni", "ha", "wa", "ga", "no", "to", "mo", "ya",
    ];
    for &p in PARTICLES {
        if let Some(before) = lower.strip_suffix(p) {
            if !before.is_empty()
                && (before.as_bytes()[before.len() - 1].is_ascii_digit()
                    || dict.lookup_en_exact(before).is_some())
            {
                return true;
            }
        }
    }
    false
}

fn is_agent_lhs_with_particle(lhs: &str, dict: &Dictionary) -> bool {
    if lhs.is_empty() || lhs.contains('/') || lhs.contains('@') || lhs.contains('~') || lhs.starts_with('.') {
        return false;
    }
    let lb = lhs.as_bytes();
    if !lb[lb.len() - 1].is_ascii_alphabetic() {
        return false;
    }
    if lhs.len() <= 5 && lhs.bytes().all(|b| b.is_ascii_uppercase()) {
        return false;
    }
    let lhs_lower = lhs.to_ascii_lowercase();
    if dict.lookup_en_exact(&lhs_lower).is_some() {
        return false;
    }
    const PARTICLES: &[&str] = &[
        "kara", "made", "desu", "nado", "deha", "toha", "nimo", "demo", "tte", "de", "wo", "ni",
        "ha", "wa", "ga", "no", "to", "mo",
    ];
    for &p in PARTICLES {
        if let Some(before_p) = lhs_lower.strip_suffix(p) {
            if before_p.is_empty() {
                continue;
            }
            if crate::romaji::is_clean_romaji_syllables(before_p) {
                return true;
            }
            if dict.lookup_en_exact(before_p).is_some() || is_dotted_code_or_domain(before_p, dict)
            {
                return true;
            }
            if is_en_compound_or_plural_word(before_p, dict) {
                return true;
            }
            // Also allow EN/Camel/ACRONYM prefix+JA or JA+ACRONYM (`Xcodekarakotobade`, `claudecodede`, `konoPRha`)
            for split in 2..before_p.len() {
                let head = &before_p[..split];
                let head_raw = &lhs[..split];
                let mid = &before_p[split..];
                let mid_raw = &lhs[split..split + mid.len()];
                if (dict.lookup_en_exact(head).is_some()
                    || is_en_compound_or_plural_word(head, dict)
                    || (mid.len() >= 4 && lhs.as_bytes()[0].is_ascii_uppercase())
                    || (head.len() >= 2
                        && crate::romaji::is_clean_romaji_syllables(head)
                        && (2..=5).contains(&mid.len())
                        && mid_raw.bytes().all(|b| b.is_ascii_uppercase())))
                    && (dict.lookup_en_exact(mid).is_some()
                        || crate::romaji::is_clean_romaji_syllables(mid)
                        || ((2..=5).contains(&mid.len())
                            && mid_raw.bytes().all(|b| b.is_ascii_uppercase())))
                {
                    let _ = head_raw;
                    return true;
                }
            }
        }
    }
    false
}

fn is_en_compound_or_plural_word(word_lower: &str, dict: &Dictionary) -> bool {
    if let Some(stem) = word_lower.strip_suffix('s') {
        if stem.len() >= 4 && dict.lookup_en_exact(stem).is_some() {
            return true;
        }
    }
    for split in 3..word_lower.len().saturating_sub(2) {
        let w1 = &word_lower[..split];
        let w2 = &word_lower[split..];
        if dict.lookup_en_exact(w1).is_some() && dict.lookup_en_exact(w2).is_some() {
            return true;
        }
    }
    false
}

fn is_whole_at_path(chunk: &str, dict: &Dictionary) -> bool {
    let Some(after) = chunk.strip_prefix('@') else {
        return false;
    };
    if after.is_empty()
        || after.contains("..")
        || after.ends_with('/')
        || after.ends_with('.')
        || (!after.contains('/') && !after.contains('.'))
        || !after
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~'))
    {
        return false;
    }
    if let Some((prefix_part, tail)) = after.rsplit_once('/') {
        if tail.is_empty()
            || (!prefix_part.is_empty() && prefix_part.split('/').any(|s| s.is_empty()))
            || (dict.lookup_en_exact(&tail.to_ascii_lowercase()).is_none()
                && has_dotfile_or_path_ja_tail(tail, dict))
        {
            return false;
        }
        if let Some((_, ext)) = tail.rsplit_once('.') {
            return KNOWN_EXT_OR_TLD.contains(&ext.to_ascii_lowercase().as_str());
        }
        // Scoped npm package (`@types/react`, `@anthropic-ai/sdk`)
        if !prefix_part.contains('/') && prefix_part.len() >= 2 && tail.len() >= 2 {
            let p_lower = prefix_part.to_ascii_lowercase();
            let t_lower = tail.to_ascii_lowercase();
            let non_ja_scope = !crate::romaji::is_clean_romaji_syllables(&p_lower)
                || !has_low_cost_ja_entry(&p_lower, dict)
                || prefix_part.contains('-');
            let non_ja_pkg = !crate::romaji::is_clean_romaji_syllables(&t_lower)
                || !has_low_cost_ja_entry(&t_lower, dict)
                || dict.lookup_en_exact(&t_lower).is_some()
                || tail.contains('-');
            return non_ja_scope
                && non_ja_pkg
                && (dict.lookup_en_exact(&t_lower).is_some()
                    || (!is_valid_ja_romaji_after_agent_token_case(tail)
                        && !is_strong_ja_tail_with_lattice(tail, dict)
                        && !crate::romaji::is_clean_romaji_syllables(&t_lower)));
        }
        return false;
    }
    let Some((stem, ext)) = after.rsplit_once('.') else {
        return false;
    };
    !stem.is_empty()
        && KNOWN_EXT_OR_TLD.contains(&ext.to_ascii_lowercase().as_str())
        && !has_dotfile_or_path_ja_tail(after, dict)
}

fn find_at_path_prefix_len(at_slice: &str, dict: &Dictionary) -> Option<usize> {
    let raw_after = at_slice.strip_prefix('@')?;
    let scan_end = raw_after
        .bytes()
        .position(|b| {
            !(b.is_ascii_alphanumeric() || matches!(b, b'/' | b'.' | b'_' | b'-' | b'~' | b':'))
        })
        .unwrap_or(raw_after.len());
    let after = &raw_after[..scan_end];
    if after.is_empty() || after.contains("..") {
        return None;
    }
    // 0. Early `<dir>/<stem>.<ext><JA_tail>/...` before a second `/` (e.g. `@docs/design.mdwoyonde/reviewsite`)
    if after.contains('/') {
        let lower = after.to_ascii_lowercase();
        for (dot_pos, _) in after.match_indices('.') {
            if dot_pos == 0 || dot_pos + 2 > after.len() {
                continue;
            }
            let after_dot_end = after[dot_pos + 1..]
                .find('/')
                .map(|rel| dot_pos + 1 + rel)
                .unwrap_or(after.len());
            let seg = &lower[dot_pos + 1..after_dot_end];
            for &ext in KNOWN_EXT_OR_TLD {
                if seg.len() > ext.len()
                    && seg.starts_with(ext)
                    && !KNOWN_EXT_OR_TLD.iter().any(|&longer| {
                        longer.len() > ext.len()
                            && longer.starts_with(ext)
                            && seg.starts_with(longer)
                    })
                {
                    let rem_seg = &after[dot_pos + 1 + ext.len()..after_dot_end];
                    if let Some(after_colon) = rem_seg.strip_prefix(':') {
                        let d_len = after_colon
                            .bytes()
                            .take_while(|b| b.is_ascii_digit())
                            .count();
                        let after_d = &after_colon[d_len..];
                        if d_len >= 1
                            && (after_d.is_empty()
                                || is_valid_ja_romaji_after_agent_token_case(after_d)
                                || is_strong_ja_tail_with_lattice(after_d, dict))
                        {
                            return Some(1 + dot_pos + 1 + ext.len() + 1 + d_len);
                        }
                    }
                    if is_valid_ja_romaji_after_agent_token_case(rem_seg) {
                        return Some(1 + dot_pos + 1 + ext.len());
                    }
                }
            }
        }
    }

    if let Some(last_sl) = after.rfind('/') {
        let prefix = &after[..=last_sl];
        if prefix.split('/').filter(|s| !s.is_empty()).any(|s| s.contains("..")) {
            return None;
        }
        let tail = &after[last_sl + 1..];
        if let Some(stem_len) = find_filename_or_ext_prefix_len(tail, dict) {
            return Some(1 + last_sl + 1 + stem_len);
        }
        let tail_lower = tail.to_ascii_lowercase();
        let mut scoped_pkg_len: Option<usize> = None;
        dict.common_prefix_search_en(&tail_lower, |len, entry| {
            if len >= 3
                && len < tail.len()
                && (entry.is_dev_glossary() || !crate::romaji::is_clean_romaji_syllables(&tail_lower[..len]))
            {
                let rem = &tail[len..];
                let rem_lower = &tail_lower[len..];
                if starts_with_strong_ja_particle(rem_lower)
                    && is_valid_ja_romaji_after_agent_token_case(rem)
                    && scoped_pkg_len.map(|prev| len > prev).unwrap_or(true)
                {
                    scoped_pkg_len = Some(len);
                }
            }
        });
        if let Some(pkg_len) = scoped_pkg_len {
            return Some(1 + last_sl + 1 + pkg_len);
        }
        if !tail.is_empty() && is_valid_ja_romaji_after_agent_token_case(tail) {
            return Some(1 + last_sl + 1);
        }
        return None;
    }
    if after.contains('.') {
        let stem_len = find_filename_or_ext_prefix_len(after, dict)?;
        return Some(1 + stem_len);
    }

    let lower = after.to_ascii_lowercase();
    // Tier 1: Longest known EN/handle word (`@claude`, `@channel`, `@Makefile`, `@Dockerfile`, `@media`)
    for p in (2..after.len()).rev() {
        let stem = &after[..p];
        let stem_lower = &lower[..p];
        let rem = &after[p..];
        if !is_valid_ja_romaji_after_agent_token_case(rem) {
            continue;
        }
        let is_known_handle = matches!(
            stem_lower,
            "claude" | "channel" | "here" | "everyone" | "codex" | "cursor" | "orca" | "path" | "media"
        ) || (stem.len() >= 3
            && !crate::romaji::is_clean_romaji_syllables(stem_lower)
            && dict.lookup_en_exact(stem_lower).is_some())
            || (stem.as_bytes()[0].is_ascii_uppercase()
                && !stem.contains('-')
                && (dict.lookup_en_exact(stem_lower).is_some()
                    || is_en_compound_or_plural_word(stem_lower, dict)
                    || matches!(stem_lower, "makefile" | "dockerfile" | "cargofile" | "gemfile")));
        if is_known_handle {
            return Some(1 + p);
        }
    }
    // Extensionless hyphenated handles with JA boundary (`@agent-reviewerniirai`)
    if let Some(sep) = after.rfind('-') {
        if sep >= 2
            && sep + 3 < after.len()
            && !after[..sep].contains(':')
            && !is_agent_lhs_with_particle(&after[..sep], dict)
        {
            let last_seg = &lower[sep + 1..];
            let mut best_seg_len: Option<usize> = None;
            dict.common_prefix_search_en(last_seg, |len, _| {
                if len >= 3 && len + 2 <= last_seg.len() {
                    let rem = &after[sep + 1 + len..];
                    if (is_valid_ja_romaji_after_agent_token_case(rem)
                        || is_strong_ja_tail_with_lattice(rem, dict))
                        && best_seg_len.map(|p| len > p).unwrap_or(true)
                    {
                        best_seg_len = Some(len);
                    }
                }
            });
            if let Some(sl) = best_seg_len {
                return Some(1 + sep + 1 + sl);
            }
        }
    }
    // Tier 2: Shortest UpperCamel / digit handle (`@2x`, `@V2`, `@FooBar`)
    for p in 2..after.len() {
        let stem = &after[..p];
        let stem_lower = &lower[..p];
        let rem = &after[p..];
        if !stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
            break;
        }
        if !is_valid_ja_romaji_after_agent_token_case(rem) {
            continue;
        }
        let is_upper_file =
            stem.as_bytes()[0].is_ascii_uppercase() && !crate::romaji::is_clean_romaji_syllables(stem_lower);
        let is_digit_handle = stem.bytes().any(|b| b.is_ascii_digit());
        if is_upper_file || is_digit_handle {
            return Some(1 + p);
        }
    }
    // Tier 3: Japanese name handle + honorific (`@tanakasannnikakuninsimasu`)
    for p in 3..after.len() {
        let stem = &after[..p];
        if !stem.bytes().all(|b| b.is_ascii_alphabetic()) {
            break;
        }
        let rem_lower = &lower[p..];
        if (rem_lower.starts_with("sann") || rem_lower.starts_with("san"))
            && is_valid_ja_romaji_after_agent_token_case(&after[p..])
        {
            return Some(1 + p);
        }
    }
    None
}

fn scan_agent_slash_commands(
    raw: &str,
    chunk_start: usize,
    chunk_end: usize,
    dict: &Dictionary,
    opts: SpanScanOptions,
    out: &mut Vec<TokenSpan>,
) {
    let chunk = &raw[chunk_start..chunk_end];
    if !chunk.contains('/') || chunk.contains("//") {
        return;
    }
    let h = &dict.header;
    let cb = chunk.as_bytes();
    let mut emitted_split_cmd = false;

    for sl in 0..cb.len() {
        if cb[sl] != b'/' || sl + 1 >= cb.len() {
            continue;
        }
        let cmd_start = chunk_start + sl + 1;
        let cmd_slice = &chunk[sl + 1..];
        if !cmd_slice.as_bytes()[0].is_ascii_lowercase() {
            continue;
        }
        let mut run_len = 0usize;
        while run_len < cmd_slice.len()
            && run_len < 36
            && (cmd_slice.as_bytes()[run_len].is_ascii_lowercase()
                || cmd_slice.as_bytes()[run_len].is_ascii_digit()
                || matches!(cmd_slice.as_bytes()[run_len], b'_' | b':' | b'-' | b'.'))
        {
            run_len += 1;
        }
        if sl + 1 + run_len < cb.len() && cb[sl + 1 + run_len] == b'/' {
            continue;
        }
        let lhs_particle_ok = is_agent_command_lhs_ok(chunk, sl, dict);
        let lhs_clean_romaji_or_at_verb = sl > 0 && {
            let lhs = &chunk[..sl];
            let lhs_trimmed = lhs.trim_end_matches([',', ':', '(', '[']);
            let lhs_lower = lhs_trimmed.to_ascii_lowercase();
            (crate::romaji::is_clean_romaji_syllables(&lhs_lower)
                && !matches!(
                    lhs_lower.as_str(),
                    "asa" | "hiru" | "yoru" | "kore" | "sore" | "are" | "hai" | "otoko" | "okane" | "sansei"
                ))
                || (lhs_trimmed != lhs
                    && !lhs_trimmed.is_empty()
                    && (lhs_trimmed.starts_with('@')
                        || is_agent_lhs_with_particle(lhs_trimmed, dict)))
                || (lhs.starts_with('@')
                    && find_at_path_prefix_len(lhs, dict).is_some_and(|plen| {
                        plen < lhs.len()
                            && crate::romaji::is_clean_romaji_syllables(&lhs[plen..].to_ascii_lowercase())
                    }))
                || (lhs.starts_with('$')
                    && scan_dollar_skill_span(chunk, 0, sl, dict)
                        .is_some_and(|(d_end, _)| d_end < sl && is_valid_ja_romaji_after_agent_token_case(&lhs[d_end..])))
        };
        if !lhs_particle_ok && !lhs_clean_romaji_or_at_verb {
            continue;
        }

        for cmd_len in (2..=run_len).rev() {
            let cmd = &cmd_slice[..cmd_len];
            if matches!(cmd.as_bytes()[cmd_len - 1], b'-' | b':' | b'_' | b'.') {
                continue;
            }
            let tail = &cmd_slice[cmd_len..];
            let boundary_ok = tail.is_empty()
                || (!tail.as_bytes()[0].is_ascii_alphanumeric()
                    && !matches!(tail.as_bytes()[0], b'/' | b'-' | b'_' | b':' | b'.'))
                || is_valid_ja_romaji_after_agent_token_case(tail);

            let is_a_group = AGENT_SLASH_COMMANDS.contains(&cmd);
            let tail_lower = tail.to_ascii_lowercase();
            let boundary_ok_for_a = boundary_ok
                || (is_a_group
                    && tail_lower.len() <= 3
                    && tail_lower.bytes().all(|b| b.is_ascii_lowercase())
                    && !crate::romaji::is_clean_romaji_syllables(&tail_lower)
                    && [
                        "kara", "made", "desu", "nado", "deha", "toha", "nimo", "demo", "tte",
                        "de", "wo", "ni", "ha", "wa", "ga", "no", "to", "mo", "ka",
                    ]
                    .iter()
                    .any(|p| p.starts_with(&tail_lower)));
            if is_a_group && boundary_ok_for_a {
                let start = chunk_start + sl;
                let incomplete_short_tail = !boundary_ok
                    || (tail_lower.len() <= 3
                        && !crate::romaji::is_clean_romaji_syllables(&tail_lower));
                let end = if incomplete_short_tail && cmd_len + tail.len() == cmd_slice.len() {
                    chunk_end
                } else {
                    cmd_start + cmd_len
                };
                let tail_has_pending = !tail_lower.is_empty()
                    && !crate::romaji::parse_romaji_span(&tail_lower, 0, false)
                        .pending_romaji
                        .is_empty();
                out.push(TokenSpan {
                    start,
                    end,
                    surface: raw[start..end].to_string(),
                    kind: SpanKind::EnCode,
                    cost: if tail.is_empty() {
                        1500
                    } else if tail_has_pending {
                        -1500
                    } else {
                        200
                    },
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
                emitted_split_cmd = true;
                break;
            }
        }
        if !emitted_split_cmd {
            for cmd_len in (2..=run_len).rev() {
                let cmd = &cmd_slice[..cmd_len];
                if matches!(cmd.as_bytes()[cmd_len - 1], b'-' | b':' | b'_' | b'.') || cmd.contains("..") {
                    continue;
                }
                let tail = &cmd_slice[cmd_len..];
                let boundary_ok = tail.is_empty()
                    || (!tail.as_bytes()[0].is_ascii_alphanumeric()
                        && !matches!(tail.as_bytes()[0], b'/' | b'-' | b'_' | b':' | b'.'))
                    || is_valid_ja_romaji_after_agent_token_case(tail);
                if !boundary_ok {
                    continue;
                }
                let seg_has_ja_tail = |cmd_last_seg: &str, full_last_seg: &str| -> bool {
                    if dict.lookup_en_exact(cmd_last_seg).is_some() {
                        return false;
                    }
                    (1..cmd_last_seg.len()).any(|sp| {
                        let head = &cmd_last_seg[..sp];
                        let rem_full = &full_last_seg[sp..];
                        let clean_split = crate::romaji::is_clean_romaji_syllables(cmd_last_seg)
                            && is_valid_ja_romaji_with_particle(rem_full);
                        let prefix_split = sp >= 2
                            && head.bytes().all(|b| b.is_ascii_alphanumeric())
                            && (dict.lookup_en_exact(head).is_some()
                                || (head.len() >= 3
                                    && !crate::romaji::is_clean_romaji_syllables(head)))
                            && is_strong_ja_tail_with_lattice(rem_full, dict);
                        clean_split || prefix_split
                    })
                };
                let kebab_last_has_ja_tail = cmd
                    .rfind(['-', '.', ':'])
                    .map(|delim| seg_has_ja_tail(&cmd[delim + 1..], &cmd_slice[delim + 1..]))
                    .unwrap_or(false);
                let cmd_has_ja_tail = !cmd.contains(['-', '.', ':'])
                    && seg_has_ja_tail(cmd, cmd_slice);
                let is_structured_cmd = (cmd.contains('-') || cmd.contains('.') || cmd.contains(':'))
                    && !cmd.starts_with(['-', '.', ':'])
                    && cmd.split(['-', '.', ':']).all(|seg| {
                        !seg.is_empty() && seg.bytes().all(|b| b.is_ascii_alphanumeric())
                    })
                    && !has_low_cost_ja_entry(&cmd.replace(['-', '.', ':'], ""), dict)
                    && !kebab_last_has_ja_tail;
                let has_unlisted_tail = !tail.is_empty() && is_strong_ja_tail_with_lattice(tail, dict);
                let is_b_group = !is_structured_cmd
                    && !kebab_last_has_ja_tail
                    && !cmd_has_ja_tail
                    && !has_low_cost_ja_entry(cmd, dict)
                    && ((!crate::romaji::is_clean_romaji_syllables(cmd)
                        && ((cmd.len() >= 4 && dict.lookup_en_exact(cmd).is_some())
                            || cmd.contains('_')
                            || cmd.contains(':')
                            || (cmd.len() <= 4
                                && !cmd
                                    .bytes()
                                    .any(|b| matches!(b, b'a' | b'e' | b'i' | b'o' | b'u' | b'y')))
                            || (cmd.len() >= 3 && has_unlisted_tail)))
                        || (cmd.len() >= 4 && dict.lookup_en_exact(cmd).is_some())
                        || (has_unlisted_tail
                            && matches!(
                                cmd,
                                "qa" | "ci" | "cd" | "pr" | "ui" | "ux" | "db" | "js" | "ts" | "go" | "py"
                            )));
                if !lhs_particle_ok
                    && lhs_clean_romaji_or_at_verb
                    && !is_structured_cmd
                    && !cmd.contains(':')
                    && !cmd.contains('_')
                    && !(has_unlisted_tail && (!crate::romaji::is_clean_romaji_syllables(cmd) || dict.lookup_en_exact(cmd).is_some()))
                    && (cmd.len() < 4 || dict.lookup_en_exact(cmd).is_none())
                {
                    continue;
                }
                let cost = if is_structured_cmd {
                    Some(if tail.is_empty() { 1500 } else { 400 })
                } else if is_b_group {
                    Some(if has_unlisted_tail { 450 } else { 1900 })
                } else {
                    None
                };
                if let Some(cmd_cost) = cost {
                    let start = chunk_start + sl;
                    let end = cmd_start + cmd_len;
                    out.push(TokenSpan {
                        start,
                        end,
                        surface: raw[start..end].to_string(),
                        kind: SpanKind::EnCode,
                        cost: cmd_cost,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                    emitted_split_cmd = true;
                    break;
                }
            }
        }
    }

    // At field start (or code-safe mode), keep leading `/[a-z]...` literal while typing
    // recognized slash-command prefixes once unambiguous (>= 3 chars or exact command),
    // so `/plan` and `/help` never oscillate while `/ashitamo`, `/ido`, and `/kyou` stay `・...`.
    if (opts.at_field_start || opts.is_code_safe) && chunk.starts_with('/') && chunk.len() >= 2 && !emitted_split_cmd {
        let after = &chunk[1..];
        if !after.contains('/')
            && after.len() <= 32
            && after.as_bytes()[0].is_ascii_lowercase()
            && after
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || matches!(b, b'_' | b':' | b'-'))
        {
            let is_a_prefix = AGENT_SLASH_COMMANDS.iter().any(|c| c.starts_with(after));
            let is_structured_cmd = after.contains('_')
                || after.contains('-')
                || after.contains(':')
                || after.bytes().any(|b| b.is_ascii_digit());
            let has_stray_romaji = !crate::romaji::parse_romaji_span(after, 0, false)
                .stray_positions
                .is_empty();
            let keep_literal = opts.is_code_safe
                || is_structured_cmd
                || (after.len() >= 3 && is_a_prefix)
                || (after.len() >= 2 && has_stray_romaji);
            if keep_literal {
                out.push(TokenSpan {
                    start: chunk_start,
                    end: chunk_end,
                    surface: chunk.to_string(),
                    kind: SpanKind::EnCode,
                    cost: 1200,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
            }
        }
    }
}

fn is_agent_command_lhs_ok(chunk: &str, sl: usize, dict: &Dictionary) -> bool {
    if sl == 0 {
        return true;
    }
    if matches!(chunk.as_bytes()[sl - 1], b',' | b':' | b'(' | b'[') {
        return true;
    }
    is_agent_lhs_with_particle(&chunk[..sl], dict)
}

fn scan_dollar_skill_span(
    raw: &str,
    dollar_pos: usize,
    chunk_end: usize,
    dict: &Dictionary,
) -> Option<(usize, i32)> {
    let after = &raw[dollar_pos + 1..chunk_end];
    if after.is_empty() || !(after.as_bytes()[0].is_ascii_alphabetic() || after.as_bytes()[0] == b'_') {
        return None;
    }
    let mut id_len = 0usize;
    while id_len < after.len()
        && id_len < 40
        && (after.as_bytes()[id_len].is_ascii_alphanumeric()
            || matches!(after.as_bytes()[id_len], b'_' | b'-'))
    {
        id_len += 1;
    }
    while id_len > 0 && after.as_bytes()[id_len - 1] == b'-' {
        id_len -= 1;
    }
    if id_len == 0 {
        return None;
    }
    let ident = &after[..id_len];
    let ident_lower = ident.to_ascii_lowercase();

    // 1. ALL_CAPS prefix with lowercase JA tail (e.g. `$HOMEnioku`, `$PATHwotoosu`, `$NODE_ENVgaproduction`)
    let caps_len = ident.bytes().take_while(|b| b.is_ascii_uppercase() || *b == b'_').count();
    if caps_len >= 2 && caps_len < ident.len() && ident.as_bytes()[caps_len - 1].is_ascii_uppercase() {
        let rem = &ident[caps_len..];
        let rem_lower = rem.to_ascii_lowercase();
        let rem_en_after_particle = ["kara", "made", "desu", "de", "wo", "ni", "ha", "wa", "ga", "no", "to", "mo"]
            .iter()
            .any(|p| {
                rem_lower
                    .strip_prefix(p)
                    .is_some_and(|rest| rest.len() >= 3 && dict.lookup_en_exact(rest).is_some())
            });
        if is_valid_ja_romaji_after_agent_token_case(rem) || rem_en_after_particle {
            return Some((dollar_pos + 1 + caps_len, 1400));
        }
    }

    // 2. Underscore/hyphen segment tail + JA (e.g. `$skill_v2wotsukau` / `$skill-creatorwotukau`)
    if let Some(sep) = ident.rfind(['_', '-']) {
        let seg_start = sep + 1;
        if seg_start < ident.len() {
            let seg_orig = &ident[seg_start..];
            let seg_lower = &ident_lower[seg_start..];
            let mut best: Option<usize> = None;
            dict.common_prefix_search_en(seg_lower, |len, _| {
                if len >= 2 && len + 2 <= seg_lower.len() {
                    let rem = &seg_orig[len..];
                    if is_valid_ja_romaji_after_agent_token_case(rem)
                        && best.map(|p| len > p).unwrap_or(true)
                    {
                        best = Some(len);
                    }
                }
            });
            if let Some(blen) = best {
                return Some((dollar_pos + 1 + seg_start + blen, 1400));
            }
        }
    }

    // 3. Longest EN word or skill name prefix + JA tail (e.g. `$skillwotsukau`, `$learnwotsukau`, `$deploywojikkou`, `$xlsxdehiraku`)
    let mut best_len: Option<usize> = None;
    dict.common_prefix_search_en(&ident_lower, |len, entry| {
        if !entry.is_upper_only() && len >= 3 && len + 2 <= ident_lower.len() {
            let rem = &ident[len..];
            if (is_valid_ja_romaji_after_agent_token_case(rem)
                || is_strong_ja_tail_with_lattice(rem, dict))
                && best_len.map(|p| len > p).unwrap_or(true)
            {
                best_len = Some(len);
            }
        }
    });
    if best_len.is_none() {
        for kw in ["skill", "learn", "swarm", "boost"] {
            if ident_lower.len() > kw.len() && ident_lower.starts_with(kw) {
                let rem = &ident[kw.len()..];
                if is_valid_ja_romaji_after_agent_token_case(rem) {
                    best_len = Some(kw.len());
                    break;
                }
            }
        }
    }
    if best_len.is_none() && !has_low_cost_ja_entry(&ident_lower, dict) {
        for split_len in (2..ident.len().saturating_sub(2)).rev() {
            let head_lower = &ident_lower[..split_len];
            let rem = &ident[split_len..];
            if !has_low_cost_ja_entry(head_lower, dict)
                && (!crate::romaji::is_clean_romaji_syllables(head_lower)
                    || dict.lookup_en_exact(head_lower).is_some())
                && is_strong_ja_tail_with_lattice(rem, dict)
            {
                best_len = Some(split_len);
                break;
            }
        }
    }
    if let Some(split_len) = best_len {
        return Some((dollar_pos + 1 + split_len, 1400));
    }

    // 4. Whole literal identifier (including romaji identifiers like `$tesuto`)
    Some((dollar_pos + 1 + id_len, 1450))
}

pub fn is_clean_code_phrase_token(core: &str, raw_tok: &str, dict: &Dictionary) -> bool {
    if raw_tok == "." || raw_tok == ".." || raw_tok.starts_with("./") {
        return true;
    }
    if core.is_empty() {
        return false;
    }
    if is_whole_code_chunk(raw_tok, dict) || is_whole_code_chunk(core, dict) {
        return true;
    }
    if core.contains("::") || core.contains("->") || core.contains("++") || core.contains("--") {
        return true;
    }
    if let Some((lhs, rhs)) = core.split_once(':') {
        if !lhs.is_empty()
            && !rhs.is_empty()
            && lhs.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            && rhs.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
            && (lhs.bytes().any(|b| b.is_ascii_digit())
                || rhs.bytes().any(|b| b.is_ascii_digit())
                || dict.lookup_en_exact(&lhs.to_ascii_lowercase()).is_some()
                || !crate::romaji::is_clean_romaji_syllables(&lhs.to_ascii_lowercase()))
        {
            return true;
        }
    }
    if core.contains('@') {
        if is_exact_email_chunk(core) || is_whole_at_path(core, dict) {
            return true;
        }
        if let Some((local, dom)) = core.split_once('@') {
            let at_pos = core.find('@').unwrap_or(0);
            return local.len() >= 2
                && dom.len() >= 2
                && !dom.contains('.')
                && !is_agent_lhs_with_particle(local, dict)
                && find_at_path_prefix_len(&core[at_pos..], dict).is_none()
                && local
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'))
                && dom
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'));
        }
        return false;
    }
    if core.contains('/') {
        return is_slash_code_path(core, dict);
    }
    if core.contains('.') {
        return is_method_call_chunk(core)
            || is_dotted_code_or_domain(core, dict)
            || raw_tok == "...";
    }
    if core.starts_with('-') || core.starts_with('+') {
        return find_cli_flag_prefix_len(core, dict).is_none()
            && !has_currency_or_issue_ja_tail(core);
    }
    if core.contains('_') {
        if let Some((_, tail)) = core.rsplit_once('_') {
            return !has_slash_ja_tail(tail, dict);
        }
        return true;
    }
    false
}

fn find_filename_or_ext_prefix_len(tail: &str, dict: &Dictionary) -> Option<usize> {
    if tail.is_empty() || tail.contains('/') {
        return None;
    }
    let lower = tail.to_ascii_lowercase();
    let skip_dot = usize::from(tail.starts_with('.'));

    // 1. `<stem>.<ext><JA tail>` (e.g. `.tmux.confwohensyuu`, `init.luawomiru`, `main.rswomiru`)
    if let Some(dot_rel) = tail[skip_dot..].rfind('.') {
        let dot_pos = skip_dot + dot_rel;
        if dot_pos + 2 <= tail.len() {
            let after_dot = &lower[dot_pos + 1..];
            if KNOWN_EXT_OR_TLD.contains(&after_dot) {
                return None;
            }
            let mut best_ext: Option<usize> = None;
            for &ext in KNOWN_EXT_OR_TLD {
                if after_dot.len() > ext.len()
                    && after_dot.starts_with(ext)
                    && !KNOWN_EXT_OR_TLD.iter().any(|&longer| {
                        longer.len() > ext.len()
                            && longer.starts_with(ext)
                            && after_dot.starts_with(longer)
                    })
                {
                    let rem_orig = &tail[dot_pos + 1 + ext.len()..];
                    let rem = &after_dot[ext.len()..];
                    if let Some(after_colon) = rem_orig.strip_prefix(':') {
                        let d_len = after_colon
                            .bytes()
                            .take_while(|b| b.is_ascii_digit())
                            .count();
                        let after_d = &after_colon[d_len..];
                        if d_len >= 1
                            && (after_d.is_empty()
                                || is_valid_ja_romaji_after_agent_token_case(after_d)
                                || is_strong_ja_tail_with_lattice(after_d, dict))
                        {
                            let end_len = dot_pos + 1 + ext.len() + 1 + d_len;
                            if best_ext.map(|prev| end_len > prev).unwrap_or(true) {
                                best_ext = Some(end_len);
                            }
                            continue;
                        }
                    }
                    if is_valid_ja_romaji_after_agent_token_case(rem_orig)
                        || (starts_with_strong_ja_particle(rem)
                            || (rem.len() >= 4 && crate::romaji::is_clean_romaji_syllables(rem)))
                    {
                        let end_len = dot_pos + 1 + ext.len();
                        if best_ext.map(|prev| end_len > prev).unwrap_or(true) {
                            best_ext = Some(end_len);
                        }
                    }
                }
            }
            if best_ext.is_some() {
                return best_ext;
            }
        }
    }

    // 2. Dotfiles ending in `rc` / `profile` / `ignore` or English/config stem (`~/.zshrcnituiki`, `~/.npmrcnituika`, `~/.envwokaku`)
    if let Some(after_orig) = tail.strip_prefix('.') {
        let after = &lower[1..];
        for split_len in (2..after.len()).rev() {
            let stem = &after[..split_len];
            let rem = &after[split_len..];
            let rem_orig = &after_orig[split_len..];
            if !stem.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_') {
                continue;
            }
            let is_cfg_stem = (stem.ends_with("rc") && stem.len() >= 4 && !crate::romaji::is_clean_romaji_syllables(stem))
                || stem.ends_with("profile")
                || stem.ends_with("ignore")
                || (stem.len() >= 3 && dict.lookup_en_exact(stem).is_some() && !crate::romaji::is_clean_romaji_syllables(stem));
            if is_cfg_stem && is_valid_ja_romaji_after_agent_token_case(rem_orig)
                && (starts_with_strong_ja_particle(rem) || !rem_orig.is_empty())
            {
                return Some(1 + split_len);
            }
        }
    }

    // 3. Path tail matching POSIX basename (`bin`, `hosts`, `env`, `log`, `tmp`, etc.) + strong JA tail
    let mut best_word_len: Option<usize> = None;
    for &base in POSIX_BASENAMES {
        if lower.len() >= base.len() + 2 && lower.starts_with(base) {
            let rem_orig = &tail[base.len()..];
            if is_valid_ja_romaji_after_agent_token_case(rem_orig)
                && best_word_len.map(|prev| base.len() > prev).unwrap_or(true)
            {
                best_word_len = Some(base.len());
            }
        }
    }

    // 4. Path tail matching `<known EN/config word>=3.. (including `api` / plural `users`) + <strong JA tail>`
    dict.common_prefix_search_en(&lower, |len, entry| {
        if !entry.is_upper_only() && len >= 3 && len + 2 <= lower.len() {
            let stem = &lower[..len];
            let stem_clean_romaji = crate::romaji::is_clean_romaji_syllables(stem);
            if stem_clean_romaji && starts_with_strong_ja_particle(lower.as_str()) {
                return;
            }
            if !stem_clean_romaji || entry.is_dev_glossary() || len >= 4 {
                let rem_orig = &tail[len..];
                let rem_lower = rem_orig.to_ascii_lowercase();
                if (starts_with_strong_ja_particle(&rem_lower)
                    || is_valid_ja_romaji_after_agent_token_case(rem_orig))
                    && best_word_len.map(|prev| len > prev).unwrap_or(true)
                {
                    best_word_len = Some(len);
                }
                if len + 3 <= lower.len() && lower.as_bytes()[len] == b's' {
                    let rem_plural_orig = &tail[len + 1..];
                    let rem_plural_lower = rem_plural_orig.to_ascii_lowercase();
                    if (starts_with_strong_ja_particle(&rem_plural_lower)
                        || is_valid_ja_romaji_after_agent_token_case(rem_plural_orig))
                        && best_word_len.map(|prev| len + 1 > prev).unwrap_or(true)
                    {
                        best_word_len = Some(len + 1);
                    }
                }
            }
        }
    });
    // 5. Generic OOV filename/dotfile stem + strong JA particle with clean JA lattice evidence
    if best_word_len.is_none() && lower.len() >= 6 {
        let min_split = if tail.starts_with('.') { 4 } else { 3 };
        for split_len in (min_split..lower.len().saturating_sub(2)).rev() {
            let stem = &lower[..split_len];
            let rem_orig = &tail[split_len..];
            if stem.ends_with(['.', '-'])
                || !stem
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
            {
                continue;
            }
            let stem_clean = stem.trim_start_matches('.');
            if stem_clean.len() < 3 || has_low_cost_ja_entry(stem_clean, dict) {
                continue;
            }
            let stem_non_ja = !crate::romaji::is_clean_romaji_syllables(stem_clean)
                || dict.lookup_en_exact(stem_clean).is_some()
                || POSIX_BASENAMES.contains(&stem_clean);
            if stem_non_ja && is_strong_ja_tail_with_lattice(rem_orig, dict) {
                return Some(split_len);
            }
        }
    }
    best_word_len
}

fn has_dotfile_or_path_ja_tail(tail: &str, dict: &Dictionary) -> bool {
    if tail.is_empty() || tail.contains('/') {
        return false;
    }
    find_filename_or_ext_prefix_len(tail, dict).is_some_and(|n| n < tail.len())
        || has_slash_ja_tail(tail, dict)
}

fn scan_path_url_email_with_tail(
    raw: &str,
    chunk_start: usize,
    chunk_end: usize,
    dict: &Dictionary,
    opts: SpanScanOptions,
    out: &mut Vec<TokenSpan>,
) {
    let chunk = &raw[chunk_start..chunk_end];
    let h = &dict.header;

    // 0a. `@path` / `@handle` at chunk start with JA tail (e.g. `@src/main.rswoyonde`, `@Makefileni...`)
    if let Some(after_at) = chunk.strip_prefix('@') {
        if let Some(at_len) = find_at_path_prefix_len(chunk, dict) {
            let end_pos = chunk_start + at_len;
            out.push(TokenSpan {
                start: chunk_start,
                end: end_pos,
                surface: raw[chunk_start..end_pos].to_string(),
                kind: SpanKind::EnCode,
                cost: 1350,
                lid: h.pos_noun_sahen,
                rid: h.pos_noun_sahen,
            });
            if !chunk[at_len..].contains('@') && !chunk[at_len..].contains('/') {
                return;
            }
        } else if opts.agent_notation {
            let lower_at = after_at.to_ascii_lowercase();
            if !after_at.is_empty()
                && !after_at.contains('/')
                && !after_at.contains('.')
                && after_at
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
                && matches!(
                    lower_at.as_str(),
                    "media" | "channel" | "here" | "everyone" | "claude" | "codex" | "cursor"
                )
            {
                out.push(TokenSpan {
                    start: chunk_start,
                    end: chunk_end,
                    surface: chunk.to_string(),
                    kind: SpanKind::EnCode,
                    cost: 1400,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
                return;
            }
        }
    }

    // 0b. CLI flags with attached JA tail (`--dangerously-skip-permissionswotukeru`, `--releasewotsukau`)
    if let Some(flag_len) = find_cli_flag_prefix_len(chunk, dict) {
        let end_pos = chunk_start + flag_len;
        out.push(TokenSpan {
            start: chunk_start,
            end: end_pos,
            surface: raw[chunk_start..end_pos].to_string(),
            kind: SpanKind::EnCode,
            cost: 1450,
            lid: h.pos_noun_sahen,
            rid: h.pos_noun_sahen,
        });
        return;
    }

    // 1. `~/.zshrcnituiki`, `~/.tmux.confwohensyuu`, `~/.ssh/confignituiki`, `./src/main.rswomiru`, `src/main.rswohiraku`, URLs, `/usr/local/binnioku`, `/var/log/syslogwomiru`
    if let Some(last_sl) = chunk.rfind('/') {
        let prefix = &chunk[..=last_sl];
        let is_single_root_posix = prefix == "/" && {
            let tail_lower = chunk[last_sl + 1..].to_ascii_lowercase();
            POSIX_BASENAMES
                .iter()
                .any(|&base| tail_lower.len() >= base.len() + 2 && tail_lower.starts_with(base))
        };
        let is_rel_slash_path = !prefix.starts_with('/') && {
            let first_seg = chunk.split('/').next().unwrap_or("");
            let slash_count = prefix.bytes().filter(|&b| b == b'/').count();
            !first_seg.is_empty()
                && !is_agent_lhs_with_particle(first_seg, dict)
                && !first_seg.starts_with('@')
                && first_seg
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
                && (chunk[last_sl + 1..].contains('.')
                    || (slash_count >= 2
                        && !crate::romaji::is_clean_romaji_syllables(
                            &first_seg.to_ascii_lowercase(),
                        )))
        };
        if prefix.starts_with("http://")
            || prefix.starts_with("https://")
            || prefix.starts_with("~/")
            || prefix.starts_with("./")
            || prefix.starts_with("../")
            || (prefix.starts_with("${") && prefix.contains("}/"))
            || is_single_root_posix
            || (prefix.starts_with('/') && prefix.len() >= 3)
            || is_rel_slash_path
        {
            let tail = &chunk[last_sl + 1..];
            if let Some(stem_len) = find_filename_or_ext_prefix_len(tail, dict) {
                let end_pos = chunk_start + last_sl + 1 + stem_len;
                out.push(TokenSpan {
                    start: chunk_start,
                    end: end_pos,
                    surface: raw[chunk_start..end_pos].to_string(),
                    kind: SpanKind::EnCode,
                    cost: 1400,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
                return;
            }
            if (prefix.starts_with("http://") || prefix.starts_with("https://"))
                && !tail.is_empty()
                && is_strong_ja_tail_with_lattice(tail, dict)
            {
                let end_pos = chunk_start + last_sl + 1;
                out.push(TokenSpan {
                    start: chunk_start,
                    end: end_pos,
                    surface: raw[chunk_start..end_pos].to_string(),
                    kind: SpanKind::EnCode,
                    cost: 1400,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
                return;
            }
        }
    } else if chunk.starts_with('.') {
        if let Some(stem_len) = find_filename_or_ext_prefix_len(chunk, dict) {
            let end_pos = chunk_start + stem_len;
            out.push(TokenSpan {
                start: chunk_start,
                end: end_pos,
                surface: raw[chunk_start..end_pos].to_string(),
                kind: SpanKind::EnCode,
                cost: 1450,
                lid: h.pos_noun_sahen,
                rid: h.pos_noun_sahen,
            });
            return;
        }
    }

    // 2. snake_case with JA tail (`node_moduleswosakujo`, `user_idgakaburu`)
    if !chunk.contains('/') && !chunk.starts_with('@') {
        if let Some(last_us) = chunk.rfind('_') {
            if last_us > 0 && last_us + 2 < chunk.len() {
                let tail_lower = chunk[last_us + 1..].to_ascii_lowercase();
                let mut best_len: Option<usize> = None;
                dict.common_prefix_search_en(&tail_lower, |len, _| {
                    if len >= 2 && len + 2 <= tail_lower.len() {
                        let rem = &tail_lower[len..];
                        if starts_with_strong_ja_particle(rem)
                            && crate::romaji::is_clean_romaji_syllables(rem)
                            && best_len.map(|p| len > p).unwrap_or(true)
                        {
                            best_len = Some(len);
                        }
                    }
                });
                if let Some(split_len) = best_len {
                    let end_pos = chunk_start + last_us + 1 + split_len;
                    out.push(TokenSpan {
                        start: chunk_start,
                        end: end_pos,
                        surface: raw[chunk_start..end_pos].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1450,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                }
            }
        }
    }

    // 3. `@handle` with JA tail (`@example_botnimention`)
    if let Some(after_at) = chunk.strip_prefix('@') {
        if has_handle_ja_tail(after_at, dict) {
            if let Some(last_us) = after_at.rfind('_') {
                let tail_lower = after_at[last_us + 1..].to_ascii_lowercase();
                let mut best_len: Option<usize> = None;
                dict.common_prefix_search_en(&tail_lower, |len, _| {
                    if len >= 2 && len + 2 <= tail_lower.len() {
                        let rem = &tail_lower[len..];
                        if starts_with_strong_ja_particle(rem)
                            && crate::romaji::is_clean_romaji_syllables(rem)
                            && best_len.map(|p| len > p).unwrap_or(true)
                        {
                            best_len = Some(len);
                        }
                    }
                });
                if let Some(split_len) = best_len {
                    let end_pos = chunk_start + 1 + last_us + 1 + split_len;
                    out.push(TokenSpan {
                        start: chunk_start,
                        end: end_pos,
                        surface: raw[chunk_start..end_pos].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1450,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                }
            } else {
                let lower = after_at.to_ascii_lowercase();
                let mut best_len: Option<usize> = None;
                dict.common_prefix_search_en(&lower, |len, _| {
                    if len >= 3 && len + 2 <= lower.len() {
                        let rem = &lower[len..];
                        if starts_with_strong_ja_particle(rem)
                            && crate::romaji::is_clean_romaji_syllables(rem)
                            && best_len.map(|p| len > p).unwrap_or(true)
                        {
                            best_len = Some(len);
                        }
                    }
                });
                if let Some(split_len) = best_len {
                    let end_pos = chunk_start + 1 + split_len;
                    out.push(TokenSpan {
                        start: chunk_start,
                        end: end_pos,
                        surface: raw[chunk_start..end_pos].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1450,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                }
            }
        }
    }

    // 4. Embedded email (priority 1) vs mid-chunk `@path` (priority 2, e.g. `Codede@src/main.rswoyonde`, `@Cargo.tomlto@Cargo.lockwokurabete`, `kono@pathhatadasii?`)
    for (at_rel, _) in chunk.match_indices('@') {
        if at_rel > 0 && at_rel + 2 < chunk.len() {
            let local = &chunk[..at_rel];
            let host_start = chunk_start + at_rel + 1;
            let email_end = if !local.contains('@')
                && local
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'+' | b'-'))
                && at_rel + 3 < chunk.len()
            {
                find_domain_or_ext_end(raw, host_start, chunk_end, true)
            } else {
                None
            };
            if let Some(dom_end) = email_end {
                out.push(TokenSpan {
                    start: chunk_start,
                    end: dom_end,
                    surface: raw[chunk_start..dom_end].to_string(),
                    kind: SpanKind::EnCode,
                    cost: 1400,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
                continue;
            }
            if opts.agent_notation {
                let at_slice = &chunk[at_rel..];
                let lhs_at_ok = is_agent_lhs_with_particle(local, dict)
                    || crate::romaji::is_clean_romaji_syllables(&local.to_ascii_lowercase())
                    || (local.starts_with('@')
                        && find_at_path_prefix_len(local, dict).is_some_and(|plen| {
                            plen < local.len()
                                && is_valid_ja_romaji_after_agent_token_case(&local[plen..])
                        }));
                if lhs_at_ok {
                    let at_path_len = if is_whole_at_path(at_slice, dict) {
                        Some(at_slice.len())
                    } else {
                        find_at_path_prefix_len(at_slice, dict)
                    };
                    if let Some(plen) = at_path_len {
                        let s = chunk_start + at_rel;
                        let e = s + plen;
                        out.push(TokenSpan {
                            start: s,
                            end: e,
                            surface: raw[s..e].to_string(),
                            kind: SpanKind::EnCode,
                            cost: 1350,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                        });
                    }
                }
            }
        }
    }
}

fn is_valid_ja_tail_after_en(rem: &str) -> bool {
    if rem.is_empty() {
        return true;
    }
    let b0 = rem.as_bytes()[0];
    if matches!(b0, b'.' | b',' | b'?' | b'!' | b']' | b')' | b'/' | b':') {
        return true;
    }
    if b0.is_ascii_uppercase() {
        return false;
    }
    let lower_rem = rem.to_ascii_lowercase();
    if starts_with_strong_ja_particle(&lower_rem) {
        return true;
    }
    let ja_prefix_end = rem
        .bytes()
        .position(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
        .unwrap_or(rem.len());
    let ja_prefix = &rem[..ja_prefix_end];
    if ja_prefix.is_empty() || ja_prefix.starts_with('-') {
        return false;
    }
    let ja_prefix_lower = ja_prefix.to_ascii_lowercase();
    if starts_with_strong_ja_particle(&ja_prefix_lower) {
        return true;
    }
    let parsed = crate::romaji::parse_romaji_span(&ja_prefix_lower, 0, true);
    parsed.stray_positions.is_empty()
        && (ja_prefix_end == rem.len() || parsed.pending_romaji.is_empty())
}

fn scan_hyphenated_en_spans(
    raw: &str,
    chunk_start: usize,
    chunk_end: usize,
    dict: &Dictionary,
    out: &mut Vec<TokenSpan>,
) {
    let chunk = &raw[chunk_start..chunk_end];
    if !chunk.contains('-') {
        return;
    }
    let bytes = chunk.as_bytes();
    let h = &dict.header;

    for (idx, &b) in bytes.iter().enumerate() {
        if b != b'-' || idx < 1 || idx + 1 >= chunk.len() || !bytes[idx - 1].is_ascii_alphanumeric() {
            continue;
        }

        let mut run_start = idx;
        while run_start > 0 && bytes[run_start - 1].is_ascii_alphanumeric() {
            run_start -= 1;
        }

        let mut left_candidates: Vec<(usize, bool)> = Vec::new();
        let push_cand = |list: &mut Vec<(usize, bool)>, s: usize, starts_upper: bool| {
            if !list.iter().any(|&(prev_s, _)| prev_s == s) {
                list.push((s, starts_upper));
            }
        };

        // Candidate A: uppercase-started EN/product/acronym segment directly before `-`
        if bytes[idx - 1].is_ascii_uppercase() || bytes[idx - 1].is_ascii_digit() {
            let mut ls = idx;
            while ls > run_start && (bytes[ls - 1].is_ascii_uppercase() || bytes[ls - 1].is_ascii_digit()) {
                ls -= 1;
            }
            if bytes[ls].is_ascii_uppercase() {
                push_cand(&mut left_candidates, ls, true);
            }
        }
        let mut pas_pos = idx;
        while pas_pos > run_start
            && (bytes[pas_pos - 1].is_ascii_lowercase() || bytes[pas_pos - 1].is_ascii_digit())
        {
            pas_pos -= 1;
        }
        while pas_pos > run_start && bytes[pas_pos - 1].is_ascii_uppercase() {
            let mut seg_start = pas_pos;
            while seg_start > run_start && bytes[seg_start - 1].is_ascii_uppercase() {
                seg_start -= 1;
            }
            if seg_start + 1 < pas_pos && pas_pos < idx && bytes[pas_pos].is_ascii_lowercase() {
                push_cand(&mut left_candidates, pas_pos - 1, true);
            }
            push_cand(&mut left_candidates, seg_start, true);
            pas_pos = seg_start;
            let prev_tail = pas_pos;
            while pas_pos > run_start
                && (bytes[pas_pos - 1].is_ascii_lowercase() || bytes[pas_pos - 1].is_ascii_digit())
            {
                pas_pos -= 1;
            }
            if pas_pos == prev_tail {
                break;
            }
        }

        // Keep only validated Candidate A starts (`len 1..=16`)
        left_candidates.retain(|&(ls, _)| {
            let left_sub = &chunk[ls..idx];
            if !(1..=16).contains(&left_sub.len()) || !left_sub.as_bytes()[0].is_ascii_uppercase() {
                return false;
            }
            let left_lower = left_sub.to_ascii_lowercase();
            ((2..=6).contains(&left_sub.len())
                && left_sub.bytes().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit())
                && left_sub.bytes().any(|c| c.is_ascii_uppercase()))
                || dict.lookup_en_exact(&left_lower).is_some()
                || left_sub == "Wi"
                || left_sub.len() == 1
        });

        // Candidate B: lowercase-started segment (whole run at chunk start, or embedded after JA vowel/'n')
        if run_start == 0 {
            let left_sub = &chunk[0..idx];
            if (1..=14).contains(&left_sub.len())
                && left_sub.bytes().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
            {
                let left_lower = left_sub.to_ascii_lowercase();
                if left_lower == "e"
                    || left_lower == "my"
                    || (left_sub.len() >= 3 && dict.lookup_en_exact(&left_lower).is_some())
                {
                    push_cand(&mut left_candidates, 0, false);
                }
            }
        }
        let emb_min = run_start.max(1).max(idx.saturating_sub(12));
        for s in emb_min..idx {
            let prev_b = bytes[s - 1];
            let valid_prev = !prev_b.is_ascii_alphabetic()
                || matches!(prev_b.to_ascii_lowercase(), b'a' | b'i' | b'u' | b'e' | b'o' | b'n');
            if !valid_prev {
                continue;
            }
            let left_sub = &chunk[s..idx];
            if !left_sub.bytes().all(|c| c.is_ascii_lowercase()) {
                continue;
            }
            let left_lower = left_sub.to_ascii_lowercase();
            if (left_sub.len() >= 3
                && dict.lookup_en_exact(&left_lower).is_some()
                && !crate::romaji::is_clean_romaji_syllables(&left_lower))
                || left_lower == "wi"
            {
                push_cand(&mut left_candidates, s, false);
            }
        }

        let right_tail = &chunk[idx + 1..];
        for (left_start, left_starts_upper) in left_candidates {
            let left_sub = &chunk[left_start..idx];
            let left_lower = left_sub.to_ascii_lowercase();

            // Shape R1: Digit RHS (`UTF-8`, `UTF-16`, `HTTP-2`, `GPT-4`, `Claude-4`, `M-1`)
            if right_tail.as_bytes()[0].is_ascii_digit()
                && (left_starts_upper || !crate::romaji::is_clean_romaji_syllables(&left_lower))
            {
                let d_len = right_tail
                    .bytes()
                    .take_while(|c| c.is_ascii_digit())
                    .count();
                if (1..=4).contains(&d_len) && is_valid_ja_tail_after_en(&right_tail[d_len..]) {
                    let abs_s = chunk_start + left_start;
                    let abs_e = chunk_start + idx + 1 + d_len;
                    out.push(TokenSpan {
                        start: abs_s,
                        end: abs_e,
                        surface: raw[abs_s..abs_e].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1500,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                }
            }

            // Shape R2: Multi-character alphabetic RHS (`Wi-Fi`, `e-mail`, `MacBook-Pro`, `Type-Script`)
            let mut found_multi_r = false;
            for p_len in 2..=right_tail.len().min(14) {
                let cand_r = &right_tail[..p_len];
                if !cand_r.bytes().all(|c| c.is_ascii_alphabetic()) {
                    break;
                }
                if !is_valid_ja_tail_after_en(&right_tail[p_len..]) {
                    continue;
                }
                if left_sub.len() == 1 && left_starts_upper && !cand_r.as_bytes()[0].is_ascii_uppercase() {
                    continue;
                }
                let cand_lower = cand_r.to_ascii_lowercase();
                let full_lower = format!("{}{}", left_lower, cand_lower);
                let full_entry = dict.lookup_en_exact(&full_lower);
                let both_lower = !left_starts_upper && !cand_r.bytes().any(|c| c.is_ascii_uppercase());

                let cand_in_dict = cand_r.len() >= 3 && dict.lookup_en_exact(&cand_lower).is_some();
                let upper_acronym_rhs = left_starts_upper
                    && cand_r.len() <= 6
                    && cand_r.bytes().all(|c| c.is_ascii_uppercase());
                let wifi_literal = left_sub == "Wi" && cand_r == "Fi";

                let right_valid = full_entry.is_some()
                    || wifi_literal
                    || upper_acronym_rhs
                    || (cand_in_dict
                        && (!both_lower
                            || left_lower == "e"
                            || left_lower == "my"
                            || !crate::romaji::is_clean_romaji_syllables(&left_lower)
                            || !crate::romaji::is_clean_romaji_syllables(&cand_lower)));

                if right_valid {
                    found_multi_r = true;
                    let abs_s = chunk_start + left_start;
                    let abs_e = chunk_start + idx + 1 + p_len;
                    let raw_span = &raw[abs_s..abs_e];
                    let all_caps = raw_span
                        .bytes()
                        .all(|c| !c.is_ascii_alphabetic() || c.is_ascii_uppercase());
                    let (surface, cost) = match full_entry {
                        Some(ref e) if e.is_proper_cased() && e.surface.contains('-') && !all_caps => {
                            (e.surface.clone(), 1400)
                        }
                        Some(_) => (raw_span.to_string(), 1400),
                        None => (raw_span.to_string(), 1500),
                    };
                    out.push(TokenSpan {
                        start: abs_s,
                        end: abs_e,
                        surface,
                        kind: SpanKind::EnCode,
                        cost,
                        lid: h.pos_noun_sahen,
                        rid: h.pos_noun_sahen,
                    });
                }
            }

            // Shape R3: Single-character RHS (`Type-C`, `USB-C`, `Type-A`, `type-c`) when no longer RHS matched
            if !found_multi_r {
                let r0 = right_tail.as_bytes()[0];
                let next_upper = right_tail
                    .as_bytes()
                    .get(1)
                    .map(|c| c.is_ascii_uppercase())
                    .unwrap_or(false);
                if !next_upper && is_valid_ja_tail_after_en(&right_tail[1..]) {
                    let allow_single_upper = r0.is_ascii_uppercase() && left_starts_upper;
                    let allow_single_lower = !left_starts_upper
                        && r0.is_ascii_lowercase()
                        && matches!(r0, b'a' | b'b' | b'c' | b'd' | b'x')
                        && left_sub.len() >= 3
                        && dict.lookup_en_exact(&left_lower).is_some()
                        && !crate::romaji::is_clean_romaji_syllables(&left_lower);
                    if allow_single_upper || allow_single_lower {
                        let abs_s = chunk_start + left_start;
                        let abs_e = chunk_start + idx + 2;
                        out.push(TokenSpan {
                            start: abs_s,
                            end: abs_e,
                            surface: raw[abs_s..abs_e].to_string(),
                            kind: SpanKind::EnCode,
                            cost: 1500,
                            lid: h.pos_noun_sahen,
                            rid: h.pos_noun_sahen,
                        });
                    }
                }
            }
        }
    }
}

fn emit_compound_pascal_prefix(
    raw: &str,
    u_start: usize,
    chunk_end: usize,
    dict: &Dictionary,
    out: &mut Vec<TokenSpan>,
) {
    let bytes = raw.as_bytes();
    let h = &dict.header;
    let mut segs: Vec<(usize, usize)> = Vec::new();
    let mut cur = u_start;
    while cur < chunk_end && bytes[cur].is_ascii_uppercase() && segs.len() < 5 {
        let s_start = cur;
        cur += 1;
        while cur < chunk_end && bytes[cur].is_ascii_lowercase() {
            cur += 1;
        }
        segs.push((s_start, cur));
    }
    if segs.len() < 2 {
        return;
    }

    let emit_compound_or_spaced = |end_pos: usize, out: &mut Vec<TokenSpan>, k: usize| {
        let span_str = &raw[u_start..end_pos];
        let combined_lower = span_str.to_ascii_lowercase();
        if let Some(entry) = dict.lookup_en_exact(&combined_lower) {
            let surf = if entry.is_proper_cased() || entry.surface.contains(' ') {
                entry.surface
            } else {
                span_str.to_string()
            };
            out.push(TokenSpan {
                start: u_start,
                end: end_pos,
                surface: surf,
                kind: SpanKind::EnCode,
                cost: 900,
                lid: h.pos_noun_proper,
                rid: h.pos_noun_proper,
            });
            return;
        }
        let mut spaced_surface: Option<String> = None;
        for split in (1..k).rev() {
            let lhs_end = segs[split - 1].1;
            let rhs_start = segs[split].0;
            if rhs_start >= end_pos {
                continue;
            }
            let lhs_raw = &raw[u_start..lhs_end];
            let rhs_raw = &raw[rhs_start..end_pos];
            let lhs_lower = lhs_raw.to_ascii_lowercase();
            let rhs_lower = rhs_raw.to_ascii_lowercase();
            if lhs_raw.len() < 3
                || rhs_raw.len() < 3
                || !matches!(
                    rhs_lower.as_str(),
                    "actions"
                        | "workers"
                        | "router"
                        | "pro"
                        | "studio"
                        | "code"
                        | "agent"
                        | "agents"
                        | "engine"
                        | "manager"
                        | "runner"
                        | "server"
                        | "client"
                        | "desktop"
                        | "browser"
                        | "drive"
                        | "mail"
                        | "docs"
                        | "sheets"
                        | "slides"
                        | "maps"
                        | "search"
                        | "watch"
                        | "cloud"
                        | "models"
                        | "pages"
                )
            {
                continue;
            }
            if let (Some(le), Some(re)) = (
                dict.lookup_en_exact(&lhs_lower),
                dict.lookup_en_exact(&rhs_lower),
            ) {
                let l_surf = if le.is_proper_cased() {
                    le.surface
                } else {
                    lhs_raw.to_string()
                };
                let r_surf = if re.is_proper_cased() {
                    re.surface
                } else {
                    rhs_raw.to_string()
                };
                spaced_surface = Some(format!("{} {}", l_surf, r_surf));
                break;
            }
        }
        let span_cost = if spaced_surface.is_some() { 900 } else { 1700 };
        out.push(TokenSpan {
            start: u_start,
            end: end_pos,
            surface: spaced_surface.unwrap_or_else(|| span_str.to_string()),
            kind: SpanKind::EnCode,
            cost: span_cost,
            lid: h.pos_noun_proper,
            rid: h.pos_noun_proper,
        });
    };

    // Walk pairs/prefixes checking if the compound or final segment+tail splits cleanly
    for k in (2..=segs.len()).rev() {
        let bridges_ja_particle = (0..k - 1)
            .any(|idx| is_agent_lhs_with_particle(&raw[u_start..segs[idx].1], dict));
        if bridges_ja_particle {
            continue;
        }
        let end_full = segs[k - 1].1;
        let combined_lower = raw[u_start..end_full].to_ascii_lowercase();
        if let Some(entry) = dict.lookup_en_exact(&combined_lower) {
            let surf = if entry.is_proper_cased() || entry.surface.contains(' ') {
                entry.surface
            } else {
                raw[u_start..end_full].to_string()
            };
            out.push(TokenSpan {
                start: u_start,
                end: end_full,
                surface: surf,
                kind: SpanKind::EnCode,
                cost: 900,
                lid: h.pos_noun_proper,
                rid: h.pos_noun_proper,
            });
        }
        let (last_s, last_e) = segs[k - 1];
        let last_lower = raw[last_s..last_e].to_ascii_lowercase();
        dict.common_prefix_search_en(&last_lower, |len, _| {
            if len >= 2 && len < last_lower.len() {
                let rem = &last_lower[len..];
                if starts_with_strong_ja_particle(rem)
                    || crate::romaji::is_clean_romaji_syllables(rem)
                {
                    let end_pos = last_s + len;
                    emit_compound_or_spaced(end_pos, out, k);
                }
            } else if len == last_lower.len() && end_full == chunk_end {
                emit_compound_or_spaced(end_full, out, k);
            }
        });
    }
}

const SPACELESS_CLI_AND_PHRASES: &[(&str, &str)] = &[
    ("npmrunbuild", "npm run build"),
    ("npmruntest", "npm run test"),
    ("npmrundev", "npm run dev"),
    ("npminstall", "npm install"),
    ("gitcheckout", "git checkout"),
    ("gitbranch", "git branch"),
    ("gitcommit", "git commit"),
    ("gitrebase", "git rebase"),
    ("gitstatus", "git status"),
    ("gitswitch", "git switch"),
    ("gitmerge", "git merge"),
    ("gitstash", "git stash"),
    ("gitfetch", "git fetch"),
    ("gitclone", "git clone"),
    ("gitreset", "git reset"),
    ("gitdiff", "git diff"),
    ("gitpull", "git pull"),
    ("gitpush", "git push"),
    ("gitlog", "git log"),
    ("brewupgrade", "brew upgrade"),
    ("brewinstall", "brew install"),
    ("brewupdate", "brew update"),
    ("cargoclippy", "cargo clippy"),
    ("cargobuild", "cargo build"),
    ("cargocheck", "cargo check"),
    ("cargotest", "cargo test"),
    ("cargorun", "cargo run"),
    ("cargofmt", "cargo fmt"),
    ("dockercompose", "docker compose"),
    ("dockerbuild", "docker build"),
    ("dockerrun", "docker run"),
    ("dockerps", "docker ps"),
    ("pipinstall", "pip install"),
    ("gobuild", "go build"),
    ("gotest", "go test"),
    ("gorun", "go run"),
    ("ghprcreate", "gh pr create"),
    ("ghprmerge", "gh pr merge"),
    ("ghprlist", "gh pr list"),
    ("ghprview", "gh pr view"),
    ("wranglerdeploy", "wrangler deploy"),
    ("wranglerdev", "wrangler dev"),
    ("kubectlapply", "kubectl apply"),
    ("kubectllogs", "kubectl logs"),
    ("kubectlget", "kubectl get"),
    ("pullrequest", "pull request"),
    ("asyncawait", "async await"),
    ("nullcheck", "null check"),
];

fn is_spaceless_cmd_ja_tail(tail: &str, dict: &Dictionary) -> bool {
    if tail.is_empty() || !tail.as_bytes()[0].is_ascii_alphanumeric() {
        return true;
    }
    if tail.bytes().any(|b| b.is_ascii_uppercase()) {
        return is_valid_ja_romaji_after_agent_token_case(tail);
    }
    if is_valid_ja_romaji_after_agent_token_case(tail) || is_strong_ja_tail_with_lattice(tail, dict) {
        return true;
    }
    let tail_lower = tail.to_ascii_lowercase();
    const JA_VERB_OR_COPULA_PREFIXES: &[&str] = &[
        "sitekara", "shitekara", "sitara", "shitara", "simasu", "shimasu", "sitemo", "shitemo",
        "site", "shite", "sita", "shita", "suruto", "suru", "sinai", "shinai", "sareru", "sareta",
        "dekiru", "dattara", "desu", "nara",
    ];
    JA_VERB_OR_COPULA_PREFIXES
        .iter()
        .any(|p| tail_lower.starts_with(p))
        && crate::romaji::is_clean_romaji_syllables(&tail_lower)
}

fn scan_spaceless_cli_and_compound_spans(
    raw: &str,
    chunk_start: usize,
    chunk_end: usize,
    dict: &Dictionary,
    out: &mut Vec<TokenSpan>,
) {
    let chunk = &raw[chunk_start..chunk_end];
    let h = &dict.header;
    for &(prefix, formatted) in SPACELESS_CLI_AND_PHRASES {
        if let Some(tail) = chunk.strip_prefix(prefix) {
            if is_spaceless_cmd_ja_tail(tail, dict) {
                out.push(TokenSpan {
                    start: chunk_start,
                    end: chunk_start + prefix.len(),
                    surface: formatted.to_string(),
                    kind: SpanKind::EnCode,
                    cost: 150,
                    lid: h.pos_noun_sahen,
                    rid: h.pos_noun_sahen,
                });
                return;
            }
        }
    }
}

fn find_domain_or_ext_end(
    raw: &str,
    start: usize,
    chunk_end: usize,
    tlds_only: bool,
) -> Option<usize> {
    let bytes = raw.as_bytes();
    let mut labels: Vec<(usize, usize)> = Vec::new();
    let mut cur = start;
    while cur < chunk_end && labels.len() < 8 {
        let lbl_start = cur;
        while cur < chunk_end
            && (bytes[cur].is_ascii_alphanumeric() || bytes[cur] == b'-')
            && (cur - lbl_start) < 32
        {
            cur += 1;
        }
        if cur == lbl_start || bytes[lbl_start] == b'-' || bytes[cur - 1] == b'-' {
            labels.clear();
            break;
        }
        labels.push((lbl_start, cur));
        if cur + 1 < chunk_end && bytes[cur] == b'.' && bytes[cur + 1].is_ascii_alphanumeric() {
            cur += 1;
        } else {
            break;
        }
    }
    if labels.len() < 2 {
        return None;
    }
    let (last_s, last_e) = *labels.last().unwrap();
    let last_lower = raw[last_s..last_e].to_ascii_lowercase();
    let table = if tlds_only { KNOWN_EMBED_DOMAIN_TLDS } else { KNOWN_EXT_OR_TLD };
    if table.contains(&last_lower.as_str())
        && (last_e == chunk_end || !bytes[last_e].is_ascii_alphabetic())
    {
        return Some(last_e);
    }
    let mut best_cand: Option<usize> = None;
    for &tld in table {
        if last_lower.len() > tld.len() && last_lower.starts_with(tld) {
            let cand_end = last_s + tld.len();
            let tail_lower = raw[cand_end..last_e].to_ascii_lowercase();
            let romaji_clean = crate::romaji::parse_romaji_span(&tail_lower, 0, true)
                .stray_positions
                .is_empty();
            if (romaji_clean || starts_with_strong_ja_particle(&tail_lower))
                && best_cand.map(|prev| cand_end > prev).unwrap_or(true)
            {
                best_cand = Some(cand_end);
            }
        }
    }
    best_cand
}

fn is_slash_code_path(chunk: &str, dict: &Dictionary) -> bool {
    let b = chunk.as_bytes();
    let Some(sl) = chunk.find('/') else {
        return false;
    };
    if chunk.starts_with('@') || sl == 0 || sl + 1 >= chunk.len() {
        return false;
    }
    if !b[sl - 1].is_ascii_alphanumeric() || !b[sl + 1].is_ascii_alphanumeric() {
        return false;
    }
    let host = &chunk[..sl];
    let rest = &chunk[sl + 1..];
    if is_dotted_code_or_domain(host, dict)
        && rest.bytes().all(|c| {
            c.is_ascii_alphanumeric()
                || matches!(c, b'/' | b'-' | b'_' | b'.' | b'~' | b'%' | b'=' | b'&' | b'#')
        })
    {
        return !has_slash_ja_tail(rest, dict);
    }
    if is_agent_lhs_with_particle(host, dict) {
        return false;
    }
    if !chunk.split('/').all(|seg| {
        !seg.is_empty()
            && seg
                .bytes()
                .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'-' | b'_' | b'.'))
    }) {
        return false;
    }
    if let Some(frac_len) = scan_fraction_or_date_prefix_len(chunk) {
        let rem = &chunk[frac_len..];
        if !rem.is_empty() && is_valid_ja_romaji_with_particle(&rem.to_ascii_lowercase()) {
            return false;
        }
    }
    if chunk.split('/').all(|seg| {
        let lower = seg.to_ascii_lowercase();
        !seg.is_empty()
            && !seg.bytes().any(|b| b.is_ascii_uppercase())
            && crate::romaji::is_clean_romaji_syllables(&lower)
            && has_low_cost_ja_entry(&lower, dict)
    }) {
        return false;
    }
    if chunk
        .rsplit_once('/')
        .map(|(_, tail)| {
            let is_short_en_word =
                tail.len() <= 3 && dict.lookup_en_exact(&tail.to_ascii_lowercase()).is_some();
            has_slash_ja_tail(tail, dict)
                || has_upper_letter_plus_ja_tail(tail)
                || has_dotfile_or_path_ja_tail(tail, dict)
                || (!is_short_en_word && is_valid_ja_romaji_after_agent_token_case(tail))
        })
        .unwrap_or(false)
        || scan_slash_pair_end(chunk, 0, chunk.len(), dict).is_some_and(|e| {
            e < chunk.len() && !matches!(chunk.as_bytes()[e], b'/' | b'.')
        })
    {
        return false;
    }
    let slash_count = b.iter().filter(|&&c| c == b'/').count();
    if slash_count >= 2 {
        return true;
    }
    if let Some((_, ext)) = chunk.rsplit_once('.') {
        if KNOWN_EXT_OR_TLD.contains(&ext.to_ascii_lowercase().as_str()) {
            return true;
        }
    }
    chunk.split('/').any(|seg| {
        let seg_lower = seg.to_ascii_lowercase();
        let is_low_cost_ja_word = !seg.bytes().any(|c| c.is_ascii_uppercase())
            && crate::romaji::is_clean_romaji_syllables(&seg_lower)
            && has_low_cost_ja_entry(&seg_lower, dict);
        seg.bytes().any(|c| c == b'_' || c.is_ascii_digit())
            || (seg.bytes().any(|c| c.is_ascii_uppercase())
                && !has_upper_letter_plus_ja_tail(seg))
            || (!crate::romaji::is_clean_romaji_syllables(&seg_lower)
                && dict.lookup_en_exact(&seg_lower).is_some())
            || (!is_low_cost_ja_word && seg.len() >= 4 && dict.lookup_en_exact(&seg_lower).is_some())
    })
}

fn is_dotted_code_or_domain(chunk: &str, dict: &Dictionary) -> bool {
    if chunk.len() > 40 || chunk.starts_with('.') || chunk.ends_with('.') || !chunk.contains('.') {
        return false;
    }
    if !chunk
        .bytes()
        .all(|c| c.is_ascii_alphanumeric() || c == b'.' || c == b'_' || c == b'-')
    {
        return false;
    }
    let parts: Vec<&str> = chunk.split('.').collect();
    if parts.len() < 2 || parts.iter().any(|p| p.is_empty()) {
        return false;
    }
    // Numeric / version / semver-prerelease strings like `3.14`, `127.0.0.1`, `v0.3.0`, `v2.0.0-beta.1`
    let all_numeric_or_ver = parts.iter().enumerate().all(|(idx, p)| {
        let stripped = if idx == 0 {
            p.strip_prefix('v').unwrap_or(p)
        } else {
            p
        };
        if !stripped.is_empty() && stripped.bytes().all(|c| c.is_ascii_digit()) {
            return true;
        }
        if idx >= 1 && parts[0].strip_prefix('v').unwrap_or(parts[0]).bytes().all(|c| c.is_ascii_digit()) {
            if let Some((num_p, pre_tag)) = stripped.split_once('-') {
                return !num_p.is_empty()
                    && num_p.bytes().all(|c| c.is_ascii_digit())
                    && !pre_tag.is_empty()
                    && pre_tag.bytes().all(|c| c.is_ascii_alphanumeric());
            }
        }
        false
    });
    if all_numeric_or_ver {
        return true;
    }
    let first_stem = parts[0];
    let first_stem_lower = first_stem.to_ascii_lowercase();
    if first_stem.len() >= 10
        && crate::romaji::is_clean_romaji_syllables(&first_stem_lower)
        && dict.lookup_en_exact(&first_stem_lower).is_none()
    {
        return false;
    }
    if parts.len() == 2 {
        let stem = parts[0];
        let last_part = parts[1];
        let stem_lower = stem.to_ascii_lowercase();
        if last_part.as_bytes()[0].is_ascii_uppercase()
            && stem.as_bytes()[0].is_ascii_lowercase()
            && crate::romaji::is_clean_romaji_syllables(&stem_lower)
        {
            return false;
        }
    }
    // Known file extension or TLD with short stem
    let last = parts.last().copied().unwrap_or("");
    let stem_len = chunk.len().saturating_sub(last.len() + 1);
    if stem_len <= 24 && KNOWN_EXT_OR_TLD.contains(&last.to_ascii_lowercase().as_str()) {
        return true;
    }
    // All parts are non-romaji English dictionary identifiers (e.g. `self.config`, `app.run`)
    parts.iter().all(|p| {
        let lower = p.to_ascii_lowercase();
        p.len() >= 2
            && !crate::romaji::is_clean_romaji_syllables(&lower)
            && dict.lookup_en_exact(&lower).is_some()
    })
}

const KNOWN_EMBED_DOMAIN_TLDS: &[&str] = &[
    "localhost",
    "app",
    "com",
    "org",
    "net",
    "dev",
    "edu",
    "gov",
    "jp",
    "io",
    "ai",
    "gg",
];

fn starts_with_strong_ja_particle(lower: &str) -> bool {
    const PARTICLES: &[&str] = &[
        "kara", "made", "desu", "nado", "deha", "toha", "nimo", "demo", "tte", "de", "wo", "ni",
        "ha", "wa", "ga", "no", "to", "mo",
    ];
    PARTICLES.iter().any(|p| lower.starts_with(p))
}

fn has_slash_ja_tail(rest: &str, dict: &Dictionary) -> bool {
    if rest.is_empty() || rest.contains('/') {
        return false;
    }
    let rest_lower = rest.to_ascii_lowercase();
    if rest.len() > 16
        && crate::romaji::is_clean_romaji_syllables(&rest_lower)
        && dict.lookup_en_exact(&rest_lower).is_none()
    {
        return true;
    }
    // ALL_CAPS acronym + lowercase JA tail (e.g. `CDnosettei`, `IPnosikumi`, `IDwoyobu`)
    let caps_prefix = rest.bytes().take_while(|b| b.is_ascii_uppercase()).count();
    if (1..=5).contains(&caps_prefix) && caps_prefix + 2 <= rest.len() {
        let rem_lower = &rest_lower[caps_prefix..];
        if starts_with_strong_ja_particle(rem_lower)
            && crate::romaji::is_clean_romaji_syllables(rem_lower)
        {
            return true;
        }
    }
    let mut found_en_ja_split = false;
    dict.common_prefix_search_en(&rest_lower, |len, _entry| {
        if len >= 2 && len < rest_lower.len() {
            let rem_lower = &rest_lower[len..];
            if starts_with_strong_ja_particle(rem_lower)
                && crate::romaji::is_clean_romaji_syllables(rem_lower)
            {
                found_en_ja_split = true;
            }
        }
    });
    found_en_ja_split
}

fn scan_slash_pair_end(
    raw: &str,
    p: usize,
    chunk_end: usize,
    dict: &Dictionary,
) -> Option<usize> {
    let bytes = raw.as_bytes();
    let chunk = &raw[p..chunk_end];
    let sl = chunk.find('/')?;
    if sl == 0 || sl > 12 || sl + 1 >= chunk.len() {
        return None;
    }
    let lhs = &chunk[..sl];
    let lhs_lower = lhs.to_ascii_lowercase();
    let rhs_all = &chunk[sl + 1..];
    if rhs_all.is_empty() {
        return None;
    }
    // Lowercase SI rate units (`km/h`, `cm/s`, `mb/s`, `gb/s`, `kb/s`, `m/s`)
    if matches!(lhs_lower.as_str(), "km" | "cm" | "mm" | "gb" | "mb" | "kb" | "m")
        && matches!(rhs_all.as_bytes()[0], b'h' | b's')
        && (rhs_all.len() == 1
            || !rhs_all.as_bytes()[1].is_ascii_alphanumeric()
            || starts_with_strong_ja_particle(&rhs_all[1..].to_ascii_lowercase()))
    {
        return Some(p + sl + 2);
    }

    let lhs_is_camel_brand = lhs.len() >= 3
        && lhs.as_bytes()[0].is_ascii_lowercase()
        && lhs[1..].bytes().any(|b| b.is_ascii_uppercase())
        && dict.lookup_en_exact(&lhs_lower).is_some();
    let lhs_is_lower_en_non_ja = lhs.len() >= 3
        && lhs.bytes().all(|b| b.is_ascii_lowercase())
        && dict.lookup_en_exact(&lhs_lower).is_some()
        && (!crate::romaji::is_clean_romaji_syllables(&lhs_lower)
            || !has_low_cost_ja_entry(&lhs_lower, dict));
    let lhs_ok = (lhs.len() <= 5 && lhs.bytes().all(|b| b.is_ascii_uppercase()))
        || (lhs.len() >= 2
            && lhs.as_bytes()[0].is_ascii_uppercase()
            && lhs.bytes().all(|b| b.is_ascii_alphabetic())
            && dict.lookup_en_exact(&lhs_lower).is_some())
        || lhs_is_camel_brand
        || lhs_is_lower_en_non_ja;
    if !lhs_ok {
        return None;
    }

    // `HTTP/2`, `HTTP/3`
    if lhs.bytes().all(|b| b.is_ascii_uppercase())
        && lhs.len() >= 2
        && rhs_all.as_bytes()[0].is_ascii_digit()
    {
        let d_len = rhs_all.bytes().take_while(|b| b.is_ascii_digit()).count();
        if (1..=2).contains(&d_len) {
            let end_pos = p + sl + 1 + d_len;
            let rem = &rhs_all[d_len..];
            if rem.is_empty()
                || !rem.as_bytes()[0].is_ascii_alphanumeric()
                || starts_with_strong_ja_particle(&rem.to_ascii_lowercase())
            {
                return Some(end_pos);
            }
        }
    }

    if rhs_all.as_bytes()[0].is_ascii_uppercase() {
        let caps_len = rhs_all.bytes().take_while(|b| b.is_ascii_uppercase()).count();
        if (1..=5).contains(&caps_len) {
            let end_pos = p + sl + 1 + caps_len;
            if end_pos == chunk_end || !bytes[end_pos].is_ascii_alphanumeric() {
                return Some(end_pos);
            }
            let rem_lower = raw[end_pos..chunk_end].to_ascii_lowercase();
            let next_alpha = raw[end_pos..]
                .bytes()
                .take_while(|b| b.is_ascii_alphabetic())
                .count();
            let rem_alpha = raw[end_pos..end_pos + next_alpha].to_ascii_lowercase();
            if caps_len >= 1
                && (starts_with_strong_ja_particle(&rem_alpha)
                    || (caps_len == 1
                        && crate::romaji::is_clean_romaji_syllables(&rem_alpha)
                        && dict.lookup_en_exact(&rhs_all.to_ascii_lowercase()).is_none()))
            {
                return Some(end_pos);
            }
            if !rem_lower.is_empty() && starts_with_strong_ja_particle(&rem_lower) {
                return Some(end_pos);
            }
        }
    } else if !lhs_is_lower_en_non_ja && !lhs_is_camel_brand {
        return None;
    }

    let rhs_lower = rhs_all.to_ascii_lowercase();
    let mut best_end: Option<usize> = None;
    dict.common_prefix_search_en(&rhs_lower, |len, entry| {
        if len >= 2 && sl + 1 + len <= chunk.len() {
            let rhs_word = &rhs_lower[..len];
            let rhs_ok = rhs_all.as_bytes()[0].is_ascii_uppercase()
                || (!entry.is_upper_only()
                    && len >= 3
                    && (!crate::romaji::is_clean_romaji_syllables(rhs_word)
                        || !has_low_cost_ja_entry(rhs_word, dict)));
            if !rhs_ok {
                return;
            }
            let rem_lower = &rhs_lower[len..];
            if rem_lower.is_empty()
                || !rem_lower.as_bytes()[0].is_ascii_alphanumeric()
                || starts_with_strong_ja_particle(rem_lower)
                || (crate::romaji::is_clean_romaji_syllables(rem_lower)
                    && crate::lattice::has_clean_ja_lattice_evidence(
                        &crate::romaji::parse_romaji_span(rem_lower, 0, true).settled_kana,
                        dict,
                    ))
            {
                let cand = p + sl + 1 + len;
                if best_end.map(|prev| cand > prev).unwrap_or(true) {
                    best_end = Some(cand);
                }
            }
        }
    });
    best_end
}

fn find_camel_ident_plus_ja_tail(run: &str, dict: &Dictionary) -> Option<usize> {
    let first_up = run.bytes().position(|c| c.is_ascii_uppercase())?;
    if first_up == 0 {
        return None;
    }
    let prefix = &run[..first_up];
    let prefix_ok = (prefix.len() >= 2 && dict.lookup_en_exact(&prefix.to_ascii_lowercase()).is_some())
        || matches!(prefix, "use" | "get" | "set" | "on" | "is" | "has" | "to" | "do" | "my")
        || matches!(run.get(..2), Some("iP" | "iO" | "iM"));
    if !prefix_ok {
        return None;
    }
    let last_up = run.bytes().rposition(|c| c.is_ascii_uppercase())?;
    let tail = &run[last_up..];
    let tail_lower = tail.to_ascii_lowercase();

    // Check ALL_CAPS tail segment + JA (`IDwoyobu` -> `ID`)
    let caps_len = tail.bytes().take_while(|b| b.is_ascii_uppercase()).count();
    if caps_len >= 2 && caps_len < tail.len() {
        let rem = &tail_lower[caps_len..];
        if starts_with_strong_ja_particle(rem) && crate::romaji::is_clean_romaji_syllables(rem) {
            return Some(last_up + caps_len);
        }
    }

    // Check TitleCase English word tail + JA (`Statewotukau` -> `State`, `Idwoyobu` -> `Id`)
    let mut best_len: Option<usize> = None;
    dict.common_prefix_search_en(&tail_lower, |len, _| {
        if len >= 2 && len + 2 <= tail_lower.len() {
            let rem = &tail_lower[len..];
            if starts_with_strong_ja_particle(rem)
                && crate::romaji::is_clean_romaji_syllables(rem)
                && best_len.map(|p| len > p).unwrap_or(true)
            {
                best_len = Some(len);
            }
        }
    });
    best_len.map(|len| last_up + len)
}

fn scan_embedded_domains(
    raw: &str,
    chunk_start: usize,
    chunk_end: usize,
    dict: &Dictionary,
    out: &mut Vec<TokenSpan>,
) {
    if !raw[chunk_start..chunk_end].contains('.') {
        return;
    }
    let bytes = raw.as_bytes();
    let h = &dict.header;

    for p in chunk_start..chunk_end {
        if p > chunk_start
            && (bytes[p - 1].is_ascii_alphanumeric() || bytes[p - 1] == b'-')
            && !is_agent_lhs_with_particle(&raw[chunk_start..p], dict)
        {
            continue;
        }
        if !bytes[p].is_ascii_alphanumeric() {
            continue;
        }

        // Collect dot-separated ASCII hostname labels
        let mut labels: Vec<(usize, usize)> = Vec::new();
        let mut cur = p;
        while cur < chunk_end && labels.len() < 8 {
            let lbl_start = cur;
            while cur < chunk_end
                && (bytes[cur].is_ascii_alphanumeric() || bytes[cur] == b'-')
                && (cur - lbl_start) < 32
            {
                cur += 1;
            }
            if cur == lbl_start || bytes[lbl_start] == b'-' || bytes[cur - 1] == b'-' {
                labels.clear();
                break;
            }
            labels.push((lbl_start, cur));
            if cur + 1 < chunk_end && bytes[cur] == b'.' && bytes[cur + 1].is_ascii_alphanumeric() {
                cur += 1;
            } else {
                break;
            }
        }

        if labels.len() < 2 {
            continue;
        }

        let (l0_s, l0_e) = labels[0];
        let label0 = &raw[l0_s..l0_e];
        let label0_lower = label0.to_ascii_lowercase();
        let (last_s, last_e) = *labels.last().unwrap();
        let last_raw = &raw[last_s..last_e];
        let last_lower = last_raw.to_ascii_lowercase();

        if label0.len() >= 10
            && crate::romaji::is_clean_romaji_syllables(&label0_lower)
            && dict.lookup_en_exact(&label0_lower).is_none()
        {
            continue;
        }
        if (3..label0.len()).any(|sp| {
            let lhs = &label0[..sp];
            let stem = &label0_lower[sp..];
            is_agent_lhs_with_particle(lhs, dict)
                && (dict.lookup_en_exact(stem).is_some() || POSIX_BASENAMES.contains(&stem))
        }) {
            continue;
        }
        if labels.len() == 2
            && last_raw.as_bytes()[0].is_ascii_uppercase()
            && label0.as_bytes()[0].is_ascii_lowercase()
            && crate::romaji::is_clean_romaji_syllables(&label0_lower)
        {
            continue;
        }

        let mut domain_end: Option<usize> = None;
        let all_ver_or_ip = labels.len() >= 3
            && labels[..labels.len() - 1].iter().all(|&(s, e)| {
                let st = raw[s..e].strip_prefix('v').unwrap_or(&raw[s..e]);
                !st.is_empty() && st.bytes().all(|b| b.is_ascii_digit())
            })
            && last_raw.as_bytes()[0].is_ascii_digit();

        if all_ver_or_ip {
            let mut d_end = last_s;
            while d_end < last_e && bytes[d_end].is_ascii_digit() {
                d_end += 1;
            }
            if d_end > last_s {
                let tail_lower = raw[d_end..last_e].to_ascii_lowercase();
                if tail_lower.is_empty()
                    || starts_with_strong_ja_particle(&tail_lower)
                    || crate::romaji::is_clean_romaji_syllables(&tail_lower)
                {
                    domain_end = Some(d_end);
                }
            }
        } else if KNOWN_EMBED_DOMAIN_TLDS.contains(&last_lower.as_str())
            && (last_e == chunk_end || !bytes[last_e].is_ascii_alphabetic())
        {
            domain_end = Some(last_e);
        } else {
            let mut best_dom_end: Option<usize> = None;
            for &tld in KNOWN_EMBED_DOMAIN_TLDS.iter().chain(KNOWN_EXT_OR_TLD.iter()) {
                if last_lower.len() > tld.len()
                    && last_lower.starts_with(tld)
                    && !KNOWN_EXT_OR_TLD.iter().any(|&longer| {
                        longer.len() > tld.len()
                            && longer.starts_with(tld)
                            && last_lower.starts_with(longer)
                    })
                {
                    let is_domain_tld = KNOWN_EMBED_DOMAIN_TLDS.contains(&tld);
                    let is_code_ext = matches!(
                        tld,
                        "md" | "json" | "rs" | "ts" | "tsx" | "js" | "jsx" | "py" | "toml" | "yaml" | "yml" | "txt" | "csv" | "tsv" | "sh" | "zsh" | "html" | "css" | "xml"
                    );
                    if !is_domain_tld && !is_code_ext {
                        continue;
                    }
                    let allow = is_code_ext
                        || labels.len() >= 3
                        || matches!(
                            tld,
                            "com" | "org" | "net" | "dev" | "jp" | "gov" | "edu" | "gg" | "localhost"
                        )
                        || !crate::romaji::is_clean_romaji_syllables(&label0_lower);
                    if !allow {
                        continue;
                    }
                    let cand_end = last_s + tld.len();
                    let mut tail_end = cand_end;
                    while tail_end < chunk_end && bytes[tail_end].is_ascii_alphabetic() {
                        tail_end += 1;
                    }
                    if tail_end == cand_end {
                        continue;
                    }
                    let tail_lower = raw[cand_end..tail_end].to_ascii_lowercase();
                    let romaji_clean = crate::romaji::parse_romaji_span(&tail_lower, 0, true)
                        .stray_positions
                        .is_empty();
                    if (romaji_clean || starts_with_strong_ja_particle(&tail_lower))
                        && best_dom_end.map(|prev| cand_end > prev).unwrap_or(true)
                    {
                        best_dom_end = Some(cand_end);
                    }
                }
            }
            domain_end = best_dom_end;
        }

        let Some(dom_end) = domain_end else {
            continue;
        };

        out.push(TokenSpan {
            start: p,
            end: dom_end,
            surface: canonical_dotted_surface(&raw[p..dom_end], dict),
            kind: SpanKind::EnCode,
            cost: 1500,
            lid: h.pos_noun_sahen,
            rid: h.pos_noun_sahen,
        });

        // Optional slash path extension right after domain (e.g. `example.co.jp/yaimetodottigaiikana?`)
        if dom_end + 1 < chunk_end && bytes[dom_end] == b'/' && bytes[dom_end + 1].is_ascii_alphanumeric() {
            let mut path_end = dom_end + 1;
            while path_end < chunk_end
                && (bytes[path_end].is_ascii_alphanumeric()
                    || matches!(bytes[path_end], b'/' | b'.' | b'_' | b'~' | b'%' | b'-'))
            {
                path_end += 1;
            }
            if path_end > dom_end + 1 {
                let rest = &raw[dom_end + 1..path_end];
                let rest_lower = rest.to_ascii_lowercase();
                let split_ja_tail = has_slash_ja_tail(rest, dict);

                if !split_ja_tail && (path_end == chunk_end || !bytes[path_end].is_ascii_alphanumeric()) {
                    out.push(TokenSpan {
                        start: p,
                        end: path_end,
                        surface: raw[p..path_end].to_string(),
                        kind: SpanKind::EnCode,
                        cost: 1550,
                        lid: h.pos_noun_proper,
                        rid: h.pos_noun_proper,
                    });
                }

                if !rest.contains('/') {
                    let mut matched_prefix_ends = Vec::new();
                    dict.common_prefix_search_en(&rest_lower, |len, _entry| {
                        if len >= 2 && len < rest.len() {
                            let rem_lower = rest_lower[len..].to_string();
                            if crate::romaji::is_clean_romaji_syllables(&rem_lower)
                                || starts_with_strong_ja_particle(&rem_lower)
                            {
                                matched_prefix_ends.push(dom_end + 1 + len);
                            }
                        }
                    });
                    for &cand_end in &matched_prefix_ends {
                        out.push(TokenSpan {
                            start: p,
                            end: cand_end,
                            surface: raw[p..cand_end].to_string(),
                            kind: SpanKind::EnCode,
                            cost: 1550,
                            lid: h.pos_noun_proper,
                            rid: h.pos_noun_proper,
                        });
                    }

                    if matched_prefix_ends.is_empty()
                        && dict.lookup_en_exact(&rest_lower).is_none()
                        && rest.len() >= 6
                    {
                        let max_split = 14.min(rest.len().saturating_sub(4));
                        for split_pos in 2..=max_split {
                            let rem_lower = &rest_lower[split_pos..];
                            if starts_with_strong_ja_particle(rem_lower)
                                && crate::romaji::is_clean_romaji_syllables(rem_lower)
                            {
                                let cand_end = dom_end + 1 + split_pos;
                                out.push(TokenSpan {
                                    start: p,
                                    end: cand_end,
                                    surface: raw[p..cand_end].to_string(),
                                    kind: SpanKind::EnCode,
                                    cost: 1750,
                                    lid: h.pos_noun_proper,
                                    rid: h.pos_noun_proper,
                                });
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
}

fn has_upper_letter_plus_ja_tail(seg: &str) -> bool {
    let b = seg.as_bytes();
    b.len() >= 3
        && b[0].is_ascii_uppercase()
        && b[1..].iter().all(|c| c.is_ascii_lowercase())
        && crate::romaji::is_clean_romaji_syllables(&seg[1..].to_ascii_lowercase())
}

fn is_pure_camel_or_ident(run: &str, dict: &Dictionary) -> bool {
    // Reject mixed camelCase runs that end with a Japanese suffix after an English/brand word
    // (e.g. `iPhonewokatta`, `macOSnosettei`), while accepting genuine identifiers like `useState`.
    if run.len() > 24 {
        return false;
    }
    let Some(first_up) = run.bytes().position(|c| c.is_ascii_uppercase()) else {
        return false;
    };
    if first_up == 0 {
        return true;
    }
    let prefix = &run[..first_up];
    let prefix_ok = (prefix.len() >= 2 && dict.lookup_en_exact(&prefix.to_ascii_lowercase()).is_some())
        || matches!(prefix, "use" | "get" | "set" | "on" | "is" | "has" | "to" | "do" | "my")
        || matches!(run.get(..2), Some("iP" | "iO" | "iM"));
    if !prefix_ok {
        return false;
    }
    // Check last Camel segment (e.g. `Phonewokatta`, `OSnosettei`, `iOS18taiou`, `macOS14ijou` vs `useState`).
    if let Some(last_up) = run.bytes().rposition(|c| c.is_ascii_uppercase()) {
        let mut caps_start = last_up;
        while caps_start > 0 && run.as_bytes()[caps_start - 1].is_ascii_uppercase() {
            caps_start -= 1;
        }
        let after_caps = last_up + 1;
        let tail = &run[last_up..];
        let tail_lower = tail.to_ascii_lowercase();
        let after_lower = &run[after_caps..].to_ascii_lowercase();
        let has_digits_plus_ja = after_lower
            .bytes()
            .rposition(|b| b.is_ascii_digit())
            .and_then(|last_d| after_lower.get(last_d + 1..))
            .is_some_and(|post| {
                post.len() >= 2
                    && (crate::romaji::is_clean_romaji_syllables(post)
                        || starts_with_strong_ja_particle(post))
            });
        if !after_lower.is_empty()
            && dict.lookup_en_exact(&tail_lower).is_none()
            && (after_caps - caps_start >= 2
                || has_digits_plus_ja
                || has_slash_ja_tail(tail, dict)
                || crate::romaji::is_clean_romaji_syllables(after_lower))
        {
            return false;
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use yaime_dict::{build_mini_test_dict, OverlayDict};

    fn test_dict() -> Dictionary {
        Dictionary::from_bytes(build_mini_test_dict()).expect("mini dict")
    }

    fn custom_dict(extra_en: &[&str]) -> Dictionary {
        let base = test_dict();
        let mut en_json: Vec<String> = [
            ("brew", "brew"),
            ("wifi", "Wi-Fi"),
            ("mail", "mail"),
            ("app", "app"),
            ("config", "config"),
            ("state", "state"),
            ("id", "id"),
            ("modules", "modules"),
            ("node", "node"),
            ("bot", "bot"),
            ("cargo", "cargo"),
            ("rust", "Rust"),
            ("go", "Go"),
            ("project", "project"),
        ]
        .into_iter()
        .map(|(k, s)| format!(r#"{{"key":"{}","surface":"{}","cost":1800}}"#, k, s))
        .collect();
        for w in extra_en {
            en_json.push(format!(
                r#"{{"key":"{}","surface":"{}","cost":1800}}"#,
                w.to_ascii_lowercase(),
                w
            ));
        }
        let ov_str = format!(
            r#"{{"schema_version":1,"version":"test-1","ja_entries":[],"en_entries":[{}],"ja_corrections":[]}}"#,
            en_json.join(",")
        );
        let ov = OverlayDict::from_json_bytes(ov_str.as_bytes(), base.header.pos_noun_general)
            .expect("overlay");
        base.with_overlay(Some(Arc::new(ov)))
    }

    #[test]
    fn test_hyphenated_romaji_not_swallowed_whole() {
        let dict = custom_dict(&[]);
        for input in [
            "brewdeinsuto-rusitaYAIMEgane",
            "100pa-sento",
            "50pa-sento",
            "3pe-jime",
            "5me-toru",
            "2ko-su",
            "T-syatu",
            "Wi-Figatunagaranai",
            "e-mailwookuru",
            "my-appwokidou",
        ] {
            let spans = scan_code_and_number_spans(input, &dict);
            assert!(
                !spans.iter().any(|s| s.start == 0 && s.end == input.len()),
                "must not swallow whole input `{}` as EnCode: {:?}",
                input,
                spans
            );
        }
    }

    #[test]
    fn test_real_kebab_and_hyphen_brand_splits() {
        let dict = custom_dict(&["YAIME", "type", "MacBook", "pro", "script", "one", "san"]);
        let spans_cli = scan_code_and_number_spans("cargo-nextest", &dict);
        assert!(spans_cli.iter().any(|s| s.surface == "cargo-nextest" && s.end == "cargo-nextest".len()));

        let spans_wifi = scan_code_and_number_spans("Wi-Figatunagaranai", &dict);
        assert!(spans_wifi.iter().any(|s| s.surface == "Wi-Fi"));

        let spans_mail = scan_code_and_number_spans("e-mailwookuru", &dict);
        assert!(spans_mail.iter().any(|s| s.surface == "e-mail"));

        let spans_app = scan_code_and_number_spans("my-appwokidou", &dict);
        assert!(spans_app.iter().any(|s| s.surface == "my-app"));

        // Positive cases: embedded uppercase/lowercase hyphenated connectors, versions, and brands
        for (input, expected) in [
            ("monita-woType-Cke-burudesetuzokusitai.", "Type-C"),
            ("monita-woUSB-Cke-buru", "USB-C"),
            ("monita-woType-Ake-buru", "Type-A"),
            ("monita-woWi-Fidesetuzoku", "Wi-Fi"),
            ("Wi-Firu-ta-", "Wi-Fi"),
            ("monita-woType-C", "Type-C"),
            ("monita-woType-Ck", "Type-C"),
            ("monita-wotype-cke-buru", "type-c"),
            ("monita-wowi-fidesetuzoku", "Wi-Fi"),
            ("kokodeUTF-8nihenkan", "UTF-8"),
            ("noMacBook-Prowotsukau", "MacBook-Pro"),
            ("Type-Scriptwokaku", "Type-Script"),
            ("USB-C", "USB-C"),
            ("Type-A", "Type-A"),
        ] {
            let spans = scan_code_and_number_spans(input, &dict);
            assert!(
                spans.iter().any(|s| s.surface == expected),
                "expected `{}` in spans for `{}`: {:?}",
                expected,
                input,
                spans
            );
        }

        let ts_spans = scan_code_and_number_spans("Type-Script", &dict);
        assert!(ts_spans.iter().any(|s| s.surface == "Type-Script"));
        assert!(!ts_spans.iter().any(|s| s.surface == "Type-S"));
        let ts_ja_spans = scan_code_and_number_spans("Type-Scriptwokaku", &dict);
        assert!(!ts_ja_spans.iter().any(|s| s.surface == "Type-S"));

        // Negative cases: must not false-trigger EN hyphen spans on JA choonpu / T-syatu / one-san
        for input in ["one-san", "monita-wo", "ke-buru", "T-syatu"] {
            let spans = scan_code_and_number_spans(input, &dict);
            assert!(
                !spans.iter().any(|s| s.kind == SpanKind::EnCode && s.surface.contains('-')),
                "must not emit hyphen EnCode for `{}`: {:?}",
                input,
                spans
            );
        }
    }

    #[test]
    fn test_paths_dotfiles_and_extensions_without_hardcoded_list() {
        let dict = custom_dict(&[]);
        let s1 = scan_code_and_number_spans("~/.tmux.confwohensyuu", &dict);
        assert!(s1.iter().any(|s| s.surface == "~/.tmux.conf"));

        let s2 = scan_code_and_number_spans("~/.npmrcnituika", &dict);
        assert!(s2.iter().any(|s| s.surface == "~/.npmrc"));

        let s3 = scan_code_and_number_spans("~/.ssh/confignituiki", &dict);
        assert!(s3.iter().any(|s| s.surface == "~/.ssh/config"));

        let s4 = scan_code_and_number_spans("~/.config/nvim/init.luawomiru", &dict);
        assert!(s4.iter().any(|s| s.surface == "~/.config/nvim/init.lua"));

        let s5 = scan_code_and_number_spans(".gitignore", &dict);
        assert!(s5.iter().any(|s| s.surface == ".gitignore"));

        let s6 = scan_code_and_number_spans(".kore", &dict);
        assert!(s6.is_empty(), ".kore must parse as JA `。これ`: {:?}", s6);
    }

    #[test]
    fn test_slash_pairs_snake_handle_k8s_and_camel_tails() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("CI/CDnosettei", &dict).iter().any(|s| s.surface == "CI/CD"));
        assert!(scan_code_and_number_spans("TCP/IPnosikumi", &dict).iter().any(|s| s.surface == "TCP/IP"));
        assert!(scan_code_and_number_spans("Go/Rustnohikaku", &dict).iter().any(|s| s.surface == "Go/Rust"));
        assert!(scan_code_and_number_spans("A/Btesuto", &dict).iter().any(|s| s.surface == "A/B"));
        assert!(scan_code_and_number_spans("node_moduleswosakujo", &dict).iter().any(|s| s.surface == "node_modules"));
        assert!(scan_code_and_number_spans("@example_botnimention", &dict).iter().any(|s| s.surface == "@example_bot"));
        assert!(scan_code_and_number_spans("k8snosettei", &dict).iter().any(|s| s.surface == "k8s"));
        assert!(scan_code_and_number_spans("useStatewotukau", &dict).iter().any(|s| s.surface == "useState"));
        assert!(scan_code_and_number_spans("getUserByIdwoyobu", &dict).iter().any(|s| s.surface == "getUserById"));
    }

    #[test]
    fn test_semver_numbers_tags_subscripts_and_operators() {
        let dict = test_dict();
        assert!(scan_code_and_number_spans("v2.0.0-beta.1", &dict).iter().any(|s| s.surface == "v2.0.0-beta.1"));
        assert!(scan_code_and_number_spans("1,000", &dict).iter().any(|s| s.surface == "1,000" && s.kind == SpanKind::Number));
        assert!(scan_code_and_number_spans("-1", &dict).iter().any(|s| s.surface == "-1" && s.kind == SpanKind::Number));
        assert!(scan_code_and_number_spans("a[0]", &dict).iter().any(|s| s.surface == "a[0]"));
        assert!(scan_code_and_number_spans("<div>", &dict).iter().any(|s| s.surface == "<div>"));
        assert!(scan_code_and_number_spans("i++;", &dict).iter().any(|s| s.surface == "i++;"));
        assert!(scan_code_and_number_spans("e.g.", &dict).iter().any(|s| s.surface == "e.g."));
    }

    #[test]
    fn test_urls_with_tail() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("https://github.com/example/projectwomite", &dict).iter().any(|s| s.surface == "https://github.com/example/project"));
        assert!(scan_code_and_number_spans("https://example.com/foo", &dict).iter().any(|s| s.surface == "https://example.com/foo"));
    }

    #[test]
    fn test_emails_and_method_calls() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("foo.bar@example.comniokuru", &dict).iter().any(|s| s.surface == "foo.bar@example.com"));
        assert!(scan_code_and_number_spans("logger.info(msg)", &dict).iter().any(|s| s.surface == "logger.info(msg)"));
    }

    #[test]
    fn test_versions_and_ips() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("v2.1.0wokoukai", &dict).iter().any(|s| s.surface == "v2.1.0"));
        assert!(scan_code_and_number_spans("192.168.1.1niaccess", &dict).iter().any(|s| s.surface == "192.168.1.1"));
    }

    #[test]
    fn test_units_and_time() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("100msdeoutousuru", &dict).iter().any(|s| s.surface == "100ms"));
        assert!(scan_code_and_number_spans("10:30nikaigi", &dict).iter().any(|s| s.surface == "10:30" && s.kind == SpanKind::Number));
    }

    #[test]
    fn test_contractions_and_secrets() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("don't", &dict).iter().any(|s| s.surface == "don't"));
        assert!(scan_code_and_number_spans("Tr0ub4dor&3", &dict).iter().any(|s| s.surface == "Tr0ub4dor&3"));
    }

    #[test]
    fn test_ellipsis_and_cpp() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("sorosorokana...", &dict).iter().any(|s| s.surface == "…"));
        assert!(scan_code_and_number_spans("C++dekosokudo", &dict).iter().any(|s| s.surface == "C++"));
    }

    #[test]
    fn test_japanese_choonpu_not_overcaptured() {
        let dict = custom_dict(&[]);
        for input in ["no-tonikaku", "sa-ba-nosetei", "sukaiburu-nosora", "alice1984"] {
            let spans = scan_code_and_number_spans(input, &dict);
            assert!(
                !spans.iter().any(|s| s.kind == SpanKind::EnCode && s.start == 0 && s.end == input.len()),
                "must not mark `{}` as whole EnCode: {:?}",
                input,
                spans
            );
        }
    }

    #[test]
    fn test_handles_and_doc_files() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("@alice", &dict).iter().any(|s| s.surface == "@alice"));
        assert!(scan_code_and_number_spans("README.mdwokakunin", &dict).iter().any(|s| s.surface == "README.md"));
    }

    #[test]
    fn test_operators_and_flags() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("x += 10", &dict).iter().any(|s| s.surface == "+="));
        assert!(scan_code_and_number_spans("flag && ready", &dict).iter().any(|s| s.surface == "&&"));
        assert!(scan_code_and_number_spans("--all-targets", &dict).iter().any(|s| s.surface == "--all-targets"));
    }

    #[test]
    fn test_pascal_compounds() {
        let dict = custom_dict(&[]);
        assert!(scan_code_and_number_spans("Reactnohookswotsukau", &dict).iter().any(|s| s.surface == "React"));
    }

    #[test]
    fn test_non_ascii_safe_and_code_tokens() {
        let dict = test_dict();
        let non_ascii = scan_code_and_number_spans("【テスト】", &dict);
        assert!(non_ascii.is_empty());

        for (inp, tok) in [
            ("#include <stdio.h>", "#include"),
            ("#include <stdio.h>", "<stdio.h>"),
            (r#"{"key": "value"}"#, r#"{"key":"#),
            (r#"{"key": "value"}"#, r#""value"}"#),
            ("[1, 2, 3]", "[1,"),
            ("[1, 2, 3]", "3]"),
            ("chmod +x script.sh", "+x"),
            ("TODO: fix later", "TODO:"),
        ] {
            let spans = scan_code_and_number_spans(inp, &dict);
            assert!(
                spans.iter().any(|s| s.surface == tok && s.kind == SpanKind::EnCode),
                "expected `{}` in `{}`: {:?}",
                tok,
                inp,
                spans
            );
        }
    }

    #[test]
    fn test_agent_notation_rules_and_partial_numbers() {
        let base = test_dict();
        let ja_json = r#"{"schema_version":1,"version":"test-agent","ja_entries":[{"reading":"あさ","surface":"朝","cost":1800},{"reading":"ひる","surface":"昼","cost":1800},{"reading":"よる","surface":"夜","cost":1800}],"en_entries":[{"key":"redis","surface":"redis","cost":1800},{"key":"app","surface":"app","cost":1800}],"ja_corrections":[]}"#;
        let ov = OverlayDict::from_json_bytes(ja_json.as_bytes(), base.header.pos_noun_general).unwrap();
        let dict = base.with_overlay(Some(Arc::new(ov)));
        let opts = SpanScanOptions {
            agent_notation: true,
            ..Default::default()
        };

        assert!(scan_code_and_number_spans_with_opts("/compactsitekarasaikai", &dict, opts)
            .iter()
            .any(|s| s.surface == "/compact"));
        assert!(scan_code_and_number_spans_with_opts("/initdeCLAUDE.mdwotukuru", &dict, opts)
            .iter()
            .any(|s| s.surface == "/init"));
        assert!(scan_code_and_number_spans_with_opts("mazu/helpwomite", &dict, opts)
            .iter()
            .any(|s| s.surface == "/help"));
        assert!(scan_code_and_number_spans_with_opts("@docs/design.mdwoyonde/reviewsite", &dict, opts)
            .iter()
            .any(|s| s.surface == "@docs/design.md"));
        assert!(scan_code_and_number_spans_with_opts("@docs/design.mdwoyonde/reviewsite", &dict, opts)
            .iter()
            .any(|s| s.surface == "/review"));
        assert!(scan_code_and_number_spans_with_opts("@tests/nonakawozenbumite", &dict, opts)
            .iter()
            .any(|s| s.surface == "@tests/"));
        assert!(scan_code_and_number_spans_with_opts("@Makefilenita-gettowotuika", &dict, opts)
            .iter()
            .any(|s| s.surface == "@Makefile"));
        assert!(scan_code_and_number_spans_with_opts("@tanakasannnikakuninsimasu", &dict, opts)
            .iter()
            .any(|s| s.surface == "@tanaka"));
        assert!(scan_code_and_number_spans_with_opts("$skillto/commandnotigai", &dict, opts)
            .iter()
            .any(|s| s.surface == "$skill"));
        assert!(scan_code_and_number_spans_with_opts("$skillto/commandnotigai", &dict, opts)
            .iter()
            .any(|s| s.surface == "/command"));
        assert!(scan_code_and_number_spans_with_opts("3/4nokakuritu", &dict, opts)
            .iter()
            .any(|s| s.surface == "3/4" && s.kind == SpanKind::Number));
        assert!(scan_code_and_number_spans_with_opts("2026/12/17nikaisai", &dict, opts)
            .iter()
            .any(|s| s.surface == "2026/12/17" && s.kind == SpanKind::Number));
        assert!(scan_code_and_number_spans_with_opts("kakakuha$20desu", &dict, opts)
            .iter()
            .any(|s| s.surface == "$20" && s.kind == SpanKind::Number));
        assert!(is_clean_code_phrase_token(".", ".", &dict));
        assert!(is_clean_code_phrase_token("./...", "./...", &dict));
        assert!(is_clean_code_phrase_token("app:latest", "app:latest", &dict));
        assert!(is_clean_code_phrase_token("redis:7", "redis:7", &dict));
        assert!(!is_whole_code_chunk("asa/hiru/yoru", &dict));

        // Step 2-5 systemic tokenizer checks
        let d2 = custom_dict(&[
            "macbook", "pro", "github", "actions", "cloudflare", "workers", "websocket", "node",
            "types", "main", "components", "button", "api",
        ]);
        assert!(is_whole_code_chunk("src/components/Button.tsx", &d2));
        assert!(is_whole_code_chunk("@types/node", &d2));
        assert!(!is_whole_code_chunk("@docs/woyondekara", &d2));
        assert!(is_method_call_chunk("arr.map(x"));

        assert!(scan_code_and_number_spans("gitstatuswomiru", &d2)
            .iter()
            .any(|s| s.surface == "git status"));
        assert!(scan_code_and_number_spans("ghprcreatesuru", &d2)
            .iter()
            .any(|s| s.surface == "gh pr create"));
        assert!(scan_code_and_number_spans("gotestwomawasu", &d2)
            .iter()
            .any(|s| s.surface == "go test"));
        assert!(scan_code_and_number_spans("pullrequestworebyu-suru", &d2)
            .iter()
            .any(|s| s.surface == "pull request"));

        let m4_spans = scan_code_and_number_spans("M4MacBookProwokatta", &d2);
        assert!(m4_spans.iter().any(|s| s.surface == "M4"));
        assert!(m4_spans.iter().any(|s| s.surface == "MacBook Pro"));

        assert!(scan_code_and_number_spans("GitHubActionsgaugokanai", &d2)
            .iter()
            .any(|s| s.surface == "GitHub Actions"));
        assert!(!scan_code_and_number_spans("WebSocketdetuusinsuru", &d2)
            .iter()
            .any(|s| s.surface == "Web Socket"));
        assert!(scan_code_and_number_spans("APIki-wohakkou", &d2)
            .iter()
            .any(|s| s.surface == "API" && s.cost == 1250));
    }

    #[test]
    fn test_digit_particle_brand_and_camel_digits_ja_tail() {
        let dict = custom_dict(&["to", "base", "string", "use", "phone"]);
        let spans = scan_code_and_number_spans("UE5toUnity6notigaiha?", &dict);
        assert!(
            !spans
                .iter()
                .any(|s| s.surface == "toUnity6notigaiha" || s.surface == "toUnity6"),
            "unexpected bogus camelCase span after digit: {:?}",
            spans
        );
        assert!(!is_pure_camel_or_ident("iPhone16wo", &dict));
        assert!(!is_pure_camel_or_ident("toUnity6notigaiha", &dict));
        assert!(!is_pure_camel_or_ident("iOS18taiou", &dict));
        assert!(is_pure_camel_or_ident("useState", &dict));
        assert!(is_pure_camel_or_ident("toBase64", &dict));
        assert!(is_pure_camel_or_ident("toString", &dict));
        assert!(is_pure_camel_or_ident("iPhone16", &dict));
    }

    #[test]
    fn test_numeric_dimension_and_floor_units() {
        let dict = custom_dict(&["days", "docker", "model", "array"]);
        for (input, want) in [
            ("3D", "3D"),
            ("3Dmoderu", "3D"),
            ("3Danime", "3D"),
            ("3DModel", "3D"),
            ("3dmoderu", "3d"),
            ("3DCGwo", "3DCG"),
            ("4Keizou", "4K"),
            ("1Fniiku", "1F"),
            ("3LDKnobukken", "3LDK"),
        ] {
            let spans = scan_code_and_number_spans(input, &dict);
            assert!(
                spans
                    .iter()
                    .any(|s| s.kind == SpanKind::EnCode && s.start == 0 && s.surface == want),
                "expected EnCode span '{want}' for '{input}', got {spans:?}"
            );
        }
        for (input, forbidden) in [
            ("3do", "3d"),
            ("3dai", "3d"),
            ("3de", "3d"),
            ("4kai", "4k"),
            ("3Days", "3D"),
            ("3GPP", "3G"),
        ] {
            let spans = scan_code_and_number_spans(input, &dict);
            assert!(
                !spans.iter().any(|s| s.surface == forbidden),
                "unexpected unit span '{forbidden}' for '{input}': {spans:?}"
            );
        }
        for ja_hyphen in ["2Dge-mu", "3Dge-mu", "3DCGge-mu"] {
            let spans = scan_code_and_number_spans(ja_hyphen, &dict);
            assert!(
                !spans
                    .iter()
                    .any(|s| s.kind == SpanKind::EnCode && s.start == 0 && s.end == ja_hyphen.len()),
                "must not mark '{ja_hyphen}' as whole EnCode: {spans:?}"
            );
        }
        for en_hyphen in ["3d-model", "2d-array"] {
            let spans = scan_code_and_number_spans(en_hyphen, &dict);
            assert!(
                spans
                    .iter()
                    .any(|s| s.kind == SpanKind::EnCode && s.start == 0 && s.end == en_hyphen.len()),
                "expected '{en_hyphen}' to stay whole EnCode: {spans:?}"
            );
        }
    }
}
