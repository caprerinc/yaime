use std::collections::{HashMap, HashSet};

pub const TOPIC_DEV: u32 = 1 << 0;
pub const TOPIC_FINANCE: u32 = 1 << 1;
pub const TOPIC_HR: u32 = 1 << 2;
pub const TOPIC_WEATHER: u32 = 1 << 3;
pub const TOPIC_ACADEMIC: u32 = 1 << 4;
pub const TOPIC_WRITING: u32 = 1 << 5;
pub const TOPIC_FOOD: u32 = 1 << 6;
pub const TOPIC_CLOTHING: u32 = 1 << 7;
pub const TOPIC_NATURE: u32 = 1 << 8;

const CJK_ECHO_BONUS: i32 = 250;

const MAX_LEFT_CHARS: usize = 1000;
const MAX_RIGHT_CHARS: usize = 256;
const MAX_CJK_TERMS: usize = 64;
const MAX_LATIN_TERMS: usize = 48;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeCursorRegion {
    Code,
    Comment,
    StringLiteral,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RegionScanState {
    Code,
    BlockComment,
    HtmlComment,
    TripleDouble,
    TripleSingle,
    DoubleQuote,
    SingleQuote,
    Backtick,
    RawDoubleQuote(usize),
}

fn tail_lines_bounded(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let tail = tail_chars(s, max_chars);
    if let Some(nl) = tail.find('\n') {
        &tail[nl + 1..]
    } else {
        tail
    }
}

fn is_c_preprocessor_directive(after_hash: &str) -> bool {
    const DIRECTIVES: &[&str] = &[
        "include", "define", "ifdef", "ifndef", "if", "else", "elif", "endif", "pragma",
    ];
    DIRECTIVES.iter().any(|&kw| {
        after_hash.strip_prefix(kw).is_some_and(|rem| {
            rem.is_empty()
                || rem
                    .chars()
                    .next()
                    .is_some_and(|c| !c.is_ascii_alphanumeric() && c != '_')
        })
    })
}

fn is_short_closed_char_literal(after: &str) -> Option<usize> {
    if let Some(rest) = after.strip_prefix('\\') {
        if let Some(hex_body) = rest.strip_prefix("u{") {
            for (count, (idx, ch)) in hex_body.char_indices().enumerate() {
                if idx > 10 {
                    return None;
                }
                if ch == '}' {
                    if count > 0 && hex_body[idx + 1..].starts_with('\'') {
                        return Some(1 + 2 + idx + 1 + 1);
                    }
                    return None;
                }
                if !ch.is_ascii_hexdigit() && ch != '_' {
                    return None;
                }
            }
            return None;
        }
        let esc = rest.chars().next()?;
        let after_esc = 1 + esc.len_utf8();
        if after[after_esc..].starts_with('\'') {
            return Some(after_esc + 1);
        }
        if esc == 'x'
            && after.len() >= 5
            && after.as_bytes()[2..4].iter().all(|b| b.is_ascii_hexdigit())
            && after.as_bytes()[4] == b'\''
        {
            return Some(5);
        }
        return None;
    }
    let ch = after.chars().next()?;
    if ch == '\'' || ch == '\n' {
        return None;
    }
    let pos = ch.len_utf8();
    if after[pos..].starts_with('\'') {
        Some(pos + 1)
    } else {
        None
    }
}

fn is_python_string_prefix_before_quote(before: &str) -> bool {
    let b = before.as_bytes();
    let len = b.len();
    for plen in [2usize, 1] {
        if len >= plen {
            let cand = &b[len - plen..];
            let valid_prefix = matches!(cand, b"f" | b"r" | b"b" | b"u" | b"fr" | b"rf" | b"br" | b"rb");
            if valid_prefix {
                let prev_ok = len == plen
                    || (!b[len - plen - 1].is_ascii_alphanumeric() && b[len - plen - 1] != b'_');
                if prev_ok {
                    return true;
                }
            }
        }
    }
    false
}

fn starts_with_english_contraction_tail(after: &str) -> bool {
    const TAILS: &[&str] = &["s", "t", "m", "re", "ve", "ll", "d"];
    let lower = after.to_ascii_lowercase();
    TAILS.iter().any(|&t| {
        lower.strip_prefix(t).is_some_and(|rem| {
            rem.is_empty()
                || rem
                    .chars()
                    .next()
                    .is_some_and(|c| !c.is_ascii_alphanumeric() && c != '_')
        })
    })
}

fn scan_rust_raw_string_start(line: &str, idx: usize) -> Option<(usize, usize)> {
    let bytes = line.as_bytes();
    if bytes[idx] != b'r' {
        return None;
    }
    let prev_ok = idx == 0 || (!bytes[idx - 1].is_ascii_alphanumeric() && bytes[idx - 1] != b'_');
    if !prev_ok {
        return None;
    }
    let mut j = idx + 1;
    let mut hashes = 0usize;
    while j < bytes.len() && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if hashes > 0 && j < bytes.len() && bytes[j] == b'"' {
        Some((hashes, j + 1 - idx))
    } else {
        None
    }
}

fn looks_like_rust_lifetime(after: &str, is_current_line: bool, right: &str) -> bool {
    let ab = after.as_bytes();
    if ab.is_empty() || !(ab[0].is_ascii_alphabetic() || ab[0] == b'_') {
        return false;
    }
    let ident_len = ab
        .iter()
        .take_while(|b| b.is_ascii_alphanumeric() || **b == b'_')
        .count();
    let ident = &after[..ident_len];
    let rest = &after[ident_len..];
    if rest.starts_with('\'') {
        return false;
    }
    if ident == "static" && !(is_current_line && right.starts_with('\'')) {
        return true;
    }
    if (rest.starts_with([':', '>']) && !rest.contains('\''))
        || (rest.is_empty() && is_current_line && right.starts_with(['>', ':', '+']))
    {
        return true;
    }
    ident.len() == 1
        && (rest.starts_with([',', '+'])
            || (rest.is_empty()
                && is_current_line
                && right.starts_with(['>', ',', ':', '+', ')'])))
}

pub fn detect_code_cursor_region(left: &str, right: &str) -> CodeCursorRegion {
    let bounded_left = tail_lines_bounded(left, 8192);
    let mut state = RegionScanState::Code;
    let mut lines = bounded_left.split('\n').peekable();

    while let Some(line) = lines.next() {
        let is_current_line = lines.peek().is_none();
        let bytes = line.as_bytes();
        let mut i = 0usize;

        while i < bytes.len() {
            match state {
                RegionScanState::BlockComment => {
                    if line[i..].starts_with("*/") {
                        state = RegionScanState::Code;
                        i += 2;
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                RegionScanState::HtmlComment => {
                    if line[i..].starts_with("-->") {
                        state = RegionScanState::Code;
                        i += 3;
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                RegionScanState::TripleDouble => {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i < bytes.len() {
                            i += line[i..].chars().next().map_or(1, char::len_utf8);
                        }
                    } else if line[i..].starts_with("\"\"\"") {
                        state = RegionScanState::Code;
                        i += 3;
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                RegionScanState::TripleSingle => {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i < bytes.len() {
                            i += line[i..].chars().next().map_or(1, char::len_utf8);
                        }
                    } else if line[i..].starts_with("'''") {
                        state = RegionScanState::Code;
                        i += 3;
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                RegionScanState::DoubleQuote => {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i < bytes.len() {
                            i += line[i..].chars().next().map_or(1, char::len_utf8);
                        }
                    } else if bytes[i] == b'"' {
                        state = RegionScanState::Code;
                        i += 1;
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                RegionScanState::SingleQuote => {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i < bytes.len() {
                            i += line[i..].chars().next().map_or(1, char::len_utf8);
                        }
                    } else if bytes[i] == b'\'' {
                        state = RegionScanState::Code;
                        i += 1;
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                RegionScanState::Backtick => {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i < bytes.len() {
                            i += line[i..].chars().next().map_or(1, char::len_utf8);
                        }
                    } else if bytes[i] == b'`' {
                        state = RegionScanState::Code;
                        i += 1;
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                RegionScanState::RawDoubleQuote(hashes) => {
                    if bytes[i] == b'"'
                        && i + 1 + hashes <= bytes.len()
                        && bytes[i + 1..i + 1 + hashes].iter().all(|&b| b == b'#')
                    {
                        state = RegionScanState::Code;
                        i += 1 + hashes;
                    } else {
                        i += line[i..].chars().next().map_or(1, char::len_utf8);
                    }
                }
                RegionScanState::Code => {
                    let rem = &line[i..];
                    if rem.starts_with("/*") {
                        state = RegionScanState::BlockComment;
                        i += 2;
                    } else if rem.starts_with("<!--") {
                        state = RegionScanState::HtmlComment;
                        i += 4;
                    } else if rem.starts_with("//") {
                        let is_uri_scheme = i >= 2
                            && bytes[i - 1] == b':'
                            && bytes[i - 2].is_ascii_alphabetic();
                        if is_uri_scheme {
                            i += 2;
                        } else if is_current_line {
                            return CodeCursorRegion::Comment;
                        } else {
                            break;
                        }
                    } else if let Some(after) = rem.strip_prefix("--") {
                        let prev_ok = i == 0
                            || (!bytes[i - 1].is_ascii_alphanumeric()
                                && !matches!(bytes[i - 1], b'_' | b')' | b']' | b'-'));
                        let next_ok = if !after.is_empty() {
                            after.chars().next().is_some_and(char::is_whitespace)
                        } else if is_current_line {
                            right.is_empty()
                                || right.chars().next().is_some_and(char::is_whitespace)
                        } else {
                            true
                        };
                        if prev_ok && next_ok {
                            if is_current_line {
                                return CodeCursorRegion::Comment;
                            }
                            break;
                        }
                        while i < bytes.len() && bytes[i] == b'-' {
                            i += 1;
                        }
                    } else if bytes[i] == b'#' {
                        let prev_ws_or_indent = line[..i]
                            .bytes()
                            .all(|b| b == b' ' || b == b'\t')
                            || line[..i].chars().last().is_some_and(char::is_whitespace);
                        let after = &rem[1..];
                        let blocked_next = if !after.is_empty() {
                            after.starts_with('[')
                                || after.starts_with('!')
                                || after.as_bytes()[0].is_ascii_digit()
                                || is_c_preprocessor_directive(after)
                        } else if is_current_line {
                            right.starts_with('[')
                                || right.starts_with('!')
                                || right.as_bytes().first().is_some_and(|b| b.is_ascii_digit())
                                || is_c_preprocessor_directive(right)
                        } else {
                            false
                        };
                        if prev_ws_or_indent && !blocked_next {
                            if is_current_line {
                                return CodeCursorRegion::Comment;
                            }
                            break;
                        }
                        i += 1;
                    } else if rem.starts_with("\"\"\"") {
                        state = RegionScanState::TripleDouble;
                        i += 3;
                    } else if rem.starts_with("'''") {
                        state = RegionScanState::TripleSingle;
                        i += 3;
                    } else if let Some((hashes, adv)) = scan_rust_raw_string_start(line, i) {
                        state = RegionScanState::RawDoubleQuote(hashes);
                        i += adv;
                    } else if bytes[i] == b'"' {
                        state = RegionScanState::DoubleQuote;
                        i += 1;
                    } else if bytes[i] == b'`' {
                        state = RegionScanState::Backtick;
                        i += 1;
                    } else if bytes[i] == b'\'' {
                        let before = &line[..i];
                        let after = &rem[1..];
                        let prev_char = before.chars().last();
                        if matches!(prev_char, Some('&' | '<')) {
                            i += 1;
                        } else if prev_char.is_some_and(|c| c.is_ascii_alphanumeric()) {
                            if let Some(consumed) = is_short_closed_char_literal(after) {
                                i += 1 + consumed;
                            } else if is_python_string_prefix_before_quote(before)
                                && (after.is_empty() || !starts_with_english_contraction_tail(after))
                            {
                                state = RegionScanState::SingleQuote;
                                i += 1;
                            } else {
                                i += 1;
                            }
                        } else if is_short_closed_char_literal(after).is_some() {
                            let consumed = is_short_closed_char_literal(after).unwrap_or(0);
                            i += 1 + consumed;
                        } else if looks_like_rust_lifetime(after, is_current_line, right) {
                            i += 1;
                        } else {
                            state = RegionScanState::SingleQuote;
                            i += 1;
                        }
                    } else {
                        i += rem.chars().next().map_or(1, char::len_utf8);
                    }
                }
            }
        }

        if !is_current_line {
            // Single-line quotes reset at newline so an unclosed quote earlier in scrollback
            // does not poison subsequent lines.
            match state {
                RegionScanState::DoubleQuote
                | RegionScanState::SingleQuote
                | RegionScanState::Backtick
                | RegionScanState::RawDoubleQuote(_) => {
                    state = RegionScanState::Code;
                }
                RegionScanState::Code
                | RegionScanState::BlockComment
                | RegionScanState::HtmlComment
                | RegionScanState::TripleDouble
                | RegionScanState::TripleSingle => {}
            }
        }
    }

    match state {
        RegionScanState::Code => CodeCursorRegion::Code,
        RegionScanState::BlockComment | RegionScanState::HtmlComment => CodeCursorRegion::Comment,
        RegionScanState::TripleDouble
        | RegionScanState::TripleSingle
        | RegionScanState::DoubleQuote
        | RegionScanState::SingleQuote
        | RegionScanState::Backtick
        | RegionScanState::RawDoubleQuote(_) => CodeCursorRegion::StringLiteral,
    }
}

#[derive(Debug, Clone, Default)]
pub struct ContextProfile {
    pub topics: u32,
    pub profile_topics: u32,
    pub dev_strong: bool,
    pub hr_strong: bool,
    pub has_tech_return_ctx: bool,
    pub has_en_ni_ikou_ctx: bool,
    pub has_dev_nokata_ctx: bool,
    pub has_proper_en_sei_ctx: bool,
    pub has_slash_pair_ctx: bool,
    pub has_digit_mannen_ctx: bool,
    pub cjk_terms: HashSet<String>,
    pub latin_terms: HashMap<String, String>,
}

const KINOU_PAST_PREFIXES: &[&str] = &[
    "きのうはさむ",
    "きのうはあつ",
    "きのうはすず",
    "きのうはあたた",
    "きのうはあめ",
    "きのうはゆき",
    "きのうはくも",
    "きのうははれ",
    "きのうはつかれ",
    "きのうはねむ",
    "きのうはねれ",
    "きのうはありがと",
    "きのうはすみ",
    "きのうはごめん",
    "きのうはおつかれ",
    "きのうはおせわ",
    "きのうはたのし",
    "きのうはよく",
    "きのうはやす",
    "きのうから",
    "きのうまで",
    "きのうのあさ",
    "きのうのひる",
    "きのうのよる",
    "きのうのばん",
    "きのうのかいぎ",
    "きのうのはなし",
    "きのうのけん",
    "きのうのてんき",
];

const KOUZA_LECTURE_PREFIXES: &[&str] = &[
    "こうざがはじま",
    "こうざにもうしこ",
    "こうざをうけ",
    "こうざをじゅこう",
    "こうざについ",
];

fn tail_chars(s: &str, max_chars: usize) -> &str {
    let total = s.chars().count();
    if total <= max_chars {
        return s;
    }
    let skip = total - max_chars;
    let byte_idx = s
        .char_indices()
        .nth(skip)
        .map(|(idx, _)| idx)
        .unwrap_or(0);
    &s[byte_idx..]
}

fn head_chars(s: &str, max_chars: usize) -> &str {
    if let Some((byte_idx, _)) = s.char_indices().nth(max_chars) {
        &s[..byte_idx]
    } else {
        s
    }
}

#[inline]
fn is_kanji(c: char) -> bool {
    let u = c as u32;
    (0x3400..=0x4DBF).contains(&u)
        || (0x4E00..=0x9FFF).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
        || matches!(c, '々' | '〆' | '〇')
}

#[inline]
fn is_katakana(c: char) -> bool {
    let u = c as u32;
    (0x30A1..=0x30FA).contains(&u) || u == 0x30FC
}

fn contains_ascii_token(text: &str, kw: &str, case_sensitive: bool) -> bool {
    let tb = text.as_bytes();
    let kb = kw.as_bytes();
    if tb.len() < kb.len() {
        return false;
    }
    for i in 0..=tb.len() - kb.len() {
        let prev_alnum = i > 0 && tb[i - 1].is_ascii_alphanumeric();
        let next_alnum = i + kb.len() < tb.len() && tb[i + kb.len()].is_ascii_alphanumeric();
        if prev_alnum || next_alnum {
            continue;
        }
        let slice = &tb[i..i + kb.len()];
        let matched = if case_sensitive {
            slice == kb
        } else {
            slice.eq_ignore_ascii_case(kb)
        };
        if matched {
            return true;
        }
    }
    false
}

fn match_topic_group(
    left: &str,
    right: &str,
    recent_left: &str,
    recent_right: &str,
    cjk_kws: &[&str],
    ascii_kws: &[(&str, bool)],
) -> (bool, usize, bool) {
    let mut distinct_total = 0usize;
    let mut has_recent = false;

    for &kw in cjk_kws {
        if left.contains(kw) || right.contains(kw) {
            distinct_total += 1;
            if recent_left.contains(kw) || recent_right.contains(kw) {
                has_recent = true;
            }
        }
    }
    for &(kw, case_sensitive) in ascii_kws {
        if contains_ascii_token(left, kw, case_sensitive)
            || contains_ascii_token(right, kw, case_sensitive)
        {
            distinct_total += 1;
            if contains_ascii_token(recent_left, kw, case_sensitive)
                || contains_ascii_token(recent_right, kw, case_sensitive)
            {
                has_recent = true;
            }
        }
    }
    let active = distinct_total >= 2 || has_recent;
    (active, distinct_total, has_recent)
}

fn detect_topics_with_strength(left: &str, right: &str) -> (u32, bool, bool) {
    if left.is_empty() && right.is_empty() {
        return (0, false, false);
    }
    let recent_left = tail_chars(left, 64);
    let recent_right = head_chars(right, 64);
    let mut topics = 0u32;

    const DEV_CJK: &[&str] = &[
        "コード",
        "配布",
        "公証",
        "署名",
        "検証",
        "実装",
        "ビルド",
        "設計",
        "仕様",
        "辞書",
        "リリース",
        "AIモデル",
        "言語モデル",
        "データモデル",
        "機械学習",
        "深層学習",
        "文字変換",
        "かな漢字変換",
        "開発環境",
        "本番環境",
        "実行環境",
        "テスト環境",
        "リポジトリ",
        "デプロイ",
    ];
    const DEV_ASCII: &[(&str, bool)] = &[
        ("code", false),
        ("API", true),
        ("Rust", false),
        ("Swift", false),
        ("Worker", false),
        ("GitHub", false),
        ("IME", true),
        ("macOS", false),
        ("CLI", true),
        ("LLM", true),
        ("AI", true),
        ("RAG", true),
        ("MCP", true),
        ("SDK", true),
        ("GPU", true),
        ("PR", true),
    ];
    let (dev_active, dev_count, _) =
        match_topic_group(left, right, recent_left, recent_right, DEV_CJK, DEV_ASCII);
    let dev_strong = dev_count >= 2
        || left.contains("モデル精度")
        || left.contains("変換精度")
        || left.contains("認識精度");
    if dev_active {
        topics |= TOPIC_DEV;
    }

    const FINANCE_CJK: &[&str] = &[
        "経費", "交通費", "請求", "見積", "会計", "売上", "予算", "契約", "領収", "経理",
        "支払", "振込", "確定申告",
    ];
    if match_topic_group(left, right, recent_left, recent_right, FINANCE_CJK, &[]).0 {
        topics |= TOPIC_FINANCE;
    }

    const HR_CJK: &[&str] = &[
        "人事", "部署", "配属", "転勤", "異動", "面談", "昇進",
    ];
    let (hr_active, hr_count, hr_recent) =
        match_topic_group(left, right, recent_left, recent_right, HR_CJK, &[]);
    let hr_strong = hr_recent || hr_count >= 2;
    if hr_active {
        topics |= TOPIC_HR;
    }

    const WEATHER_CJK: &[&str] = &[
        "雨が", "雪が", "天気", "台風", "気温", "予報", "降水", "晴れ", "曇り", "天気予報",
    ];
    if match_topic_group(left, right, recent_left, recent_right, WEATHER_CJK, &[]).0 {
        topics |= TOPIC_WEATHER;
    }

    const ACADEMIC_CJK: &[&str] = &[
        "歴史", "古代", "論文", "研究", "文献", "実験", "考察",
    ];
    if match_topic_group(left, right, recent_left, recent_right, ACADEMIC_CJK, &[]).0 {
        topics |= TOPIC_ACADEMIC;
    }

    const WRITING_CJK: &[&str] = &[
        "原稿", "校正", "推敲", "執筆", "校閲", "赤入れ", "入稿", "ゲラ", "記事の", "誤字",
        "脱字",
    ];
    if match_topic_group(left, right, recent_left, recent_right, WRITING_CJK, &[]).0 {
        topics |= TOPIC_WRITING;
    }

    const FOOD_CJK: &[&str] = &[
        "食べ", "食べる", "舐め", "舐める", "料理", "食事", "弁当", "甘い", "菓子", "ご飯",
    ];
    if match_topic_group(left, right, recent_left, recent_right, FOOD_CJK, &[]).0 {
        topics |= TOPIC_FOOD;
    }

    const CLOTHING_CJK: &[&str] = &[
        "着物", "洋服", "衣服", "制服", "礼服", "私服", "和服", "シャツ", "ジャケット", "ドレス",
        "長袖", "半袖", "袖口",
    ];
    if match_topic_group(left, right, recent_left, recent_right, CLOTHING_CJK, &[]).0 {
        topics |= TOPIC_CLOTHING;
    }

    const NATURE_CJK: &[&str] = &[
        "森林", "森の中", "森の奥", "林の中", "蜘蛛の巣", "鳥の巣", "昆虫", "蜘蛛", "クモの巣",
        "木々",
    ];
    if match_topic_group(left, right, recent_left, recent_right, NATURE_CJK, &[]).0 {
        topics |= TOPIC_NATURE;
    }

    (topics, dev_strong, hr_strong)
}

fn collect_cjk_terms(text: &str, out: &mut HashSet<String>) {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum RunKind {
        None,
        Kanji,
        Katakana,
    }

    let mut kind = RunKind::None;
    let mut start = 0usize;
    let mut char_len = 0usize;

    let flush = |start: usize, end: usize, char_len: usize, out: &mut HashSet<String>| {
        if out.len() < MAX_CJK_TERMS && (2..=8).contains(&char_len) {
            out.insert(text[start..end].to_string());
        }
    };

    for (idx, c) in text.char_indices() {
        let next_kind = if is_kanji(c) {
            RunKind::Kanji
        } else if is_katakana(c) {
            RunKind::Katakana
        } else {
            RunKind::None
        };

        if next_kind == kind && next_kind != RunKind::None {
            char_len += 1;
        } else {
            if kind != RunKind::None {
                flush(start, idx, char_len, out);
                if out.len() >= MAX_CJK_TERMS {
                    return;
                }
            }
            kind = next_kind;
            start = idx;
            char_len = usize::from(next_kind != RunKind::None);
        }
    }

    if kind != RunKind::None {
        flush(start, text.len(), char_len, out);
    }
}

fn has_upper(s: &str) -> bool {
    s.bytes().any(|b| b.is_ascii_uppercase())
}

fn collect_latin_terms(text: &str, out: &mut HashMap<String, String>) {
    let bytes = text.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-') {
            let start = i;
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'.' | b'_' | b'-'))
            {
                i += 1;
            }
            let trimmed = text[start..i].trim_matches(|c| matches!(c, '.' | '_' | '-'));
            if (3..=32).contains(&trimmed.len()) && trimmed.bytes().any(|c| c.is_ascii_alphabetic())
            {
                let lower = trimmed.to_ascii_lowercase();
                if let Some(existing) = out.get_mut(&lower) {
                    if !has_upper(existing) && has_upper(trimmed) {
                        *existing = trimmed.to_string();
                    }
                } else if out.len() < MAX_LATIN_TERMS {
                    out.insert(lower, trimmed.to_string());
                }
            }
        } else {
            i += 1;
        }
    }
}

impl ContextProfile {
    pub fn analyze(field_left: &str, field_right: &str) -> Self {
        Self::analyze_with_kana(field_left, field_right, "")
    }

    pub fn analyze_with_kana(field_left: &str, field_right: &str, buffer_kana: &str) -> Self {
        Self::analyze_with_buffer(field_left, field_right, "", buffer_kana)
    }

    pub fn analyze_with_buffer(
        field_left: &str,
        field_right: &str,
        raw_buffer: &str,
        buffer_kana: &str,
    ) -> Self {
        let left = tail_chars(field_left, MAX_LEFT_CHARS);
        let right = head_chars(field_right, MAX_RIGHT_CHARS);

        let (field_topics, dev_strong_field, hr_strong) = detect_topics_with_strength(left, right);
        let kana_topics = detect_topics_kana(buffer_kana);
        let ascii_topics = detect_topics_raw_ascii(raw_buffer);
        let topics = field_topics | kana_topics | ascii_topics;
        let dev_strong = dev_strong_field
            || (kana_topics & TOPIC_DEV) != 0
            || (ascii_topics & TOPIC_DEV) != 0;
        let mut cjk_terms = HashSet::new();
        collect_cjk_terms(left, &mut cjk_terms);
        collect_cjk_terms(right, &mut cjk_terms);

        let mut latin_terms = HashMap::new();
        collect_latin_terms(left, &mut latin_terms);
        collect_latin_terms(right, &mut latin_terms);

        let raw_lower = raw_buffer.to_ascii_lowercase();
        let left_tail = tail_chars(left, 32);
        let has_tech_return_ctx = raw_lower.contains("nullga")
            || raw_lower.contains("undefinedga")
            || raw_lower.contains("errorga")
            || raw_lower.contains("era-ga")
            || raw_lower.contains("responsega")
            || raw_lower.contains("/healthga")
            || raw_lower.contains("404ga")
            || raw_lower.contains("500ga")
            || raw_lower.contains("200ga")
            || left_tail.ends_with("null が")
            || left_tail.ends_with("404 が")
            || left_tail.ends_with("500 が")
            || left_tail.ends_with("200 が")
            || left_tail.ends_with("/health が")
            || left_tail.ends_with("エラーが")
            || left_tail.ends_with("レスポンスが");
        let has_en_ni_ikou_ctx = raw_lower
            .strip_suffix("niikou")
            .is_some_and(|pre| {
                pre.len() >= 3
                    && pre.bytes().any(|b| b.is_ascii_alphabetic())
                    && !crate::romaji::is_clean_romaji_syllables(pre)
            })
            || raw_lower
                .strip_suffix("heikou")
                .is_some_and(|pre| {
                    pre.len() >= 2
                        && (pre.bytes().last().is_some_and(|b| b.is_ascii_digit())
                            || (pre.bytes().any(|b| b.is_ascii_alphabetic())
                                && !crate::romaji::is_clean_romaji_syllables(pre)))
                })
            || ((left_tail.ends_with('に') || left_tail.ends_with('へ'))
                && left_tail
                    .strip_suffix(['に', 'へ'])
                    .map(|s| s.trim_end())
                    .and_then(|s| s.bytes().last())
                    .is_some_and(|b| b.is_ascii_alphanumeric()));
        let has_dev_nokata_ctx = raw_lower
            .strip_suffix("nokata")
            .is_some_and(|pre| {
                pre.len() >= 2
                    && pre.bytes().any(|b| b.is_ascii_alphabetic())
                    && !crate::romaji::is_clean_romaji_syllables(pre)
            })
            || left_tail.ends_with("TypeScript の")
            || left_tail.ends_with("TypeScriptの")
            || left_tail.ends_with("Rust の")
            || left_tail.ends_with("Go の")
            || left_tail.ends_with("Swift の")
            || left_tail.ends_with("Python の")
            || left_tail.ends_with("引数の")
            || left_tail.ends_with("戻り値の");
        let has_proper_en_sei_ctx = raw_buffer.strip_suffix("sei").is_some_and(|pre| {
            pre.len() >= 3
                && pre.bytes().all(|b| b.is_ascii_alphanumeric())
                && pre.as_bytes()[0].is_ascii_uppercase()
                && pre.bytes().any(|b| b.is_ascii_alphabetic())
        });
        let left_last_tok = left_tail.split_whitespace().last().unwrap_or("");
        let has_slash_pair_ctx = raw_lower.strip_suffix("ryouhou").is_some_and(|pre| {
            let pb = pre.as_bytes();
            (1..pb.len().saturating_sub(1)).any(|i| {
                pb[i] == b'/'
                    && pb[i - 1].is_ascii_alphanumeric()
                    && pb[i + 1].is_ascii_alphanumeric()
            })
        }) || (left_last_tok.is_ascii()
            && left_last_tok.contains('/')
            && left_last_tok.bytes().any(|b| b.is_ascii_alphanumeric()));
        let has_digit_mannen_ctx = raw_lower
            .match_indices("mannen")
            .any(|(idx, _)| idx > 0 && raw_lower.as_bytes()[idx - 1].is_ascii_digit())
            || left_tail
                .trim_end()
                .bytes()
                .last()
                .is_some_and(|b| b.is_ascii_digit());

        Self {
            topics,
            profile_topics: 0,
            dev_strong,
            hr_strong,
            has_tech_return_ctx,
            has_en_ni_ikou_ctx,
            has_dev_nokata_ctx,
            has_proper_en_sei_ctx,
            has_slash_pair_ctx,
            has_digit_mannen_ctx,
            cjk_terms,
            latin_terms,
        }
    }

    #[inline]
    fn profile_topic_bonus(&self, topic_bit: u32, field_bonus: i32) -> i32 {
        if (self.profile_topics & topic_bit) == 0 {
            return 0;
        }
        // Only apply static profile role bonus when the active field context has no evidence of a different topic.
        if (self.topics & !topic_bit) != 0 {
            return 0;
        }
        field_bonus.min(1850)
    }

    pub fn ja_surface_bonus(
        &self,
        settled_kana: &str,
        kana_off: usize,
        left_context: &str,
        surface: &str,
    ) -> i32 {
        let before_kana = &settled_kana[..kana_off];
        let after_full = &settled_kana[kana_off..];
        let mut bonus = 0i32;

        let has_rain_snow = before_kana.ends_with("あめが")
            || before_kana.ends_with("ゆきが")
            || before_kana.ends_with("ひょうが")
            || before_kana.ends_with("あられが")
            || (kana_off == 0
                && (left_context.ends_with("雨が")
                    || left_context.ends_with("雪が")
                    || left_context.ends_with("雹が")
                    || left_context.ends_with("霰が")));
        let has_weather_clause = has_rain_snow
            || ((self.topics & TOPIC_WEATHER) != 0
                && (before_kana.ends_with("あめは")
                    || before_kana.ends_with("ゆきは")
                    || before_kana.ends_with("あめも")
                    || before_kana.ends_with("ゆきも")));
        if has_weather_clause && matches!(surface, "降っ" | "降る" | "降り" | "降ら") {
            bonus += 350;
        }

        let has_hr = before_kana.contains("じんじ")
            || before_kana.contains("ぶしょ")
            || left_context.contains("人事")
            || left_context.contains("部署");
        let has_expense = before_kana.contains("けいひ")
            || before_kana.contains("こうつうひ")
            || left_context.contains("経費")
            || left_context.contains("交通費");
        let has_history = before_kana.contains("れきし")
            || before_kana.contains("こだい")
            || left_context.contains("歴史")
            || left_context.contains("古代")
            || left_context.contains("史料")
            || left_context.contains("古文書")
            || left_context.contains("考古");
        let has_food_colloc =
            before_kana.ends_with("をなめ") || before_kana.ends_with("でたべ");
        let has_cloth_direct_obj = before_kana.ends_with("きものを")
            || before_kana.ends_with("ふくを")
            || before_kana.ends_with("しゃつを")
            || before_kana.ends_with("せいふくを")
            || before_kana.ends_with("じゃけっとを")
            || before_kana.ends_with("こーとを")
            || before_kana.ends_with("わふくを")
            || before_kana.ends_with("ようふくを")
            || before_kana.ends_with("どれすを")
            || before_kana.ends_with("すーつを")
            || before_kana.ends_with("ぱじゃまを")
            || (kana_off == 0
                && (left_context.ends_with("着物を")
                    || left_context.ends_with("服を")
                    || left_context.ends_with("シャツを")
                    || left_context.ends_with("制服を")
                    || left_context.ends_with("ジャケットを")
                    || left_context.ends_with("コートを")));
        let has_cloth_colloc = before_kana.contains("きもの") || has_cloth_direct_obj;
        let has_other_colloc =
            has_rain_snow || has_hr || has_expense || has_history || has_food_colloc || has_cloth_colloc;

        let skip_idou_physical = surface == "異動"
            && (after_full.starts_with("いどうじかん")
                || after_full.starts_with("いどうきょり")
                || after_full.starts_with("いどうしゅだん")
                || after_full.starts_with("いどうそくど")
                || after_full.starts_with("いどうちゅう")
                || left_context.contains("場所まで")
                || left_context.ends_with("まで")
                || left_context.ends_with("席に"));
        if !skip_idou_physical {
            if has_hr && matches!(surface, "異動" | "内示") {
                bonus += 2100;
            } else if (self.topics & TOPIC_HR) != 0
                && self.hr_strong
                && matches!(surface, "異動" | "配属" | "評価" | "内示")
            {
                bonus += 1800;
            } else if matches!(surface, "異動" | "配属" | "評価" | "内示") && !has_other_colloc {
                bonus += self.profile_topic_bonus(TOPIC_HR, 1800);
            }
        }

        let skip_seisan = surface == "精算"
            && (after_full.starts_with("せいさんりょう")
                || after_full.starts_with("せいさんけいかく")
                || after_full.starts_with("せいさんせい")
                || after_full.starts_with("せいさんしゃ")
                || after_full.starts_with("せいさんらいん")
                || after_full.starts_with("せいさんぶつ"));
        let skip_seikyu = surface == "請求" && after_full.starts_with("せいきゅうに");
        let skip_kouza = surface == "口座"
            && KOUZA_LECTURE_PREFIXES
                .iter()
                .any(|p| after_full.starts_with(p));
        if !skip_seisan && !skip_seikyu && !skip_kouza {
            if has_expense && surface == "精算" {
                bonus += 2100;
            } else if (self.topics & TOPIC_FINANCE) != 0
                && matches!(surface, "精算" | "決済" | "計上" | "請求" | "納品" | "口座")
            {
                bonus += 1850;
            } else if matches!(surface, "精算" | "決済" | "計上" | "請求" | "納品" | "口座") && !has_other_colloc
            {
                bonus += self.profile_topic_bonus(TOPIC_FINANCE, 1850);
            }
        }

        if has_history && surface == "史料" {
            bonus += 2100;
        } else if matches!(surface, "考察" | "仮説") {
            let skip_kasetu = surface == "仮説"
                && (after_full.starts_with("かせつじゅうたく")
                    || after_full.starts_with("かせつこうじ")
                    || after_full.starts_with("かせつあしば"));
            if !skip_kasetu {
                if (self.topics & TOPIC_ACADEMIC) != 0 {
                    bonus += 1850;
                } else if !has_other_colloc {
                    bonus += self.profile_topic_bonus(TOPIC_ACADEMIC, 1850);
                }
            }
        }

        if matches!(
            surface,
            "仕様"
                | "実装"
                | "配布"
                | "公証"
                | "署名"
                | "検証"
                | "環境"
                | "参照"
                | "移行"
                | "構成"
                | "変換"
                | "確定"
                | "候補"
                | "機能"
                | "精度"
        ) {
            let skip_shiyou = surface == "仕様"
                && (after_full.starts_with("しようとおも")
                    || after_full.starts_with("しようとし")
                    || after_full.starts_with("しようかな")
                    || after_full.starts_with("しようね")
                    || after_full.starts_with("しようよ")
                    || after_full.starts_with("しようと")
                    || after_full.starts_with("しようす")
                    || (after_full.starts_with("しようし") && !after_full.starts_with("しようしょ"))
                    || after_full.starts_with("しようさ")
                    || after_full.starts_with("しようせ")
                    || after_full.starts_with("しようでき")
                    || after_full.starts_with("しようちゅう")
                    || after_full.starts_with("しようかのう"));
            let skip_ikou = surface == "移行"
                && (after_full.starts_with("いこうは")
                    || after_full.starts_with("いこうの")
                    || after_full.starts_with("いこうも")
                    || after_full.starts_with("いこうで"));
        let skip_kinou = surface == "機能"
            && KINOU_PAST_PREFIXES.iter().any(|p| after_full.starts_with(p));
            let skip_kensyou = surface == "検証" && after_full.starts_with("けんしょうにあた");
            let skip_kankyou = surface == "環境"
                && (after_full.starts_with("かんきょうほご")
                    || after_full.starts_with("かんきょうおせん")
                    || after_full.starts_with("かんきょうもんだい")
                    || after_full.starts_with("かんきょうはかい"));
            let skip_kakutei = surface == "確定" && after_full.starts_with("かくていしんこく");
            let skip_seido_seido = surface == "精度"
                && (before_kana.ends_with("あたらしい")
                    || before_kana.ends_with("かいしゃの")
                    || before_kana.ends_with("しゃないの")
                    || before_kana.ends_with("きぞんの")
                    || before_kana.ends_with("げんこうの")
                    || before_kana.ends_with("ふくしの")
                    || before_kana.ends_with("じんじの"))
                && after_full.strip_prefix("せいど").is_some_and(|rest| {
                    rest.starts_with("をつく")
                        || rest.starts_with("をどうにゅう")
                        || rest.starts_with("をかえ")
                        || rest.starts_with("がはじま")
                        || rest.starts_with("をつか")
                        || rest.starts_with("につい")
                });
            if !skip_shiyou
                && !skip_ikou
                && !skip_kinou
                && !skip_kensyou
                && !skip_kankyou
                && !skip_kakutei
            {
                if surface == "精度" {
                    if !skip_seido_seido || self.dev_strong {
                        if (self.topics & TOPIC_DEV) != 0 {
                            bonus += 1400;
                        } else if !has_other_colloc && !skip_seido_seido {
                            bonus += self.profile_topic_bonus(TOPIC_DEV, 1400);
                        }
                    }
                } else if (self.topics & TOPIC_DEV) != 0 {
                    bonus += 1200;
                } else if !has_other_colloc {
                    bonus += self.profile_topic_bonus(TOPIC_DEV, 1200);
                }
            }
        }

        if matches!(surface, "校正" | "推敲" | "文脈" | "表現" | "原稿") {
            let skip_kousei = surface == "校正"
                && (after_full.starts_with("こうせいろうどう")
                    || after_full.starts_with("こうせいに")
                    || after_full.starts_with("こうせいをかんが")
                    || after_full.starts_with("こうせいようそ")
                    || before_kana.ends_with("ちーむの")
                    || before_kana.ends_with("てぃーむの")
                    || before_kana.ends_with("そしきの")
                    || before_kana.ends_with("かいしゃの")
                    || before_kana.ends_with("ぶしょの")
                    || before_kana.ends_with("しすてむの")
                    || before_kana.ends_with("ぺーじの")
                    || before_kana.ends_with("がめんの")
                    || before_kana.ends_with("めんばーの")
                    || before_kana.ends_with("でーたの")
                    || before_kana.ends_with("あぷりの"));
            if !skip_kousei {
                if (self.topics & TOPIC_WRITING) != 0 {
                    bonus += 1900;
                } else if !has_other_colloc {
                    bonus += self.profile_topic_bonus(TOPIC_WRITING, 1900);
                }
            }
        }

        if matches!(surface, "飴" | "箸") {
            let skip_ame = surface == "飴"
                && (has_rain_snow
                    || after_full.starts_with("あめが")
                    || after_full.starts_with("あめのひ")
                    || after_full.starts_with("あめも"));
            let skip_hasi = surface == "箸"
                && (after_full.starts_with("はしをわた")
                    || after_full.starts_with("はしのした")
                    || after_full.starts_with("はしのうえ"));
            if !skip_ame && !skip_hasi {
                if (self.topics & TOPIC_FOOD) != 0 || has_food_colloc {
                    bonus += 1800;
                } else if !has_other_colloc {
                    bonus += self.profile_topic_bonus(TOPIC_FOOD, 1800);
                }
            }
        }

        if matches!(surface, "着る" | "着" | "着物") {
            let cloth_ok = surface == "着物" || has_cloth_direct_obj;
            if cloth_ok {
                if (self.topics & TOPIC_CLOTHING) != 0 || has_cloth_colloc {
                    bonus += 1600;
                } else if !has_other_colloc {
                    bonus += self.profile_topic_bonus(TOPIC_CLOTHING, 1600);
                }
            }
        }

        if surface == "蜘蛛" {
            let has_kumo_no_su = after_full.starts_with("くものす");
            if (self.topics & TOPIC_NATURE) != 0 || has_kumo_no_su {
                bonus += 1900;
            }
        }

        if surface == "表" && settled_kana[kana_off..].starts_with("ひょう") {
            let after = &settled_kana[kana_off + "ひょう".len()..];
            const TABLE_RIGHT_COLLOCATIONS: &[&str] = &[
                "をつく",
                "をさくせい",
                "にまと",
                "でまと",
                "でひかく",
                "にしゅつりょく",
                "をしゅつりょく",
                "をだし",
                "をだす",
                "をか",
                "にせいり",
                "けいしき",
                "けいさん",
                "をみ",
                "をかくにん",
                "をはり",
                "をはっ",
                "をはる",
                "をそうにゅう",
            ];
            if TABLE_RIGHT_COLLOCATIONS.iter().any(|p| after.starts_with(p)) {
                bonus += 2200;
            }
        }

        let mut explicit_bonus = 0i32;
        if surface == "講座" && KOUZA_LECTURE_PREFIXES.iter().any(|p| after_full.starts_with(p)) {
            explicit_bonus += 1500;
        }
        if surface == "昨日" && KINOU_PAST_PREFIXES.iter().any(|p| after_full.starts_with(p)) {
            explicit_bonus += 1500;
        }
        if surface == "公園"
            && (after_full.starts_with("こうえんをさんぽ")
                || after_full.starts_with("こうえんであそ")
                || after_full.starts_with("こうえんをある")
                || after_full.starts_with("こうえんのべんち"))
        {
            explicit_bonus += 1500;
        }
        if matches!(surface, "切る" | "切っ" | "切ら") {
            let cut_prefix = before_kana.ends_with("りんごを")
                || before_kana.ends_with("やさいを")
                || before_kana.ends_with("いとを")
                || before_kana.ends_with("かみを")
                || before_kana.ends_with("でんげんを")
                || before_kana.ends_with("はんぶんに")
                || (kana_off == 0
                    && (left_context.ends_with("りんごを")
                        || left_context.ends_with("リンゴを")
                        || left_context.ends_with("野菜を")
                        || left_context.ends_with("糸を")
                        || left_context.ends_with("髪を")
                        || left_context.ends_with("紙を")
                        || left_context.ends_with("電源を")
                        || left_context.ends_with("半分に")));
            let knife_cut = (before_kana.ends_with("ほうちょうで")
                || (kana_off == 0 && left_context.ends_with("包丁で")))
                && after_full.starts_with("きる");
            if knife_cut {
                explicit_bonus += 2600;
            } else if cut_prefix {
                explicit_bonus += 1500;
            }
        }
        if surface == "型"
            && (after_full.starts_with("かたえらー")
                || (self.has_dev_nokata_ctx
                    && (before_kana.ends_with("の") || kana_off == 0)
                    && after_full.starts_with("かた")))
        {
            explicit_bonus += 3200;
        }
        if matches!(surface, "返る" | "返っ" | "返ら")
            && self.has_tech_return_ctx
            && (before_kana.ends_with("が")
                || (kana_off == 0 && (left_context.ends_with("が") || left_context.ends_with("が "))))
            && after_full.starts_with("かえ")
        {
            explicit_bonus += 5200;
        }
        if surface == "移行"
            && self.has_en_ni_ikou_ctx
            && (before_kana.ends_with('に') || before_kana.ends_with('へ') || kana_off == 0)
            && after_full == "いこう"
        {
            explicit_bonus += if before_kana.ends_with('へ') {
                2600
            } else {
                1500
            };
        }
        if surface == "精度"
            && (before_kana.ends_with("へんかん")
                || before_kana.ends_with("にんしき")
                || before_kana.ends_with("よそく")
                || before_kana.ends_with("けんさく")
                || before_kana.ends_with("ぶんるい")
                || before_kana.ends_with("そくてい"))
        {
            explicit_bonus += 1600;
        }
        if surface == "負荷"
            && after_full.starts_with("ふか")
            && ((self.topics & TOPIC_DEV) != 0
                || left_context.contains("サーバー")
                || left_context.contains("サーバ")
                || left_context.contains("CPU")
                || left_context.contains("メモリ")
                || left_context.contains("システム")
                || before_kana.contains("さーばー")
                || before_kana.contains("しすてむ"))
        {
            explicit_bonus += 1800;
        }
        if surface == "製"
            && after_full == "せい"
            && self.has_proper_en_sei_ctx
        {
            explicit_bonus += 2400;
        }
        if surface == "両方"
            && after_full.starts_with("りょうほう")
            && (self.has_slash_pair_ctx
                || (before_kana.ends_with('の')
                    && (before_kana.contains('と')
                        || left_context.contains('と')
                        || left_context.contains('/'))))
        {
            explicit_bonus += 1800;
        }
        if surface == "秋"
            && after_full.starts_with("あき")
            && (before_kana.contains("なつ")
                || before_kana.contains("はる")
                || after_full.contains("ふゆ")
                || left_context.contains("夏")
                || left_context.contains("春"))
        {
            explicit_bonus += 1800;
        }
        if surface == "九時"
            && after_full.starts_with("くじ")
            && (before_kana.ends_with("ごぜん")
                || before_kana.ends_with("ごご")
                || (kana_off == 0
                    && (left_context.ends_with("午前") || left_context.ends_with("午後"))))
        {
            explicit_bonus += 2200;
        }
        if surface == "十時"
            && after_full.starts_with("じゅうじ")
            && (before_kana.ends_with("ごぜん")
                || before_kana.ends_with("ごご")
                || before_kana.ends_with("あさ")
                || before_kana.ends_with("よる")
                || after_full.starts_with("じゅうじから")
                || after_full.starts_with("じゅうじまで")
                || after_full.starts_with("じゅうじすぎ")
                || after_full.starts_with("じゅうじはん"))
        {
            explicit_bonus += 2200;
        }
        if surface == "万"
            && after_full.starts_with("まんえん")
            && self.has_digit_mannen_ctx
        {
            explicit_bonus += 2200;
        }
        if surface == "円"
            && before_kana.ends_with("まん")
            && after_full.starts_with("えん")
            && self.has_digit_mannen_ctx
        {
            explicit_bonus += 1200;
        }

        // Low CJK echo weight so field echoes cannot override explicit user learning.
        if surface.chars().count() >= 2 && self.cjk_terms.contains(surface) {
            bonus += CJK_ECHO_BONUS;
        }

        bonus.min(2400) + explicit_bonus
    }

    pub fn en_echo_surface(&self, lower_word: &str) -> Option<&str> {
        self.latin_terms.get(lower_word).map(String::as_str)
    }
}

fn detect_topics_kana(kana: &str) -> u32 {
    if kana.is_empty() {
        return 0;
    }
    let mut topics = 0u32;
    if [
        "こーど",
        "れぽじとり",
        "りぽじとり",
        "ばぐ",
        "でぷろい",
        "ぶらんち",
        "ぷるりく",
        "こみっと",
    ]
    .iter()
    .any(|k| kana.contains(k))
    {
        topics |= TOPIC_DEV;
    }
    if ["あめが", "ゆきが", "てんき", "よほう"]
        .iter()
        .any(|k| kana.contains(k))
    {
        topics |= TOPIC_WEATHER;
    }
    if ["たべる", "たべた", "なめる", "なめた", "りょうり", "べんとう"]
        .iter()
        .any(|k| kana.contains(k))
    {
        topics |= TOPIC_FOOD;
    }
    if ["きもの", "わふく", "しゃつ", "じゃけっと"]
        .iter()
        .any(|k| kana.contains(k))
    {
        topics |= TOPIC_CLOTHING;
    }
    if ["もりのなか", "もりのおく", "くものす"]
        .iter()
        .any(|k| kana.contains(k))
    {
        topics |= TOPIC_NATURE;
    }
    topics
}

fn contains_upper_token(raw: &str, upper_kw: &str) -> bool {
    let rb = raw.as_bytes();
    let kb = upper_kw.as_bytes();
    if rb.len() < kb.len() {
        return false;
    }
    for i in 0..=rb.len() - kb.len() {
        if &rb[i..i + kb.len()] == kb {
            let prev_upper = i > 0 && rb[i - 1].is_ascii_uppercase();
            let next_upper = i + kb.len() < rb.len() && rb[i + kb.len()].is_ascii_uppercase();
            if !prev_upper && !next_upper {
                return true;
            }
        }
    }
    false
}

fn contains_alpha_bounded_lower(lower: &str, kw: &str) -> bool {
    let lb = lower.as_bytes();
    let kb = kw.as_bytes();
    if lb.len() < kb.len() {
        return false;
    }
    for i in 0..=lb.len() - kb.len() {
        if &lb[i..i + kb.len()] == kb {
            let prev_alpha = i > 0 && lb[i - 1].is_ascii_alphabetic();
            let next_alpha = i + kb.len() < lb.len() && lb[i + kb.len()].is_ascii_alphabetic();
            if !prev_alpha && !next_alpha {
                return true;
            }
        }
    }
    false
}

fn detect_topics_raw_ascii(raw: &str) -> u32 {
    if raw.is_empty() {
        return 0;
    }
    let lower = raw.to_ascii_lowercase();
    const LONG_DEV_KEYWORDS: &[&str] = &[
        "github", "gitlab", "docker", "kubernetes", "rust", "swift", "typescript",
        "javascript", "react", "python", "postgres", "sqlite", "terraform", "claude",
        "openai", "macos", "windows", "vitest", "karabiner", "branch", "commit",
        "deploy", "merge", "worker", "hotfix", "worktree", "lockfile", "codebase",
        "typecheck", "refactor", "debug", "lint",
    ];
    if LONG_DEV_KEYWORDS.iter().any(|k| lower.contains(k)) {
        return TOPIC_DEV;
    }
    const SHORT_DEV_KEYWORDS: &[(&str, &str)] = &[
        ("PR", "pr"),
        ("API", "api"),
        ("CLI", "cli"),
        ("SDK", "sdk"),
        ("LLM", "llm"),
        ("SQL", "sql"),
        ("GIT", "git"),
        ("AWS", "aws"),
        ("K8S", "k8s"),
        ("IME", "ime"),
    ];
    if SHORT_DEV_KEYWORDS
        .iter()
        .any(|(up, lo)| contains_upper_token(raw, up) || contains_alpha_bounded_lower(&lower, lo))
        || lower.contains("k8s")
        || ((lower.starts_with("mainni")
            || lower.starts_with("mainwo")
            || lower.starts_with("mainhe")
            || lower.starts_with("mainkara"))
            && (lower.contains("maji")
                || lower.contains("merge")
                || lower.contains("push")
                || lower.contains("pull")
                || lower.contains("branch")
                || lower.contains("commit")
                || lower.contains("rebase")))
    {
        return TOPIC_DEV;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_context_profile_extracts_topics_and_entities() {
        let left = "MyApp の配布パッケージを公証し、API の設計を進める。経費や原稿の確認も行う。";
        let prof = ContextProfile::analyze(left, "PostgreSQL で記録する。");

        assert_ne!(prof.topics & TOPIC_DEV, 0);
        assert_ne!(prof.topics & TOPIC_FINANCE, 0);
        assert_ne!(prof.topics & TOPIC_WRITING, 0);
        assert_eq!(prof.en_echo_surface("myapp"), Some("MyApp"));
        assert_eq!(prof.en_echo_surface("api"), Some("API"));
        assert_eq!(prof.en_echo_surface("postgresql"), Some("PostgreSQL"));
        assert!(prof.cjk_terms.contains("公証"));
        assert!(prof.cjk_terms.contains("パッケージ"));

        assert!(prof.ja_surface_bonus("しよう", 0, left, "仕様") >= 1200);
        assert!(prof.ja_surface_bonus("せいさん", 0, left, "精算") >= 1800);
        assert!(prof.ja_surface_bonus("こうせい", 0, left, "校正") >= 1800);
    }

    #[test]
    fn test_context_profile_window_bounds_unicode_safely() {
        let long_left = "あ".repeat(1200) + "MyApp";
        let prof = ContextProfile::analyze(&long_left, "");
        assert_eq!(prof.en_echo_surface("myapp"), Some("MyApp"));
    }

    #[test]
    fn test_hyou_table_right_collocation_bonus() {
        let prof = ContextProfile::default();
        assert!(prof.ja_surface_bonus("ひょうをつくる", 0, "", "表") >= 2200);
        assert!(
            prof.ja_surface_bonus(
                "けーぶるのてぃあひょうをつくって。",
                "けーぶるのてぃあ".len(),
                "",
                "表"
            ) >= 2200
        );
        assert!(prof.ja_surface_bonus("ひょうにまとめる", 0, "", "表") >= 2200);
        assert!(prof.ja_surface_bonus("ひょうでひかく", 0, "", "表") >= 2200);
        assert_eq!(prof.ja_surface_bonus("ひょうをいれる", 0, "", "表"), 0);
        assert_eq!(prof.ja_surface_bonus("ひょうをあつめる", 0, "", "表"), 0);
        assert_eq!(prof.ja_surface_bonus("おもてをつくる", 0, "", "表"), 0);
    }

    #[test]
    fn test_analyze_with_buffer_raw_dev_topic() {
        let pr_prof = ContextProfile::analyze_with_buffer("", "", "GitHubdePRwomaji", "");
        assert_ne!(pr_prof.topics & TOPIC_DEV, 0);

        let api_prof = ContextProfile::analyze_with_buffer("", "", "claudeAPIwonageru", "");
        assert_ne!(api_prof.topics & TOPIC_DEV, 0);

        let apuri_prof = ContextProfile::analyze_with_buffer("", "", "apuridekensaku", "");
        assert_eq!(apuri_prof.topics & TOPIC_DEV, 0);

        let gitai_prof = ContextProfile::analyze_with_buffer("", "", "gitaiwoyomu", "");
        assert_eq!(gitai_prof.topics & TOPIC_DEV, 0);
    }

    #[test]
    fn test_topic_misfire_regressions() {
        // 1. 小林さんと話した。 + kumogaooi -> should NOT trigger NATURE / 蜘蛛
        let p1 = ContextProfile::analyze("小林さんと話した。", "");
        assert_eq!(p1.topics & TOPIC_NATURE, 0);
        assert_eq!(p1.ja_surface_bonus("くもがおおい", 0, "小林さんと話した。", "蜘蛛"), 0);

        // 2. 苦手を克服した。 + kamiwokiru -> should NOT trigger CLOTHING / 着る
        let p2 = ContextProfile::analyze("苦手を克服した。", "");
        assert_eq!(p2.topics & TOPIC_CLOTHING, 0);
        assert_eq!(p2.ja_surface_bonus("きる", 0, "苦手を克服した。", "着る"), 0);

        // 3. AI の話。 + asitakarasiyoutoomou -> 仕様 must NOT be boosted in しようと思う
        let p3 = ContextProfile::analyze("AI の話。", "");
        assert_ne!(p3.topics & TOPIC_DEV, 0);
        assert_eq!(
            p3.ja_surface_bonus("あしたからしようとおもう", "あしたから".len(), "AI の話。", "仕様"),
            0
        );

        // 4. チームで話した。 + idousuru -> should NOT trigger HR / 異動
        let p4 = ContextProfile::analyze("チームで話した。", "");
        assert_eq!(p4.topics & TOPIC_HR, 0);
        assert_eq!(p4.ja_surface_bonus("いどうする", 0, "チームで話した。", "異動"), 0);

        // 5. モデルさんと会った。 + atarasiiseidowotukuru -> should NOT trigger DEV / 精度
        let p5 = ContextProfile::analyze("モデルさんと会った。", "");
        assert_eq!(p5.topics & TOPIC_DEV, 0);
        assert_eq!(
            p5.ja_surface_bonus("あたらしいせいどをつくる", "あたらしい".len(), "モデルさんと会った。", "精度"),
            0
        );

        // Single-mention >64 chars away without a second keyword should not trigger topic
        let far_left = format!("AI について。{}", "あ".repeat(80));
        let p_far = ContextProfile::analyze(&far_left, "");
        assert_eq!(p_far.topics & TOPIC_DEV, 0);

        // Heldout positive cases remain active
        assert_ne!(ContextProfile::analyze("森の奥で大きな", "").topics & TOPIC_NATURE, 0);
        assert_ne!(ContextProfile::analyze("森の中で", "").topics & TOPIC_NATURE, 0);
        assert_ne!(ContextProfile::analyze("LLM の", "").topics & TOPIC_DEV, 0);
        assert_ne!(ContextProfile::analyze("API の", "").topics & TOPIC_DEV, 0);
        assert_ne!(ContextProfile::analyze("RAG で", "").topics & TOPIC_DEV, 0);
        assert_ne!(ContextProfile::analyze("MCP サーバ", "").topics & TOPIC_DEV, 0);

        // Round-4 misfire probe regressions (32 probes)
        let p_lin = ContextProfile::analyze("小林の席で", "");
        assert_eq!(p_lin.topics & TOPIC_NATURE, 0);
        assert_eq!(ContextProfile::analyze("森のくまさんを歌った。", "").topics & TOPIC_NATURE, 0);
        assert_eq!(ContextProfile::analyze("調査の結果、", "").topics & TOPIC_ACADEMIC, 0);
        assert_eq!(ContextProfile::analyze("資料を確認しました。", "").topics & TOPIC_ACADEMIC, 0);
        assert_eq!(
            ContextProfile::analyze("実験の後、", "").ja_surface_bonus("かせつじゅうたく", 0, "実験の後、", "仮説"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("研究開発部の", "").ja_surface_bonus("しりょうをさくせいする", 0, "研究開発部の", "史料"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("予算の範囲で", "").ja_surface_bonus("せいさんりょうをふやす", 0, "予算の範囲で", "精算"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("契約の件です。", "").ja_surface_bonus("せいさんけいかく", 0, "契約の件です。", "精算"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("支払は済んだ。", "").ja_surface_bonus("せいきゅうにやらない", 0, "支払は済んだ。", "請求"),
            0
        );
        assert_eq!(ContextProfile::analyze("入力フォームの", "").topics & TOPIC_WRITING, 0);
        assert_eq!(ContextProfile::analyze("記事を読んだ。", "").topics & TOPIC_WRITING, 0);
        assert_eq!(ContextProfile::analyze("編集部は", "").topics & TOPIC_WRITING, 0);
        assert_eq!(
            ContextProfile::analyze("採用サイトのページを", "").topics & TOPIC_HR,
            0
        );
        assert_eq!(
            ContextProfile::analyze("面談の場所まで", "").ja_surface_bonus("いどうじかん", 0, "面談の場所まで", "異動"),
            0
        );
        assert_eq!(ContextProfile::analyze("退職した人の席に", "").topics & TOPIC_HR, 0);
        assert_eq!(
            ContextProfile::analyze("このコードで", "").ja_surface_bonus("しようする", 0, "このコードで", "仕様"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("API を", "").ja_surface_bonus("しようします", 0, "API を", "仕様"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("リリース", "").ja_surface_bonus("いこうはちゅういする", 0, "リリース", "移行"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("コードを書いた。", "").ja_surface_bonus("きのうはさむかった", 0, "コードを書いた。", "機能"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("設計の話の後、", "").ja_surface_bonus("けんしょうにあたる", 0, "設計の話の後、", "検証"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("AI の話。", "").ja_surface_bonus("かんきょうほご", 0, "AI の話。", "環境"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("実装が終わったら", "").ja_surface_bonus("かくていしんこく", 0, "実装が終わったら", "確定"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("ご飯の後、", "").ja_surface_bonus("あめがふってきた", 0, "ご飯の後、", "飴"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("料理の後、", "").ja_surface_bonus("はしをわたる", 0, "料理の後、", "箸"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("甘いものが好き。", "").ja_surface_bonus("あめのひ", 0, "甘いものが好き。", "飴"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("シャツを買った。", "").ja_surface_bonus("かみをきる", "かみを".len(), "シャツを買った。", "着る"),
            0
        );
        assert_eq!(
            ContextProfile::analyze("制服のまま", "").ja_surface_bonus("でんわをきる", "でんわを".len(), "制服のまま", "着る"),
            0
        );
        assert_eq!(ContextProfile::analyze("生地を", "").topics & TOPIC_CLOTHING, 0);
        assert_eq!(
            ContextProfile::analyze("晴れの日は", "").ja_surface_bonus("かぶがふる", "かぶが".len(), "晴れの日は", "降る"),
            0
        );
        // Active 5 profile roles should reach up to 1850 when unopposed
        let mut prof_hr = ContextProfile::analyze("", "");
        prof_hr.profile_topics = TOPIC_HR;
        assert!(prof_hr.ja_surface_bonus("いどうする", 0, "", "異動") >= 1800);

        let mut prof_fin = ContextProfile::analyze("", "");
        prof_fin.profile_topics = TOPIC_FINANCE;
        assert!(prof_fin.ja_surface_bonus("こうざをひらいた", 0, "", "口座") >= 1800);

        let mut prof_ac = ContextProfile::analyze("", "");
        prof_ac.profile_topics = TOPIC_ACADEMIC;
        assert!(prof_ac.ja_surface_bonus("かせつをたてる", 0, "", "仮説") >= 1800);

        let mut prof_wr = ContextProfile::analyze("", "");
        prof_wr.profile_topics = TOPIC_WRITING;
        assert!(prof_wr.ja_surface_bonus("げんこうをかく", 0, "", "原稿") >= 1800);

        let mut prof_dev = ContextProfile::analyze("", "");
        prof_dev.profile_topics = TOPIC_DEV;
        assert!(prof_dev.ja_surface_bonus("しようをかく", 0, "", "仕様") >= 1200);
    }

    #[test]
    fn test_code_cursor_region_empty_and_plain_code() {
        assert_eq!(detect_code_cursor_region("", ""), CodeCursorRegion::Code);
        assert_eq!(
            detect_code_cursor_region("let x = 1;\n", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("curl https://example.com ", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_line_and_doc_comments() {
        assert_eq!(
            detect_code_cursor_region("// konokansuuhakousokudesu", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("let x = 1; // comment", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("/// doc comment", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("//! inner doc", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("// prev\nlet x = ", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_block_comments() {
        assert_eq!(
            detect_code_cursor_region("/* start\n * middle", " */"),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("/* ok */ code", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("let s = \"/* not comment\";\nlet y = ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("// /* not block\nlet y = ", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_html_comments() {
        assert_eq!(
            detect_code_cursor_region("<!-- html\ncomment", " -->"),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("<!-- ok --> <div>", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_python_shell_hash_comments() {
        assert_eq!(
            detect_code_cursor_region("# python comment", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("    # indented shell comment", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("x = 1 # inline comment", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("foo#bar ", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_rust_attrs_digits_and_c_directives() {
        assert_eq!(
            detect_code_cursor_region("#[derive(Debug)] ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("#![allow(dead_code)] ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("#!/usr/bin/env python3\nx = ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("#123 ", ""),
            CodeCursorRegion::Code
        );
        for dir in [
            "#include <stdio.h> ",
            "#define MAX 10 ",
            "#ifdef DEBUG ",
            "#ifndef RELEASE ",
            "#if 1 ",
            "#else ",
            "#elif 0 ",
            "#endif ",
            "#pragma once ",
        ] {
            assert_eq!(
                detect_code_cursor_region(dir, ""),
                CodeCursorRegion::Code,
                "directive '{}' should remain Code",
                dir
            );
        }
    }

    #[test]
    fn test_code_cursor_region_sql_lua_dash_comments() {
        assert_eq!(
            detect_code_cursor_region("SELECT * FROM users -- ", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("-- lua comment", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("git log --oneline", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("git log --", "oneline"),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("x-- + 1", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_double_and_backtick_strings() {
        assert_eq!(
            detect_code_cursor_region("const msg = \"", "\""),
            CodeCursorRegion::StringLiteral
        );
        assert_eq!(
            detect_code_cursor_region("const msg = \"hello\"; ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("const tmpl = `hello ", "`"),
            CodeCursorRegion::StringLiteral
        );
        assert_eq!(
            detect_code_cursor_region("const tmpl = `hello`; ", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_triple_quote_strings() {
        assert_eq!(
            detect_code_cursor_region("\"\"\"\nmultiline docstring", "\n\"\"\""),
            CodeCursorRegion::StringLiteral
        );
        assert_eq!(
            detect_code_cursor_region("\"\"\"closed\"\"\"\nx = 1", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("'''\nsingle triple", "\n'''"),
            CodeCursorRegion::StringLiteral
        );
        assert_eq!(
            detect_code_cursor_region("'''closed'''\nx = 1", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_escaped_quotes_and_raw_strings() {
        assert_eq!(
            detect_code_cursor_region("let s = \"escaped \\\"quote ", "\""),
            CodeCursorRegion::StringLiteral
        );
        assert_eq!(
            detect_code_cursor_region("let s = \"escaped \\\"quote\\\"\"; ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("let s = \"backslash \\\\\"; ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("let r = r#\"raw \"quote\" ", "\"#"),
            CodeCursorRegion::StringLiteral
        );
        assert_eq!(
            detect_code_cursor_region("let r = r#\"raw\"#; ", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_rust_lifetimes() {
        assert_eq!(
            detect_code_cursor_region("fn foo<'a>(x: &'a str) -> &'static str { ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("impl<'a, 'b> Foo<'a, 'b> { // inside comment", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("fn foo<'a, 'b", ">() {}"),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("'outer: loop { ", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_contractions_and_single_quotes() {
        assert_eq!(
            detect_code_cursor_region("if don't && it's && I'm ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("let q = b'\"'; let x = ", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("const msg = 'hello", "'"),
            CodeCursorRegion::StringLiteral
        );
    }

    #[test]
    fn test_code_cursor_region_utf8_japanese_context() {
        assert_eq!(
            detect_code_cursor_region("// 日本語のコメント ", ""),
            CodeCursorRegion::Comment
        );
        assert_eq!(
            detect_code_cursor_region("println!(\"結果: ", "\");"),
            CodeCursorRegion::StringLiteral
        );
        assert_eq!(
            detect_code_cursor_region("let メッセージ = \"完了\";\n", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_code_cursor_region_previous_line_unclosed_quote_does_not_poison() {
        assert_eq!(
            detect_code_cursor_region("echo \"unclosed\ncd ..", ""),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("let c = '\nlet x = 1", ""),
            CodeCursorRegion::Code
        );
    }

    #[test]
    fn test_step5_collocation_bonuses_and_skips() {
        let mut prof_fin = ContextProfile::analyze("", "");
        prof_fin.profile_topics = TOPIC_FINANCE;
        assert_eq!(
            prof_fin.ja_surface_bonus("こうざにもうしこむ", 0, "", "口座"),
            0
        );
        assert!(prof_fin.ja_surface_bonus("こうざにもうしこむ", 0, "", "講座") >= 1500);
        assert!(prof_fin.ja_surface_bonus("こうざをひらいた", 0, "", "口座") >= 1800);

        let mut prof_dev = ContextProfile::analyze("", "");
        prof_dev.profile_topics = TOPIC_DEV;
        assert_eq!(
            prof_dev.ja_surface_bonus("きのうはねむれなかった", 0, "", "機能"),
            0
        );
        assert!(prof_dev.ja_surface_bonus("きのうはねむれなかった", 0, "", "昨日") >= 1500);

        let prof_park = ContextProfile::default();
        assert!(prof_park.ja_surface_bonus("こうえんをさんぽする", 0, "", "公園") >= 1500);
        assert!(prof_park.ja_surface_bonus("ほうちょうできる", "ほうちょうで".len(), "", "切る") >= 2600);

        let p_ret = ContextProfile::analyze_with_buffer("", "", "404gakaeru", "");
        assert!(p_ret.has_tech_return_ctx);
        assert!(p_ret.ja_surface_bonus("404がかえる", "404が".len(), "", "返る") >= 5000);

        let p_type = ContextProfile::analyze_with_buffer("", "", "typscriptnokata", "");
        assert!(p_type.has_dev_nokata_ctx);
        assert!(p_type.ja_surface_bonus("のかた", "の".len(), "", "型") >= 3000);

        let p_mig = ContextProfile::analyze_with_buffer("", "", "drizzleniikou", "");
        assert!(p_mig.has_en_ni_ikou_ctx);
        assert!(p_mig.ja_surface_bonus("にいこう", "に".len(), "", "移行") >= 1500);

        let p_trip = ContextProfile::analyze_with_buffer("", "", "toukyouniikou", "");
        assert!(!p_trip.has_en_ni_ikou_ctx);
    }

    #[test]
    fn test_wave2_context_collocations_and_guards() {
        let p_brand = ContextProfile::analyze_with_buffer("", "", "Applesei", "せい");
        assert!(p_brand.has_proper_en_sei_ctx);
        assert!(p_brand.ja_surface_bonus("せい", 0, "", "製") >= 2400);

        let p_slash = ContextProfile::analyze_with_buffer("", "", "iOS/Androidryouhou", "");
        assert!(p_slash.has_slash_pair_ctx);
        assert!(p_slash.ja_surface_bonus("りょうほう", 0, "", "両方") >= 1800);

        let p_chemo = ContextProfile::analyze_with_buffer("", "", "kagakuryouhou", "");
        assert!(!p_chemo.has_slash_pair_ctx);
        assert_eq!(
            p_chemo.ja_surface_bonus("かがくりょうほう", "かがく".len(), "", "両方"),
            0
        );

        let p_money = ContextProfile::analyze_with_buffer("", "", "3mannenkakaru", "まんえんかかる");
        assert!(p_money.has_digit_mannen_ctx);
        assert!(p_money.ja_surface_bonus("まんえんかかる", 0, "", "万") >= 2200);
        assert!(p_money.ja_surface_bonus("まんえんかかる", "まん".len(), "", "円") >= 1200);

        let p_pen = ContextProfile::analyze_with_buffer("", "", "mannenhitu", "まんねんひつ");
        assert!(!p_pen.has_digit_mannen_ctx);
        assert_eq!(p_pen.ja_surface_bonus("まんねんひつ", 0, "", "万"), 0);

        let p_time = ContextProfile::default();
        assert!(p_time.ja_surface_bonus("ごぜんくじ", "ごぜん".len(), "", "九時") >= 2200);
        assert!(p_time.ja_surface_bonus("じゅうじから", 0, "", "十時") >= 2200);
        assert_eq!(p_time.ja_surface_bonus("じゅうじか", 0, "", "十時"), 0);

        let p_hr = ContextProfile::analyze("人事部から", "");
        assert!(p_hr.ja_surface_bonus("いどうのないじ", "いどうの".len(), "人事部から", "内示") >= 2100);

        let p_ver = ContextProfile::analyze_with_buffer("", "", "v2karav3heikou", "");
        assert!(p_ver.has_en_ni_ikou_ctx);
        assert!(p_ver.ja_surface_bonus("へいこう", "へ".len(), "", "移行") >= 2600);

        let p_par = ContextProfile::analyze_with_buffer("", "", "heikoushori", "");
        assert!(!p_par.has_en_ni_ikou_ctx);
        assert_eq!(p_par.ja_surface_bonus("へいこうしょり", 0, "", "移行"), 0);

        let p_ime = ContextProfile::analyze_with_buffer("", "", "IMEnohenkanseido", "");
        assert_ne!(p_ime.topics & TOPIC_DEV, 0);
        assert!(p_ime.ja_surface_bonus("のへんかんせいど", "のへんかん".len(), "", "精度") >= 2400);

        let p_merge = ContextProfile::analyze_with_buffer(
            "",
            "",
            "burantiwomajisita",
            "ぶらんちをまじした",
        );
        assert_ne!(p_merge.topics & TOPIC_DEV, 0);

        let p_maji = ContextProfile::analyze_with_buffer("", "", "majide", "まじで");
        assert_eq!(p_maji.topics & TOPIC_DEV, 0);
    }

    #[test]
    fn test_python_string_prefix_utf8_multibyte_no_panic() {
        assert!(!is_python_string_prefix_before_quote("それは"));
        assert!(!is_python_string_prefix_before_quote("これ"));
        assert!(!is_python_string_prefix_before_quote("あ"));
        assert!(is_python_string_prefix_before_quote("テストf"));
        assert!(is_python_string_prefix_before_quote("日本語fr"));
        assert!(!is_python_string_prefix_before_quote("a"));
        assert!(is_python_string_prefix_before_quote("rb"));
        assert!(!is_python_string_prefix_before_quote("abc"));
        assert!(!is_python_string_prefix_before_quote(""));
        assert_eq!(
            detect_code_cursor_region("これは日本語の文字列で「れ", "」"),
            CodeCursorRegion::Code
        );
        assert_eq!(
            detect_code_cursor_region("それは'", "テスト"),
            CodeCursorRegion::StringLiteral
        );
        assert_eq!(
            detect_code_cursor_region("日本語fr\"", "abc"),
            CodeCursorRegion::StringLiteral
        );
    }
}
