#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpanKind {
    Bos,
    Eos,
    JaMorpheme,
    JaKanaFallback,
    JaPendingRomaji,
    JaPunctOpen,
    JaPunctClose,
    EnWord,
    EnCode,
    EnUnknown,
    Number,
    Space,
}

impl SpanKind {
    pub fn is_english_like(self) -> bool {
        matches!(self, Self::EnWord | Self::EnCode | Self::EnUnknown)
    }

    pub fn is_japanese_punct(self) -> bool {
        matches!(self, Self::JaPunctOpen | Self::JaPunctClose)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SpacingOptions {
    pub enabled: bool,
    pub space_around_digits: bool,
}

impl Default for SpacingOptions {
    fn default() -> Self {
        Self {
            enabled: true,
            space_around_digits: true,
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SurroundingContext {
    pub left: Option<String>,
    pub right: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RenderedToken {
    pub surface: String,
    pub kind: SpanKind,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FormattedOutput {
    pub text: String,
    pub unspaced: String,
    pub spaced_changed: bool,
}

/// Returns true for Japanese / CJK text characters (Hiragana, Katakana, Kanji, iteration marks),
/// intentionally excluding fullwidth brackets and punctuation (`「」『』（）・、。`).
#[inline]
pub fn is_cjk_text(c: char) -> bool {
    let u = c as u32;
    (0x3041..=0x3096).contains(&u)
        || (0x30A1..=0x30FA).contains(&u)
        || u == 0x30FC
        || (0x3400..=0x4DBF).contains(&u)
        || (0x4E00..=0x9FFF).contains(&u)
        || (0xF900..=0xFAFF).contains(&u)
        || matches!(c, '々' | '〆' | '〇')
}

#[inline]
fn is_latin_or_digit_target(c: char, space_around_digits: bool) -> bool {
    c.is_ascii_alphabetic() || (space_around_digits && c.is_ascii_digit())
}

#[inline]
pub fn needs_space_chars(left: char, right: char, space_around_digits: bool) -> bool {
    if left.is_whitespace() || right.is_whitespace() {
        return false;
    }
    (is_cjk_text(left) && is_latin_or_digit_target(right, space_around_digits))
        || (is_latin_or_digit_target(left, space_around_digits) && is_cjk_text(right))
}

fn token_has_latin(s: &str) -> bool {
    s.chars().any(|c| c.is_ascii_alphabetic())
}

fn needs_space_between_adjacent(
    prev: &RenderedToken,
    curr: &RenderedToken,
    space_around_digits: bool,
) -> bool {
    if prev.kind == SpanKind::Space
        || curr.kind == SpanKind::Space
        || prev.kind == SpanKind::JaPendingRomaji
        || curr.kind == SpanKind::JaPendingRomaji
        || prev.kind.is_japanese_punct()
        || curr.kind.is_japanese_punct()
    {
        return false;
    }
    let Some(prev_last) = prev.surface.chars().last() else {
        return false;
    };
    let Some(curr_first) = curr.surface.chars().next() else {
        return false;
    };
    if prev_last.is_whitespace() || curr_first.is_whitespace() {
        return false;
    }
    if needs_space_chars(prev_last, curr_first, space_around_digits) {
        return true;
    }
    if prev.kind == SpanKind::EnCode
        && (token_has_latin(&prev.surface) || prev.surface.starts_with('$'))
        && is_cjk_text(curr_first)
    {
        return true;
    }
    if prev.kind == SpanKind::Number
        && space_around_digits
        && prev.surface.ends_with('%')
        && is_cjk_text(curr_first)
    {
        return true;
    }
    if matches!(prev.kind, SpanKind::EnWord | SpanKind::EnCode)
        && prev.surface.len() >= 3
        && prev.surface.bytes().all(|b| b.is_ascii_alphabetic())
        && prev.surface.bytes().any(|b| b.is_ascii_lowercase())
        && curr.kind == SpanKind::Number
        && curr.surface.len() >= 2
        && curr.surface.chars().all(|c| c.is_ascii_digit())
    {
        return true;
    }
    let curr_lead_alpha = curr
        .surface
        .bytes()
        .take_while(|b| b.is_ascii_alphabetic())
        .count();
    if matches!(prev.kind, SpanKind::EnWord | SpanKind::EnCode)
        && matches!(curr.kind, SpanKind::EnWord | SpanKind::EnCode)
        && prev.surface.len() >= 2
        && prev.surface.as_bytes()[0].is_ascii_alphabetic()
        && prev_last.is_ascii_digit()
        && curr_lead_alpha >= 3
        && curr_first.is_ascii_uppercase()
        && curr.surface[..curr_lead_alpha]
            .bytes()
            .any(|b| b.is_ascii_lowercase())
    {
        return true;
    }
    if is_cjk_text(prev_last)
        && ((curr.kind == SpanKind::EnCode
            && (token_has_latin(&curr.surface) || curr.surface.starts_with('$')))
            || (space_around_digits
                && curr.kind == SpanKind::Number
                && curr.surface.starts_with('$')))
    {
        return true;
    }
    // Insert a word space when two separate EnWord lexicon nodes are segmented from continuous input
    // (e.g. `git` + `push`, `npm` + `install`, `Docker` + `Compose`), without touching punctuation.
    if prev.kind == SpanKind::EnWord
        && curr.kind == SpanKind::EnWord
        && prev_last.is_ascii_alphanumeric()
        && curr_first.is_ascii_alphanumeric()
    {
        return true;
    }
    false
}

pub fn format_tokens(
    tokens: &[RenderedToken],
    surrounding: &SurroundingContext,
    opts: SpacingOptions,
    apply_right_boundary: bool,
) -> FormattedOutput {
    let mut unspaced = String::new();
    for tok in tokens {
        unspaced.push_str(&tok.surface);
    }

    if !opts.enabled || tokens.is_empty() {
        return FormattedOutput {
            text: unspaced.clone(),
            unspaced,
            spaced_changed: false,
        };
    }

    let mut internal = String::with_capacity(unspaced.len() + 8);
    let mut prev_non_empty: Option<&RenderedToken> = None;
    for tok in tokens {
        if tok.surface.is_empty() {
            continue;
        }
        if let Some(prev) = prev_non_empty {
            if needs_space_between_adjacent(prev, tok, opts.space_around_digits) {
                internal.push(' ');
            }
        }
        let tok_surface_owned: String;
        let tok_surface: &str = if tok.kind == SpanKind::JaMorpheme
            && opts.space_around_digits
            && tok.surface.chars().any(|c| c.is_ascii_digit())
            && tok.surface.chars().any(is_cjk_text)
        {
            tok_surface_owned = format_inline_cjk_spacing(&tok.surface, opts);
            &tok_surface_owned
        } else {
            &tok.surface
        };
        internal.push_str(tok_surface);
        prev_non_empty = Some(tok);
    }

    let first_tok = tokens.iter().find(|t| !t.surface.is_empty());
    let last_tok = tokens.iter().rev().find(|t| !t.surface.is_empty());

    let mut need_leading_space = false;
    if let (Some(left_ctx), Some(first)) = (surrounding.left.as_deref(), first_tok) {
        if !first.kind.is_japanese_punct() && first.kind != SpanKind::Space {
            if let (Some(lc), Some(fc)) = (left_ctx.chars().last(), internal.chars().next()) {
                let last_left_ascii_word = left_ctx
                    .rsplit(|c: char| !c.is_ascii_alphanumeric())
                    .next()
                    .unwrap_or("");
                let lead_digits = first
                    .surface
                    .bytes()
                    .take_while(|b| b.is_ascii_digit())
                    .count();
                let is_product_version_num = last_left_ascii_word.len() >= 3
                    && last_left_ascii_word.bytes().all(|b| b.is_ascii_alphabetic())
                    && last_left_ascii_word.bytes().any(|b| b.is_ascii_lowercase())
                    && first.kind == SpanKind::Number
                    && lead_digits >= 2
                    && first
                        .surface
                        .as_bytes()
                        .get(lead_digits)
                        .is_none_or(|b| !b.is_ascii_alphabetic());
                let first_lead_alpha = first
                    .surface
                    .bytes()
                    .take_while(|b| b.is_ascii_alphabetic())
                    .count();
                let is_chip_product_gap = last_left_ascii_word.len() >= 2
                    && last_left_ascii_word.as_bytes()[0].is_ascii_alphabetic()
                    && lc.is_ascii_digit()
                    && matches!(first.kind, SpanKind::EnWord | SpanKind::EnCode)
                    && first_lead_alpha >= 3
                    && fc.is_ascii_uppercase()
                    && first.surface[..first_lead_alpha]
                        .bytes()
                        .any(|b| b.is_ascii_lowercase());
                if !lc.is_whitespace()
                    && !fc.is_whitespace()
                    && (needs_space_chars(lc, fc, opts.space_around_digits)
                        || is_product_version_num
                        || is_chip_product_gap
                        || (opts.space_around_digits
                            && lc == '%'
                            && left_ctx
                                .as_bytes()
                                .iter()
                                .rev()
                                .nth(1)
                                .is_some_and(|b| b.is_ascii_digit())
                            && is_cjk_text(fc))
                        || (is_cjk_text(lc)
                            && ((first.kind == SpanKind::EnCode
                                && (token_has_latin(&first.surface)
                                    || first.surface.starts_with('$')))
                                || (opts.space_around_digits
                                    && first.kind == SpanKind::Number
                                    && first.surface.starts_with('$'))
                                || ((first.surface.starts_with('@') || first.surface.starts_with("$("))
                                    && token_has_latin(&first.surface)))))
                {
                    need_leading_space = true;
                }
            }
        }
    }

    let mut need_trailing_space = false;
    if apply_right_boundary {
        if let (Some(right_ctx), Some(last)) = (surrounding.right.as_deref(), last_tok) {
            if !last.kind.is_japanese_punct() && last.kind != SpanKind::Space {
                if let (Some(lc), Some(rc)) = (internal.chars().last(), right_ctx.chars().next()) {
                    if !lc.is_whitespace()
                        && !rc.is_whitespace()
                        && (needs_space_chars(lc, rc, opts.space_around_digits)
                            || (last.kind == SpanKind::EnCode
                                && (token_has_latin(&last.surface) || last.surface.starts_with('$'))
                                && is_cjk_text(rc))
                            || (last.kind == SpanKind::Number
                                && opts.space_around_digits
                                && last.surface.ends_with('%')
                                && is_cjk_text(rc)))
                    {
                        need_trailing_space = true;
                    }
                }
            }
        }
    }

    let mut text = String::with_capacity(
        internal.len() + usize::from(need_leading_space) + usize::from(need_trailing_space),
    );
    if need_leading_space {
        text.push(' ');
    }
    text.push_str(&internal);
    if need_trailing_space {
        text.push(' ');
    }

    let spaced_changed = text != unspaced;
    FormattedOutput {
        text,
        unspaced,
        spaced_changed,
    }
}

/// Applies spacing only to an already-built flat string (used e.g. when formatting raw fallback strings).
pub fn format_inline_cjk_spacing(text: &str, opts: SpacingOptions) -> String {
    if !opts.enabled || text.chars().count() < 2 {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len() + 8);
    out.push(chars[0]);
    for i in 1..chars.len() {
        let prev = chars[i - 1];
        let curr = chars[i];
        if needs_space_chars(prev, curr, opts.space_around_digits) {
            out.push(' ');
        }
        out.push(curr);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tok(surface: &str, kind: SpanKind) -> RenderedToken {
        RenderedToken {
            surface: surface.to_string(),
            kind,
        }
    }

    #[test]
    fn test_inline_mixed_and_brackets() {
        let tokens = vec![
            tok("今日は", SpanKind::JaMorpheme),
            tok("GitHub", SpanKind::EnWord),
            tok("で", SpanKind::JaMorpheme),
            tok("3", SpanKind::Number),
            tok("件", SpanKind::JaMorpheme),
            tok("review", SpanKind::EnWord),
            tok("した", SpanKind::JaMorpheme),
        ];
        let out = format_tokens(
            &tokens,
            &SurroundingContext::default(),
            SpacingOptions::default(),
            false,
        );
        assert_eq!(out.text, "今日は GitHub で 3 件 review した");

        let bracket_tokens = vec![
            tok("「", SpanKind::JaPunctOpen),
            tok("GitHub", SpanKind::EnWord),
            tok("」", SpanKind::JaPunctClose),
            tok("を", SpanKind::JaMorpheme),
            tok("使う", SpanKind::JaMorpheme),
            tok("。", SpanKind::JaPunctClose),
        ];
        let bout = format_tokens(
            &bracket_tokens,
            &SurroundingContext::default(),
            SpacingOptions::default(),
            false,
        );
        assert_eq!(bout.text, "「GitHub」を使う。");
    }

    #[test]
    fn test_surrounding_left_and_right_boundaries() {
        let tokens = vec![tok("GitHub", SpanKind::EnWord)];
        let ctx = SurroundingContext {
            left: Some("今日は".to_string()),
            right: Some("で検索".to_string()),
        };
        let out = format_tokens(&tokens, &ctx, SpacingOptions::default(), true);
        assert_eq!(out.text, " GitHub ");

        let bracket_ctx = SurroundingContext {
            left: Some("「".to_string()),
            right: Some("」".to_string()),
        };
        let bout = format_tokens(&tokens, &bracket_ctx, SpacingOptions::default(), true);
        assert_eq!(bout.text, "GitHub");

        let already_spaced = SurroundingContext {
            left: Some("今日は ".to_string()),
            right: Some(" で検索".to_string()),
        };
        let sout = format_tokens(&tokens, &already_spaced, SpacingOptions::default(), true);
        assert_eq!(sout.text, "GitHub");
    }

    #[test]
    fn test_digits_toggle_and_encode_preservation() {
        let tokens = vec![
            tok("100ms", SpanKind::EnCode),
            tok("で", SpanKind::JaMorpheme),
            tok("3", SpanKind::Number),
            tok("件", SpanKind::JaMorpheme),
        ];
        let with_digits = format_tokens(
            &tokens,
            &SurroundingContext::default(),
            SpacingOptions {
                enabled: true,
                space_around_digits: true,
            },
            false,
        );
        assert_eq!(with_digits.text, "100ms で 3 件");

        let no_digits = format_tokens(
            &tokens,
            &SurroundingContext::default(),
            SpacingOptions {
                enabled: true,
                space_around_digits: false,
            },
            false,
        );
        assert_eq!(no_digits.text, "100ms で3件");
    }

    #[test]
    fn test_digit_spacing_inside_combined_ja_morpheme() {
        let tokens = vec![
            tok("2026", SpanKind::Number),
            tok("年", SpanKind::JaMorpheme),
            tok("12月", SpanKind::JaMorpheme),
            tok("16日", SpanKind::JaMorpheme),
        ];
        let out = format_tokens(
            &tokens,
            &SurroundingContext::default(),
            SpacingOptions::default(),
            false,
        );
        assert_eq!(out.text, "2026 年 12 月 16 日");
    }

    #[test]
    fn test_product_version_percent_and_chip_spacing() {
        let ver_ctx = SurroundingContext {
            left: Some("macOS".to_string()),
            right: None,
        };
        let ver_out = format_tokens(
            &[tok("14", SpanKind::Number), tok("以上", SpanKind::JaMorpheme)],
            &ver_ctx,
            SpacingOptions::default(),
            false,
        );
        assert_eq!(ver_out.text, " 14 以上");

        let pct_ctx = SurroundingContext {
            left: Some("50%".to_string()),
            right: None,
        };
        let pct_out = format_tokens(
            &[tok("割引", SpanKind::JaMorpheme)],
            &pct_ctx,
            SpacingOptions::default(),
            false,
        );
        assert_eq!(pct_out.text, " 割引");

        let chip_out = format_tokens(
            &[
                tok("M4", SpanKind::EnCode),
                tok("MacBook Pro", SpanKind::EnCode),
            ],
            &SurroundingContext::default(),
            SpacingOptions::default(),
            false,
        );
        assert_eq!(chip_out.text, "M4 MacBook Pro");
    }
}
