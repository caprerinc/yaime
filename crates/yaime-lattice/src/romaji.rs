#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KanaUnit {
    pub kana: String,
    pub raw_start: usize,
    pub raw_end: usize,
    pub is_stray: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RomajiSpan {
    pub units: Vec<KanaUnit>,
    pub settled_kana: String,
    pub pending_romaji: String,
    pub pending_start: usize,
    pub stray_positions: Vec<usize>,
}

impl RomajiSpan {
    pub fn display_hiragana(&self) -> String {
        if self.pending_romaji.is_empty() {
            self.settled_kana.clone()
        } else {
            format!("{}{}", self.settled_kana, self.pending_romaji)
        }
    }
}

pub fn parse_romaji_span(raw: &str, base_offset: usize, flush_trailing_n: bool) -> RomajiSpan {
    let lower = raw.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut units = Vec::with_capacity(raw.len());
    let mut settled_kana = String::with_capacity(raw.len() * 3);
    let mut stray_positions = Vec::new();
    let mut i = 0usize;

    while i < bytes.len() {
        let rem = &lower[i..];

        if rem.starts_with("nn") || rem.starts_with("n'") {
            let start = base_offset + i;
            let end = base_offset + i + 2;
            settled_kana.push('ん');
            units.push(KanaUnit {
                kana: "ん".to_string(),
                raw_start: start,
                raw_end: end,
                is_stray: false,
            });
            i += 2;
            continue;
        }

        if bytes[i] == b'n' {
            if i + 1 < bytes.len() {
                let next = bytes[i + 1];
                if !matches!(next, b'a' | b'i' | b'u' | b'e' | b'o' | b'y' | b'n' | b'\'') {
                    let start = base_offset + i;
                    let end = base_offset + i + 1;
                    settled_kana.push('ん');
                    units.push(KanaUnit {
                        kana: "ん".to_string(),
                        raw_start: start,
                        raw_end: end,
                        is_stray: false,
                    });
                    i += 1;
                    continue;
                }
            } else if flush_trailing_n {
                let start = base_offset + i;
                let end = base_offset + i + 1;
                settled_kana.push('ん');
                units.push(KanaUnit {
                    kana: "ん".to_string(),
                    raw_start: start,
                    raw_end: end,
                    is_stray: false,
                });
                i += 1;
                continue;
            }
        }

        // `tch` -> `っ` + `ch...` (e.g., matcha -> まっちゃ)
        if rem.starts_with("tch") {
            let start = base_offset + i;
            let end = base_offset + i + 1;
            settled_kana.push('っ');
            units.push(KanaUnit {
                kana: "っ".to_string(),
                raw_start: start,
                raw_end: end,
                is_stray: false,
            });
            i += 1;
            continue;
        }

        // Doubled consonant -> `っ` (excluding vowels, `n`, `y`)
        if i + 1 < bytes.len()
            && bytes[i] == bytes[i + 1]
            && bytes[i].is_ascii_alphabetic()
            && !matches!(bytes[i], b'a' | b'i' | b'u' | b'e' | b'o' | b'n' | b'y')
        {
            let start = base_offset + i;
            let end = base_offset + i + 1;
            settled_kana.push('っ');
            units.push(KanaUnit {
                kana: "っ".to_string(),
                raw_start: start,
                raw_end: end,
                is_stray: false,
            });
            i += 1;
            continue;
        }

        let mut matched = false;
        for len in (1..=4).rev() {
            if rem.len() >= len && rem.is_char_boundary(len) {
                if let Some(kana) = lookup_rule(&rem[..len]) {
                    let start = base_offset + i;
                    let end = base_offset + i + len;
                    settled_kana.push_str(kana);
                    units.push(KanaUnit {
                        kana: kana.to_string(),
                        raw_start: start,
                        raw_end: end,
                        is_stray: false,
                    });
                    i += len;
                    matched = true;
                    break;
                }
            }
        }
        if matched {
            continue;
        }

        if is_potential_romaji_prefix(rem) {
            return RomajiSpan {
                units,
                settled_kana,
                pending_romaji: raw[i..].to_string(),
                pending_start: base_offset + i,
                stray_positions,
            };
        }

        let ch = raw[i..].chars().next().unwrap();
        let ch_len = ch.len_utf8();
        if ch.is_ascii_alphabetic() {
            stray_positions.push(base_offset + i);
        }
        let mut s = String::with_capacity(ch_len);
        s.push(ch);
        settled_kana.push(ch);
        units.push(KanaUnit {
            kana: s,
            raw_start: base_offset + i,
            raw_end: base_offset + i + ch_len,
            is_stray: ch.is_ascii_alphabetic(),
        });
        i += ch_len;
    }

    RomajiSpan {
        units,
        settled_kana,
        pending_romaji: String::new(),
        pending_start: base_offset + raw.len(),
        stray_positions,
    }
}

pub fn hiragana_to_katakana(input: &str) -> String {
    input
        .chars()
        .map(|c| {
            let u = c as u32;
            if (0x3041..=0x3096).contains(&u) {
                char::from_u32(u + 0x60).unwrap_or(c)
            } else {
                c
            }
        })
        .collect()
}

pub fn hiragana_to_half_katakana(input: &str) -> String {
    let mut out = String::with_capacity(input.len() * 2);
    for c in input.chars() {
        let mapped = match c {
            'あ' => "ｱ", 'い' => "ｲ", 'う' => "ｳ", 'え' => "ｴ", 'お' => "ｵ",
            'か' => "ｶ", 'き' => "ｷ", 'く' => "ｸ", 'け' => "ｹ", 'こ' => "ｺ",
            'さ' => "ｻ", 'し' => "ｼ", 'す' => "ｽ", 'せ' => "ｾ", 'そ' => "ｿ",
            'た' => "ﾀ", 'ち' => "ﾁ", 'つ' => "ﾂ", 'て' => "ﾃ", 'と' => "ﾄ",
            'な' => "ﾅ", 'に' => "ﾆ", 'ぬ' => "ﾇ", 'ね' => "ﾈ", 'の' => "ﾉ",
            'は' => "ﾊ", 'ひ' => "ﾋ", 'ふ' => "ﾌ", 'へ' => "ﾍ", 'ほ' => "ﾎ",
            'ま' => "ﾏ", 'み' => "ﾐ", 'む' => "ﾑ", 'め' => "ﾒ", 'も' => "ﾓ",
            'や' => "ﾔ", 'ゆ' => "ﾕ", 'よ' => "ﾖ",
            'ら' => "ﾗ", 'り' => "ﾘ", 'る' => "ﾙ", 'れ' => "ﾚ", 'ろ' => "ﾛ",
            'わ' => "ﾜ", 'を' => "ｦ", 'ん' => "ﾝ",
            'が' => "ｶﾞ", 'ぎ' => "ｷﾞ", 'ぐ' => "ｸﾞ", 'げ' => "ｹﾞ", 'ご' => "ｺﾞ",
            'ざ' => "ｻﾞ", 'じ' => "ｼﾞ", 'ず' => "ｽﾞ", 'ぜ' => "ｾﾞ", 'ぞ' => "ｿﾞ",
            'だ' => "ﾀﾞ", 'ぢ' => "ﾁﾞ", 'づ' => "ﾂﾞ", 'で' => "ﾃﾞ", 'ど' => "ﾄﾞ",
            'ば' => "ﾊﾞ", 'び' => "ﾋﾞ", 'ぶ' => "ﾌﾞ", 'べ' => "ﾍﾞ", 'ぼ' => "ﾎﾞ",
            'ぱ' => "ﾊﾟ", 'ぴ' => "ﾋﾟ", 'ぷ' => "ﾌﾟ", 'ぺ' => "ﾍﾟ", 'ぽ' => "ﾎﾟ",
            'ゔ' => "ｳﾞ",
            'ぁ' => "ｧ", 'ぃ' => "ｨ", 'ぅ' => "ｩ", 'ぇ' => "ｪ", 'ぉ' => "ｫ",
            'ゃ' => "ｬ", 'ゅ' => "ｭ", 'ょ' => "ｮ", 'っ' => "ｯ",
            'ー' => "ｰ", '、' => "､", '。' => "｡", '「' => "｢", '」' => "｣", '・' => "･",
            _ => {
                out.push(c);
                continue;
            }
        };
        out.push_str(mapped);
    }
    out
}

pub fn ascii_to_fullwidth(input: &str) -> String {
    input
        .chars()
        .map(|c| match c {
            ' ' => '　',
            '!'..='~' => char::from_u32(c as u32 + 0xFEE0).unwrap_or(c),
            _ => c,
        })
        .collect()
}

pub fn is_clean_romaji_syllables(raw: &str) -> bool {
    if raw.is_empty() || !raw.chars().all(|c| c.is_ascii_alphabetic()) {
        return false;
    }
    let span = parse_romaji_span(raw, 0, true);
    span.pending_romaji.is_empty() && span.stray_positions.is_empty()
}

fn is_potential_romaji_prefix(s: &str) -> bool {
    matches!(
        s,
        "b" | "by" | "c" | "ch" | "cy" | "d" | "dh" | "dw" | "dy"
            | "f" | "fw" | "fy" | "g" | "gw" | "gy" | "h" | "hy"
            | "j" | "jy" | "k" | "kw" | "ky" | "l" | "lt" | "lts" | "ly"
            | "m" | "my" | "n" | "ny" | "p" | "py" | "q" | "qw"
            | "r" | "ry" | "s" | "sh" | "sw" | "sy" | "t" | "tc" | "th" | "ts" | "tw" | "ty"
            | "v" | "vy" | "w" | "wh" | "x" | "xt" | "xts" | "xy" | "y" | "z" | "zy"
    )
}

fn lookup_rule(s: &str) -> Option<&'static str> {
    Some(match s {
        "a" => "あ", "i" => "い", "u" => "う", "e" => "え", "o" => "お",
        "-" => "ー", "," => "、", "." => "。", "[" => "「", "]" => "」", "/" => "・",
        "?" => "？", "!" => "！",
        "z." => "…", "z," => "‥", "z/" => "・", "z-" => "〜",
        "z[" => "『", "z]" => "』", "zh" => "←", "zj" => "↓", "zk" => "↑", "zl" => "→",
        "ka" => "か", "ki" => "き", "ku" => "く", "ke" => "け", "ko" => "こ",
        "kya" => "きゃ", "kyi" => "きぃ", "kyu" => "きゅ", "kye" => "きぇ", "kyo" => "きょ",
        "kwa" => "くぁ", "kwi" => "くぃ", "kwu" => "くぅ", "kwe" => "くぇ", "kwo" => "くぉ",
        "ga" => "が", "gi" => "ぎ", "gu" => "ぐ", "ge" => "げ", "go" => "ご",
        "gya" => "ぎゃ", "gyi" => "ぎぃ", "gyu" => "ぎゅ", "gye" => "ぎぇ", "gyo" => "ぎょ",
        "gwa" => "ぐぁ", "gwi" => "ぐぃ", "gwu" => "ぐぅ", "gwe" => "ぐぇ", "gwo" => "ぐぉ",
        "sa" => "さ", "si" | "shi" => "し", "su" => "す", "se" => "せ", "so" => "そ",
        "sha" | "sya" => "しゃ", "shu" | "syu" => "しゅ", "she" | "sye" => "しぇ", "sho" | "syo" => "しょ",
        "za" => "ざ", "zi" | "ji" => "じ", "zu" => "ず", "ze" => "ぜ", "zo" => "ぞ",
        "ja" | "jya" | "zya" => "じゃ", "ju" | "jyu" | "zyu" => "じゅ", "je" | "jye" | "zye" => "じぇ", "jo" | "jyo" | "zyo" => "じょ",
        "ta" => "た", "ti" | "chi" => "ち", "tu" | "tsu" => "つ", "te" => "て", "to" => "と",
        "cha" | "tya" | "cya" => "ちゃ", "chu" | "tyu" | "cyu" => "ちゅ", "che" | "tye" | "cye" => "ちぇ", "cho" | "tyo" | "cyo" => "ちょ",
        "tsa" => "つぁ", "tsi" => "つぃ", "tse" => "つぇ", "tso" => "つぉ",
        "tha" => "てゃ", "thi" => "てぃ", "thu" => "てゅ", "the" => "てぇ", "tho" => "てょ",
        "twu" => "とぅ",
        "da" => "だ", "di" => "ぢ", "du" => "づ", "de" => "で", "do" => "ど",
        "dya" => "ぢゃ", "dyu" => "ぢゅ", "dye" => "ぢぇ", "dyo" => "ぢょ",
        "dha" => "でゃ", "dhi" => "でぃ", "dhu" => "でゅ", "dhe" => "でぇ", "dho" => "でょ",
        "dwu" => "どぅ",
        "na" => "な", "ni" => "に", "nu" => "ぬ", "ne" => "ね", "no" => "の",
        "nya" => "にゃ", "nyu" => "にゅ", "nye" => "にぇ", "nyo" => "にょ",
        "ha" => "は", "hi" => "ひ", "hu" | "fu" => "ふ", "he" => "へ", "ho" => "ほ",
        "hya" => "ひゃ", "hyu" => "ひゅ", "hye" => "ひぇ", "hyo" => "ひょ",
        "fa" => "ふぁ", "fi" => "ふぃ", "fe" => "ふぇ", "fo" => "ふぉ", "fya" => "ふゃ", "fyu" => "ふゅ", "fyo" => "ふょ",
        "ba" => "ば", "bi" => "び", "bu" => "ぶ", "be" => "べ", "bo" => "ぼ",
        "bya" => "びゃ", "byu" => "びゅ", "bye" => "びぇ", "byo" => "びょ",
        "pa" => "ぱ", "pi" => "ぴ", "pu" => "ぷ", "pe" => "ぺ", "po" => "ぽ",
        "pya" => "ぴゃ", "pyu" => "ぴゅ", "pye" => "ぴぇ", "pyo" => "ぴょ",
        "ma" => "ま", "mi" => "み", "mu" => "む", "me" => "め", "mo" => "も",
        "mya" => "みゃ", "myu" => "みゅ", "mye" => "みぇ", "myo" => "みょ",
        "ya" => "や", "yu" => "ゆ", "ye" => "いぇ", "yo" => "よ",
        "ra" => "ら", "ri" => "り", "ru" => "る", "re" => "れ", "ro" => "ろ",
        "rya" => "りゃ", "ryu" => "りゅ", "rye" => "りぇ", "ryo" => "りょ",
        "wa" => "わ", "wi" => "うぃ", "we" => "うぇ", "wo" => "を",
        "wha" => "うぁ", "whi" => "うぃ", "whu" => "う", "whe" => "うぇ", "who" => "うぉ",
        "va" => "ゔぁ", "vi" => "ゔぃ", "vu" => "ゔ", "ve" => "ゔぇ", "vo" => "ゔぉ",
        "vya" => "ゔゃ", "vyu" => "ゔゅ", "vyo" => "ゔょ",
        "qa" | "qwa" => "くぁ", "qi" | "qwi" => "くぃ", "qu" => "く", "qe" | "qwe" => "くぇ", "qo" | "qwo" => "くぉ",
        "xa" | "la" => "ぁ", "xi" | "li" => "ぃ", "xu" | "lu" => "ぅ", "xe" | "le" => "ぇ", "xo" | "lo" => "ぉ",
        "xya" | "lya" => "ゃ", "xyu" | "lyu" => "ゅ", "xyo" | "lyo" => "ょ",
        "xtu" | "xtsu" | "ltu" | "ltsu" => "っ",
        "xwa" | "lwa" => "ゎ", "xka" | "lka" => "ヵ", "xke" | "lke" => "ヶ",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_romaji_fixes() {
        let s1 = parse_romaji_span("hon.", 0, true);
        assert_eq!(s1.settled_kana, "ほん。");
        assert!(s1.stray_positions.is_empty());

        let s2 = parse_romaji_span("matcha", 0, true);
        assert_eq!(s2.settled_kana, "まっちゃ");
        assert!(s2.stray_positions.is_empty());

        let s3 = parse_romaji_span("shinkansen", 0, true);
        assert_eq!(s3.settled_kana, "しんかんせん");

        let s4 = parse_romaji_span("shin'ai", 0, true);
        assert_eq!(s4.settled_kana, "しんあい");

        let s5 = parse_romaji_span("knesaku", 0, true);
        assert_eq!(s5.stray_positions, vec![0]);

        assert_eq!(parse_romaji_span("z.", 0, true).settled_kana, "…");
        assert_eq!(parse_romaji_span("z/", 0, true).settled_kana, "・");
        assert_eq!(parse_romaji_span("z[", 0, true).settled_kana, "『");
        assert_eq!(parse_romaji_span("z]", 0, true).settled_kana, "』");
        assert_eq!(parse_romaji_span("zl", 0, true).settled_kana, "→");

        let non_ascii = parse_romaji_span("【テスト】", 0, true);
        assert_eq!(non_ascii.settled_kana, "【テスト】");
    }
}
