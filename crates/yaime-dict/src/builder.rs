use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::Path;
use std::time::Instant;

use crate::format::{
    fnv1a64, write_i16, write_u16, write_u32, DictHeader, SectionDesc, EN_ENTRY_REC_SIZE,
    EN_FLAG_CODE_TOKEN, EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY, EN_FLAG_PROPER_CASED,
    EN_FLAG_UPPER_ONLY, HEADER_SIZE, JA_CORR_FLAG_STRONG, JA_CORR_REC_SIZE, JA_ENTRY_REC_SIZE,
    JA_READING_REC_SIZE, POS_CLASS_BOUND, POS_CLASS_CONTENT, POS_CLASS_COUNTER,
    POS_CLASS_FINAL_PARTICLE, POS_CLASS_OTHER, POS_CLASS_PARTICLE, POS_CLASS_PERSON_NAME,
    POS_CLASS_PREFIX, POS_CLASS_SAHEN_SURU, POS_CLASS_SUFFIX, SYMSPELL_REC_SIZE,
};

#[derive(Debug, Clone)]
pub struct BuildStats {
    pub pos_size: u32,
    pub ja_readings: usize,
    pub ja_entries: usize,
    pub ja_corrections: usize,
    pub en_entries: usize,
    pub symspell_pairs: usize,
    pub total_bytes: usize,
    pub elapsed_ms: u128,
}

#[derive(Debug, Clone)]
pub struct RawJaEntry {
    pub reading: String,
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
    pub surface: String,
}

#[derive(Debug, Clone)]
pub struct RawJaCorrection {
    pub wrong_reading: String,
    pub right_reading: String,
    pub surface: String,
    pub reason: String,
    pub flags: u16,
}

#[derive(Debug, Clone)]
pub struct RawEnEntry {
    pub key: String,
    pub surface: String,
    pub base_cost: i16,
    pub flags: u8,
}

#[derive(Debug, Clone, Copy)]
pub struct SpecialPosIds {
    pub bos_eos: u16,
    pub noun_sahen: u16,
    pub noun_general: u16,
    pub noun_proper: u16,
    pub noun_number: u16,
    pub punct_open: u16,
    pub punct_close: u16,
    pub punct_period: u16,
    pub punct_comma: u16,
}

struct StringPool {
    buf: Vec<u8>,
    dedup: HashMap<String, (u32, u16)>,
}

impl StringPool {
    fn new() -> Self {
        Self {
            buf: Vec::with_capacity(4 * 1024 * 1024),
            dedup: HashMap::with_capacity(200_000),
        }
    }

    fn intern(&mut self, s: &str) -> (u32, u16) {
        if let Some(&loc) = self.dedup.get(s) {
            return loc;
        }
        let bytes = s.as_bytes();
        let len = bytes.len().min(u16::MAX as usize);
        let off = self.buf.len() as u32;
        self.buf.extend_from_slice(&bytes[..len]);
        let loc = (off, len as u16);
        self.dedup.insert(s.to_string(), loc);
        loc
    }
}

pub fn build_dict_from_files(
    mozc_dir: &Path,
    scowl_dir: &Path,
    dev_glossary_path: &Path,
    kana_typos_path: &Path,
) -> Result<(Vec<u8>, BuildStats), String> {
    let started = Instant::now();

    let id_def_text = fs::read_to_string(mozc_dir.join("id.def"))
        .map_err(|e| format!("failed to read id.def: {}", e))?;
    let (pos_classes, special_pos) = parse_id_def(&id_def_text)?;

    let conn_text = fs::read_to_string(mozc_dir.join("connection_single_column.txt"))
        .map_err(|e| format!("failed to read connection_single_column.txt: {}", e))?;
    let (pos_size, conn_matrix) = parse_connection_matrix(&conn_text)?;
    if pos_classes.len() < pos_size as usize {
        return Err(format!(
            "id.def entries ({}) < pos_size ({})",
            pos_classes.len(),
            pos_size
        ));
    }

    let mut ja_entries = Vec::with_capacity(700_000);
    for i in 0..=9 {
        let dict_file = mozc_dir.join(format!("dictionary{:02}.txt", i));
        if dict_file.exists() {
            let txt = fs::read_to_string(&dict_file)
                .map_err(|e| format!("failed to read {:?}: {}", dict_file, e))?;
            parse_mozc_dictionary(&txt, pos_size, &mut ja_entries);
        }
    }
    ensure_baseline_punctuation(&special_pos, &mut ja_entries);

    let mut ja_corrections = Vec::new();
    let kana_typos_txt = fs::read_to_string(kana_typos_path)
        .map_err(|e| format!("failed to read {:?}: {}", kana_typos_path, e))?;
    parse_kana_typos(&kana_typos_txt, &mut ja_corrections);

    let mozc_rc_path = mozc_dir.join("reading_correction.tsv");
    if mozc_rc_path.exists() {
        let rc_txt = fs::read_to_string(&mozc_rc_path)
            .map_err(|e| format!("failed to read {:?}: {}", mozc_rc_path, e))?;
        parse_mozc_reading_corrections(&rc_txt, &mut ja_corrections);
    }

    let en_35 = read_optional_wordlist(&scowl_dir.join("en_35.txt"));
    let en_50 = read_optional_wordlist(&scowl_dir.join("en_50.txt"));
    let en_60 = read_optional_wordlist(&scowl_dir.join("en_60.txt"));
    let dev_glossary_txt = fs::read_to_string(dev_glossary_path)
        .map_err(|e| format!("failed to read {:?}: {}", dev_glossary_path, e))?;

    let en_entries = build_en_lexicon(&en_35, &en_50, &en_60, &dev_glossary_txt);

    let (bytes, mut stats) = build_dict_from_parts(
        pos_size,
        special_pos,
        &pos_classes[..pos_size as usize],
        &conn_matrix,
        ja_entries,
        ja_corrections,
        en_entries,
    )?;
    stats.elapsed_ms = started.elapsed().as_millis();
    Ok((bytes, stats))
}

fn read_optional_wordlist(path: &Path) -> Vec<String> {
    match fs::read_to_string(path) {
        Ok(txt) => txt.lines().map(|l| l.trim().to_string()).collect(),
        Err(_) => Vec::new(),
    }
}

fn parse_id_def(text: &str) -> Result<(Vec<u8>, SpecialPosIds), String> {
    let mut rows: Vec<(usize, String)> = Vec::new();
    let mut max_id = 0usize;

    let mut pos = SpecialPosIds {
        bos_eos: 0,
        noun_sahen: 1841,
        noun_general: 1851,
        noun_proper: 1920,
        noun_number: 2043,
        punct_open: 2656,
        punct_close: 2655,
        punct_period: 2652,
        punct_comma: 2658,
    };

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Some((id_str, feat)) = trimmed.split_once(' ') else {
            continue;
        };
        let Ok(id) = id_str.parse::<usize>() else {
            continue;
        };
        max_id = max_id.max(id);
        let id16 = id as u16;
        if feat.starts_with("BOS/EOS") {
            pos.bos_eos = id16;
        } else if feat == "名詞,サ変接続,*,*,*,*,*" {
            pos.noun_sahen = id16;
        } else if feat == "名詞,一般,*,*,*,*,*" {
            pos.noun_general = id16;
        } else if feat == "名詞,固有名詞,一般,*,*,*,*" {
            pos.noun_proper = id16;
        } else if feat == "名詞,数,*,*,*,*,*" {
            pos.noun_number = id16;
        } else if feat.starts_with("記号,括弧開") {
            pos.punct_open = id16;
        } else if feat.starts_with("記号,括弧閉") {
            pos.punct_close = id16;
        } else if feat == "記号,句点,*,*,*,*,。" || feat == "記号,句点,*,*,*,*,*" {
            if feat.ends_with("。") {
                pos.punct_period = id16;
            }
        } else if (feat == "記号,読点,*,*,*,*,、" || feat == "記号,読点,*,*,*,*,*")
            && feat.ends_with("、")
        {
            pos.punct_comma = id16;
        }
        rows.push((id, feat.to_string()));
    }

    let mut classes = vec![0u8; max_id + 1];
    for (id, feat) in rows {
        classes[id] = classify_pos_feature(&feat);
    }
    Ok((classes, pos))
}

fn classify_pos_feature(feat: &str) -> u8 {
    let parts: Vec<&str> = feat.split(',').collect();
    let p1 = parts.first().copied().unwrap_or("");
    let p2 = parts.get(1).copied().unwrap_or("");
    let p3 = parts.get(2).copied().unwrap_or("");
    let p5 = parts.get(4).copied().unwrap_or("");

    match p1 {
        "接頭詞" => POS_CLASS_PREFIX,
        "動詞" => {
            if p2 == "非自立" {
                POS_CLASS_BOUND
            } else if p2 == "接尾" {
                POS_CLASS_SUFFIX
            } else if p5.contains("サ変・スル") {
                POS_CLASS_SAHEN_SURU
            } else {
                POS_CLASS_CONTENT
            }
        }
        "名詞" => {
            if p2 == "接尾" {
                if p3 == "助数詞" {
                    POS_CLASS_COUNTER
                } else {
                    POS_CLASS_SUFFIX
                }
            } else if matches!(p2, "非自立" | "特殊") {
                POS_CLASS_BOUND
            } else if p2 == "固有名詞" && p3 == "人名" {
                POS_CLASS_PERSON_NAME
            } else {
                POS_CLASS_CONTENT
            }
        }
        "形容詞" => {
            if p2 == "非自立" {
                POS_CLASS_BOUND
            } else if p2 == "接尾" {
                POS_CLASS_SUFFIX
            } else {
                POS_CLASS_CONTENT
            }
        }
        "助詞" => {
            if p2.contains("終助詞") {
                POS_CLASS_FINAL_PARTICLE
            } else {
                POS_CLASS_PARTICLE
            }
        }
        "副詞" | "連体詞" | "接続詞" | "感動詞" => POS_CLASS_CONTENT,
        _ => POS_CLASS_OTHER,
    }
}

fn parse_connection_matrix(text: &str) -> Result<(u32, Vec<i16>), String> {
    let mut lines = text.lines();
    let header = lines
        .next()
        .ok_or_else(|| "empty connection_single_column.txt".to_string())?;
    let pos_size: u32 = header
        .trim()
        .parse()
        .map_err(|_| format!("invalid pos_size header: {}", header))?;
    let expected = (pos_size as usize) * (pos_size as usize);
    let mut matrix = Vec::with_capacity(expected);
    for line in lines {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: i32 = trimmed
            .parse()
            .map_err(|_| format!("invalid connection cost '{}'", trimmed))?;
        matrix.push(val.clamp(i16::MIN as i32, i16::MAX as i32) as i16);
    }
    if matrix.len() != expected {
        return Err(format!(
            "connection matrix size mismatch: got {}, expected {}",
            matrix.len(),
            expected
        ));
    }
    Ok((pos_size, matrix))
}

fn parse_mozc_dictionary(text: &str, pos_size: u32, out: &mut Vec<RawJaEntry>) {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = trimmed.split('\t');
        let (Some(reading), Some(lid_s), Some(rid_s), Some(cost_s), Some(surface)) =
            (cols.next(), cols.next(), cols.next(), cols.next(), cols.next())
        else {
            continue;
        };
        let (Ok(lid), Ok(rid), Ok(cost_i32)) = (
            lid_s.parse::<u32>(),
            rid_s.parse::<u32>(),
            cost_s.parse::<i32>(),
        ) else {
            continue;
        };
        if lid >= pos_size || rid >= pos_size || reading.is_empty() || surface.is_empty() {
            continue;
        }
        out.push(RawJaEntry {
            reading: reading.to_string(),
            lid: lid as u16,
            rid: rid as u16,
            cost: cost_i32.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
            surface: surface.to_string(),
        });
    }
}

fn ensure_baseline_punctuation(pos: &SpecialPosIds, out: &mut Vec<RawJaEntry>) {
    let required = [
        ("。", pos.punct_period, pos.punct_period, 1200, "。"),
        ("、", pos.punct_comma, pos.punct_comma, 1200, "、"),
        ("？", pos.punct_period, pos.punct_period, 1200, "？"),
        ("！", pos.punct_period, pos.punct_period, 1200, "！"),
        ("「", pos.punct_open, pos.punct_open, 1400, "「"),
        ("」", pos.punct_close, pos.punct_close, 1400, "」"),
        ("・", pos.punct_comma, pos.punct_comma, 2200, "・"),
        ("ー", pos.noun_general, pos.noun_general, 3000, "ー"),
    ];
    for (r, lid, rid, cost, s) in required {
        if !out.iter().any(|e| e.reading == r && e.surface == s) {
            out.push(RawJaEntry {
                reading: r.to_string(),
                lid,
                rid,
                cost,
                surface: s.to_string(),
            });
        }
    }
}

fn parse_kana_typos(text: &str, out: &mut Vec<RawJaCorrection>) {
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 2 {
            continue;
        }
        let wrong = cols[0].trim();
        let right = cols[1].trim();
        let surface = cols.get(2).map(|s| s.trim()).unwrap_or("");
        let reason = cols.get(3).map(|s| s.trim()).unwrap_or("");
        if wrong.is_empty() || right.is_empty() || wrong == right || reason.is_empty() {
            continue;
        }
        out.push(RawJaCorrection {
            wrong_reading: wrong.to_string(),
            right_reading: right.to_string(),
            surface: surface.to_string(),
            reason: reason.to_string(),
            flags: JA_CORR_FLAG_STRONG,
        });
    }
}

fn parse_mozc_reading_corrections(text: &str, out: &mut Vec<RawJaCorrection>) {
    let mut existing: HashSet<(String, String)> = out
        .iter()
        .map(|c| (c.wrong_reading.clone(), c.surface.clone()))
        .collect();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut cols = trimmed.split('\t');
        let (Some(word), Some(err_r), Some(corr_r)) = (cols.next(), cols.next(), cols.next())
        else {
            continue;
        };
        let w = word.trim();
        let e = err_r.trim();
        let c = corr_r.trim();
        if w.is_empty() || e.is_empty() || c.is_empty() || e == c {
            continue;
        }
        let key = (e.to_string(), w.to_string());
        if existing.contains(&key) {
            continue;
        }
        existing.insert(key);
        out.push(RawJaCorrection {
            wrong_reading: e.to_string(),
            right_reading: c.to_string(),
            surface: w.to_string(),
            reason: format!("読み訂正: {} → {}", e, c),
            flags: 0,
        });
    }
}

fn is_valid_scowl_token(w: &str) -> bool {
    if !w.is_ascii() || w.is_empty() || w.len() > 24 {
        return false;
    }
    if w.len() == 1 {
        return w == "a" || w == "I";
    }
    if w.ends_with("'s") || w.ends_with('\'') || w.starts_with('\'') || w.starts_with('-') || w.ends_with('-') {
        return false;
    }
    let mut alpha_count = 0usize;
    for b in w.bytes() {
        if b.is_ascii_alphabetic() {
            alpha_count += 1;
        } else if b != b'\'' && b != b'-' {
            return false;
        }
    }
    if alpha_count < 2 {
        return false;
    }
    let lower = w.to_ascii_lowercase();
    !is_roman_numeral_noise(&lower)
}

fn is_roman_numeral_noise(lower: &str) -> bool {
    matches!(
        lower,
        "ii" | "iii" | "iv" | "vi" | "vii" | "viii" | "ix" | "xi" | "xii" | "xiii" | "xiv" | "xv"
            | "xvi" | "xvii" | "xviii" | "xix" | "xx"
    )
}

pub fn build_en_lexicon(
    en_35: &[String],
    en_50: &[String],
    en_60: &[String],
    dev_glossary_txt: &str,
) -> Vec<RawEnEntry> {
    let mut map: HashMap<String, RawEnEntry> = HashMap::with_capacity(64_000);

    let mut insert_scowl = |words: &[String], cost: i16, extra_flags: u8, min_len: usize| {
        for raw in words {
            let w = raw.trim();
            if w.len() < min_len || !is_valid_scowl_token(w) {
                continue;
            }
            let lower = w.to_ascii_lowercase();
            let is_proper = w.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false);
            let flags = extra_flags | if is_proper { EN_FLAG_PROPER_CASED } else { 0 };

            match map.get_mut(&lower) {
                None => {
                    map.insert(
                        lower.clone(),
                        RawEnEntry {
                            key: lower,
                            surface: w.to_string(),
                            base_cost: cost,
                            flags,
                        },
                    );
                }
                Some(existing) => {
                    if cost < existing.base_cost {
                        existing.base_cost = cost;
                        existing.flags |= extra_flags;
                    }
                    // Prefer lowercase generic form when both lowercase and capitalized exist in SCOWL
                    if !is_proper && existing.surface != lower {
                        existing.surface = lower.clone();
                        existing.flags &= !EN_FLAG_PROPER_CASED;
                    }
                }
            }
        }
    };

    insert_scowl(en_35, 3600, EN_FLAG_COMMON_TIER35, 1);
    insert_scowl(en_50, 4900, 0, 3);
    insert_scowl(en_60, 6100, 0, 3);

    for line in dev_glossary_txt.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split('\t').collect();
        if cols.len() < 4 {
            continue;
        }
        let key = cols[0].trim().to_ascii_lowercase();
        let canonical = cols[1].trim();
        let flag_tag = cols[3].trim();
        if key.is_empty() || canonical.is_empty() {
            continue;
        }
        let mut flags = EN_FLAG_DEV_GLOSSARY;
        let cost = match flag_tag {
            "proper" => {
                flags |= EN_FLAG_PROPER_CASED;
                2500
            }
            "code" => {
                flags |= EN_FLAG_CODE_TOKEN;
                2550
            }
            "upper" => {
                flags |= EN_FLAG_PROPER_CASED;
                2500
            }
            "upper_only" => {
                flags |= EN_FLAG_PROPER_CASED | EN_FLAG_UPPER_ONLY;
                2500
            }
            _ => {
                flags |= EN_FLAG_COMMON_TIER35;
                2700
            }
        };
        map.insert(
            key.clone(),
            RawEnEntry {
                key,
                surface: canonical.to_string(),
                base_cost: cost,
                flags,
            },
        );
    }

    let mut entries: Vec<RawEnEntry> = map.into_values().collect();
    entries.sort_by(|a, b| a.key.as_bytes().cmp(b.key.as_bytes()));
    entries
}

pub fn build_dict_from_parts(
    pos_size: u32,
    special_pos: SpecialPosIds,
    pos_classes: &[u8],
    conn_matrix: &[i16],
    ja_entries_raw: Vec<RawJaEntry>,
    mut ja_corrections_raw: Vec<RawJaCorrection>,
    mut en_entries_raw: Vec<RawEnEntry>,
) -> Result<(Vec<u8>, BuildStats), String> {
    if conn_matrix.len() != (pos_size as usize) * (pos_size as usize) {
        return Err("conn_matrix length does not match pos_size^2".to_string());
    }
    if pos_classes.len() != pos_size as usize {
        return Err("pos_classes length does not match pos_size".to_string());
    }

    let mut pool = StringPool::new();

    // Group JA entries by reading (BTreeMap keeps readings sorted by UTF-8 byte order!)
    let mut grouped_ja: BTreeMap<String, Vec<RawJaEntry>> = BTreeMap::new();
    for entry in ja_entries_raw {
        grouped_ja
            .entry(entry.reading.clone())
            .or_default()
            .push(entry);
    }

    let mut ja_readings_bytes = Vec::with_capacity(grouped_ja.len() * JA_READING_REC_SIZE);
    let mut ja_entries_bytes = Vec::with_capacity(grouped_ja.len() * 2 * JA_ENTRY_REC_SIZE);
    let mut ja_entry_count = 0usize;

    for (reading, mut list) in grouped_ja {
        list.sort_by_key(|e| e.cost);
        // Deduplicate identical (surface, lid, rid) keeping lowest cost
        let mut seen: HashSet<(String, u16, u16)> = HashSet::with_capacity(list.len());
        list.retain(|e| seen.insert((e.surface.clone(), e.lid, e.rid)));

        let (key_off, key_len) = pool.intern(&reading);
        let entry_off = ja_entry_count as u32;
        let count = list.len().min(u16::MAX as usize);

        let mut rrec = [0u8; JA_READING_REC_SIZE];
        write_u32(&mut rrec, 0, key_off);
        write_u16(&mut rrec, 4, key_len);
        write_u32(&mut rrec, 6, entry_off);
        write_u16(&mut rrec, 10, count as u16);
        ja_readings_bytes.extend_from_slice(&rrec);

        for e in list.into_iter().take(count) {
            let (surf_off, surf_len) = pool.intern(&e.surface);
            let mut erec = [0u8; JA_ENTRY_REC_SIZE];
            write_u16(&mut erec, 0, e.lid);
            write_u16(&mut erec, 2, e.rid);
            write_i16(&mut erec, 4, e.cost);
            write_u32(&mut erec, 6, surf_off);
            write_u16(&mut erec, 10, surf_len);
            ja_entries_bytes.extend_from_slice(&erec);
            ja_entry_count += 1;
        }
    }

    // Sort JA corrections by wrong_reading UTF-8 bytes
    ja_corrections_raw.sort_by(|a, b| {
        a.wrong_reading
            .as_bytes()
            .cmp(b.wrong_reading.as_bytes())
            .then_with(|| b.flags.cmp(&a.flags))
    });
    let mut ja_corr_bytes = Vec::with_capacity(ja_corrections_raw.len() * JA_CORR_REC_SIZE);
    for c in &ja_corrections_raw {
        let (w_off, w_len) = pool.intern(&c.wrong_reading);
        let (r_off, r_len) = pool.intern(&c.right_reading);
        let (s_off, s_len) = pool.intern(&c.surface);
        let (n_off, n_len) = pool.intern(&c.reason);
        let mut rec = [0u8; JA_CORR_REC_SIZE];
        write_u32(&mut rec, 0, w_off);
        write_u16(&mut rec, 4, w_len);
        write_u32(&mut rec, 6, r_off);
        write_u16(&mut rec, 10, r_len);
        write_u32(&mut rec, 12, s_off);
        write_u16(&mut rec, 16, s_len);
        write_u32(&mut rec, 18, n_off);
        write_u16(&mut rec, 22, n_len);
        write_u16(&mut rec, 24, c.flags);
        ja_corr_bytes.extend_from_slice(&rec);
    }

    // Sort EN entries by lowercase ASCII bytes
    en_entries_raw.sort_by(|a, b| a.key.as_bytes().cmp(b.key.as_bytes()));
    en_entries_raw.dedup_by(|a, b| a.key == b.key);

    let mut en_bytes = Vec::with_capacity(en_entries_raw.len() * EN_ENTRY_REC_SIZE);
    let mut sym_pairs: Vec<(u64, u32)> = Vec::with_capacity(en_entries_raw.len() * 6);

    for (idx, e) in en_entries_raw.iter().enumerate() {
        let (k_off, k_len) = pool.intern(&e.key);
        let (s_off, s_len) = pool.intern(&e.surface);
        let mut rec = [0u8; EN_ENTRY_REC_SIZE];
        write_u32(&mut rec, 0, k_off);
        write_u16(&mut rec, 4, k_len);
        write_u32(&mut rec, 6, s_off);
        write_u16(&mut rec, 10, s_len);
        write_i16(&mut rec, 12, e.base_cost);
        rec[14] = e.flags;
        en_bytes.extend_from_slice(&rec);

        if e.key.len() >= 4 && (e.flags & EN_FLAG_UPPER_ONLY) == 0 {
            let kb = e.key.as_bytes();
            let mut del_buf = Vec::with_capacity(kb.len());
            let mut seen_hashes = Vec::with_capacity(kb.len());
            for skip in 0..kb.len() {
                del_buf.clear();
                del_buf.extend_from_slice(&kb[..skip]);
                del_buf.extend_from_slice(&kb[skip + 1..]);
                let h = fnv1a64(&del_buf);
                if !seen_hashes.contains(&h) {
                    seen_hashes.push(h);
                    sym_pairs.push((h, idx as u32));
                }
            }
        }
    }

    sym_pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let mut sym_bytes = Vec::with_capacity(sym_pairs.len() * SYMSPELL_REC_SIZE);
    for (h, idx) in &sym_pairs {
        let mut rec = [0u8; SYMSPELL_REC_SIZE];
        crate::format::write_u64(&mut rec, 0, *h);
        write_u32(&mut rec, 8, *idx);
        sym_bytes.extend_from_slice(&rec);
    }

    // Assemble contiguous binary image
    let conn_byte_len = conn_matrix.len() * 2;
    let mut out = Vec::with_capacity(
        HEADER_SIZE
            + conn_byte_len
            + pos_classes.len()
            + ja_readings_bytes.len()
            + ja_entries_bytes.len()
            + ja_corr_bytes.len()
            + en_bytes.len()
            + sym_bytes.len()
            + pool.buf.len()
            + 64,
    );
    out.resize(HEADER_SIZE, 0);

    let align8 = |buf: &mut Vec<u8>| {
        while (buf.len() & 7) != 0 {
            buf.push(0);
        }
    };

    align8(&mut out);
    let conn_off = out.len() as u64;
    for &c in conn_matrix {
        out.extend_from_slice(&c.to_le_bytes());
    }

    align8(&mut out);
    let pos_cls_off = out.len() as u64;
    out.extend_from_slice(pos_classes);

    align8(&mut out);
    let ja_read_off = out.len() as u64;
    let ja_read_count = (ja_readings_bytes.len() / JA_READING_REC_SIZE) as u64;
    out.extend_from_slice(&ja_readings_bytes);

    align8(&mut out);
    let ja_ent_off = out.len() as u64;
    out.extend_from_slice(&ja_entries_bytes);

    align8(&mut out);
    let ja_corr_off = out.len() as u64;
    out.extend_from_slice(&ja_corr_bytes);

    align8(&mut out);
    let en_off = out.len() as u64;
    out.extend_from_slice(&en_bytes);

    align8(&mut out);
    let sym_off = out.len() as u64;
    out.extend_from_slice(&sym_bytes);

    align8(&mut out);
    let pool_off = out.len() as u64;
    let pool_len = pool.buf.len() as u64;
    out.extend_from_slice(&pool.buf);

    let header = DictHeader {
        pos_size,
        pos_bos_eos: special_pos.bos_eos,
        pos_noun_sahen: special_pos.noun_sahen,
        pos_noun_general: special_pos.noun_general,
        pos_noun_proper: special_pos.noun_proper,
        pos_noun_number: special_pos.noun_number,
        pos_punct_open: special_pos.punct_open,
        pos_punct_close: special_pos.punct_close,
        pos_punct_period: special_pos.punct_period,
        pos_punct_comma: special_pos.punct_comma,
        conn_matrix: SectionDesc {
            offset: conn_off,
            count: conn_matrix.len() as u64,
        },
        pos_is_content: SectionDesc {
            offset: pos_cls_off,
            count: pos_classes.len() as u64,
        },
        ja_readings: SectionDesc {
            offset: ja_read_off,
            count: ja_read_count,
        },
        ja_entries: SectionDesc {
            offset: ja_ent_off,
            count: ja_entry_count as u64,
        },
        ja_corrections: SectionDesc {
            offset: ja_corr_off,
            count: ja_corrections_raw.len() as u64,
        },
        en_entries: SectionDesc {
            offset: en_off,
            count: en_entries_raw.len() as u64,
        },
        symspell_index: SectionDesc {
            offset: sym_off,
            count: sym_pairs.len() as u64,
        },
        string_pool: SectionDesc {
            offset: pool_off,
            count: pool_len,
        },
    };
    out[0..HEADER_SIZE].copy_from_slice(&header.encode());

    let stats = BuildStats {
        pos_size,
        ja_readings: ja_read_count as usize,
        ja_entries: ja_entry_count,
        ja_corrections: ja_corrections_raw.len(),
        en_entries: en_entries_raw.len(),
        symspell_pairs: sym_pairs.len(),
        total_bytes: out.len(),
        elapsed_ms: 0,
    };
    Ok((out, stats))
}

/// Builds a compact self-contained dictionary for unit tests across crates.
pub fn build_mini_test_dict() -> Vec<u8> {
    // POS IDs 0..10:
    // 0: BOS/EOS
    // 1: 名詞,一般
    // 2: 名詞,サ変接続
    // 3: 名詞,固有名詞
    // 4: 名詞,数
    // 5: 名詞,接尾 (助数詞等)
    // 6: 助詞
    // 7: 動詞,自立
    // 8: 動詞,サ変・スル
    // 9: 助動詞/接尾
    // 10: 記号,括弧開
    // 11: 記号,括弧閉
    // 12: 記号,句点
    // 13: 記号,読点
    let pos_size = 14u32;
    let pos_classes = vec![
        POS_CLASS_OTHER,      // 0: BOS/EOS
        POS_CLASS_CONTENT,    // 1: 名詞,一般
        POS_CLASS_CONTENT,    // 2: 名詞,サ変接続
        POS_CLASS_CONTENT,    // 3: 名詞,固有名詞
        POS_CLASS_CONTENT,    // 4: 名詞,数
        POS_CLASS_COUNTER,    // 5: 名詞,接尾 (助数詞)
        POS_CLASS_PARTICLE,   // 6: 助詞
        POS_CLASS_CONTENT,    // 7: 動詞,自立
        POS_CLASS_SAHEN_SURU, // 8: 動詞,サ変・スル
        POS_CLASS_OTHER,      // 9: 助動詞/接尾
        POS_CLASS_OTHER,      // 10: 記号,括弧開
        POS_CLASS_OTHER,      // 11: 記号,括弧閉
        POS_CLASS_OTHER,      // 12: 記号,句点
        POS_CLASS_OTHER,      // 13: 記号,読点
    ];
    let special = SpecialPosIds {
        bos_eos: 0,
        noun_general: 1,
        noun_sahen: 2,
        noun_proper: 3,
        noun_number: 4,
        punct_open: 10,
        punct_close: 11,
        punct_period: 12,
        punct_comma: 13,
    };

    let mut conn = vec![2200i16; (pos_size * pos_size) as usize];
    let mut set_conn = |l: u16, r: u16, cost: i16| {
        conn[(l as usize) * (pos_size as usize) + (r as usize)] = cost;
    };
    for p in 0..pos_size as u16 {
        set_conn(0, p, 400);
        set_conn(p, 0, 400);
    }
    // Noun / Proper / Sahen -> Particle
    for l in [1, 2, 3, 4, 5] {
        set_conn(l, 6, 150);
    }
    // Particle -> Noun / Verb / Proper
    for r in [1, 2, 3, 4, 7] {
        set_conn(6, r, 250);
    }
    // Number -> Counter suffix
    set_conn(4, 5, 100);
    // Sahen / Proper -> Suru verb
    set_conn(2, 8, 120);
    set_conn(3, 8, 250);
    // Verb -> Aux / Suffix
    set_conn(7, 9, 150);
    set_conn(8, 9, 150);
    // Anything -> Punct close / period / comma
    for l in 1..10 {
        set_conn(l, 11, 200);
        set_conn(l, 12, 150);
        set_conn(l, 13, 150);
    }
    set_conn(10, 3, 150);
    set_conn(11, 6, 150);

    let ja_items: &[(&str, u16, u16, i16, &str)] = &[
        ("きょう", 1, 1, 2500, "今日"),
        ("は", 6, 6, 1800, "は"),
        ("が", 6, 6, 1800, "が"),
        ("を", 6, 6, 1800, "を"),
        ("に", 6, 6, 1900, "に"),
        ("で", 6, 6, 1900, "で"),
        ("の", 6, 6, 1700, "の"),
        ("と", 6, 6, 1900, "と"),
        ("けんさく", 2, 2, 2400, "検索"),
        ("かくにん", 2, 2, 2400, "確認"),
        ("さくせい", 2, 2, 2400, "作成"),
        ("おうとう", 2, 2, 2500, "応答"),
        ("きどう", 2, 2, 2500, "起動"),
        ("へんかん", 2, 2, 2400, "変換"),
        ("へんかん", 2, 2, 3400, "返還"),
        ("にほんご", 1, 1, 2300, "日本語"),
        ("もんだい", 1, 1, 2400, "問題"),
        ("ほんとう", 1, 1, 2400, "本当"),
        ("かんたん", 1, 1, 2400, "簡単"),
        ("これ", 1, 1, 2200, "これ"),
        ("それ", 1, 1, 2200, "それ"),
        ("こ", 5, 5, 4200, "個"),
        ("れ", 9, 9, 4500, "れ"),
        ("ねこ", 1, 1, 2600, "猫"),
        ("かいもの", 2, 2, 2500, "買い物"),
        ("かい", 5, 5, 4200, "回"),
        ("もの", 1, 1, 3200, "もの"),
        ("ほん", 1, 1, 2600, "本"),
        ("まっちゃ", 1, 1, 2700, "抹茶"),
        ("あめ", 1, 1, 2600, "雨"),
        ("ふっ", 7, 7, 2600, "降っ"),
        ("て", 9, 9, 1800, "て"),
        ("い", 9, 9, 2000, "い"),
        ("ます", 9, 9, 1800, "ます"),
        ("あした", 1, 1, 2500, "明日"),
        ("かいぎ", 1, 1, 2500, "会議"),
        ("しりょう", 1, 1, 2500, "資料"),
        ("し", 8, 8, 1900, "し"),
        ("た", 9, 9, 1700, "た"),
        ("する", 8, 8, 1900, "する"),
        ("つかう", 7, 7, 2500, "使う"),
        ("かく", 7, 7, 2600, "書く"),
        ("まけた", 7, 7, 2400, "負けた"),
        ("くろ", 1, 1, 2600, "黒"),
        ("しんかんせん", 1, 1, 2400, "新幹線"),
        ("かんけい", 1, 1, 2400, "関係"),
        ("げんき", 1, 1, 2400, "元気"),
        ("どんどん", 1, 1, 2500, "どんどん"),
        ("よろしく", 1, 1, 2200, "よろしく"),
        ("ありがとう", 1, 1, 2200, "ありがとう"),
        ("けん", 5, 5, 2500, "件"),
        ("ふんいき", 1, 1, 2500, "雰囲気"),
        ("しみゅれーしょん", 1, 1, 2400, "シミュレーション"),
        ("すこし", 1, 1, 2500, "少し"),
        ("ずつ", 9, 9, 2400, "ずつ"),
        ("。", 12, 12, 1200, "。"),
        ("、", 13, 13, 1200, "、"),
        ("？", 12, 12, 1200, "？"),
        ("！", 12, 12, 1200, "！"),
        ("「", 10, 10, 1400, "「"),
        ("」", 11, 11, 1400, "」"),
    ];

    let ja_entries = ja_items
        .iter()
        .map(|(r, lid, rid, cost, s)| RawJaEntry {
            reading: (*r).to_string(),
            lid: *lid,
            rid: *rid,
            cost: *cost,
            surface: (*s).to_string(),
        })
        .collect();

    let ja_corrections = vec![
        RawJaCorrection {
            wrong_reading: "ふいんき".to_string(),
            right_reading: "ふんいき".to_string(),
            surface: "雰囲気".to_string(),
            reason: "誤読補正: ふいんき → 雰囲気".to_string(),
            flags: JA_CORR_FLAG_STRONG,
        },
        RawJaCorrection {
            wrong_reading: "しゅみれーしょん".to_string(),
            right_reading: "しみゅれーしょん".to_string(),
            surface: "シミュレーション".to_string(),
            reason: "誤読補正: シュミレーション → シミュレーション".to_string(),
            flags: JA_CORR_FLAG_STRONG,
        },
        RawJaCorrection {
            wrong_reading: "すこしづつ".to_string(),
            right_reading: "すこしずつ".to_string(),
            surface: "少しずつ".to_string(),
            reason: "表記補正: づつ → ずつ".to_string(),
            flags: JA_CORR_FLAG_STRONG,
        },
    ];

    let dev_glossary = "\
github\tGitHub\t1\tproper
react\tReact\t1\tproper
hooks\thooks\t1\tword
docker\tDocker\t1\tproper
config\tconfig\t1\tword
review\treview\t1\tword
typescript\tTypeScript\t1\tproper
git\tgit\t1\tcode
commit\tcommit\t1\tword
pr\tPR\t1\tupper_only
";
    let scowl35 = vec![
        "hello".to_string(),
        "world".to_string(),
        "make".to_string(),
        "install".to_string(),
    ];
    let en_entries = build_en_lexicon(&scowl35, &[], &[], dev_glossary);

    build_dict_from_parts(
        pos_size,
        special,
        &pos_classes,
        &conn,
        ja_entries,
        ja_corrections,
        en_entries,
    )
    .expect("mini test dict build")
    .0
}
