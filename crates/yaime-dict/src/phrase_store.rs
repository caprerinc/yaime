use std::collections::{HashMap, VecDeque};
use std::fmt::Write as FmtWrite;
use std::fs;
use std::path::Path;
use std::process;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::user_store::atomic_write;

pub const MAX_PENDING_HASHES: usize = 30_000;
pub const MAX_PROMOTED_PHRASES: usize = 3_000;
pub const PROMOTION_MIN_GAP_SECS: u64 = 600;
pub const HALF_LIFE_DAYS: f64 = 30.0;
pub const SUPPRESS_DURATION_SECS: u64 = 14 * 86_400;
pub const MAX_EFFECTIVE_COUNT: u32 = 20;
pub const MIN_SURFACE_CHARS: usize = 4;
pub const MAX_SURFACE_CHARS: usize = 24;
pub const MIN_READING_KANA: usize = 6;
pub const MAX_READING_KANA: usize = 40;
pub const MIN_SAVED_KANA: usize = 3;
pub const MAX_PREV_CONTEXTS_PER_PHRASE: usize = 24;
pub const MAX_PREV_CONTEXT_CHARS: usize = 8;
pub const MAX_PREFIX_SCAN_MATCHES: usize = 64;
pub const MAX_PREFIX_SCAN_TOTAL: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
struct PendingEntry {
    first_ts: u64,
    last_ts: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhraseRecord {
    pub reading: String,
    pub surface: String,
    pub count: u32,
    pub first_ts: u64,
    pub last_ts: u64,
    pub prev_context_hashes: Vec<(u64, u32)>,
    pub bos_count: u32,
    pub consecutive_ignores: u8,
    pub suppressed_until: u64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct PhraseHit {
    pub reading: String,
    pub surface: String,
    pub typed_kana: usize,
    pub total_kana: usize,
    pub score: f64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PhraseRowSummary {
    pub reading: String,
    pub surface: String,
    pub count: u32,
    pub last_ts: u64,
    pub suppressed_until: u64,
}

#[derive(Debug, Clone, Default)]
pub struct PhraseStoreDirtySnapshot {
    pub salt: u64,
    pub promoted: Option<Vec<PhraseRecord>>,
    pub pending: Option<Vec<(u64, u64, u64)>>,
}

fn now_unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn default_salt() -> u64 {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9E37_79B9_7F4A_7C15);
    let pid = u64::from(process::id());
    let local_addr = (&nanos as *const u64) as usize as u64;
    let mixed = splitmix64(nanos ^ (pid.rotate_left(17)) ^ local_addr.rotate_left(7));
    if mixed == 0 {
        0xD1B5_4A32_D192_ED03
    } else {
        mixed
    }
}

fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

pub fn keyed_hash64(salt: u64, reading: &str, surface: &str) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64 ^ salt;
    let prime = 0x0000_0100_0000_01B3u64;
    for &b in reading.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(prime);
    }
    h ^= 0xFF;
    h = h.wrapping_mul(prime);
    for &b in surface.as_bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(prime);
    }
    splitmix64(h)
}

pub fn keyed_context_hash64(salt: u64, ctx_suffix: &str) -> u64 {
    keyed_hash64(salt ^ 0x517C_C1B7_2722_0A95, "ctx", ctx_suffix)
}

fn has_japanese_char(c: char) -> bool {
    let cp = c as u32;
    (0x3041..=0x3096).contains(&cp)
        || (0x30A1..=0x30FA).contains(&cp)
        || (0x4E00..=0x9FFF).contains(&cp)
        || (0x3400..=0x4DBF).contains(&cp)
}

pub fn is_allowed_ja_surface_char(c: char) -> bool {
    has_japanese_char(c) || matches!(c, '々' | '〆' | 'ー' | '、' | '。' | '・')
}

fn is_kanji_numeral(c: char) -> bool {
    matches!(
        c,
        '〇' | '零'
            | '一'
            | '二'
            | '三'
            | '四'
            | '五'
            | '六'
            | '七'
            | '八'
            | '九'
            | '十'
            | '百'
            | '千'
            | '万'
            | '億'
            | '兆'
    )
}

pub fn has_long_kanji_numeral_run(s: &str) -> bool {
    let mut run = 0usize;
    for c in s.chars() {
        if is_kanji_numeral(c) {
            run += 1;
            if run >= 3 {
                return true;
            }
        } else {
            run = 0;
        }
    }
    false
}

pub fn is_clean_ja_reading(reading: &str) -> bool {
    let len = reading.chars().count();
    (MIN_READING_KANA..=MAX_READING_KANA).contains(&len)
        && reading
            .chars()
            .all(|c| ('\u{3041}'..='\u{3096}').contains(&c) || c == 'ー')
}

pub fn is_clean_ja_surface(surface: &str) -> bool {
    let len = surface.chars().count();
    if !(MIN_SURFACE_CHARS..=MAX_SURFACE_CHARS).contains(&len) {
        return false;
    }
    let mut saw_ja = false;
    for c in surface.chars() {
        if !is_allowed_ja_surface_char(c) {
            return false;
        }
        if has_japanese_char(c) {
            saw_ja = true;
        }
    }
    saw_ja && !has_long_kanji_numeral_run(surface)
}

pub fn sanitize_phrase_context(raw: &str) -> String {
    let mut rev_clean: Vec<char> = Vec::with_capacity(MAX_PREV_CONTEXT_CHARS);
    for c in raw.trim().chars().rev() {
        if !is_allowed_ja_surface_char(c) {
            break;
        }
        rev_clean.push(c);
        if rev_clean.len() >= MAX_PREV_CONTEXT_CHARS {
            break;
        }
    }
    let cleaned: String = rev_clean.into_iter().rev().collect();
    if has_long_kanji_numeral_run(&cleaned) {
        String::new()
    } else {
        cleaned
    }
}

fn context_suffix_hashes(salt: u64, raw: &str) -> Vec<u64> {
    let cleaned = sanitize_phrase_context(raw);
    if cleaned.is_empty() {
        return Vec::new();
    }
    let chars: Vec<char> = cleaned.chars().collect();
    let n = chars.len();
    if n < 2 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(4);
    let mut push_slice = |slice: &[char]| {
        let s: String = slice.iter().collect();
        let h = keyed_context_hash64(salt, &s);
        if !out.contains(&h) {
            out.push(h);
        }
    };
    if n == 2 {
        push_slice(&chars);
        return out;
    }
    for &len in &[3usize, 5, 8] {
        if n >= len {
            push_slice(&chars[n - len..]);
        }
    }
    if matches!(n, 4 | 6 | 7) {
        push_slice(&chars);
    }
    out
}

pub struct PhraseStore {
    salt: u64,
    pending: HashMap<u64, PendingEntry>,
    pending_order: VecDeque<u64>,
    promoted: Vec<PhraseRecord>,
    dirty_promoted: bool,
    dirty_pending: bool,
}

impl Default for PhraseStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PhraseStore {
    pub fn new() -> Self {
        Self::with_salt(default_salt())
    }

    pub fn with_salt(salt: u64) -> Self {
        let safe_salt = if salt == 0 { 0xD1B5_4A32_D192_ED03 } else { salt };
        Self {
            salt: safe_salt,
            pending: HashMap::new(),
            pending_order: VecDeque::new(),
            promoted: Vec::new(),
            dirty_promoted: false,
            dirty_pending: false,
        }
    }

    /// Read-only load from `dir`; never creates files when none exist yet.
    pub fn load_from_dir(dir: &Path) -> Self {
        let mut store = Self::new();
        let mut salt_from_pending = false;
        let pending_path = dir.join("phrases_pending.tsv");
        if pending_path.is_file() {
            if let Ok(text) = fs::read_to_string(&pending_path) {
                salt_from_pending = store.parse_pending(&text);
            }
        }
        let phrases_path = dir.join("phrases.tsv");
        if phrases_path.is_file() {
            if let Ok(text) = fs::read_to_string(&phrases_path) {
                store.parse_promoted(&text, !salt_from_pending);
            }
        }
        store.dirty_promoted = false;
        store.dirty_pending = false;
        store
    }

    fn parse_pending(&mut self, text: &str) -> bool {
        self.pending.clear();
        self.pending_order.clear();
        let mut parsed_salt = false;
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(hex_salt) = trimmed.strip_prefix("# salt=") {
                if let Ok(s) = u64::from_str_radix(hex_salt.trim(), 16) {
                    if s != 0 {
                        self.salt = s;
                        parsed_salt = true;
                    }
                }
                continue;
            }
            if trimmed.starts_with('#') {
                continue;
            }
            let mut cols = trimmed.split('\t');
            if let (Some(h_s), Some(f_s), Some(l_s)) = (cols.next(), cols.next(), cols.next()) {
                if let (Ok(h), Ok(first_ts), Ok(last_ts)) = (
                    u64::from_str_radix(h_s.trim(), 16),
                    f_s.trim().parse::<u64>(),
                    l_s.trim().parse::<u64>(),
                ) {
                    if let std::collections::hash_map::Entry::Vacant(e) = self.pending.entry(h) {
                        e.insert(PendingEntry { first_ts, last_ts });
                        self.pending_order.push_back(h);
                    }
                }
            }
        }
        while self.pending_order.len() > MAX_PENDING_HASHES {
            if let Some(old_h) = self.pending_order.pop_front() {
                self.pending.remove(&old_h);
            }
        }
        parsed_salt
    }

    fn parse_promoted(&mut self, text: &str, adopt_salt: bool) {
        self.promoted.clear();
        for line in text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(hex_salt) = trimmed.strip_prefix("# YAIME phrases v2 salt=") {
                if adopt_salt {
                    if let Ok(s) = u64::from_str_radix(hex_salt.trim(), 16) {
                        if s != 0 {
                            self.salt = s;
                        }
                    }
                }
                continue;
            }
            if trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('\t').collect();
            if cols.len() < 8 {
                continue;
            }
            let reading = cols[0].trim();
            let surface = cols[1].trim();
            if !is_clean_ja_reading(reading) || !is_clean_ja_surface(surface) {
                continue;
            }
            let Ok(count) = cols[2].trim().parse::<u32>() else {
                continue;
            };
            let Ok(first_ts) = cols[3].trim().parse::<u64>() else {
                continue;
            };
            let Ok(last_ts) = cols[4].trim().parse::<u64>() else {
                continue;
            };
            let Ok(bos_count) = cols[5].trim().parse::<u32>() else {
                continue;
            };
            let Ok(consecutive_ignores) = cols[6].trim().parse::<u8>() else {
                continue;
            };
            let Ok(suppressed_until) = cols[7].trim().parse::<u64>() else {
                continue;
            };
            let mut prev_context_hashes = Vec::new();
            if let Some(raw_ctxs) = cols.get(8) {
                for item in raw_ctxs.split(',').filter(|s| !s.is_empty()) {
                    if let Some((hash_s, cnt_s)) = item.rsplit_once(':') {
                        let hs = hash_s.trim();
                        if hs.len() == 16 && hs.bytes().all(|b| b.is_ascii_hexdigit()) {
                            if let (Ok(h), Ok(cnt)) =
                                (u64::from_str_radix(hs, 16), cnt_s.trim().parse::<u32>())
                            {
                                prev_context_hashes.push((h, cnt.max(1)));
                            }
                        }
                    }
                }
                prev_context_hashes.truncate(MAX_PREV_CONTEXTS_PER_PHRASE);
            }
            self.promoted.push(PhraseRecord {
                reading: reading.to_string(),
                surface: surface.to_string(),
                count,
                first_ts,
                last_ts,
                prev_context_hashes,
                bos_count,
                consecutive_ignores,
                suppressed_until,
            });
        }
        self.sort_promoted();
        if self.promoted.len() > MAX_PROMOTED_PHRASES {
            self.prune_promoted_if_needed(now_unix_secs());
        }
    }

    fn sort_promoted(&mut self) {
        self.promoted.sort_by(|a, b| {
            a.reading
                .cmp(&b.reading)
                .then_with(|| a.surface.cmp(&b.surface))
        });
    }

    pub fn decayed_score(count: u32, last_ts: u64, now_ts: u64) -> f64 {
        let eff_count = count.min(MAX_EFFECTIVE_COUNT) as f64;
        let age_days = now_ts.saturating_sub(last_ts) as f64 / 86_400.0;
        eff_count * 0.5_f64.powf(age_days / HALF_LIFE_DAYS)
    }

    fn update_record_context(
        salt: u64,
        rec: &mut PhraseRecord,
        prev_context: Option<&str>,
        is_bos: bool,
    ) {
        if is_bos {
            rec.bos_count = rec.bos_count.saturating_add(1);
        }
        let Some(raw_ctx) = prev_context else {
            return;
        };
        let hashes = context_suffix_hashes(salt, raw_ctx);
        if hashes.is_empty() {
            return;
        }
        for h in hashes {
            if let Some((_, cnt)) = rec.prev_context_hashes.iter_mut().find(|(ch, _)| *ch == h) {
                *cnt = cnt.saturating_add(1);
            } else {
                rec.prev_context_hashes.push((h, 1));
            }
        }
        rec.prev_context_hashes.sort_by_key(|a| std::cmp::Reverse(a.1));
        rec.prev_context_hashes.truncate(MAX_PREV_CONTEXTS_PER_PHRASE);
    }

    fn prune_promoted_if_needed(&mut self, now_ts: u64) {
        if self.promoted.len() <= MAX_PROMOTED_PHRASES {
            return;
        }
        let mut scored: Vec<(f64, u64, PhraseRecord)> = self
            .promoted
            .drain(..)
            .map(|r| (Self::decayed_score(r.count, r.last_ts, now_ts), r.last_ts, r))
            .collect();
        scored.sort_by(|a, b| {
            b.0.partial_cmp(&a.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| b.1.cmp(&a.1))
        });
        scored.truncate(MAX_PROMOTED_PHRASES);
        self.promoted = scored.into_iter().map(|(_, _, r)| r).collect();
        self.sort_promoted();
    }

    fn find_promoted_index(&self, reading: &str, surface: &str) -> Option<usize> {
        self.promoted
            .binary_search_by(|r| {
                r.reading
                    .as_str()
                    .cmp(reading)
                    .then_with(|| r.surface.as_str().cmp(surface))
            })
            .ok()
    }

    pub fn record_chunk_at(
        &mut self,
        reading: &str,
        surface: &str,
        prev_context: Option<&str>,
        is_bos: bool,
        now_ts: u64,
    ) -> bool {
        if !is_clean_ja_reading(reading) || !is_clean_ja_surface(surface) {
            return false;
        }

        if let Some(idx) = self.find_promoted_index(reading, surface) {
            let salt = self.salt;
            let rec = &mut self.promoted[idx];
            rec.count = rec.count.saturating_add(1);
            rec.last_ts = rec.last_ts.max(now_ts);
            rec.consecutive_ignores = 0;
            rec.suppressed_until = 0;
            Self::update_record_context(salt, rec, prev_context, is_bos);
            self.dirty_promoted = true;
            return true;
        }

        let h = keyed_hash64(self.salt, reading, surface);
        if let Some(entry) = self.pending.get_mut(&h) {
            if now_ts.saturating_sub(entry.first_ts) >= PROMOTION_MIN_GAP_SECS {
                let first_ts = entry.first_ts;
                self.pending.remove(&h);
                self.pending_order.retain(|&x| x != h);
                let mut rec = PhraseRecord {
                    reading: reading.to_string(),
                    surface: surface.to_string(),
                    count: 2,
                    first_ts,
                    last_ts: now_ts,
                    prev_context_hashes: Vec::new(),
                    bos_count: 0,
                    consecutive_ignores: 0,
                    suppressed_until: 0,
                };
                Self::update_record_context(self.salt, &mut rec, prev_context, is_bos);
                let pos = self.promoted.partition_point(|r| {
                    r.reading
                        .as_str()
                        .cmp(reading)
                        .then_with(|| r.surface.as_str().cmp(surface))
                        == std::cmp::Ordering::Less
                });
                self.promoted.insert(pos, rec);
                self.prune_promoted_if_needed(now_ts);
                self.dirty_promoted = true;
                self.dirty_pending = true;
                return true;
            } else {
                entry.last_ts = entry.last_ts.max(now_ts);
                self.dirty_pending = true;
                return true;
            }
        }

        self.pending.insert(
            h,
            PendingEntry {
                first_ts: now_ts,
                last_ts: now_ts,
            },
        );
        self.pending_order.push_back(h);
        while self.pending_order.len() > MAX_PENDING_HASHES {
            if let Some(evict_h) = self.pending_order.pop_front() {
                self.pending.remove(&evict_h);
            }
        }
        self.dirty_pending = true;
        true
    }

    #[allow(clippy::too_many_arguments)]
    pub fn lookup_prefix_at(
        &self,
        prefix_reading: &str,
        compatible_next: &[String],
        real_left_ctx: Option<&str>,
        is_bos: bool,
        after_particle: bool,
        session_backoff: bool,
        now_ts: u64,
    ) -> Option<PhraseHit> {
        let prefix_chars = prefix_reading.chars().count();
        if prefix_chars < 2 {
            return None;
        }
        let ctx_hashes: Vec<u64> = real_left_ctx
            .map(|s| context_suffix_hashes(self.salt, s))
            .unwrap_or_default();

        let start = self
            .promoted
            .partition_point(|r| r.reading.as_str() < prefix_reading);

        let mut sum_eff = 0.0f64;
        let mut best: Option<(&PhraseRecord, f64, u32)> = None;
        let mut second_eff: Option<f64> = None;
        let mut matched_records = 0usize;
        let mut scanned_records = 0usize;

        for rec in &self.promoted[start..] {
            if !rec.reading.starts_with(prefix_reading) {
                break;
            }
            scanned_records += 1;
            if scanned_records > MAX_PREFIX_SCAN_TOTAL {
                return None;
            }
            if rec.suppressed_until > now_ts || rec.count < 2 {
                continue;
            }
            if !compatible_next.is_empty() {
                let rest = &rec.reading[prefix_reading.len()..];
                if !compatible_next.iter().any(|p| rest.starts_with(p.as_str())) {
                    continue;
                }
            }
            let base = Self::decayed_score(rec.count, rec.last_ts, now_ts);
            if base < 1.5 {
                continue;
            }
            matched_records += 1;
            if matched_records > MAX_PREFIX_SCAN_MATCHES {
                return None;
            }

            let ctx_hits = if ctx_hashes.is_empty() {
                0
            } else {
                rec.prev_context_hashes
                    .iter()
                    .filter(|(h, _)| ctx_hashes.contains(h))
                    .map(|(_, cnt)| *cnt)
                    .max()
                    .unwrap_or(0)
            };

            let mut eff = base;
            if ctx_hits > 0 {
                eff *= 2.0;
            }
            if is_bos && rec.bos_count > 0 {
                eff *= 1.5;
            }
            sum_eff += eff;

            let is_better = match best {
                None => true,
                Some((b_rec, b_eff, _)) => {
                    eff > b_eff
                        || ((eff - b_eff).abs() < 1e-12
                            && (rec.last_ts > b_rec.last_ts
                                || (rec.last_ts == b_rec.last_ts && rec.surface < b_rec.surface)))
                }
            };
            if is_better {
                if let Some((_, prev_best_eff, _)) = best {
                    second_eff = Some(second_eff.map_or(prev_best_eff, |s| s.max(prev_best_eff)));
                }
                best = Some((rec, eff, ctx_hits));
            } else {
                second_eff = Some(second_eff.map_or(eff, |s| s.max(eff)));
            }
        }

        let (top_rec, top_eff, top_ctx_hits) = best?;
        if prefix_chars == 2 && top_ctx_hits < 3 {
            return None;
        }
        if (session_backoff || after_particle) && top_rec.count < 4 {
            return None;
        }
        let total_kana = top_rec.reading.chars().count();
        if total_kana < MIN_READING_KANA
            || total_kana.saturating_sub(prefix_chars) < MIN_SAVED_KANA
        {
            return None;
        }
        if sum_eff <= 0.0 {
            return None;
        }
        let min_share = if after_particle { 0.75 } else { 0.60 };
        if (top_eff / sum_eff) < min_share {
            return None;
        }
        if let Some(s2) = second_eff {
            if top_eff < 1.5 * s2 {
                return None;
            }
        }

        Some(PhraseHit {
            reading: top_rec.reading.clone(),
            surface: top_rec.surface.clone(),
            typed_kana: prefix_chars,
            total_kana,
            score: top_eff,
        })
    }

    pub fn is_record_suppressed(&self, reading: &str, surface: &str, now_ts: u64) -> bool {
        let Some(idx) = self.find_promoted_index(reading, surface) else {
            return true;
        };
        let rec = &self.promoted[idx];
        rec.suppressed_until > now_ts || rec.count < 2
    }

    pub fn note_accepted(&mut self, reading: &str, surface: &str, now_ts: u64) -> bool {
        let Some(idx) = self.find_promoted_index(reading, surface) else {
            return false;
        };
        let rec = &mut self.promoted[idx];
        rec.count = rec.count.saturating_add(1);
        rec.last_ts = rec.last_ts.max(now_ts);
        rec.consecutive_ignores = 0;
        rec.suppressed_until = 0;
        self.dirty_promoted = true;
        true
    }

    pub fn note_ignored(&mut self, reading: &str, surface: &str, now_ts: u64) -> bool {
        let Some(idx) = self.find_promoted_index(reading, surface) else {
            return false;
        };
        let rec = &mut self.promoted[idx];
        rec.consecutive_ignores = rec.consecutive_ignores.saturating_add(1);
        if rec.consecutive_ignores >= 3 {
            rec.suppressed_until = now_ts.saturating_add(SUPPRESS_DURATION_SECS);
            rec.consecutive_ignores = 0;
        }
        self.dirty_promoted = true;
        true
    }

    pub fn list_rows(&self) -> Vec<PhraseRowSummary> {
        let mut rows: Vec<PhraseRowSummary> = self
            .promoted
            .iter()
            .map(|r| PhraseRowSummary {
                reading: r.reading.clone(),
                surface: r.surface.clone(),
                count: r.count,
                last_ts: r.last_ts,
                suppressed_until: r.suppressed_until,
            })
            .collect();
        rows.sort_by(|a, b| {
            b.last_ts
                .cmp(&a.last_ts)
                .then_with(|| b.count.cmp(&a.count))
                .then_with(|| a.reading.cmp(&b.reading))
        });
        rows
    }

    pub fn remove(&mut self, reading: &str, surface: &str) -> bool {
        let Some(idx) = self.find_promoted_index(reading, surface) else {
            return false;
        };
        self.promoted.remove(idx);
        self.dirty_promoted = true;
        let h = keyed_hash64(self.salt, reading, surface);
        if self.pending.remove(&h).is_some() {
            self.pending_order.retain(|&x| x != h);
            self.dirty_pending = true;
        }
        true
    }

    pub fn clear_in_memory(&mut self) {
        self.promoted.clear();
        self.pending.clear();
        self.pending_order.clear();
        self.salt = default_salt();
        self.dirty_promoted = false;
        self.dirty_pending = false;
    }

    pub fn remove_files(dir: &Path) -> std::io::Result<()> {
        for name in ["phrases.tsv", "phrases_pending.tsv"] {
            let path = dir.join(name);
            if path.exists() {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    pub fn clear(&mut self, dir: Option<&Path>) -> std::io::Result<()> {
        self.clear_in_memory();
        if let Some(d) = dir {
            Self::remove_files(d)?;
        }
        Ok(())
    }

    pub fn is_dirty(&self) -> bool {
        self.dirty_promoted || self.dirty_pending
    }

    pub fn is_promoted_dirty(&self) -> bool {
        self.dirty_promoted
    }

    pub fn is_pending_dirty(&self) -> bool {
        self.dirty_pending
    }

    pub fn mark_dirty(&mut self, promoted: bool, pending: bool) {
        if promoted {
            self.dirty_promoted = true;
        }
        if pending {
            self.dirty_pending = true;
        }
    }

    pub fn promoted_len(&self) -> usize {
        self.promoted.len()
    }

    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    pub fn take_dirty_snapshot(&mut self) -> Option<PhraseStoreDirtySnapshot> {
        if !self.dirty_promoted && !self.dirty_pending {
            return None;
        }
        let promoted = if self.dirty_promoted {
            self.dirty_promoted = false;
            Some(self.promoted.clone())
        } else {
            None
        };
        let pending = if self.dirty_pending {
            self.dirty_pending = false;
            Some(
                self.pending
                    .iter()
                    .map(|(&h, e)| (h, e.first_ts, e.last_ts))
                    .collect(),
            )
        } else {
            None
        };
        Some(PhraseStoreDirtySnapshot {
            salt: self.salt,
            promoted,
            pending,
        })
    }

    pub fn encode_snapshot_bytes(
        snap: &PhraseStoreDirtySnapshot,
    ) -> (Option<Vec<u8>>, Option<Vec<u8>>) {
        let phrases_bytes = snap.promoted.as_ref().map(|rows| {
            let mut buf = String::with_capacity(rows.len() * 72 + 48);
            let _ = writeln!(buf, "# YAIME phrases v2 salt={:016x}", snap.salt);
            for r in rows {
                let _ = write!(
                    buf,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t",
                    r.reading,
                    r.surface,
                    r.count,
                    r.first_ts,
                    r.last_ts,
                    r.bos_count,
                    r.consecutive_ignores,
                    r.suppressed_until
                );
                for (i, (h, cnt)) in r.prev_context_hashes.iter().enumerate() {
                    if i > 0 {
                        buf.push(',');
                    }
                    let _ = write!(buf, "{:016x}:{}", h, cnt);
                }
                buf.push('\n');
            }
            buf.into_bytes()
        });

        let pending_bytes = snap.pending.as_ref().map(|entries| {
            let mut sorted = entries.clone();
            sorted.sort_unstable_by_key(|&(h, first_ts, _)| (first_ts, h));
            let mut buf = String::with_capacity(sorted.len() * 40 + 32);
            let _ = writeln!(buf, "# salt={:016x}", snap.salt);
            for (h, first_ts, last_ts) in sorted {
                let _ = writeln!(buf, "{:016x}\t{}\t{}", h, first_ts, last_ts);
            }
            buf.into_bytes()
        });

        (phrases_bytes, pending_bytes)
    }

    pub fn write_snapshot(dir: &Path, snap: &PhraseStoreDirtySnapshot) -> std::io::Result<()> {
        let (phrases_bytes, pending_bytes) = Self::encode_snapshot_bytes(snap);
        if let Some(ref bytes) = phrases_bytes {
            atomic_write(&dir.join("phrases.tsv"), bytes)?;
        }
        if let Some(ref bytes) = pending_bytes {
            atomic_write(&dir.join("phrases_pending.tsv"), bytes)?;
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn seed_promoted_for_bench(
        &mut self,
        reading: &str,
        surface: &str,
        count: u32,
        now_ts: u64,
    ) {
        if !is_clean_ja_reading(reading) || !is_clean_ja_surface(surface) {
            return;
        }
        if let Some(idx) = self.find_promoted_index(reading, surface) {
            self.promoted[idx].count = self.promoted[idx].count.max(count);
            self.promoted[idx].last_ts = self.promoted[idx].last_ts.max(now_ts);
            self.dirty_promoted = true;
            return;
        }
        self.promoted.push(PhraseRecord {
            reading: reading.to_string(),
            surface: surface.to_string(),
            count: count.max(2),
            first_ts: now_ts.saturating_sub(PROMOTION_MIN_GAP_SECS + 60),
            last_ts: now_ts,
            prev_context_hashes: Vec::new(),
            bos_count: 1,
            consecutive_ignores: 0,
            suppressed_until: 0,
        });
        self.sort_promoted();
        self.dirty_promoted = true;
    }

    #[doc(hidden)]
    pub fn seed_pending_for_bench(&mut self, count: usize, now_ts: u64) {
        let target = count.min(MAX_PENDING_HASHES);
        let mut i = 0u64;
        while self.pending.len() < target {
            i += 1;
            let h = splitmix64(self.salt ^ i.wrapping_mul(0x9E37_79B9_7F4A_7C15));
            if let std::collections::hash_map::Entry::Vacant(e) = self.pending.entry(h) {
                e.insert(PendingEntry {
                    first_ts: now_ts,
                    last_ts: now_ts,
                });
                self.pending_order.push_back(h);
            }
        }
        if target > 0 {
            self.dirty_pending = true;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::env;

    #[test]
    fn test_t8_promotion_rules_and_no_plaintext_in_pending() {
        let mut store = PhraseStore::with_salt(0x1234_5678_9ABC_DEF0);
        let t0 = 1_760_000_000u64;
        let reading = "おせわになっております";
        let surface = "お世話になっております";

        // 1st commit -> hashed pending only, zero promoted
        assert!(store.record_chunk_at(reading, surface, None, true, t0));
        assert_eq!(store.promoted_len(), 0);
        assert_eq!(store.pending_len(), 1);
        assert!(store
            .lookup_prefix_at("おせわ", &[], None, true, false, false, t0)
            .is_none());

        // Pending snapshot must contain ZERO plaintext
        let snap1 = store.take_dirty_snapshot().expect("pending dirty");
        let (phrases1, pending1) = PhraseStore::encode_snapshot_bytes(&snap1);
        assert!(phrases1.is_none());
        let pending_txt = String::from_utf8(pending1.expect("pending bytes")).unwrap();
        assert!(!pending_txt.contains("お世話"));
        assert!(!pending_txt.contains("おせわ"));

        // 2nd commit < 10 minutes -> still not promoted
        assert!(store.record_chunk_at(reading, surface, None, true, t0 + 599));
        assert_eq!(store.promoted_len(), 0);

        // Repeat commit >= 10 minutes after first_ts -> promoted!
        assert!(store.record_chunk_at(reading, surface, Some("株式会社より"), true, t0 + 600));
        assert_eq!(store.promoted_len(), 1);
        assert_eq!(store.pending_len(), 0);

        let hit = store
            .lookup_prefix_at("おせわ", &[], None, true, false, false, t0 + 605)
            .expect("promoted phrase hit");
        assert_eq!(hit.surface, surface);
        assert_eq!(hit.typed_kana, 3);
        assert_eq!(hit.total_kana, 11);
    }

    #[test]
    fn test_t10_filter_rejects_ascii_digits_urls_and_symbols() {
        let mut store = PhraseStore::with_salt(42);
        let t0 = 1_760_000_000u64;
        let bad_cases = [
            ("ぎっとはぶです", "GitHub です"),
            ("でんわばんごう", "09012345678"),
            ("きんがくです", "１０００円です"),
            ("めーるです", "test@example.com"),
            ("ぱすです", "/usr/local/bin"),
            ("ゆーあーるえる", "https://example"),
            ("えーぴーあいです", "ＡＰＩキーです"),
            ("ぱすわーどです", "パスワードはａｂｃ"),
            ("でんわばんごうに", "〇九〇一二三四五六七八"),
            ("りょうかいです", "了解です!!"),
            ("やまだとうきょう", "山田＠東京です"),
            ("しゃないゆーあーる", "ｈｔｔｐｓ：／／社内"),
            ("さんぜんまんえん", "金額は三千万円です"),
            ("かくにんちゅう", "(確認中)です#重要"),
            ("はんかくかなです", "ﾊﾝｶｸｶﾅです"),
            ("短すぎ", "短すぎ"),
            ("短", "短い"),
        ];
        for (r, s) in bad_cases {
            assert!(
                !store.record_chunk_at(r, s, None, false, t0),
                "should reject ({}, {})",
                r,
                s
            );
            assert!(
                !store.record_chunk_at(r, s, None, false, t0 + 700),
                "should reject 2nd ({}, {})",
                r,
                s
            );
        }
        assert_eq!(store.pending_len(), 0);
        assert_eq!(store.promoted_len(), 0);

        // Allowed clean Japanese (including punctuation & small non-3-run kanji like 一応)
        assert!(store.record_chunk_at("いちおうかくにん", "一応確認します", None, false, t0));
        assert!(store.record_chunk_at(
            "いちおうかくにん",
            "一応確認します",
            None,
            false,
            t0 + 700
        ));
        assert_eq!(store.promoted_len(), 1);
    }

    #[test]
    fn test_t10_property_zero_plaintext_context_and_strict_schema() {
        let mut store = PhraseStore::with_salt(0xDEAD_BEEF_CAFE_BABEu64);
        let t0 = 1_760_000_000u64;
        let readings = [
            "おせわになっております",
            "よろしくおねがいします",
            "あしたかいぎしりょう",
            "ほんじつのかいぎです",
            "かくにんいたしました",
        ];
        let alphabet: Vec<char> = concat!(
            "あいうえおかけきくこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをん",
            "アイウエオカキクケコ株式会社会議確認資料本日",
            "abcXYZ01289０１２ＡＢＣ＠：／!#()ﾊﾝｶｸ",
            "一二三四五九〇十百千万円",
            "、。・々〆ー"
        )
        .chars()
        .collect();

        let mut rng = 0x1357_9BDF_2468_ACE0u64;
        for step in 0..240usize {
            rng = splitmix64(rng.wrapping_add(step as u64 + 1));
            let r = readings[step % readings.len()];
            let len = 4 + ((rng as usize) % 10);
            let mut s = String::new();
            let mut ctx = String::new();
            for j in 0..len {
                let idx = (splitmix64(rng ^ (j as u64)) as usize) % alphabet.len();
                s.push(alphabet[idx]);
            }
            if step % 3 == 0 {
                // Deliberately include realistic clean JA surfaces mixed in
                s = match step % 2 {
                    0 => "お世話になっております。".to_string(),
                    _ => "会議資料を確認します".to_string(),
                };
            }
            for j in 0..10 {
                let idx = (splitmix64(rng.wrapping_mul(31) ^ (j as u64)) as usize) % alphabet.len();
                ctx.push(alphabet[idx]);
            }
            let ctx_arg = if step % 4 == 0 {
                Some("佐藤花子様の診断結果、")
            } else {
                Some(ctx.as_str())
            };
            store.record_chunk_at(r, &s, ctx_arg, step % 2 == 0, t0);
            store.record_chunk_at(r, &s, ctx_arg, step % 2 == 0, t0 + 700);
        }

        let snap = store.take_dirty_snapshot().expect("snapshot");
        let (phrases_b, pending_b) = PhraseStore::encode_snapshot_bytes(&snap);
        if let Some(pb) = phrases_b {
            let txt = String::from_utf8(pb).unwrap();
            assert!(!txt.contains("佐藤"));
            assert!(!txt.contains("花子"));
            assert!(!txt.contains("診断"));
            for line in txt.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
                let cols: Vec<&str> = line.split('\t').collect();
                assert_eq!(cols.len(), 9);
                assert!(is_clean_ja_reading(cols[0]));
                assert!(is_clean_ja_surface(cols[1]));
                for c in cols[2..=7].iter() {
                    assert!(c.chars().all(|ch| ch.is_ascii_digit()));
                }
                if !cols[8].is_empty() {
                    for pair in cols[8].split(',') {
                        let (h, cnt) = pair.split_once(':').expect("hash:count");
                        assert_eq!(h.len(), 16);
                        assert!(h.bytes().all(|b| b.is_ascii_hexdigit()));
                        assert!(cnt.chars().all(|ch| ch.is_ascii_digit()));
                    }
                }
            }
        }
        if let Some(pen_b) = pending_b {
            assert!(pen_b.iter().all(|b| b.is_ascii()));
        }
    }

    #[test]
    fn test_t11_competing_prefixes_silence_and_context_disambiguation() {
        assert_eq!(sanitize_phrase_context("本日の朝会："), "");

        let mut store = PhraseStore::with_salt(99);
        let t0 = 1_760_000_000u64;

        // Equal competing pair with shared prefix "おつかれさま"
        for (surf, ctx, step) in [
            ("お疲れ様です", "朝会、", 0),
            ("お疲れ様でした", "退勤、", 1),
        ] {
            let r = if step == 0 {
                "おつかれさまです"
            } else {
                "おつかれさまでした"
            };
            store.record_chunk_at(r, surf, Some(ctx), false, t0);
            store.record_chunk_at(r, surf, Some(ctx), false, t0 + 700);
        }

        // Without context, equal tie -> must stay silent
        assert!(store
            .lookup_prefix_at("おつかれ", &[], None, false, false, false, t0 + 710)
            .is_none());

        // With matching left context ("朝会、") -> 2x boost gives >= 2/3 share and > 1.5x margin -> hits!
        let hit = store
            .lookup_prefix_at(
                "おつかれ",
                &[],
                Some("本日の朝会、"),
                false,
                false,
                false,
                t0 + 710,
            )
            .expect("context disambiguates competing prefix");
        assert_eq!(hit.surface, "お疲れ様です");

        // 2-kana relaxation requires >= 3 context hits, so with 1 hit it must stay None
        assert!(store
            .lookup_prefix_at(
                "おつ",
                &[],
                Some("本日の朝会、"),
                false,
                false,
                false,
                t0 + 710
            )
            .is_none());
        store.record_chunk_at("おつかれさまです", "お疲れ様です", Some("朝会、"), false, t0 + 720);
        store.record_chunk_at("おつかれさまです", "お疲れ様です", Some("朝会、"), false, t0 + 730);
        let hit2 = store
            .lookup_prefix_at(
                "おつ",
                &[],
                Some("本日の朝会、"),
                false,
                false,
                false,
                t0 + 735,
            )
            .expect("2-kana allowed after 3 real context matches");
        assert_eq!(hit2.surface, "お疲れ様です");
    }

    #[test]
    fn test_t12_60_day_decay_drops_count_two() {
        let mut store = PhraseStore::with_salt(7);
        let t0 = 1_760_000_000u64;
        store.record_chunk_at("よろしくおねがいします", "よろしくお願いします", None, true, t0);
        store.record_chunk_at(
            "よろしくおねがいします",
            "よろしくお願いします",
            None,
            true,
            t0 + 700,
        );
        assert!(store
            .lookup_prefix_at("よろし", &[], None, true, false, false, t0 + 705)
            .is_some());
        // 60 days later: count 2 decays to 0.5 < 1.5 -> must disappear
        let t60d = t0 + 700 + 60 * 86_400;
        assert!(store
            .lookup_prefix_at("よろし", &[], None, true, false, false, t60d)
            .is_none());
    }

    #[test]
    fn test_t17_three_ignores_suppress_14_days() {
        let mut store = PhraseStore::with_salt(11);
        let t0 = 1_760_000_000u64;
        let r = "かくにんいたしました";
        let s = "確認いたしました";
        store.record_chunk_at(r, s, None, false, t0);
        store.record_chunk_at(r, s, None, false, t0 + 700);
        assert!(store
            .lookup_prefix_at("かくに", &[], None, false, false, false, t0 + 710)
            .is_some());

        store.note_ignored(r, s, t0 + 720);
        store.note_ignored(r, s, t0 + 730);
        assert!(store
            .lookup_prefix_at("かくに", &[], None, false, false, false, t0 + 735)
            .is_some());
        store.note_ignored(r, s, t0 + 740);
        assert!(store
            .lookup_prefix_at("かくに", &[], None, false, false, false, t0 + 745)
            .is_none());
        // After 14 days it becomes eligible again (note count=2 also decays over 14d to 2 * 0.5^(14/30) ~ 1.447 < 1.5, so boost count=3 to isolate expiry)
        let mut store2 = PhraseStore::with_salt(12);
        store2.record_chunk_at(r, s, None, false, t0);
        store2.record_chunk_at(r, s, None, false, t0 + 700);
        store2.record_chunk_at(r, s, None, false, t0 + 800);
        for dt in [810, 820, 830] {
            store2.note_ignored(r, s, t0 + dt);
        }
        assert!(store2
            .lookup_prefix_at("かくに", &[], None, false, false, false, t0 + 835)
            .is_none());
        assert!(store2
            .lookup_prefix_at(
                "かくに",
                &[],
                None,
                false,
                false,
                false,
                t0 + 830 + SUPPRESS_DURATION_SECS
            )
            .is_some());
    }

    #[test]
    fn test_t15_t18_persistence_perms_and_clear() {
        let tmp = env::temp_dir().join(format!("yaime_phrase_store_test_{}", process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        // Empty load must NOT create files on disk (I6)
        let empty = PhraseStore::load_from_dir(&tmp);
        assert!(!tmp.join("phrases.tsv").exists());
        assert!(!tmp.join("phrases_pending.tsv").exists());
        assert!(!empty.is_dirty());

        let mut store = PhraseStore::with_salt(0xCAFE_BABE_1234_5678);
        let t0 = 1_760_000_000u64;
        store.record_chunk_at(
            "おせわになっております",
            "お世話になっております",
            Some("佐藤花子様の診断結果、"),
            true,
            t0,
        );
        store.record_chunk_at(
            "よろしくおねがいします",
            "よろしくお願いします",
            None,
            false,
            t0,
        );
        store.record_chunk_at(
            "おせわになっております",
            "お世話になっております",
            Some("佐藤花子様の診断結果、"),
            true,
            t0 + 700,
        );
        let snap = store.take_dirty_snapshot().expect("dirty snapshot");
        assert!(!store.is_dirty());
        PhraseStore::write_snapshot(&tmp, &snap).expect("write snapshot");

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            for name in ["phrases.tsv", "phrases_pending.tsv"] {
                let mode = fs::metadata(tmp.join(name)).unwrap().permissions().mode() & 0o777;
                assert_eq!(mode, 0o600, "{} permissions should be 0600", name);
            }
        }

        // B-1 & pending: ZERO plaintext context in phrases.tsv and ZERO plaintext in phrases_pending.tsv
        let phrases_disk = fs::read_to_string(tmp.join("phrases.tsv")).unwrap();
        assert!(!phrases_disk.contains("佐藤"));
        assert!(!phrases_disk.contains("花子"));
        assert!(!phrases_disk.contains("診断"));
        let pending_disk = fs::read_to_string(tmp.join("phrases_pending.tsv")).unwrap();
        assert!(!pending_disk.contains("よろしく"));

        let mut reloaded = PhraseStore::load_from_dir(&tmp);
        assert_eq!(reloaded.promoted_len(), 1);
        assert_eq!(reloaded.pending_len(), 1);
        // Salt roundtripped cleanly, so promoting the pending entry at t0+700 succeeds!
        assert!(reloaded.record_chunk_at(
            "よろしくおねがいします",
            "よろしくお願いします",
            None,
            false,
            t0 + 700
        ));
        assert_eq!(reloaded.promoted_len(), 2);

        reloaded.clear(Some(&tmp)).unwrap();
        assert_eq!(reloaded.promoted_len(), 0);
        assert_eq!(reloaded.pending_len(), 0);
        assert!(!tmp.join("phrases.tsv").exists());
        assert!(!tmp.join("phrases_pending.tsv").exists());

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn test_m2_competition_share_includes_exhausted_frequent_phrase_and_l10_cap() {
        // M-2: "お疲れ様です" (count 20) vs "お疲れ様でした" (count 2)
        // Prefix "おつかれさま" leaves only 2 kana on #1 -> must stay silent instead of suggesting #2!
        let mut store = PhraseStore::with_salt(55);
        let t0 = 1_760_000_000u64;
        for i in 0..20 {
            store.record_chunk_at(
                "おつかれさまです",
                "お疲れ様です",
                None,
                false,
                t0 + if i == 0 { 0 } else { 700 + i },
            );
        }
        store.record_chunk_at("おつかれさまでした", "お疲れ様でした", None, false, t0);
        store.record_chunk_at(
            "おつかれさまでした",
            "お疲れ様でした",
            None,
            false,
            t0 + 700,
        );

        assert_eq!(
            store
                .lookup_prefix_at("おつかれさ", &[], None, false, false, false, t0 + 750)
                .map(|h| h.surface)
                .as_deref(),
            Some("お疲れ様です")
        );
        assert!(
            store
                .lookup_prefix_at("おつかれさま", &[], None, false, false, false, t0 + 750)
                .is_none(),
            "low-frequency longer tail must NOT win when higher-frequency phrase only lacks MIN_SAVED_KANA"
        );

        // L-10: cap at MAX_PREFIX_SCAN_MATCHES (64)
        let mut big = PhraseStore::with_salt(77);
        for i in 0..=(MAX_PREFIX_SCAN_MATCHES + 5) {
            let suffix_chars = ['あ', 'い', 'う', 'え', 'お', 'か', 'き', 'く', 'け', 'こ'];
            let reading = format!(
                "おせわになった{}{}",
                suffix_chars[i % 10],
                suffix_chars[(i / 10) % 10]
            );
            let surface = format!(
                "お世話になった番号{}{}",
                suffix_chars[i % 10],
                suffix_chars[(i / 10) % 10]
            );
            big.record_chunk_at(&reading, &surface, None, false, t0);
            big.record_chunk_at(&reading, &surface, None, false, t0 + 700);
        }
        assert!(
            big.lookup_prefix_at("おせわ", &[], None, false, false, false, t0 + 710)
                .is_none(),
            "exceeding MAX_PREFIX_SCAN_MATCHES must return None cleanly"
        );
    }
}
