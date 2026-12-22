use std::collections::HashSet;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::format::{
    damerau_levenshtein_le1, fnv1a64, is_content_pos_class, read_i16, read_u16, read_u32,
    read_u64, DictHeader, EN_ENTRY_REC_SIZE, EN_FLAG_COMMON_TIER35, EN_FLAG_DEV_GLOSSARY,
    EN_FLAG_PROPER_CASED, EN_FLAG_UPPER_ONLY, JA_CORR_FLAG_STRONG, JA_CORR_REC_SIZE,
    JA_ENTRY_REC_SIZE, JA_READING_REC_SIZE, SYMSPELL_REC_SIZE,
};
use crate::overlay::OverlayDict;
use crate::packs::PackBundle;

#[derive(Debug, Clone)]
pub struct JaEntry {
    pub lid: u16,
    pub rid: u16,
    pub cost: i16,
    pub surface: String,
}

#[derive(Debug, Clone)]
pub struct JaCorrection {
    pub wrong_reading: String,
    pub right_reading: String,
    pub surface: String,
    pub reason: String,
    pub is_strong: bool,
}

#[derive(Debug, Clone)]
pub struct EnEntry {
    pub key: String,
    pub surface: String,
    pub base_cost: i16,
    pub flags: u8,
}

impl EnEntry {
    pub fn is_proper_cased(&self) -> bool {
        (self.flags & EN_FLAG_PROPER_CASED) != 0
    }

    pub fn is_dev_glossary(&self) -> bool {
        (self.flags & EN_FLAG_DEV_GLOSSARY) != 0
    }

    pub fn is_common_tier35(&self) -> bool {
        (self.flags & EN_FLAG_COMMON_TIER35) != 0
    }

    pub fn is_upper_only(&self) -> bool {
        (self.flags & EN_FLAG_UPPER_ONLY) != 0
    }
}

enum DictStorage {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl DictStorage {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

struct BaseDict {
    storage: DictStorage,
    header: DictHeader,
    en_buckets: [(usize, usize); 256],
    ja_hira_buckets: [(usize, usize); 96], // U+3040..=U+309F
}

#[derive(Clone)]
pub struct Dictionary {
    base: Arc<BaseDict>,
    pub header: DictHeader,
    base_version: String,
    overlay: Option<Arc<OverlayDict>>,
}

impl Dictionary {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file =
            File::open(path).map_err(|e| format!("failed to open dictionary {:?}: {}", path, e))?;
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| format!("failed to mmap dictionary {:?}: {}", path, e))?;
        Self::from_storage(DictStorage::Mmap(mmap), "bundled".to_string())
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, String> {
        Self::from_storage(DictStorage::Owned(bytes), "bundled".to_string())
    }

    fn from_storage(storage: DictStorage, base_version: String) -> Result<Self, String> {
        let data = storage.as_bytes();
        let header = DictHeader::decode(data)?;
        Self::validate_bounds(data, &header)?;

        let mut base = BaseDict {
            storage,
            header,
            en_buckets: [(0, 0); 256],
            ja_hira_buckets: [(0, 0); 96],
        };
        base.build_bucket_indexes();
        Ok(Self {
            base: Arc::new(base),
            header,
            base_version,
            overlay: None,
        })
    }

    pub fn with_base_version(&self, version: String) -> Self {
        let mut next = self.clone();
        if !version.trim().is_empty() {
            next.base_version = version.trim().to_string();
        }
        next
    }

    pub fn with_overlay(&self, overlay: Option<Arc<OverlayDict>>) -> Self {
        let mut next = self.clone();
        next.overlay = overlay.map(|ov| {
            let fallback = self.header.pos_noun_general;
            let clamped = ov.clamp_pos(
                |pid| {
                    (pid as u32) < self.header.pos_size
                        && matches!(
                            self.pos_class(pid),
                            crate::POS_CLASS_CONTENT | crate::POS_CLASS_SAHEN_SURU
                        )
                },
                fallback,
            );
            Arc::new(clamped)
        });
        next
    }

    pub fn base_ja_min_cost(&self, kana: &str) -> Option<i16> {
        self.base.lookup_ja_exact(kana).into_iter().map(|e| e.cost).min()
    }

    pub fn base_has_en_key(&self, lower: &str) -> bool {
        self.base.lookup_en_exact(lower).is_some()
    }

    pub fn pack_annotation(&self, surface: &str) -> Option<&str> {
        self.overlay.as_deref().and_then(|ov| ov.pack_annotation(surface))
    }

    pub fn with_overlay_and_packs(
        &self,
        overlay: Option<Arc<OverlayDict>>,
        bundle: Option<&PackBundle>,
        enabled_slugs: &[String],
        revoked: &[String],
    ) -> Self {
        let Some(pack_bundle) = bundle else {
            return self.with_overlay(overlay);
        };
        if enabled_slugs.is_empty() {
            return self.with_overlay(overlay);
        }
        let merged = OverlayDict::merge_with_packs(
            overlay.as_deref(),
            pack_bundle,
            enabled_slugs,
            revoked,
            self.header.pos_noun_general,
            |kana| self.base_ja_min_cost(kana),
            |key| self.base_has_en_key(key),
        );
        if merged.version().is_empty() && merged.counts() == (0, 0, 0) {
            self.with_overlay(None)
        } else {
            self.with_overlay(Some(Arc::new(merged)))
        }
    }

    pub fn base_version(&self) -> &str {
        &self.base_version
    }

    pub fn overlay(&self) -> Option<&OverlayDict> {
        self.overlay.as_deref()
    }

    pub fn overlay_arc(&self) -> Option<Arc<OverlayDict>> {
        self.overlay.clone()
    }

    pub fn overlay_version(&self) -> Option<&str> {
        self.overlay.as_ref().map(|o| o.version())
    }

    pub fn overlay_counts(&self) -> (usize, usize, usize) {
        self.overlay.as_ref().map(|o| o.counts()).unwrap_or((0, 0, 0))
    }

    pub fn ja_entry_count(&self) -> u64 {
        self.header.ja_entries.count
    }

    pub fn en_entry_count(&self) -> u64 {
        self.header.en_entries.count
    }

    fn validate_bounds(data: &[u8], h: &DictHeader) -> Result<(), String> {
        let len = data.len();
        let check = |off: u64, count: u64, elem_size: usize, name: &str| -> Result<(), String> {
            let bytes = count
                .checked_mul(elem_size as u64)
                .ok_or_else(|| format!("{} size multiplication overflow", name))?;
            let end = off
                .checked_add(bytes)
                .ok_or_else(|| format!("{} end offset overflow", name))?;
            if usize::try_from(end).map(|e| e > len).unwrap_or(true) {
                return Err(format!("{} out of bounds", name));
            }
            Ok(())
        };

        if h.pos_size == 0 || h.pos_size > 16_384 {
            return Err(format!("invalid pos_size: {}", h.pos_size));
        }
        let pos_sq = (h.pos_size as u64)
            .checked_mul(h.pos_size as u64)
            .ok_or_else(|| "pos_size^2 overflow".to_string())?;
        if h.conn_matrix.count != pos_sq {
            return Err(format!(
                "conn_matrix count mismatch: got {}, expected {}",
                h.conn_matrix.count, pos_sq
            ));
        }
        if h.pos_is_content.count != h.pos_size as u64 {
            return Err(format!(
                "pos_is_content count mismatch: got {}, expected {}",
                h.pos_is_content.count, h.pos_size
            ));
        }
        let pos_lim = h.pos_size as u16;
        for (label, pid) in [
            ("pos_bos_eos", h.pos_bos_eos),
            ("pos_noun_sahen", h.pos_noun_sahen),
            ("pos_noun_general", h.pos_noun_general),
            ("pos_noun_proper", h.pos_noun_proper),
            ("pos_noun_number", h.pos_noun_number),
            ("pos_punct_open", h.pos_punct_open),
            ("pos_punct_close", h.pos_punct_close),
            ("pos_punct_period", h.pos_punct_period),
            ("pos_punct_comma", h.pos_punct_comma),
        ] {
            if pid >= pos_lim {
                return Err(format!("{} ({}) >= pos_size ({})", label, pid, pos_lim));
            }
        }

        check(h.conn_matrix.offset, h.conn_matrix.count, 2, "conn_matrix")?;
        check(
            h.pos_is_content.offset,
            h.pos_is_content.count,
            1,
            "pos_is_content",
        )?;
        check(
            h.ja_readings.offset,
            h.ja_readings.count,
            JA_READING_REC_SIZE,
            "ja_readings",
        )?;
        check(
            h.ja_entries.offset,
            h.ja_entries.count,
            JA_ENTRY_REC_SIZE,
            "ja_entries",
        )?;
        check(
            h.ja_corrections.offset,
            h.ja_corrections.count,
            JA_CORR_REC_SIZE,
            "ja_corrections",
        )?;
        check(
            h.en_entries.offset,
            h.en_entries.count,
            EN_ENTRY_REC_SIZE,
            "en_entries",
        )?;
        check(
            h.symspell_index.offset,
            h.symspell_index.count,
            SYMSPELL_REC_SIZE,
            "symspell_index",
        )?;
        check(h.string_pool.offset, h.string_pool.count, 1, "string_pool")?;

        // Validate the entire string pool as UTF-8 once, then check O(1) slice bounds and
        // UTF-8 char boundaries for every record so corrupt dictionaries fail cleanly at load time.
        let pool_start = h.string_pool.offset as usize;
        let pool_len = h.string_pool.count as usize;
        let pool_str = std::str::from_utf8(&data[pool_start..pool_start + pool_len])
            .map_err(|_| "string_pool contains invalid UTF-8".to_string())?;
        let check_pool_slice = |off: u32, slen: u16, ctx: &str| -> Result<(), String> {
            let start = off as usize;
            let end = start
                .checked_add(slen as usize)
                .ok_or_else(|| format!("{} string slice overflow", ctx))?;
            if end > pool_len {
                return Err(format!("{} string slice out of pool bounds", ctx));
            }
            if !pool_str.is_char_boundary(start) || !pool_str.is_char_boundary(end) {
                return Err(format!("{} string slice splits UTF-8 codepoint", ctx));
            }
            Ok(())
        };

        let ja_read_base = h.ja_readings.offset as usize;
        for i in 0..(h.ja_readings.count as usize) {
            let rec = ja_read_base + i * JA_READING_REC_SIZE;
            check_pool_slice(read_u32(data, rec), read_u16(data, rec + 4), "ja_reading")?;
            let entry_off = read_u32(data, rec + 6) as u64;
            let count = read_u16(data, rec + 10) as u64;
            if entry_off.checked_add(count).map(|e| e > h.ja_entries.count).unwrap_or(true) {
                return Err("ja_reading entry span out of bounds".to_string());
            }
        }

        let ja_ent_base = h.ja_entries.offset as usize;
        for i in 0..(h.ja_entries.count as usize) {
            let rec = ja_ent_base + i * JA_ENTRY_REC_SIZE;
            let lid = read_u16(data, rec);
            let rid = read_u16(data, rec + 2);
            if lid >= pos_lim || rid >= pos_lim {
                return Err("ja_entry POS id >= pos_size".to_string());
            }
            check_pool_slice(read_u32(data, rec + 6), read_u16(data, rec + 10), "ja_entry")?;
        }

        let ja_corr_base = h.ja_corrections.offset as usize;
        for i in 0..(h.ja_corrections.count as usize) {
            let rec = ja_corr_base + i * JA_CORR_REC_SIZE;
            check_pool_slice(read_u32(data, rec), read_u16(data, rec + 4), "ja_corr.wrong")?;
            check_pool_slice(read_u32(data, rec + 6), read_u16(data, rec + 10), "ja_corr.right")?;
            check_pool_slice(read_u32(data, rec + 12), read_u16(data, rec + 16), "ja_corr.surface")?;
            check_pool_slice(read_u32(data, rec + 18), read_u16(data, rec + 22), "ja_corr.reason")?;
        }

        let en_base = h.en_entries.offset as usize;
        for i in 0..(h.en_entries.count as usize) {
            let rec = en_base + i * EN_ENTRY_REC_SIZE;
            check_pool_slice(read_u32(data, rec), read_u16(data, rec + 4), "en_entry.key")?;
            check_pool_slice(read_u32(data, rec + 6), read_u16(data, rec + 10), "en_entry.surface")?;
        }

        let sym_base = h.symspell_index.offset as usize;
        let en_count = h.en_entries.count;
        for i in 0..(h.symspell_index.count as usize) {
            let rec = sym_base + i * SYMSPELL_REC_SIZE;
            let en_idx = read_u32(data, rec + 8) as u64;
            if en_idx >= en_count {
                return Err("symspell_index en_idx out of bounds".to_string());
            }
        }

        Ok(())
    }

    #[inline]
    pub fn connection_cost(&self, left_rid: u16, right_lid: u16) -> i32 {
        self.base.connection_cost(left_rid, right_lid)
    }

    #[inline]
    pub fn pos_class(&self, pos_id: u16) -> u8 {
        self.base.pos_class(pos_id)
    }

    #[inline]
    pub fn is_content_pos(&self, pos_id: u16) -> bool {
        self.base.is_content_pos(pos_id)
    }

    pub fn lookup_ja_exact(&self, kana: &str) -> Vec<JaEntry> {
        let mut out = Vec::new();
        if let Some(ref ov) = self.overlay {
            out.extend(ov.lookup_ja_exact(kana).iter().cloned());
        }
        let base_entries = self.base.lookup_ja_exact(kana);
        if out.is_empty() {
            return base_entries;
        }
        for entry in base_entries {
            if !out
                .iter()
                .any(|e| e.surface == entry.surface && e.lid == entry.lid && e.rid == entry.rid)
            {
                out.push(entry);
            }
        }
        out
    }

    pub fn common_prefix_search_ja(&self, kana: &str, mut f: impl FnMut(usize, &[JaEntry])) {
        self.base.common_prefix_search_ja(kana, &mut f);
        if let Some(ref ov) = self.overlay {
            ov.common_prefix_search_ja(kana, &mut f);
        }
    }

    pub fn lookup_ja_corrections(&self, kana: &str) -> Vec<JaCorrection> {
        let mut out = Vec::new();
        if let Some(ref ov) = self.overlay {
            out.extend(ov.lookup_ja_corrections(kana).iter().cloned());
        }
        let base_corrs = self.base.lookup_ja_corrections(kana);
        if out.is_empty() {
            return base_corrs;
        }
        for c in base_corrs {
            if !out
                .iter()
                .any(|x| x.right_reading == c.right_reading && x.surface == c.surface)
            {
                out.push(c);
            }
        }
        out
    }

    pub fn lookup_ja_correction(&self, kana: &str) -> Option<JaCorrection> {
        self.lookup_ja_corrections(kana)
            .into_iter()
            .find(|c| c.is_strong)
    }

    pub fn common_prefix_search_ja_corrections(
        &self,
        kana: &str,
        mut f: impl FnMut(usize, JaCorrection),
    ) {
        if let Some(ref ov) = self.overlay {
            ov.common_prefix_search_ja_corrections(kana, &mut f);
        }
        self.base.common_prefix_search_ja_corrections(kana, f);
    }

    pub fn lookup_en_exact(&self, lower: &str) -> Option<EnEntry> {
        let base = self.base.lookup_en_exact(lower);
        let ov = self.overlay.as_deref().and_then(|o| o.lookup_en_exact(lower));
        match (ov, base) {
            (Some(ov_e), Some(base_e)) => {
                if ov_e.surface.eq_ignore_ascii_case(&base_e.surface) {
                    Some(ov_e.clone())
                } else {
                    Some(base_e)
                }
            }
            (Some(ov_e), None) => Some(ov_e.clone()),
            (None, Some(base_e)) => Some(base_e),
            (None, None) => None,
        }
    }

    pub fn common_prefix_search_en(&self, lower: &str, mut f: impl FnMut(usize, EnEntry)) {
        self.base.common_prefix_search_en(lower, &mut f);
        if let Some(ref ov) = self.overlay {
            ov.common_prefix_search_en(lower, |len, entry| {
                let allow = match self.base.lookup_en_exact(&entry.key) {
                    Some(base_e) => entry.surface.eq_ignore_ascii_case(&base_e.surface),
                    None => true,
                };
                if allow {
                    f(len, entry);
                }
            });
        }
    }

    /// O(len(query)) SymSpell 1-delete lookup returning exact Damerau-Levenshtein <= 1 matches.
    pub fn symspell_lookup(&self, query_lower: &str, max_results: usize) -> Vec<EnEntry> {
        self.base
            .symspell_lookup(query_lower, max_results, self.overlay.as_deref())
    }
}

impl BaseDict {
    fn build_bucket_indexes(&mut self) {
        let en_n = self.header.en_entries.count as usize;
        for b in 0..=255u8 {
            let lo = self.partition_point_en(0, en_n, |k| k.first().copied().unwrap_or(0) < b);
            let hi = self.partition_point_en(lo, en_n, |k| k.first().copied().unwrap_or(0) <= b);
            self.en_buckets[b as usize] = (lo, hi);
        }

        let ja_n = self.header.ja_readings.count as usize;
        let mut utf8_buf = [0u8; 4];
        for idx in 0..96u32 {
            let ch = char::from_u32(0x3040 + idx).unwrap_or('\u{3040}');
            let ch_bytes = ch.encode_utf8(&mut utf8_buf).as_bytes();
            let lo = self.partition_point_ja(0, ja_n, |k| k < ch_bytes);
            let next_ch = char::from_u32(0x3040 + idx + 1).unwrap_or('\u{30A0}');
            let mut next_buf = [0u8; 4];
            let next_bytes = next_ch.encode_utf8(&mut next_buf).as_bytes();
            let hi = self.partition_point_ja(lo, ja_n, |k| k < next_bytes);
            self.ja_hira_buckets[idx as usize] = (lo, hi);
        }
    }

    #[inline]
    fn pool_str(&self, off: u32, len: u16) -> &str {
        let data = self.storage.as_bytes();
        let start = self.header.string_pool.offset as usize + off as usize;
        let end = start + len as usize;
        std::str::from_utf8(&data[start..end]).unwrap_or("")
    }

    #[inline]
    fn ja_reading_key(&self, idx: usize) -> &[u8] {
        let data = self.storage.as_bytes();
        let rec = self.header.ja_readings.offset as usize + idx * JA_READING_REC_SIZE;
        let off = read_u32(data, rec) as usize;
        let len = read_u16(data, rec + 4) as usize;
        let start = self.header.string_pool.offset as usize + off;
        &data[start..start + len]
    }

    #[inline]
    fn ja_reading_entries_span(&self, idx: usize) -> (usize, usize) {
        let data = self.storage.as_bytes();
        let rec = self.header.ja_readings.offset as usize + idx * JA_READING_REC_SIZE;
        let entry_off = read_u32(data, rec + 6) as usize;
        let count = read_u16(data, rec + 10) as usize;
        (entry_off, count)
    }

    #[inline]
    fn read_ja_entry(&self, idx: usize) -> JaEntry {
        let data = self.storage.as_bytes();
        let rec = self.header.ja_entries.offset as usize + idx * JA_ENTRY_REC_SIZE;
        let lid = read_u16(data, rec);
        let rid = read_u16(data, rec + 2);
        let cost = read_i16(data, rec + 4);
        let surf_off = read_u32(data, rec + 6);
        let surf_len = read_u16(data, rec + 10);
        JaEntry {
            lid,
            rid,
            cost,
            surface: self.pool_str(surf_off, surf_len).to_string(),
        }
    }

    #[inline]
    fn en_entry_key(&self, idx: usize) -> &[u8] {
        let data = self.storage.as_bytes();
        let rec = self.header.en_entries.offset as usize + idx * EN_ENTRY_REC_SIZE;
        let off = read_u32(data, rec) as usize;
        let len = read_u16(data, rec + 4) as usize;
        let start = self.header.string_pool.offset as usize + off;
        &data[start..start + len]
    }

    #[inline]
    fn read_en_entry(&self, idx: usize) -> EnEntry {
        let data = self.storage.as_bytes();
        let rec = self.header.en_entries.offset as usize + idx * EN_ENTRY_REC_SIZE;
        let k_off = read_u32(data, rec);
        let k_len = read_u16(data, rec + 4);
        let s_off = read_u32(data, rec + 6);
        let s_len = read_u16(data, rec + 10);
        let base_cost = read_i16(data, rec + 12);
        let flags = data[rec + 14];
        EnEntry {
            key: self.pool_str(k_off, k_len).to_string(),
            surface: self.pool_str(s_off, s_len).to_string(),
            base_cost,
            flags,
        }
    }

    fn partition_point_ja(&self, mut lo: usize, mut hi: usize, pred: impl Fn(&[u8]) -> bool) -> usize {
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(self.ja_reading_key(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    fn partition_point_en(&self, mut lo: usize, mut hi: usize, pred: impl Fn(&[u8]) -> bool) -> usize {
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if pred(self.en_entry_key(mid)) {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        lo
    }

    #[inline]
    fn connection_cost(&self, left_rid: u16, right_lid: u16) -> i32 {
        let pos_size = self.header.pos_size as usize;
        if (left_rid as usize) >= pos_size || (right_lid as usize) >= pos_size {
            return 4000;
        }
        let data = self.storage.as_bytes();
        let idx = (left_rid as usize) * pos_size + (right_lid as usize);
        let off = self.header.conn_matrix.offset as usize + idx * 2;
        read_i16(data, off) as i32
    }

    #[inline]
    fn pos_class(&self, pos_id: u16) -> u8 {
        if (pos_id as u64) >= self.header.pos_is_content.count {
            return 0;
        }
        let data = self.storage.as_bytes();
        data[self.header.pos_is_content.offset as usize + pos_id as usize]
    }

    #[inline]
    fn is_content_pos(&self, pos_id: u16) -> bool {
        is_content_pos_class(self.pos_class(pos_id))
    }

    fn lookup_ja_exact(&self, kana: &str) -> Vec<JaEntry> {
        let kb = kana.as_bytes();
        if kb.is_empty() {
            return Vec::new();
        }
        let (lo0, hi0) = self.ja_initial_range(kana);
        let idx = self.partition_point_ja(lo0, hi0, |k| k < kb);
        if idx < hi0 && self.ja_reading_key(idx) == kb {
            let (entry_off, count) = self.ja_reading_entries_span(idx);
            let mut out = Vec::with_capacity(count);
            for j in 0..count {
                out.push(self.read_ja_entry(entry_off + j));
            }
            return out;
        }
        Vec::new()
    }

    fn common_prefix_search_ja(&self, kana: &str, mut f: impl FnMut(usize, &[JaEntry])) {
        if kana.is_empty() {
            return;
        }
        let kb = kana.as_bytes();
        let (mut lo, mut hi) = self.ja_initial_range(kana);
        if lo >= hi {
            return;
        }
        let mut entries_buf = Vec::new();
        for (byte_idx, _) in kana.char_indices().skip(1).chain(std::iter::once((kana.len(), '\0'))) {
            let prefix = &kb[..byte_idx];
            lo = self.partition_point_ja(lo, hi, |k| k < prefix);
            if lo >= hi {
                break;
            }
            if self.ja_reading_key(lo) == prefix {
                let (entry_off, count) = self.ja_reading_entries_span(lo);
                entries_buf.clear();
                entries_buf.reserve(count);
                for j in 0..count {
                    entries_buf.push(self.read_ja_entry(entry_off + j));
                }
                f(byte_idx, &entries_buf);
            }
            // Narrow hi to entries that still start with `prefix`
            hi = self.partition_point_ja(lo, hi, |k| k.starts_with(prefix));
            if lo >= hi {
                break;
            }
        }
    }

    fn ja_initial_range(&self, kana: &str) -> (usize, usize) {
        if let Some(first) = kana.chars().next() {
            let u = first as u32;
            if (0x3040..=0x309F).contains(&u) {
                return self.ja_hira_buckets[(u - 0x3040) as usize];
            }
        }
        (0, self.header.ja_readings.count as usize)
    }

    fn lookup_ja_corrections(&self, kana: &str) -> Vec<JaCorrection> {
        let kb = kana.as_bytes();
        let n = self.header.ja_corrections.count as usize;
        if kb.is_empty() || n == 0 {
            return Vec::new();
        }
        let data = self.storage.as_bytes();
        let base = self.header.ja_corrections.offset as usize;
        let get_wrong = |idx: usize| -> &[u8] {
            let rec = base + idx * JA_CORR_REC_SIZE;
            let off = read_u32(data, rec) as usize;
            let len = read_u16(data, rec + 4) as usize;
            let start = self.header.string_pool.offset as usize + off;
            &data[start..start + len]
        };

        let mut lo = 0usize;
        let mut hi = n;
        while lo < hi {
            let mid = lo + (hi - lo) / 2;
            if get_wrong(mid) < kb {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }

        let mut out = Vec::new();
        while lo < n && get_wrong(lo) == kb {
            let rec = base + lo * JA_CORR_REC_SIZE;
            let w_off = read_u32(data, rec);
            let w_len = read_u16(data, rec + 4);
            let r_off = read_u32(data, rec + 6);
            let r_len = read_u16(data, rec + 10);
            let s_off = read_u32(data, rec + 12);
            let s_len = read_u16(data, rec + 16);
            let n_off = read_u32(data, rec + 18);
            let n_len = read_u16(data, rec + 22);
            let flags = read_u16(data, rec + 24);
            out.push(JaCorrection {
                wrong_reading: self.pool_str(w_off, w_len).to_string(),
                right_reading: self.pool_str(r_off, r_len).to_string(),
                surface: self.pool_str(s_off, s_len).to_string(),
                reason: self.pool_str(n_off, n_len).to_string(),
                is_strong: (flags & JA_CORR_FLAG_STRONG) != 0,
            });
            lo += 1;
        }
        out
    }

    fn common_prefix_search_ja_corrections(
        &self,
        kana: &str,
        mut f: impl FnMut(usize, JaCorrection),
    ) {
        let kb = kana.as_bytes();
        let n = self.header.ja_corrections.count as usize;
        if kb.is_empty() || n == 0 {
            return;
        }
        let data = self.storage.as_bytes();
        let base = self.header.ja_corrections.offset as usize;
        let get_wrong = |idx: usize| -> &[u8] {
            let rec = base + idx * JA_CORR_REC_SIZE;
            let off = read_u32(data, rec) as usize;
            let len = read_u16(data, rec + 4) as usize;
            let start = self.header.string_pool.offset as usize + off;
            &data[start..start + len]
        };

        let part = |mut a: usize, mut b: usize, pred: &dyn Fn(&[u8]) -> bool| -> usize {
            while a < b {
                let mid = a + (b - a) / 2;
                if pred(get_wrong(mid)) {
                    a = mid + 1;
                } else {
                    b = mid;
                }
            }
            a
        };

        let mut lo = 0usize;
        let mut hi = n;
        for (byte_idx, _) in kana
            .char_indices()
            .skip(1)
            .chain(std::iter::once((kana.len(), '\0')))
        {
            let prefix = &kb[..byte_idx];
            lo = part(lo, hi, &|k| k < prefix);
            if lo >= hi {
                break;
            }
            let mut cur = lo;
            while cur < hi && get_wrong(cur) == prefix {
                let rec = base + cur * JA_CORR_REC_SIZE;
                let w_off = read_u32(data, rec);
                let w_len = read_u16(data, rec + 4);
                let r_off = read_u32(data, rec + 6);
                let r_len = read_u16(data, rec + 10);
                let s_off = read_u32(data, rec + 12);
                let s_len = read_u16(data, rec + 16);
                let n_off = read_u32(data, rec + 18);
                let n_len = read_u16(data, rec + 22);
                let flags = read_u16(data, rec + 24);
                f(
                    byte_idx,
                    JaCorrection {
                        wrong_reading: self.pool_str(w_off, w_len).to_string(),
                        right_reading: self.pool_str(r_off, r_len).to_string(),
                        surface: self.pool_str(s_off, s_len).to_string(),
                        reason: self.pool_str(n_off, n_len).to_string(),
                        is_strong: (flags & JA_CORR_FLAG_STRONG) != 0,
                    },
                );
                cur += 1;
            }
            hi = part(lo, hi, &|k| k.starts_with(prefix));
            if lo >= hi {
                break;
            }
        }
    }

    fn lookup_en_exact(&self, lower: &str) -> Option<EnEntry> {
        let kb = lower.as_bytes();
        let first = *kb.first()?;
        let (lo, hi) = self.en_buckets[first as usize];
        if lo >= hi {
            return None;
        }
        let idx = self.partition_point_en(lo, hi, |k| k < kb);
        if idx < hi && self.en_entry_key(idx) == kb {
            Some(self.read_en_entry(idx))
        } else {
            None
        }
    }

    fn common_prefix_search_en(&self, lower: &str, mut f: impl FnMut(usize, EnEntry)) {
        let kb = lower.as_bytes();
        let Some(&first) = kb.first() else {
            return;
        };
        let (mut lo, mut hi) = self.en_buckets[first as usize];
        if lo >= hi {
            return;
        }
        let max_len = kb.len().min(24);
        for end in 1..=max_len {
            let prefix = &kb[..end];
            lo = self.partition_point_en(lo, hi, |k| k < prefix);
            if lo >= hi {
                break;
            }
            if self.en_entry_key(lo) == prefix {
                f(end, self.read_en_entry(lo));
            }
            hi = self.partition_point_en(lo, hi, |k| k.starts_with(prefix));
            if lo >= hi {
                break;
            }
        }
    }

    fn symspell_lookup(
        &self,
        query_lower: &str,
        max_results: usize,
        overlay: Option<&OverlayDict>,
    ) -> Vec<EnEntry> {
        let qb = query_lower.as_bytes();
        if qb.len() < 4 || qb.len() > 25 || !qb.is_ascii() {
            return Vec::new();
        }
        let sym_n = self.header.symspell_index.count as usize;
        if sym_n == 0 {
            return Vec::new();
        }
        let data = self.storage.as_bytes();
        let base = self.header.symspell_index.offset as usize;
        let read_sym = |idx: usize| -> (u64, u32) {
            let rec = base + idx * SYMSPELL_REC_SIZE;
            (read_u64(data, rec), read_u32(data, rec + 8))
        };

        let mut seen_en_idx: HashSet<u32> = HashSet::new();
        let mut results: Vec<EnEntry> = Vec::new();

        // Collect probe hashes: exact query hash (handles deletion typos like gihub -> github)
        // plus 1-char deletions (handles substitution, insertion, transposition)
        let mut probes = Vec::with_capacity(qb.len() + 1);
        probes.push(fnv1a64(qb));
        let mut del_buf = Vec::with_capacity(qb.len());
        for skip in 0..qb.len() {
            del_buf.clear();
            del_buf.extend_from_slice(&qb[..skip]);
            del_buf.extend_from_slice(&qb[skip + 1..]);
            probes.push(fnv1a64(&del_buf));
        }

        // Also match if query itself is a 1-char insertion over a dictionary word:
        // check both overlay and base exact entries
        for skip in 0..qb.len() {
            del_buf.clear();
            del_buf.extend_from_slice(&qb[..skip]);
            del_buf.extend_from_slice(&qb[skip + 1..]);
            if let Ok(s) = std::str::from_utf8(&del_buf) {
                let exact_opt = match (
                    overlay.and_then(|ov| ov.lookup_en_exact(s)),
                    self.lookup_en_exact(s),
                ) {
                    (Some(ov), Some(base)) => {
                        if ov.surface.eq_ignore_ascii_case(&base.surface) {
                            Some(ov.clone())
                        } else {
                            Some(base)
                        }
                    }
                    (Some(ov), None) => Some(ov.clone()),
                    (None, Some(base)) => Some(base),
                    (None, None) => None,
                };
                if let Some(exact) = exact_opt {
                    if !exact.is_upper_only()
                        && damerau_levenshtein_le1(query_lower, &exact.key)
                        && !results.iter().any(|r| r.key == exact.key)
                    {
                        results.push(exact);
                    }
                }
            }
        }

        if let Some(ov) = overlay {
            for (key, entry) in ov.en_entries() {
                if entry.is_upper_only() || key == query_lower {
                    continue;
                }
                if (key.len() as isize - qb.len() as isize).abs() <= 1
                    && damerau_levenshtein_le1(query_lower, key)
                    && !results.iter().any(|r| r.key == *key)
                {
                    results.push(entry.clone());
                }
            }
        }

        for h in probes {
            let mut lo = 0usize;
            let mut hi = sym_n;
            while lo < hi {
                let mid = lo + (hi - lo) / 2;
                if read_sym(mid).0 < h {
                    lo = mid + 1;
                } else {
                    hi = mid;
                }
            }
            let mut checked = 0usize;
            while lo < sym_n && checked < 64 {
                let (rec_h, en_idx) = read_sym(lo);
                if rec_h != h {
                    break;
                }
                lo += 1;
                checked += 1;
                if !seen_en_idx.insert(en_idx) {
                    continue;
                }
                let entry = self.read_en_entry(en_idx as usize);
                if entry.key == query_lower || entry.is_upper_only() {
                    continue;
                }
                if damerau_levenshtein_le1(query_lower, &entry.key) {
                    results.push(entry);
                }
            }
        }

        results.sort_by(|a, b| {
            a.base_cost
                .cmp(&b.base_cost)
                .then_with(|| a.key.cmp(&b.key))
        });
        results.truncate(max_results);
        results
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::builder::build_mini_test_dict;

    #[test]
    fn test_mini_dict_roundtrip_and_symspell() {
        let bytes = build_mini_test_dict();
        let dict = Dictionary::from_bytes(bytes).expect("open mini dict");

        let ja = dict.lookup_ja_exact("にほんご");
        assert_eq!(ja[0].surface, "日本語");

        let mut prefixes = Vec::new();
        dict.common_prefix_search_ja("きょうはけんさく", |len, entries| {
            prefixes.push((len, entries[0].surface.clone()));
        });
        assert!(prefixes.iter().any(|(_, s)| s == "今日"));

        let gh = dict.lookup_en_exact("github").expect("github in dict");
        assert_eq!(gh.surface, "GitHub");

        let sym1 = dict.symspell_lookup("githbu", 3);
        assert_eq!(sym1[0].key, "github");

        let sym2 = dict.symspell_lookup("typscript", 3);
        assert_eq!(sym2[0].key, "typescript");

        let sym3 = dict.symspell_lookup("dcoker", 3);
        assert_eq!(sym3[0].key, "docker");

        let sym4 = dict.symspell_lookup("gihub", 3);
        assert_eq!(sym4[0].key, "github");

        let sym5 = dict.symspell_lookup("githhub", 3);
        assert_eq!(sym5[0].key, "github");

        let corr = dict.lookup_ja_correction("ふいんき").expect("ふいんき");
        assert_eq!(corr.right_reading, "ふんいき");
        assert_eq!(corr.surface, "雰囲気");
    }

    #[test]
    fn test_corrupt_dict_rejected_cleanly() {
        let valid = build_mini_test_dict();
        assert!(Dictionary::from_bytes(valid[..100].to_vec()).is_err());

        // Corrupt pos_size to mismatch conn_matrix.count
        let mut bad_pos = valid.clone();
        bad_pos[12..16].copy_from_slice(&999u32.to_le_bytes());
        assert!(Dictionary::from_bytes(bad_pos).is_err());

        // Corrupt ja_readings count overflow
        let mut overflow = valid.clone();
        overflow[40 + 2 * 16 + 8..40 + 2 * 16 + 16]
            .copy_from_slice(&(u64::MAX / 2).to_le_bytes());
        assert!(Dictionary::from_bytes(overflow).is_err());

        // Corrupt string pool byte inside first ja_reading slice -> invalid UTF-8 / bounds
        let h = DictHeader::decode(&valid).unwrap();
        let mut bad_slice = valid.clone();
        let rec0 = h.ja_readings.offset as usize;
        bad_slice[rec0..rec0 + 4].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(Dictionary::from_bytes(bad_slice).is_err());
    }
}
