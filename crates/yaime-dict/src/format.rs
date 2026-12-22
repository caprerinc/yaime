pub const DICT_MAGIC: [u8; 8] = *b"YAIMEDIC";
pub const DICT_VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 256;

pub const EN_FLAG_PROPER_CASED: u8 = 1 << 0;
pub const EN_FLAG_DEV_GLOSSARY: u8 = 1 << 1;
pub const EN_FLAG_COMMON_TIER35: u8 = 1 << 2;
pub const EN_FLAG_UPPER_ONLY: u8 = 1 << 3;
pub const EN_FLAG_CODE_TOKEN: u8 = 1 << 4;

pub const JA_CORR_FLAG_STRONG: u16 = 1 << 0;

// POS classification tags stored in the existing 1-byte `pos_is_content` table.
pub const POS_CLASS_OTHER: u8 = 0;
pub const POS_CLASS_CONTENT: u8 = 1;
pub const POS_CLASS_PREFIX: u8 = 2;
pub const POS_CLASS_SAHEN_SURU: u8 = 3;
pub const POS_CLASS_SUFFIX: u8 = 4;
pub const POS_CLASS_BOUND: u8 = 5;
pub const POS_CLASS_FINAL_PARTICLE: u8 = 6;
pub const POS_CLASS_PARTICLE: u8 = 7;
pub const POS_CLASS_PERSON_NAME: u8 = 8;
pub const POS_CLASS_COUNTER: u8 = 9;

#[inline]
pub fn is_content_pos_class(cls: u8) -> bool {
    matches!(
        cls,
        POS_CLASS_CONTENT | POS_CLASS_PREFIX | POS_CLASS_SAHEN_SURU | POS_CLASS_PERSON_NAME
    )
}

pub const JA_READING_REC_SIZE: usize = 12;
pub const JA_ENTRY_REC_SIZE: usize = 12;
pub const JA_CORR_REC_SIZE: usize = 28;
pub const EN_ENTRY_REC_SIZE: usize = 16;
pub const SYMSPELL_REC_SIZE: usize = 12;

#[derive(Debug, Clone, Copy, Default)]
pub struct SectionDesc {
    pub offset: u64,
    pub count: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct DictHeader {
    pub pos_size: u32,
    pub pos_bos_eos: u16,
    pub pos_noun_sahen: u16,
    pub pos_noun_general: u16,
    pub pos_noun_proper: u16,
    pub pos_noun_number: u16,
    pub pos_punct_open: u16,
    pub pos_punct_close: u16,
    pub pos_punct_period: u16,
    pub pos_punct_comma: u16,
    pub conn_matrix: SectionDesc,
    pub pos_is_content: SectionDesc,
    pub ja_readings: SectionDesc,
    pub ja_entries: SectionDesc,
    pub ja_corrections: SectionDesc,
    pub en_entries: SectionDesc,
    pub symspell_index: SectionDesc,
    pub string_pool: SectionDesc,
}

impl DictHeader {
    pub fn encode(&self) -> [u8; HEADER_SIZE] {
        let mut buf = [0u8; HEADER_SIZE];
        buf[0..8].copy_from_slice(&DICT_MAGIC);
        write_u32(&mut buf, 8, DICT_VERSION);
        write_u32(&mut buf, 12, self.pos_size);
        write_u16(&mut buf, 16, self.pos_bos_eos);
        write_u16(&mut buf, 18, self.pos_noun_sahen);
        write_u16(&mut buf, 20, self.pos_noun_general);
        write_u16(&mut buf, 22, self.pos_noun_proper);
        write_u16(&mut buf, 24, self.pos_noun_number);
        write_u16(&mut buf, 26, self.pos_punct_open);
        write_u16(&mut buf, 28, self.pos_punct_close);
        write_u16(&mut buf, 30, self.pos_punct_period);
        write_u16(&mut buf, 32, self.pos_punct_comma);

        let secs = [
            self.conn_matrix,
            self.pos_is_content,
            self.ja_readings,
            self.ja_entries,
            self.ja_corrections,
            self.en_entries,
            self.symspell_index,
            self.string_pool,
        ];
        for (i, s) in secs.iter().enumerate() {
            let base = 40 + i * 16;
            write_u64(&mut buf, base, s.offset);
            write_u64(&mut buf, base + 8, s.count);
        }
        buf
    }

    pub fn decode(data: &[u8]) -> Result<Self, String> {
        if data.len() < HEADER_SIZE {
            return Err("dictionary file too small for header".to_string());
        }
        if data[0..8] != DICT_MAGIC {
            return Err("invalid dictionary magic header".to_string());
        }
        let version = read_u32(data, 8);
        if version != DICT_VERSION {
            return Err(format!("unsupported dictionary version: {}", version));
        }

        let sec = |i: usize| -> SectionDesc {
            let base = 40 + i * 16;
            SectionDesc {
                offset: read_u64(data, base),
                count: read_u64(data, base + 8),
            }
        };

        Ok(Self {
            pos_size: read_u32(data, 12),
            pos_bos_eos: read_u16(data, 16),
            pos_noun_sahen: read_u16(data, 18),
            pos_noun_general: read_u16(data, 20),
            pos_noun_proper: read_u16(data, 22),
            pos_noun_number: read_u16(data, 24),
            pos_punct_open: read_u16(data, 26),
            pos_punct_close: read_u16(data, 28),
            pos_punct_period: read_u16(data, 30),
            pos_punct_comma: read_u16(data, 32),
            conn_matrix: sec(0),
            pos_is_content: sec(1),
            ja_readings: sec(2),
            ja_entries: sec(3),
            ja_corrections: sec(4),
            en_entries: sec(5),
            symspell_index: sec(6),
            string_pool: sec(7),
        })
    }
}

#[inline]
pub fn read_u16(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
pub fn read_i16(buf: &[u8], off: usize) -> i16 {
    i16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
pub fn read_u32(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[inline]
pub fn read_u64(buf: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        buf[off],
        buf[off + 1],
        buf[off + 2],
        buf[off + 3],
        buf[off + 4],
        buf[off + 5],
        buf[off + 6],
        buf[off + 7],
    ])
}

#[inline]
pub fn write_u16(buf: &mut [u8], off: usize, v: u16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_i16(buf: &mut [u8], off: usize, v: i16) {
    buf[off..off + 2].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u32(buf: &mut [u8], off: usize, v: u32) {
    buf[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn write_u64(buf: &mut [u8], off: usize, v: u64) {
    buf[off..off + 8].copy_from_slice(&v.to_le_bytes());
}

#[inline]
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

/// Checks whether two ASCII strings are within Optimal String Alignment / Damerau-Levenshtein distance <= 1.
pub fn damerau_levenshtein_le1(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab == bb {
        return true;
    }
    if ab.len().abs_diff(bb.len()) > 1 {
        return false;
    }

    if ab.len() == bb.len() {
        let mut diffs = [0usize; 3];
        let mut count = 0usize;
        for i in 0..ab.len() {
            if ab[i] != bb[i] {
                if count >= 2 {
                    return false;
                }
                diffs[count] = i;
                count += 1;
            }
        }
        return match count {
            1 => true,
            2 => diffs[1] == diffs[0] + 1 && ab[diffs[0]] == bb[diffs[1]] && ab[diffs[1]] == bb[diffs[0]],
            _ => false,
        };
    }

    let (shorter, longer) = if ab.len() < bb.len() {
        (ab, bb)
    } else {
        (bb, ab)
    };
    let mut i = 0usize;
    let mut j = 0usize;
    let mut skipped = false;
    while i < shorter.len() && j < longer.len() {
        if shorter[i] == longer[j] {
            i += 1;
            j += 1;
        } else if !skipped {
            skipped = true;
            j += 1;
        } else {
            return false;
        }
    }
    true
}
