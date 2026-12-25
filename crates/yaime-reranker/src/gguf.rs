use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

const MAX_GGUF_KV: usize = 16_384;
const MAX_GGUF_TENSORS: usize = 16_384;
const MAX_GGUF_STR_BYTES: usize = 16 * 1024 * 1024;
const MAX_GGUF_ARRAY_LEN: usize = 1_000_000;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q8_0 = 8,
    Q4K = 12,
    Q6K = 14,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            14 => Ok(Self::Q6K),
            _ => Err(format!("Unsupported GGML tensor type: {}", v)),
        }
    }

    pub fn block_size(self) -> usize {
        match self {
            Self::F32 | Self::F16 => 1,
            Self::Q8_0 => 32,
            Self::Q4K | Self::Q6K => 256,
        }
    }

    pub fn type_size(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 => 2,
            Self::Q8_0 => 34,
            Self::Q4K => 144,
            Self::Q6K => 210,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q8_0 => "Q8_0",
            Self::Q4K => "Q4_K",
            Self::Q6K => "Q6_K",
        }
    }
}

#[derive(Debug, Clone)]
pub enum GgufValue {
    UInt32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    UInt64(u64),
    Int64(i64),
    Float64(f64),
    UInt8(u8),
    Int8(i8),
    UInt16(u16),
    Int16(i16),
    StringArray(Vec<String>),
    Float32Array(Vec<f32>),
    Int32Array(Vec<i32>),
    OtherArray,
}

impl GgufValue {
    pub fn as_usize(&self) -> Option<usize> {
        match self {
            Self::UInt32(v) => Some(*v as usize),
            Self::Int32(v) if *v >= 0 => Some(*v as usize),
            Self::UInt64(v) => usize::try_from(*v).ok(),
            Self::Int64(v) if *v >= 0 => usize::try_from(*v).ok(),
            Self::UInt16(v) => Some(*v as usize),
            Self::UInt8(v) => Some(*v as usize),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        match self {
            Self::Float32(v) => Some(*v),
            Self::Float64(v) => Some(*v as f32),
            Self::UInt32(v) => Some(*v as f32),
            Self::Int32(v) => Some(*v as f32),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(v) => Some(*v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub dims: Vec<usize>,
    pub ggml_type: GgmlType,
    pub byte_offset: usize,
    pub byte_len: usize,
}

pub struct GgufFile {
    mmap: Mmap,
    pub metadata: HashMap<String, GgufValue>,
    pub tensors: HashMap<String, TensorInfo>,
    pub data_offset: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| "GGUF offset overflow".to_string())?;
        if end > self.data.len() {
            return Err("Unexpected EOF while parsing GGUF".to_string());
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_u8(&mut self) -> Result<u8, String> {
        Ok(self.read_bytes(1)?[0])
    }

    fn read_i8(&mut self) -> Result<i8, String> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, String> {
        let b = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn read_i16(&mut self) -> Result<i16, String> {
        let b = self.read_bytes(2)?;
        Ok(i16::from_le_bytes([b[0], b[1]]))
    }

    fn read_u32(&mut self) -> Result<u32, String> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_i32(&mut self) -> Result<i32, String> {
        let b = self.read_bytes(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_u64(&mut self) -> Result<u64, String> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_i64(&mut self) -> Result<i64, String> {
        let b = self.read_bytes(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_f32(&mut self) -> Result<f32, String> {
        let b = self.read_bytes(4)?;
        Ok(f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f64(&mut self) -> Result<f64, String> {
        let b = self.read_bytes(8)?;
        Ok(f64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    fn read_str(&mut self) -> Result<String, String> {
        let len = usize::try_from(self.read_u64()?)
            .map_err(|_| "GGUF string length overflow".to_string())?;
        if len > MAX_GGUF_STR_BYTES {
            return Err(format!("GGUF string length {} exceeds limit", len));
        }
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, String> {
        match vtype {
            0 => Ok(GgufValue::UInt8(self.read_u8()?)),
            1 => Ok(GgufValue::Int8(self.read_i8()?)),
            2 => Ok(GgufValue::UInt16(self.read_u16()?)),
            3 => Ok(GgufValue::Int16(self.read_i16()?)),
            4 => Ok(GgufValue::UInt32(self.read_u32()?)),
            5 => Ok(GgufValue::Int32(self.read_i32()?)),
            6 => Ok(GgufValue::Float32(self.read_f32()?)),
            7 => Ok(GgufValue::Bool(self.read_u8()? != 0)),
            8 => Ok(GgufValue::String(self.read_str()?)),
            9 => {
                let etype = self.read_u32()?;
                let cnt = usize::try_from(self.read_u64()?)
                    .map_err(|_| "GGUF array length overflow".to_string())?;
                if cnt > MAX_GGUF_ARRAY_LEN {
                    return Err(format!("GGUF array length {} exceeds limit", cnt));
                }
                match etype {
                    8 => {
                        let mut v = Vec::with_capacity(cnt.min(65_536));
                        for _ in 0..cnt {
                            v.push(self.read_str()?);
                        }
                        Ok(GgufValue::StringArray(v))
                    }
                    6 => {
                        let mut v = Vec::with_capacity(cnt.min(65_536));
                        for _ in 0..cnt {
                            v.push(self.read_f32()?);
                        }
                        Ok(GgufValue::Float32Array(v))
                    }
                    5 => {
                        let mut v = Vec::with_capacity(cnt.min(65_536));
                        for _ in 0..cnt {
                            v.push(self.read_i32()?);
                        }
                        Ok(GgufValue::Int32Array(v))
                    }
                    _ => {
                        for _ in 0..cnt {
                            let _ = self.read_value(etype)?;
                        }
                        Ok(GgufValue::OtherArray)
                    }
                }
            }
            10 => Ok(GgufValue::UInt64(self.read_u64()?)),
            11 => Ok(GgufValue::Int64(self.read_i64()?)),
            12 => Ok(GgufValue::Float64(self.read_f64()?)),
            _ => Err(format!("Unknown GGUF value type: {}", vtype)),
        }
    }
}

impl GgufFile {
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("Failed to open {}: {}", path.display(), e))?;
        let mmap = unsafe {
            Mmap::map(&file).map_err(|e| format!("Failed to mmap {}: {}", path.display(), e))?
        };
        let mut cur = Cursor::new(&mmap);

        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err("Invalid GGUF magic header".to_string());
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(format!("Unsupported GGUF version: {}", version));
        }

        let n_tensors = usize::try_from(cur.read_u64()?)
            .map_err(|_| "GGUF tensor count overflow".to_string())?;
        let n_kv = usize::try_from(cur.read_u64()?)
            .map_err(|_| "GGUF KV count overflow".to_string())?;
        if n_tensors > MAX_GGUF_TENSORS {
            return Err(format!("GGUF tensor count {} exceeds limit", n_tensors));
        }
        if n_kv > MAX_GGUF_KV {
            return Err(format!("GGUF KV count {} exceeds limit", n_kv));
        }

        let mut metadata = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = cur.read_str()?;
            let vtype = cur.read_u32()?;
            let val = cur.read_value(vtype)?;
            metadata.insert(key, val);
        }

        let alignment = metadata
            .get("general.alignment")
            .and_then(|v| v.as_usize())
            .filter(|&a| a > 0)
            .unwrap_or(32);

        let mut raw_tensors = Vec::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = cur.read_str()?;
            let n_dims = usize::try_from(cur.read_u32()?)
                .map_err(|_| "GGUF tensor ndims overflow".to_string())?;
            if n_dims == 0 || n_dims > 4 {
                return Err(format!("Unsupported ndims {} for tensor {}", n_dims, name));
            }
            let mut dims = Vec::with_capacity(n_dims);
            let mut n_elems: usize = 1;
            for _ in 0..n_dims {
                let d = usize::try_from(cur.read_u64()?)
                    .map_err(|_| "GGUF tensor dim overflow".to_string())?;
                n_elems = n_elems
                    .checked_mul(d)
                    .ok_or_else(|| "GGUF element count overflow".to_string())?;
                dims.push(d);
            }
            let ggml_type = GgmlType::from_u32(cur.read_u32()?)?;
            let rel_offset = usize::try_from(cur.read_u64()?)
                .map_err(|_| "GGUF tensor offset overflow".to_string())?;
            let bs = ggml_type.block_size();
            if n_elems % bs != 0 {
                return Err(format!(
                    "Tensor {} element count {} is not divisible by block size {}",
                    name, n_elems, bs
                ));
            }
            let byte_len = (n_elems / bs) * ggml_type.type_size();
            raw_tensors.push((name, dims, ggml_type, rel_offset, byte_len));
        }

        let data_offset = cur.pos.div_ceil(alignment) * alignment;
        let mut tensors = HashMap::with_capacity(n_tensors);
        for (name, dims, ggml_type, rel_offset, byte_len) in raw_tensors {
            let byte_offset = data_offset
                .checked_add(rel_offset)
                .ok_or_else(|| "Tensor byte offset overflow".to_string())?;
            let byte_end = byte_offset
                .checked_add(byte_len)
                .ok_or_else(|| "Tensor byte end overflow".to_string())?;
            if byte_end > mmap.len() {
                return Err(format!("Tensor {} extends past EOF", name));
            }
            tensors.insert(
                name,
                TensorInfo {
                    dims,
                    ggml_type,
                    byte_offset,
                    byte_len,
                },
            );
        }

        Ok(Self {
            mmap,
            metadata,
            tensors,
            data_offset,
        })
    }

    pub fn tensor_bytes(&self, info: &TensorInfo) -> &[u8] {
        self.tensor_bytes_range(info.byte_offset, info.byte_len)
    }

    pub fn tensor_bytes_range(&self, byte_offset: usize, byte_len: usize) -> &[u8] {
        &self.mmap[byte_offset..byte_offset + byte_len]
    }
}
