use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::path::Path;

use crate::error::GgufError;
use crate::types::{GgmlType, GgufValueType, MetadataValue, ModelSummary, TensorInfo, TensorRole};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";
const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Debug)]
enum Backing {
    /// Opened from disk without `mmap`; only file length is tracked here, while
    /// tensor payloads are streamed via `piston-io` Direct I/O / managed buffer pool.
    Disk { file_len: u64 },
    /// In-memory buffer (used for synthetic test fixtures).
    Owned(Vec<u8>),
}

/// Parsed GGUF file metadata and tensor descriptors without mapping the tensor payload.
///
/// Only the header, metadata KV pairs, and tensor descriptors are read eagerly;
/// tensor payloads remain on disk until streamed via `piston-io`.
#[derive(Debug)]
pub struct GgufFile {
    backing: Backing,
    pub version: u32,
    pub alignment: u64,
    pub tensor_data_offset: u64,
    pub metadata: HashMap<String, MetadataValue>,
    pub tensors: Vec<TensorInfo>,
}

impl GgufFile {
    /// Opens a GGUF file from disk and parses only its header, metadata, and tensor descriptors
    /// (zero `mmap` of the model payload).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, GgufError> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        let reader = BufReader::with_capacity(64 * 1024, file);
        let mut cursor = StreamCursor::new(reader, file_len);
        Self::parse_cursor(Backing::Disk { file_len }, &mut cursor)
    }

    /// Parses a GGUF file from an in-memory byte buffer (useful for synthetic fixtures).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, GgufError> {
        let file_len = bytes.len() as u64;
        let mut cursor = StreamCursor::new(std::io::Cursor::new(&bytes[..]), file_len);
        let parsed = Self::parse_cursor(Backing::Disk { file_len }, &mut cursor)?;
        Ok(Self {
            backing: Backing::Owned(bytes),
            ..parsed
        })
    }

    /// Returns the full underlying byte slice when backed by an in-memory buffer.
    #[inline]
    pub fn raw_bytes(&self) -> Result<&[u8], GgufError> {
        match &self.backing {
            Backing::Owned(v) => Ok(v.as_slice()),
            Backing::Disk { .. } => Err(GgufError::PayloadNotInMemory),
        }
    }

    /// Returns the raw byte slice for `tensor` when backed by an in-memory buffer.
    pub fn tensor_bytes(&self, tensor: &TensorInfo) -> Result<&[u8], GgufError> {
        let data = self.raw_bytes()?;
        let size = tensor
            .byte_size
            .ok_or_else(|| GgufError::InvalidTensorShape {
                name: tensor.name.clone(),
            })?;
        let start = self
            .tensor_data_offset
            .checked_add(tensor.offset)
            .ok_or_else(|| GgufError::TensorOutOfBounds {
                name: tensor.name.clone(),
                start: u64::MAX,
                end: u64::MAX,
                file_len: data.len(),
            })?;
        let end = start
            .checked_add(size)
            .ok_or_else(|| GgufError::TensorOutOfBounds {
                name: tensor.name.clone(),
                start,
                end: u64::MAX,
                file_len: data.len(),
            })?;

        let start_usize = usize::try_from(start).map_err(|_| GgufError::TensorOutOfBounds {
            name: tensor.name.clone(),
            start,
            end,
            file_len: data.len(),
        })?;
        let end_usize = usize::try_from(end).map_err(|_| GgufError::TensorOutOfBounds {
            name: tensor.name.clone(),
            start,
            end,
            file_len: data.len(),
        })?;

        data.get(start_usize..end_usize)
            .ok_or_else(|| GgufError::TensorOutOfBounds {
                name: tensor.name.clone(),
                start,
                end,
                file_len: data.len(),
            })
    }

    /// Returns the underlying file size in bytes.
    pub fn file_size(&self) -> u64 {
        match &self.backing {
            Backing::Disk { file_len } => *file_len,
            Backing::Owned(v) => v.len() as u64,
        }
    }

    /// Looks up a metadata value by key.
    pub fn get_meta(&self, key: &str) -> Option<&MetadataValue> {
        self.metadata.get(key)
    }

    /// Extracts a high-level model summary for resource planning and inspection.
    pub fn summary(&self) -> ModelSummary {
        let architecture = self
            .get_meta("general.architecture")
            .and_then(MetadataValue::as_str)
            .unwrap_or("unknown")
            .to_string();

        let name = self
            .get_meta("general.name")
            .and_then(MetadataValue::as_str)
            .map(ToOwned::to_owned);

        let arch_u64 = |suffix: &str| -> Option<u64> {
            let key = format!("{architecture}.{suffix}");
            self.get_meta(&key).and_then(MetadataValue::as_u64)
        };

        let mut total_tensor_bytes = 0u64;
        let mut shared_critical_bytes = 0u64;
        let mut attention_bytes = 0u64;
        let mut dense_ffn_bytes = 0u64;
        let mut moe_experts_bytes = 0u64;
        let mut other_bytes = 0u64;
        let mut quant_histogram: BTreeMap<GgmlType, (usize, u64)> = BTreeMap::new();

        for tensor in &self.tensors {
            let bytes = tensor.byte_size.unwrap_or(0);
            total_tensor_bytes = total_tensor_bytes.saturating_add(bytes);
            match tensor.role() {
                TensorRole::SharedCritical => {
                    shared_critical_bytes = shared_critical_bytes.saturating_add(bytes);
                }
                TensorRole::Attention => {
                    attention_bytes = attention_bytes.saturating_add(bytes);
                }
                TensorRole::DenseFfn => {
                    dense_ffn_bytes = dense_ffn_bytes.saturating_add(bytes);
                }
                TensorRole::MoeExperts => {
                    moe_experts_bytes = moe_experts_bytes.saturating_add(bytes);
                }
                TensorRole::Other => {
                    other_bytes = other_bytes.saturating_add(bytes);
                }
            }
            let entry = quant_histogram.entry(tensor.ggml_type).or_insert((0, 0));
            entry.0 += 1;
            entry.1 = entry.1.saturating_add(bytes);
        }

        let vocab_size = self
            .get_meta("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_array_len);

        let block_count = arch_u64("block_count");
        let context_length = arch_u64("context_length");
        let embedding_length = arch_u64("embedding_length");
        let head_count = arch_u64("attention.head_count");
        let head_count_kv = arch_u64("attention.head_count_kv");
        let attention_key_length = arch_u64("attention.key_length");
        let expert_count = arch_u64("expert_count");
        let expert_used_count = arch_u64("expert_used_count");

        ModelSummary {
            architecture,
            name,
            file_size_bytes: self.file_size(),
            tensor_data_offset: self.tensor_data_offset,
            total_tensor_bytes,
            shared_critical_bytes,
            attention_bytes,
            dense_ffn_bytes,
            moe_experts_bytes,
            other_bytes,
            tensor_count: self.tensors.len(),
            block_count,
            context_length,
            embedding_length,
            head_count,
            head_count_kv,
            attention_key_length,
            expert_count,
            expert_used_count,
            vocab_size,
            quant_histogram,
        }
    }

    fn parse_cursor<R: Read>(
        backing: Backing,
        cursor: &mut StreamCursor<R>,
    ) -> Result<Self, GgufError> {
        let (version, alignment, tensor_data_offset, metadata, tensors) = {
            let magic = cursor.read_exact::<4>()?;
            if &magic != GGUF_MAGIC {
                return Err(GgufError::InvalidMagic);
            }

            let version = cursor.read_u32()?;
            if version != 2 && version != 3 {
                return Err(GgufError::UnsupportedVersion(version));
            }

            let tensor_count = cursor.read_u64()?;
            let metadata_kv_count = cursor.read_u64()?;

            let kv_cap = usize::try_from(metadata_kv_count).unwrap_or(0).min(4096);
            let mut metadata = HashMap::with_capacity(kv_cap);
            for _ in 0..metadata_kv_count {
                let key = cursor.read_string()?;
                let raw_type = cursor.read_u32()?;
                let value_type = GgufValueType::from_u32(raw_type)
                    .ok_or(GgufError::UnknownValueType(raw_type))?;
                let value = cursor.read_value(value_type, 0)?;
                metadata.insert(key, value);
            }

            let alignment = match metadata.get("general.alignment") {
                Some(val) => {
                    let align = val.as_u64().ok_or(GgufError::InvalidAlignment(0))?;
                    if align == 0 || !align.is_power_of_two() {
                        return Err(GgufError::InvalidAlignment(align));
                    }
                    align
                }
                None => DEFAULT_ALIGNMENT,
            };

            let tensor_cap = usize::try_from(tensor_count).unwrap_or(0).min(8192);
            let mut tensors = Vec::with_capacity(tensor_cap);
            for _ in 0..tensor_count {
                let name = cursor.read_string()?;
                let n_dims = cursor.read_u32()?;
                let n_dims_usize = usize::try_from(n_dims)
                    .map_err(|_| GgufError::InvalidTensorShape { name: name.clone() })?;
                if (n_dims_usize as u64) > cursor.remaining() / 8 {
                    return Err(GgufError::UnexpectedEof {
                        offset: cursor.pos(),
                    });
                }

                let mut dims = Vec::with_capacity(n_dims_usize);
                let mut element_count: u64 = 1;
                for _ in 0..n_dims_usize {
                    let d = cursor.read_u64()?;
                    element_count = element_count
                        .checked_mul(d)
                        .ok_or_else(|| GgufError::InvalidTensorShape { name: name.clone() })?;
                    dims.push(d);
                }

                let ggml_type = GgmlType::from_u32(cursor.read_u32()?);
                let offset = cursor.read_u64()?;
                let byte_size = ggml_type.byte_size(element_count);

                tensors.push(TensorInfo {
                    name,
                    dims,
                    ggml_type,
                    offset,
                    element_count,
                    byte_size,
                });
            }

            let pos = cursor.pos() as u64;
            let tensor_data_offset = align_up(pos, alignment);

            (version, alignment, tensor_data_offset, metadata, tensors)
        };

        Ok(Self {
            backing,
            version,
            alignment,
            tensor_data_offset,
            metadata,
            tensors,
        })
    }
}

#[inline]
const fn align_up(offset: u64, alignment: u64) -> u64 {
    let rem = offset % alignment;
    if rem == 0 {
        offset
    } else {
        offset + (alignment - rem)
    }
}

struct StreamCursor<R: Read> {
    reader: R,
    pos: u64,
    file_len: u64,
}

impl<R: Read> StreamCursor<R> {
    fn new(reader: R, file_len: u64) -> Self {
        Self {
            reader,
            pos: 0,
            file_len,
        }
    }

    #[inline]
    fn pos(&self) -> usize {
        self.pos as usize
    }

    #[inline]
    fn remaining(&self) -> u64 {
        self.file_len.saturating_sub(self.pos)
    }

    fn read_exact<const N: usize>(&mut self) -> Result<[u8; N], GgufError> {
        let mut arr = [0u8; N];
        self.reader.read_exact(&mut arr).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                GgufError::UnexpectedEof { offset: self.pos() }
            } else {
                GgufError::Io(e)
            }
        })?;
        self.pos = self.pos.saturating_add(N as u64);
        Ok(arr)
    }

    fn read_vec(&mut self, len: usize) -> Result<Vec<u8>, GgufError> {
        if (len as u64) > self.remaining() {
            return Err(GgufError::UnexpectedEof { offset: self.pos() });
        }
        let mut buf = vec![0u8; len];
        self.reader.read_exact(&mut buf).map_err(|e| {
            if e.kind() == std::io::ErrorKind::UnexpectedEof {
                GgufError::UnexpectedEof { offset: self.pos() }
            } else {
                GgufError::Io(e)
            }
        })?;
        self.pos = self.pos.saturating_add(len as u64);
        Ok(buf)
    }

    fn read_u8(&mut self) -> Result<u8, GgufError> {
        Ok(self.read_exact::<1>()?[0])
    }

    fn read_i8(&mut self) -> Result<i8, GgufError> {
        Ok(self.read_u8()? as i8)
    }

    fn read_u16(&mut self) -> Result<u16, GgufError> {
        Ok(u16::from_le_bytes(self.read_exact::<2>()?))
    }

    fn read_i16(&mut self) -> Result<i16, GgufError> {
        Ok(i16::from_le_bytes(self.read_exact::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, GgufError> {
        Ok(u32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_i32(&mut self) -> Result<i32, GgufError> {
        Ok(i32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_u64(&mut self) -> Result<u64, GgufError> {
        Ok(u64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_i64(&mut self) -> Result<i64, GgufError> {
        Ok(i64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_f32(&mut self) -> Result<f32, GgufError> {
        Ok(f32::from_le_bytes(self.read_exact::<4>()?))
    }

    fn read_f64(&mut self) -> Result<f64, GgufError> {
        Ok(f64::from_le_bytes(self.read_exact::<8>()?))
    }

    fn read_string(&mut self) -> Result<String, GgufError> {
        let start = self.pos();
        let len = self.read_u64()?;
        let len_usize =
            usize::try_from(len).map_err(|_| GgufError::UnexpectedEof { offset: start })?;
        let bytes = self.read_vec(len_usize)?;
        String::from_utf8(bytes).map_err(|_| GgufError::InvalidUtf8 { offset: start })
    }

    fn read_value(&mut self, ty: GgufValueType, depth: usize) -> Result<MetadataValue, GgufError> {
        const MAX_ARRAY_DEPTH: usize = 8;
        match ty {
            GgufValueType::Uint8 => Ok(MetadataValue::Uint8(self.read_u8()?)),
            GgufValueType::Int8 => Ok(MetadataValue::Int8(self.read_i8()?)),
            GgufValueType::Uint16 => Ok(MetadataValue::Uint16(self.read_u16()?)),
            GgufValueType::Int16 => Ok(MetadataValue::Int16(self.read_i16()?)),
            GgufValueType::Uint32 => Ok(MetadataValue::Uint32(self.read_u32()?)),
            GgufValueType::Int32 => Ok(MetadataValue::Int32(self.read_i32()?)),
            GgufValueType::Float32 => Ok(MetadataValue::Float32(self.read_f32()?)),
            GgufValueType::Bool => Ok(MetadataValue::Bool(self.read_u8()? != 0)),
            GgufValueType::String => Ok(MetadataValue::String(self.read_string()?)),
            GgufValueType::Uint64 => Ok(MetadataValue::Uint64(self.read_u64()?)),
            GgufValueType::Int64 => Ok(MetadataValue::Int64(self.read_i64()?)),
            GgufValueType::Float64 => Ok(MetadataValue::Float64(self.read_f64()?)),
            GgufValueType::Array => {
                if depth >= MAX_ARRAY_DEPTH {
                    return Err(GgufError::UnexpectedEof { offset: self.pos() });
                }
                let raw_elem = self.read_u32()?;
                let elem_type = GgufValueType::from_u32(raw_elem)
                    .ok_or(GgufError::UnknownValueType(raw_elem))?;
                let len = self.read_u64()?;
                let len_usize = usize::try_from(len)
                    .map_err(|_| GgufError::UnexpectedEof { offset: self.pos() })?;
                // Every array element occupies at least 1 byte in the stream.
                if (len_usize as u64) > self.remaining() {
                    return Err(GgufError::UnexpectedEof { offset: self.pos() });
                }
                let mut items = Vec::with_capacity(len_usize);
                for _ in 0..len_usize {
                    items.push(self.read_value(elem_type, depth + 1)?);
                }
                Ok(MetadataValue::Array(items))
            }
        }
    }
}
