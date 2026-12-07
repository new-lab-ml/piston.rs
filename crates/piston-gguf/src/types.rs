use std::collections::BTreeMap;
use std::fmt;

/// GGML tensor element / quantization type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q8_1,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Q8K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    I8,
    I16,
    I32,
    I64,
    F64,
    Iq1M,
    Bf16,
    Tq1_0,
    Tq2_0,
    Mxfp4,
    Unknown(u32),
}

impl GgmlType {
    /// Converts a raw GGML type ID from a GGUF header.
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Q4_0,
            3 => Self::Q4_1,
            6 => Self::Q5_0,
            7 => Self::Q5_1,
            8 => Self::Q8_0,
            9 => Self::Q8_1,
            10 => Self::Q2K,
            11 => Self::Q3K,
            12 => Self::Q4K,
            13 => Self::Q5K,
            14 => Self::Q6K,
            15 => Self::Q8K,
            16 => Self::Iq2Xxs,
            17 => Self::Iq2Xs,
            18 => Self::Iq3Xxs,
            19 => Self::Iq1S,
            20 => Self::Iq4Nl,
            21 => Self::Iq3S,
            22 => Self::Iq2S,
            23 => Self::Iq4Xs,
            24 => Self::I8,
            25 => Self::I16,
            26 => Self::I32,
            27 => Self::I64,
            28 => Self::F64,
            29 => Self::Iq1M,
            30 => Self::Bf16,
            34 => Self::Tq1_0,
            35 => Self::Tq2_0,
            39 => Self::Mxfp4,
            other => Self::Unknown(other),
        }
    }

    /// Returns `(block_elements, block_bytes)` if the type layout is known.
    pub const fn block_layout(self) -> Option<(u64, u64)> {
        match self {
            Self::F32 => Some((1, 4)),
            Self::F16 => Some((1, 2)),
            Self::Q4_0 => Some((32, 18)),
            Self::Q4_1 => Some((32, 20)),
            Self::Q5_0 => Some((32, 22)),
            Self::Q5_1 => Some((32, 24)),
            Self::Q8_0 => Some((32, 34)),
            Self::Q8_1 => Some((32, 36)),
            Self::Q2K => Some((256, 84)),
            Self::Q3K => Some((256, 110)),
            Self::Q4K => Some((256, 144)),
            Self::Q5K => Some((256, 176)),
            Self::Q6K => Some((256, 210)),
            Self::Q8K => Some((256, 292)),
            Self::Iq2Xxs => Some((256, 66)),
            Self::Iq2Xs => Some((256, 74)),
            Self::Iq3Xxs => Some((256, 98)),
            Self::Iq1S => Some((256, 50)),
            Self::Iq4Nl => Some((32, 18)),
            Self::Iq3S => Some((256, 110)),
            Self::Iq2S => Some((256, 82)),
            Self::Iq4Xs => Some((256, 136)),
            Self::I8 => Some((1, 1)),
            Self::I16 => Some((1, 2)),
            Self::I32 => Some((1, 4)),
            Self::I64 => Some((1, 8)),
            Self::F64 => Some((1, 8)),
            Self::Iq1M => Some((256, 56)),
            Self::Bf16 => Some((1, 2)),
            Self::Tq1_0 => Some((256, 54)),
            Self::Tq2_0 => Some((256, 66)),
            Self::Mxfp4 => Some((32, 17)),
            Self::Unknown(_) => None,
        }
    }

    /// Computes the byte size required for `element_count` elements.
    pub fn byte_size(self, element_count: u64) -> Option<u64> {
        let (block_elems, block_bytes) = self.block_layout()?;
        let blocks = element_count.div_ceil(block_elems);
        blocks.checked_mul(block_bytes)
    }
}

impl fmt::Display for GgmlType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::F32 => f.write_str("F32"),
            Self::F16 => f.write_str("F16"),
            Self::Q4_0 => f.write_str("Q4_0"),
            Self::Q4_1 => f.write_str("Q4_1"),
            Self::Q5_0 => f.write_str("Q5_0"),
            Self::Q5_1 => f.write_str("Q5_1"),
            Self::Q8_0 => f.write_str("Q8_0"),
            Self::Q8_1 => f.write_str("Q8_1"),
            Self::Q2K => f.write_str("Q2_K"),
            Self::Q3K => f.write_str("Q3_K"),
            Self::Q4K => f.write_str("Q4_K"),
            Self::Q5K => f.write_str("Q5_K"),
            Self::Q6K => f.write_str("Q6_K"),
            Self::Q8K => f.write_str("Q8_K"),
            Self::Iq2Xxs => f.write_str("IQ2_XXS"),
            Self::Iq2Xs => f.write_str("IQ2_XS"),
            Self::Iq3Xxs => f.write_str("IQ3_XXS"),
            Self::Iq1S => f.write_str("IQ1_S"),
            Self::Iq4Nl => f.write_str("IQ4_NL"),
            Self::Iq3S => f.write_str("IQ3_S"),
            Self::Iq2S => f.write_str("IQ2_S"),
            Self::Iq4Xs => f.write_str("IQ4_XS"),
            Self::I8 => f.write_str("I8"),
            Self::I16 => f.write_str("I16"),
            Self::I32 => f.write_str("I32"),
            Self::I64 => f.write_str("I64"),
            Self::F64 => f.write_str("F64"),
            Self::Iq1M => f.write_str("IQ1_M"),
            Self::Bf16 => f.write_str("BF16"),
            Self::Tq1_0 => f.write_str("TQ1_0"),
            Self::Tq2_0 => f.write_str("TQ2_0"),
            Self::Mxfp4 => f.write_str("MXFP4"),
            Self::Unknown(id) => write!(f, "UNKNOWN({id})"),
        }
    }
}

/// GGUF metadata value tag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum GgufValueType {
    Uint8 = 0,
    Int8 = 1,
    Uint16 = 2,
    Int16 = 3,
    Uint32 = 4,
    Int32 = 5,
    Float32 = 6,
    Bool = 7,
    String = 8,
    Array = 9,
    Uint64 = 10,
    Int64 = 11,
    Float64 = 12,
}

impl GgufValueType {
    pub const fn from_u32(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::Uint8),
            1 => Some(Self::Int8),
            2 => Some(Self::Uint16),
            3 => Some(Self::Int16),
            4 => Some(Self::Uint32),
            5 => Some(Self::Int32),
            6 => Some(Self::Float32),
            7 => Some(Self::Bool),
            8 => Some(Self::String),
            9 => Some(Self::Array),
            10 => Some(Self::Uint64),
            11 => Some(Self::Int64),
            12 => Some(Self::Float64),
            _ => None,
        }
    }
}

/// Typed GGUF metadata value.
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    Uint8(u8),
    Int8(i8),
    Uint16(u16),
    Int16(i16),
    Uint32(u32),
    Int32(i32),
    Float32(f32),
    Bool(bool),
    String(String),
    Array(Vec<MetadataValue>),
    Uint64(u64),
    Int64(i64),
    Float64(f64),
}

impl MetadataValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::Uint8(v) => Some(v as u64),
            Self::Uint16(v) => Some(v as u64),
            Self::Uint32(v) => Some(v as u64),
            Self::Uint64(v) => Some(v),
            Self::Int8(v) if v >= 0 => Some(v as u64),
            Self::Int16(v) if v >= 0 => Some(v as u64),
            Self::Int32(v) if v >= 0 => Some(v as u64),
            Self::Int64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_array_len(&self) -> Option<usize> {
        match self {
            Self::Array(items) => Some(items.len()),
            _ => None,
        }
    }
}

/// Descriptor for a single tensor inside a GGUF file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: GgmlType,
    /// Byte offset relative to `tensor_data_offset`.
    pub offset: u64,
    /// Total number of elements (`dims.iter().product()`).
    pub element_count: u64,
    /// Byte length of the tensor payload, if `ggml_type` has a known layout.
    pub byte_size: Option<u64>,
}

/// Classification of tensor role for smart RAM vs. Disk placement planning.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorRole {
    /// Embeddings, output head, norms, and router weights — small & hot on every token.
    SharedCritical,
    /// Attention projections (`attn_*`, `wq`, `wk`, `wv`, `wo`, etc.).
    Attention,
    /// Dense FFN weights (`ffn_gate`, `ffn_up`, `ffn_down`).
    DenseFfn,
    /// Mixture-of-Experts routed weights (`*_exps*`).
    MoeExperts,
    /// Any other tensor.
    Other,
}

impl TensorInfo {
    /// Classifies this tensor by its GGUF naming convention.
    pub fn role(&self) -> TensorRole {
        let name = self.name.as_str();
        if name.contains("_exps") {
            TensorRole::MoeExperts
        } else if name.starts_with("token_embd")
            || name.starts_with("output")
            || name.contains("norm")
            || name.contains("ffn_gate_inp")
            || name.contains("_shexp")
        {
            TensorRole::SharedCritical
        } else if name.contains("attn_") {
            TensorRole::Attention
        } else if name.contains("ffn_") {
            TensorRole::DenseFfn
        } else {
            TensorRole::Other
        }
    }
}

/// High-level summary extracted from GGUF metadata and tensor descriptors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelSummary {
    pub architecture: String,
    pub name: Option<String>,
    pub file_size_bytes: u64,
    pub tensor_data_offset: u64,
    pub total_tensor_bytes: u64,
    pub shared_critical_bytes: u64,
    pub attention_bytes: u64,
    pub dense_ffn_bytes: u64,
    pub moe_experts_bytes: u64,
    pub other_bytes: u64,
    pub tensor_count: usize,
    pub block_count: Option<u64>,
    pub context_length: Option<u64>,
    pub embedding_length: Option<u64>,
    pub head_count: Option<u64>,
    pub head_count_kv: Option<u64>,
    pub attention_key_length: Option<u64>,
    pub expert_count: Option<u64>,
    pub expert_used_count: Option<u64>,
    pub vocab_size: Option<usize>,
    pub quant_histogram: BTreeMap<GgmlType, (usize, u64)>,
}

impl ModelSummary {
    pub fn is_moe(&self) -> bool {
        self.expert_count.is_some_and(|n| n > 1) || self.moe_experts_bytes > 0
    }
}
