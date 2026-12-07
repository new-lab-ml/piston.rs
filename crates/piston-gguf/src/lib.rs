//! Zero-copy GGUF v2/v3 parser for `piston.rs`.

mod error;
mod parser;
mod types;

pub use error::GgufError;
pub use parser::GgufFile;
pub use types::{GgmlType, GgufValueType, MetadataValue, ModelSummary, TensorInfo, TensorRole};

#[cfg(test)]
mod tests {
    use super::*;

    fn push_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_synthetic_gguf() -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes()); // version 3
        buf.extend_from_slice(&2u64.to_le_bytes()); // 2 tensors
        buf.extend_from_slice(&3u64.to_le_bytes()); // 3 kv pairs

        // KV 1: general.architecture = "llama"
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        push_str(&mut buf, "llama");

        // KV 2: llama.block_count = 32
        push_str(&mut buf, "llama.block_count");
        buf.extend_from_slice(&(GgufValueType::Uint32 as u32).to_le_bytes());
        buf.extend_from_slice(&32u32.to_le_bytes());

        // KV 3: tokenizer.ggml.tokens = ["<unk>", "hello"]
        push_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&(GgufValueType::Array as u32).to_le_bytes());
        buf.extend_from_slice(&(GgufValueType::String as u32).to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        push_str(&mut buf, "<unk>");
        push_str(&mut buf, "hello");

        // Tensor 1: token_embd.weight [4, 2] F32 at offset 0 (32 bytes)
        push_str(&mut buf, "token_embd.weight");
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&4u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // F32
        buf.extend_from_slice(&0u64.to_le_bytes()); // offset 0

        // Tensor 2: blk.0.ffn_gate_exps.weight [256] IQ4_XS at offset 32 (136 bytes)
        push_str(&mut buf, "blk.0.ffn_gate_exps.weight");
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&256u64.to_le_bytes());
        buf.extend_from_slice(&23u32.to_le_bytes()); // IQ4_XS
        buf.extend_from_slice(&32u64.to_le_bytes()); // offset 32

        // Align to 32 bytes
        while buf.len() % 32 != 0 {
            buf.push(0);
        }

        // Payload: 32 bytes for tensor 1 + 136 bytes for tensor 2
        buf.extend_from_slice(&[0xAA; 32]);
        buf.extend_from_slice(&[0x55; 136]);
        buf
    }

    #[test]
    fn parses_synthetic_gguf_and_reads_zero_copy_tensors() {
        let bytes = build_synthetic_gguf();
        let gguf = GgufFile::from_bytes(bytes).expect("synthetic GGUF should parse");

        assert_eq!(gguf.version, 3);
        assert_eq!(gguf.alignment, 32);
        assert_eq!(gguf.tensors.len(), 2);

        let summary = gguf.summary();
        assert_eq!(summary.architecture, "llama");
        assert_eq!(summary.block_count, Some(32));
        assert_eq!(summary.vocab_size, Some(2));
        assert_eq!(summary.shared_critical_bytes, 32);
        assert_eq!(summary.moe_experts_bytes, 136);
        assert!(summary.is_moe());

        let t0 = &gguf.tensors[0];
        let t1 = &gguf.tensors[1];
        assert_eq!(gguf.tensor_bytes(t0).unwrap(), &[0xAA; 32]);
        assert_eq!(gguf.tensor_bytes(t1).unwrap(), &[0x55; 136]);
    }

    #[test]
    fn rejects_invalid_magic() {
        let err = GgufFile::from_bytes(b"NOPE1234".to_vec()).unwrap_err();
        assert!(matches!(err, GgufError::InvalidMagic));
    }

    #[test]
    fn rejects_unsupported_version() {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&1u32.to_le_bytes());
        let err = GgufFile::from_bytes(buf).unwrap_err();
        assert!(matches!(err, GgufError::UnsupportedVersion(1)));
    }
}
