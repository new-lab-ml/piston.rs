//! High-speed tensor weight I/O (positional disk reads, mmap, and background prefetch).

pub mod error;
pub mod prefetcher;
pub mod source;

pub use error::IoError;
pub use prefetcher::{PrefetchHandle, Prefetcher};
pub use source::{DiskWeightSource, MmapWeightSource, TensorRegion, WeightSource};

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use piston_gguf::{GgmlType, TensorInfo};

    use super::*;

    fn sample_tensor(name: &str, offset: u64, byte_size: u64) -> TensorInfo {
        TensorInfo {
            name: name.to_string(),
            dims: vec![16, 4],
            ggml_type: GgmlType::F32,
            offset,
            element_count: byte_size / 4,
            byte_size: Some(byte_size),
        }
    }

    #[test]
    fn moe_expert_region_splits_stacked_tensor_evenly() {
        let tensor = sample_tensor("blk.0.ffn_gate_exps.weight", 64, 4096);
        let r0 = TensorRegion::moe_expert(1024, &tensor, 0, 4).unwrap();
        let r2 = TensorRegion::moe_expert(1024, &tensor, 2, 4).unwrap();

        assert_eq!(r0.file_offset, 1024 + 64);
        assert_eq!(r0.len, 1024);
        assert_eq!(r2.file_offset, 1024 + 64 + 2048);
        assert_eq!(r2.len, 1024);

        assert!(TensorRegion::moe_expert(1024, &tensor, 4, 4).is_err());
    }

    #[test]
    fn disk_weight_source_and_prefetcher_read_exact_regions() {
        let mut path = std::env::temp_dir();
        path.push(format!("piston_io_test_{}.bin", std::process::id()));
        let payload: Vec<u8> = (0..256u32).flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(&path, &payload).unwrap();

        let source = Arc::new(DiskWeightSource::open(&path).unwrap());
        let region = TensorRegion {
            file_offset: 128,
            len: 64,
        };
        let direct = source.read_region(region).unwrap();
        assert_eq!(direct.as_slice(), &payload[128..192]);

        let prefetcher = Prefetcher::new(source.clone());
        let handle = prefetcher.prefetch(region).unwrap();
        let prefetched = handle.wait().unwrap();
        assert_eq!(prefetched, direct);
        assert_eq!(source.bytes_read(), 128);

        let _ = std::fs::remove_file(&path);
    }
}
