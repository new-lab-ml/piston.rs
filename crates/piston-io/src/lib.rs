//! High-speed tensor weight I/O (Direct I/O, `io_uring`, managed buffer pool, and background prefetch).

pub mod aligned;
pub mod error;
pub mod pool;
pub mod prefetcher;
pub mod source;

pub use aligned::{AlignedBuf, DIRECT_IO_ALIGN};
pub use error::IoError;
pub use pool::{BufferPool, BufferPoolStats, PooledBuf};
pub use prefetcher::{PrefetchHandle, Prefetcher};
pub use source::{DirectWeightSource, DiskWeightSource, TensorRegion, WeightSource};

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

    #[test]
    fn direct_weight_source_and_buffer_pool_handle_unaligned_and_batch_reads() {
        let mut path = std::env::temp_dir();
        path.push(format!("piston_direct_io_test_{}.bin", std::process::id()));
        // 20 KiB payload (not a multiple of 4096 at the end if we trim, let's make it 19000 bytes).
        let payload: Vec<u8> = (0..19_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &payload).unwrap();

        let pool = BufferPool::new(1024 * 1024);
        let source = DirectWeightSource::open(&path, Arc::clone(&pool)).unwrap();

        // Unaligned region crossing 4096-byte boundary.
        let r1 = TensorRegion {
            file_offset: 4000,
            len: 300,
        };
        let r2 = TensorRegion {
            file_offset: 18_500,
            len: 500,
        };

        let mut b1 = vec![0u8; r1.len];
        let mut b2 = vec![0u8; r2.len];
        source
            .read_batch_into(&mut [(r1, &mut b1), (r2, &mut b2)])
            .unwrap();

        assert_eq!(&b1[..], &payload[4000..4300]);
        assert_eq!(&b2[..], &payload[18_500..19_000]);

        // Second read should reuse pooled buffers without new allocations.
        let stats_after_first = pool.stats();
        let mut b3 = vec![0u8; r1.len];
        source.read_region_into(r1, &mut b3).unwrap();
        assert_eq!(&b3[..], &payload[4000..4300]);
        let stats_after_second = pool.stats();
        assert!(stats_after_second.reuses > stats_after_first.reuses);

        let _ = std::fs::remove_file(&path);
    }
}
